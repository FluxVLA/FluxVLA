# Copyright 2026 Limx Dynamics
"""Explicit checkpoint I/O for mounts without file expansion or symlinks.

The payload formats remain torch and safetensors. A single JSON reference is
published only after both immutable payloads have been closed and read back.
This does not change native filesystem saves or qualify large FUSE caches.
"""

import hashlib
import json
import os
import struct
import sys
import uuid
from pathlib import Path

import torch
from safetensors.torch import save

CHUNK_BYTES = 1024 * 1024
SCHEMA = 'fluxvla.streaming-checkpoint.v1'
MAX_HEADER_BYTES = 100_000_000


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _write_all(stream, data, digest):
    view = memoryview(data)
    for offset in range(0, len(view), CHUNK_BYTES):
        chunk = view[offset:offset + CHUNK_BYTES]
        if stream.write(chunk) != len(chunk):
            raise OSError('Short checkpoint write')
        digest.update(chunk)


def _tensor_header(tensors):
    if sys.byteorder != 'little':
        raise ValueError('Streaming safetensors requires a little-endian host')
    ranges = []
    for name, tensor in tensors.items():
        if (not isinstance(tensor, torch.Tensor)
                or tensor.layout != torch.strided
                or tensor.device.type != 'cpu' or not tensor.is_contiguous()):
            raise ValueError('Streaming export requires contiguous '
                             'CPU tensors')
        size = tensor.numel() * tensor.element_size()
        if size:
            ranges.append((tensor.data_ptr(), tensor.data_ptr() + size, name))
    ranges.sort()
    for left, right in zip(ranges, ranges[1:]):
        if right[0] < left[1]:
            raise RuntimeError('Some tensors share memory: '
                               f'{left[2]}, {right[2]}')

    # Let the installed public serializer validate names/dtypes and encode the
    # dtype tags. Only zero-element tensors are serialized into Python bytes.
    skeleton = save({
        name: torch.empty(0, dtype=tensor.dtype, device='cpu')
        for name, tensor in tensors.items()
    })
    length = struct.unpack('<Q', skeleton[:8])[0]
    dtype_header = json.loads(skeleton[8:8 + length])
    header = {}
    offset = 0
    for name in sorted(tensors, key=lambda k: (-tensors[k].element_size(), k)):
        tensor = tensors[name]
        dtype = dtype_header[name]['dtype']
        if dtype.startswith('F4'):
            raise ValueError('Streaming export does not support packed dtypes')
        size = tensor.numel() * tensor.element_size()
        header[name] = {
            'dtype': dtype,
            'shape': list(tensor.shape),
            'data_offsets': [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(
        header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 8)
    if len(encoded) > MAX_HEADER_BYTES:
        raise ValueError('Safetensors header exceeds the format limit')
    return header, encoded, offset


def write_safetensors_streaming(tensors, path):
    """Write CPU tensor byte views with bounded chunks; return verified hash.

    GPU/noncontiguous/shared/packed tensors fail explicitly. FSDP callers move
    state to CPU and flatten/pack it using the same rules as native export.
    """
    header, encoded, payload_size = _tensor_header(tensors)
    digest = hashlib.sha256()
    with Path(path).open('xb') as stream:
        _write_all(stream, struct.pack('<Q', len(encoded)), digest)
        _write_all(stream, encoded, digest)
        for name in header:
            # reshape handles scalar tensors; uint8 avoids numpy BF16 support.
            raw = tensors[name].detach().reshape(-1).view(torch.uint8).numpy()
            _write_all(stream, memoryview(raw), digest)
        stream.flush()
        os.fsync(stream.fileno())
    size = 8 + len(encoded) + payload_size
    expected = digest.hexdigest()
    if Path(path).stat().st_size != size or _sha256(path) != expected:
        raise OSError('Safetensors readback differs from the written payload')
    return {'size': size, 'sha256': expected}


def _stage_path(path):
    path = Path(path)
    return path.with_name(f'.{path.name}.{uuid.uuid4().hex}.partial')


def save_streaming_checkpoint(checkpoint, tensors, checkpoint_path):
    """Save both payloads and publish latest JSON; exceptions never fall back.

    Use a fresh output directory when switching from native saving. Existing
    step filenames are never overwritten. On failure, unreferenced partials
    or complete payloads remain available for diagnosis.
    """
    pt = Path(checkpoint_path)
    sf = pt.with_suffix('.safetensors')
    if pt.exists() or sf.exists():
        raise FileExistsError('Streaming checkpoint payloads are immutable')
    if not tensors:
        raise ValueError('Cannot publish a checkpoint without '
                         'exported weights')
    # Validate before writing a potentially large torch checkpoint.
    _tensor_header(tensors)
    stages = {p: _stage_path(p) for p in (pt, sf)}
    torch.save(checkpoint, stages[pt])
    with stages[pt].open('rb+') as stream:
        os.fsync(stream.fileno())
    pt_info = {
        'size': stages[pt].stat().st_size,
        'sha256': _sha256(stages[pt]),
    }
    sf_info = write_safetensors_streaming(tensors, stages[sf])
    manifest = {
        'schema': SCHEMA,
        'global_step': checkpoint['global_step'],
        'epoch': checkpoint['epoch'],
        'checkpoint': dict(path=pt.name, **pt_info),
        'safetensors': dict(path=sf.name, **sf_info),
    }
    # Neither file is the latest reference until both are fully verified.
    os.replace(stages[sf], sf)
    os.replace(stages[pt], pt)
    latest = pt.parent / 'latest-checkpoint.json'
    stage = _stage_path(latest)
    payload = (json.dumps(manifest, indent=2) + '\n').encode('utf-8')
    digest = hashlib.sha256()
    with stage.open('xb') as stream:
        _write_all(stream, payload, digest)
        stream.flush()
        os.fsync(stream.fileno())
    if _sha256(stage) != digest.hexdigest():
        raise OSError('Latest checkpoint reference failed readback')
    os.replace(stage, latest)
    return manifest


def resolve_streaming_checkpoint(manifest_path):
    """Validate one reference snapshot and return its torch payload path."""
    path = Path(manifest_path)
    with path.open('rb') as stream:
        payload = stream.read(CHUNK_BYTES + 1)
    if len(payload) > CHUNK_BYTES:
        raise ValueError('Checkpoint reference exceeds 1MiB')
    manifest = json.loads(payload)
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported checkpoint reference schema')
    resolved = {}
    for key, suffix in (('checkpoint', '.pt'), ('safetensors',
                                                '.safetensors')):
        row = manifest[key]
        name = row['path']
        if (not isinstance(name, str) or Path(name).name != name or '/' in name
                or '\\' in name or not name.endswith(suffix)):
            raise ValueError('Checkpoint reference requires '
                             'payload basenames')
        target = path.parent / name
        if target.is_symlink():
            raise ValueError(
                'Streaming checkpoint payload cannot be a symlink')
        if (target.stat().st_size != row['size']
                or _sha256(target) != row['sha256']):
            raise OSError(f'Checkpoint reference integrity failure: {name}')
        resolved[key] = target
    if (resolved['checkpoint'].with_suffix('.safetensors') !=
            resolved['safetensors']):
        raise ValueError('Checkpoint reference payload names do not match')
    return str(resolved['checkpoint'])
