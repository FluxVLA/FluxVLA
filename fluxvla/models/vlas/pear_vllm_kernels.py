# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Portable fused kernels and MTP speculative decoding for PEAR on vLLM.

Upstream ``mit-han-lab/pear`` ships Hopper-only (``sm_90``, ``TP=4``) and
Datacenter-Blackwell-only (``sm_100``, ``TP=2``) rollout plugins tied to
``vllm==0.34.0``, plus an RTX-5090/PRO-6000-only NVFP4 ``TP=1`` deploy plugin.
Meanwhile, stock ``vllm`` disables fused QK-RMSNorm-RoPE-Gate on multimodal
``Qwen3_5ForConditionalGeneration`` and fails when running ``MTPSpeculator``
against ``mit-han-lab/Qwen3.8-27B-PEAR`` because:

1. RL-exported ``Qwen3.8-27B-PEAR`` sets ``mtp_num_hidden_layers=0`` and omits
   the frozen ``mtp.*`` layer from base ``Qwen/Qwen3.8-27B``;
2. Stock ``MTPSpeculator.load_draft_model`` instantiates ``Qwen3_5MTP`` with
   the *target* ``model_config`` (``mtp_num_hidden_layers=0``) instead of
   ``draft_model_config`` (``mtp_num_hidden_layers=1``);
3. Stock ``AutoRegressiveSpeculator`` feeds 1-D ``positions`` into
   ``Qwen3_5MTP`` instead of advancing 3-D ``M-RoPE`` ``(T, H, W)`` positions.

This module provides:

* :func:`prepare_pear_mtp_draft` — builds a lightweight (~1.05 GB) MTP draft
  checkpoint directory by extracting only the 15 ``mtp.*`` tensors from
  ``Qwen/Qwen3.8-27B`` shard 18 and linking ``embed_tokens`` / ``lm_head`` +
  tokenizer assets from the target PEAR checkpoint;
* :func:`install_pear_vllm_kernels` & :class:`PearVLLMWorkerExtension` —
  GPU-agnostic (``sm_80`` A800/A100, ``sm_90`` H100/H800, ``sm_100`` B200,
  ``sm_120`` RTX PRO 5000/6000/5090; any ``TP``) custom kernels and M-RoPE MTP
  speculator compatible with both ``vllm 0.28.x`` and ``vllm 0.34.x``:

  - FP32 ``cos_sin`` rotary cache (``PearFp32Rope``),
  - Fused Triton ``_qk_norm_rope_gate_kernel`` (FP32 ``(1 + w)`` Q/K RMSNorm +
    3-D interleaved M-RoPE + Q-gate split in one pass, no BF16 round-trip),
  - Fused Triton ``_fused_sigmoid_mul_kernel`` (FP32 ``attn * sigmoid(gate)``
    with a single BF16 store),
  - Fused FlashInfer ``silu_and_mul`` SwiGLU MLP across all 64 target layers +
    MTP layer,
  - ``PearQwen3_5MTPSpeculator`` (``SPECULATIVE_TOKENS=3`` +
    ``use_local_argmax_reduction=True`` + 3-D M-RoPE CUDA-graph-safe drafting).
"""

from __future__ import annotations
import copy
import json
import logging
import os
import shutil
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_BASE_MTP_REPO = 'Qwen/Qwen3.8-27B'
# Official base commit used by mit-han-lab/pear scripts/models/qwen3_8_27b.sh:
OFFICIAL_QWEN3_8_27B_REVISION = '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
DEFAULT_BASE_MTP_REVISION = OFFICIAL_QWEN3_8_27B_REVISION
DEFAULT_BASE_MTP_SHARD = 'model-00018-of-00018.safetensors'
DEFAULT_SPECULATIVE_TOKENS = 3
STANDALONE_MODULE_DIR = str(Path(__file__).resolve().parent)
# Import directly as top-level ``pear_vllm_kernels`` (with
# STANDALONE_MODULE_DIR on PYTHONPATH) so standalone vLLM virtualenvs never
# trigger fluxvla/__init__.py or compiled C++/CUDA ops required only by
# FluxVLA training runners.
WORKER_EXTENSION_CLS = 'pear_vllm_kernels.PearVLLMWorkerExtension'

_TOKENIZER_ASSET_FILENAMES = (
    'tokenizer.json',
    'tokenizer_config.json',
    'vocab.json',
    'merges.txt',
    'special_tokens_map.json',
    'added_tokens.json',
    'chat_template.jinja',
    'preprocessor_config.json',
    'video_preprocessor_config.json',
    'generation_config.json',
)

_KERNELS_INSTALLED = False


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        rel = os.path.relpath(src, start=dst.parent)
        dst.symlink_to(rel)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _extract_mtp_safetensors_binary(src_shard: Path,
                                    dst_file: Path) -> tuple[List[str], bool]:
    """Extract ``mtp.*`` tensors from ``src_shard`` in streaming binary."""
    import struct

    with src_shard.open('rb') as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f'Corrupt safetensors header in {src_shard}')
        hdr_len = struct.unpack('<Q', raw_len)[0]
        hdr = json.loads(fh.read(hdr_len).decode('utf-8'))
        data_base = 8 + hdr_len

        mtp_keys = sorted(k for k in hdr if k.startswith('mtp.'))
        has_lm_head = 'lm_head.weight' in hdr
        if not mtp_keys:
            raise ValueError(
                f'No mtp.* tensors found in {src_shard}; expected frozen '
                f'Qwen3.8-27B MTP layer weights.')

        new_hdr: Dict[str, Any] = {'__metadata__': {'format': 'pt'}}
        cur_off = 0
        copy_spans: List[tuple[int, int]] = []
        for key in mtp_keys:
            entry = hdr[key]
            start, end = int(entry['data_offsets'][0]), int(
                entry['data_offsets'][1])
            nbytes = end - start
            new_hdr[key] = {
                'dtype': entry['dtype'],
                'shape': entry['shape'],
                'data_offsets': [cur_off, cur_off + nbytes],
            }
            copy_spans.append((data_base + start, nbytes))
            cur_off += nbytes

        new_hdr_bytes = json.dumps(
            new_hdr, separators=(',', ':')).encode('utf-8')
        pad = (-len(new_hdr_bytes)) % 8
        if pad:
            new_hdr_bytes += b' ' * pad

        tmp_file = dst_file.with_suffix('.safetensors.tmp')
        with tmp_file.open('wb') as out_fh:
            out_fh.write(struct.pack('<Q', len(new_hdr_bytes)))
            out_fh.write(new_hdr_bytes)
            chunk_sz = 32 * 1024 * 1024
            for abs_off, rem in copy_spans:
                fh.seek(abs_off)
                while rem > 0:
                    buf = fh.read(min(chunk_sz, rem))
                    if not buf:
                        raise EOFError(
                            f'Unexpected EOF reading {src_shard} at {abs_off}')
                    out_fh.write(buf)
                    rem -= len(buf)
        tmp_file.replace(dst_file)
    return mtp_keys, has_lm_head


def _try_range_download_mtp_safetensors(
    repo_id: str,
    dst_file: Path,
    *,
    revision: Optional[str] = OFFICIAL_QWEN3_8_27B_REVISION,
    shard_filename: str = DEFAULT_BASE_MTP_SHARD,
) -> Optional[tuple[List[str], bool]]:
    """Fetch only the ~849 MB ``mtp.*`` byte range from HF via HTTP Range."""
    import concurrent.futures
    import struct
    import urllib.request

    endpoint = os.environ.get('HF_ENDPOINT',
                              'https://huggingface.co').rstrip('/')
    rev = revision or 'main'
    url = f'{endpoint}/{repo_id}/resolve/{rev}/{shard_filename}'
    token = (
        os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))
    base_headers: Dict[str, str] = {'User-Agent': 'FluxVLA-PEAR-MTP/1.0'}
    if token:
        base_headers['Authorization'] = f'Bearer {token}'

    try:
        req = urllib.request.Request(
            url, headers={
                **base_headers,
                'Range': 'bytes=0-65535',
            })
        with urllib.request.urlopen(req, timeout=30) as resp:
            if getattr(resp, 'status', 200) != 206:
                return None
            head_buf = resp.read()
        if len(head_buf) < 8:
            return None
        hdr_len = struct.unpack('<Q', head_buf[:8])[0]
        if len(head_buf) < 8 + hdr_len:
            req_hdr = urllib.request.Request(
                url,
                headers={
                    **base_headers,
                    'Range': f'bytes=8-{8 + hdr_len - 1}',
                },
            )
            with urllib.request.urlopen(req_hdr, timeout=30) as resp_hdr:
                if getattr(resp_hdr, 'status', 200) != 206:
                    return None
                hdr_bytes = resp_hdr.read()
        else:
            hdr_bytes = head_buf[8:8 + hdr_len]

        hdr = json.loads(hdr_bytes.decode('utf-8'))
        mtp_keys = sorted(k for k in hdr if k.startswith('mtp.'))
        if not mtp_keys:
            return None
        has_lm_head = 'lm_head.weight' in hdr

        # Check if mtp.* tensors form a compact slice (849.4 MB vs 3.39 GB).
        data_base = 8 + hdr_len
        min_rel = min(int(hdr[k]['data_offsets'][0]) for k in mtp_keys)
        max_rel = max(int(hdr[k]['data_offsets'][1]) for k in mtp_keys)
        mtp_total = sum(
            int(hdr[k]['data_offsets'][1]) - int(hdr[k]['data_offsets'][0])
            for k in mtp_keys)
        if max_rel - min_rel != mtp_total:
            return None

        new_hdr: Dict[str, Any] = {'__metadata__': {'format': 'pt'}}
        for key in mtp_keys:
            entry = hdr[key]
            s, e = int(entry['data_offsets'][0]), int(entry['data_offsets'][1])
            new_hdr[key] = {
                'dtype': entry['dtype'],
                'shape': entry['shape'],
                'data_offsets': [s - min_rel, e - min_rel],
            }
        new_hdr_bytes = json.dumps(
            new_hdr, separators=(',', ':')).encode('utf-8')
        pad = (-len(new_hdr_bytes)) % 8
        if pad:
            new_hdr_bytes += b' ' * pad
        out_data_offset = 8 + len(new_hdr_bytes)

        tmp_file = dst_file.with_suffix('.safetensors.tmp')
        with tmp_file.open('wb') as out_fh:
            out_fh.truncate(out_data_offset + mtp_total)
            out_fh.seek(0)
            out_fh.write(struct.pack('<Q', len(new_hdr_bytes)))
            out_fh.write(new_hdr_bytes)

        chunk_sz = 32 * 1024 * 1024
        ranges: List[tuple[int, int, int]] = []
        rel_pos = 0
        while rel_pos < mtp_total:
            ln = min(chunk_sz, mtp_total - rel_pos)
            src_start = data_base + min_rel + rel_pos
            ranges.append((rel_pos, src_start, src_start + ln - 1))
            rel_pos += ln

        def _fetch_part(spec: tuple[int, int, int]) -> tuple[int, bytes]:
            dst_rel, byte_s, byte_e = spec
            expected = byte_e - byte_s + 1
            for attempt in range(4):
                try:
                    r = urllib.request.Request(
                        url,
                        headers={
                            **base_headers,
                            'Range': f'bytes={byte_s}-{byte_e}',
                        },
                    )
                    with urllib.request.urlopen(r, timeout=90) as pr:
                        body = pr.read()
                    if len(body) != expected:
                        raise IOError(f'Short read {len(body)} != {expected}')
                    return dst_rel, body
                except Exception:
                    if attempt == 3:
                        raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            with tmp_file.open('r+b') as out_fh:
                futures = [pool.submit(_fetch_part, sp) for sp in ranges]
                for fut in concurrent.futures.as_completed(futures):
                    dst_rel, chunk_bytes = fut.result()
                    out_fh.seek(out_data_offset + dst_rel)
                    out_fh.write(chunk_bytes)

        tmp_file.replace(dst_file)
        return mtp_keys, has_lm_head
    except Exception as exc:
        logger.debug('HTTP Range MTP fetch fell back to full shard: %s', exc)
        return None


def _resolve_mtp_safetensors_file(
    mtp_source: str | os.PathLike[str],
    *,
    revision: Optional[str] = OFFICIAL_QWEN3_8_27B_REVISION,
    shard_filename: str = DEFAULT_BASE_MTP_SHARD,
    cache_dir: Optional[str | os.PathLike[str]] = None,
) -> Path:
    source_path = Path(mtp_source)
    if source_path.is_file():
        return source_path.resolve()
    if source_path.is_dir():
        direct = source_path / 'mtp.safetensors'
        if direct.is_file():
            return direct.resolve()
        shard = source_path / shard_filename
        if shard.is_file():
            return shard.resolve()
        index_path = source_path / 'model.safetensors.index.json'
        if index_path.is_file():
            raw_idx = json.loads(index_path.read_text(encoding='utf-8'))
            weight_map = raw_idx.get('weight_map', {})
            mtp_files = sorted({
                fname
                for key, fname in weight_map.items() if key.startswith('mtp.')
            })
            if len(mtp_files) == 1 and (source_path / mtp_files[0]).is_file():
                return (source_path / mtp_files[0]).resolve()
        single = source_path / 'model.safetensors'
        if single.is_file():
            return single.resolve()
        raise FileNotFoundError(
            f'No MTP safetensors shard found under directory {source_path}.')

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=str(mtp_source),
        filename=shard_filename,
        revision=revision,
        cache_dir=None if cache_dir is None else str(cache_dir),
    )
    return Path(downloaded).resolve()


def _resolve_target_model_dir(
    target_model: str | os.PathLike[str],
    *,
    cache_dir: Optional[str | os.PathLike[str]] = None,
) -> Path:
    target_path = Path(target_model)
    if target_path.is_dir():
        return target_path.resolve()

    from huggingface_hub import snapshot_download

    resolved = snapshot_download(
        repo_id=str(target_model),
        allow_patterns=[
            'config.json',
            'model.safetensors.index.json',
            *list(_TOKENIZER_ASSET_FILENAMES),
        ],
        cache_dir=None if cache_dir is None else str(cache_dir),
    )
    return Path(resolved).resolve()


def validate_pear_mtp_draft_dir(draft_dir: str | os.PathLike[str]) -> bool:
    """Return True iff ``draft_dir`` is a ready-to-serve PEAR MTP draft dir."""
    root = Path(draft_dir)
    cfg_path = root / 'config.json'
    mtp_path = root / 'mtp.safetensors'
    index_path = root / 'model.safetensors.index.json'
    if not (cfg_path.is_file() and mtp_path.is_file()
            and index_path.is_file()):
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
        idx = json.loads(index_path.read_text(encoding='utf-8'))
    except Exception:
        return False
    text_cfg = cfg.get('text_config') or {}
    if int(cfg.get('mtp_num_hidden_layers', 0)) < 1:
        return False
    if text_cfg and int(text_cfg.get('mtp_num_hidden_layers', 0)) < 1:
        return False
    weight_map = idx.get('weight_map') or {}
    has_mtp = any(k.startswith('mtp.') for k in weight_map)
    if not has_mtp:
        return False
    for shard_rel in set(weight_map.values()):
        if not (root / shard_rel).exists():
            return False
    return True


def prepare_pear_mtp_draft(
    target_model: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    mtp_source: str | os.PathLike[str] = DEFAULT_BASE_MTP_REPO,
    mtp_revision: Optional[str] = OFFICIAL_QWEN3_8_27B_REVISION,
    shard_filename: str = DEFAULT_BASE_MTP_SHARD,
    head_dtype: str = 'float32',
    cache_dir: Optional[str | os.PathLike[str]] = None,
    force: bool = False,
) -> Path:
    """Build or reuse a lightweight MTP draft directory for Qwen3.8-27B-PEAR.

    Extracts only the ``mtp.*`` tensors (~849.4 MB) into ``mtp.safetensors``
    so ``PearQwen3_5RolloutMTP`` loads quickly before ``load_eagle_model``
    shares the target model's ``embed_tokens`` and ``lm_head`` in GPU memory.
    """
    out_path = Path(output_dir).resolve()
    if not force and validate_pear_mtp_draft_dir(out_path):
        return out_path

    target_dir = _resolve_target_model_dir(target_model, cache_dir=cache_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mtp_out_file = out_path / 'mtp.safetensors'

    source_desc = str(mtp_source)
    range_res: Optional[tuple[List[str], bool]] = None
    if not Path(mtp_source).exists():
        range_res = _try_range_download_mtp_safetensors(
            str(mtp_source),
            mtp_out_file,
            revision=mtp_revision,
            shard_filename=shard_filename,
        )

    if range_res is not None:
        mtp_keys, source_has_lm_head = range_res
        source_shard: Optional[Path] = None
    else:
        source_shard = _resolve_mtp_safetensors_file(
            mtp_source,
            revision=mtp_revision,
            shard_filename=shard_filename,
            cache_dir=cache_dir,
        )
        source_desc = str(source_shard)
        mtp_keys, source_has_lm_head = _extract_mtp_safetensors_binary(
            source_shard, mtp_out_file)

    weight_map: Dict[str, str] = {key: 'mtp.safetensors' for key in mtp_keys}

    # Note: we intentionally keep ONLY mtp.safetensors (~849.4 MB) inside
    # draft_dir so vLLM's DefaultModelLoader does not re-scan 55.6 GB of target
    # shards during draft startup. PearQwen3_5RolloutMTP.load_weights marks
    # embed_tokens and lm_head as satisfied before load_eagle_model shares the
    # target model's GPU embed_tokens and lm_head in-place.
    index_payload = {
        'metadata': {
            'source_mtp_shard': source_desc,
            'target_model': str(target_dir),
        },
        'weight_map': dict(sorted(weight_map.items())),
    }
    (out_path / 'model.safetensors.index.json').write_text(
        json.dumps(index_payload, indent=2) + '\n',
        encoding='utf-8',
    )

    cfg = json.loads((target_dir / 'config.json').read_text(encoding='utf-8'))
    cfg['mtp_num_hidden_layers'] = 1
    if head_dtype:
        cfg['head_dtype'] = head_dtype
    if isinstance(cfg.get('text_config'), dict):
        cfg['text_config']['mtp_num_hidden_layers'] = 1
        if head_dtype:
            cfg['text_config']['head_dtype'] = head_dtype
    (out_path / 'config.json').write_text(
        json.dumps(cfg, indent=2) + '\n',
        encoding='utf-8',
    )

    for asset_name in _TOKENIZER_ASSET_FILENAMES:
        src_asset = target_dir / asset_name
        if src_asset.is_file():
            _link_or_copy(src_asset, out_path / asset_name)

    return out_path


def build_pear_vllm_serve_env(
    base_env: Optional[Mapping[str, str]] = None,
    *,
    use_v2_model_runner: bool = True,
    gdn_decode_kernel: str = 'cuda',
) -> Dict[str, str]:
    """Return env vars enabling vLLM V2 runner + CUDA GDN decode kernel."""
    env = dict(os.environ if base_env is None else base_env)
    env.setdefault('VLLM_ALLREDUCE_USE_FLASHINFER', '0')
    if use_v2_model_runner:
        env['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    if gdn_decode_kernel:
        env['VLLM_GDN_DECODE_KERNEL'] = str(gdn_decode_kernel)
    py_entries = [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p]
    if STANDALONE_MODULE_DIR not in py_entries:
        py_entries.insert(0, STANDALONE_MODULE_DIR)
    env['PYTHONPATH'] = os.pathsep.join(py_entries)
    return env


def build_pear_vllm_serve_command(
    model: str,
    *,
    served_model_name: str = 'qwen3_8_27b',
    host: str = '0.0.0.0',
    port: int = 8000,
    tensor_parallel_size: int = 2,
    max_model_len: int = 260096,
    gpu_memory_utilization: float = 0.88,
    max_num_seqs: int = 16,
    mtp_draft_dir: Optional[str | os.PathLike[str]] = None,
    num_speculative_tokens: int = DEFAULT_SPECULATIVE_TOKENS,
    use_local_argmax_reduction: bool = True,
    enable_custom_kernels: bool = True,
    cudagraph_mode: str = 'FULL_AND_PIECEWISE',
    limit_images_per_prompt: int = 1016,
    vllm_bin: str = 'vllm',
    extra_args: Optional[Sequence[str]] = None,
) -> List[str]:
    """Construct the ``vllm serve`` command with PEAR MTP + fused kernels."""
    cmd: List[str] = [
        str(vllm_bin),
        'serve',
        str(model),
        '--served-model-name',
        str(served_model_name),
        '--host',
        str(host),
        '--port',
        str(int(port)),
        '--tensor-parallel-size',
        str(int(tensor_parallel_size)),
        '--trust-remote-code',
        '--dtype',
        'bfloat16',
        '--max-model-len',
        str(int(max_model_len)),
        '--max-num-seqs',
        str(int(max_num_seqs)),
        '--gpu-memory-utilization',
        str(float(gpu_memory_utilization)),
        '--mamba-cache-mode',
        'align',
        '--enable-prefix-caching',
        '--mm-encoder-attn-backend',
        'TORCH_SDPA',
        '--no-mm-device-do-normalize',
        '--no-numa-bind',
        '--reasoning-parser',
        'qwen3',
        '--generation-config',
        'vllm',
        '--hf-overrides',
        json.dumps({'head_dtype': 'float32'}),
        '--limit-mm-per-prompt',
        json.dumps({
            'image': int(limit_images_per_prompt),
            'video': 0,
        }),
    ]
    if cudagraph_mode:
        cmd.extend([
            '--compilation-config',
            json.dumps({'cudagraph_mode': str(cudagraph_mode)}),
        ])
    if enable_custom_kernels:
        cmd.extend(['--worker-extension-cls', WORKER_EXTENSION_CLS])
    if int(num_speculative_tokens) > 0:
        if mtp_draft_dir is None:
            raise ValueError(
                'mtp_draft_dir is required when num_speculative_tokens > 0.')
        spec_cfg = {
            'method': 'mtp',
            'model': str(mtp_draft_dir),
            'num_speculative_tokens': int(num_speculative_tokens),
            'use_local_argmax_reduction': bool(use_local_argmax_reduction),
        }
        cmd.extend(['--speculative-config', json.dumps(spec_cfg)])
    if extra_args:
        cmd.extend(str(arg) for arg in extra_args)
    return cmd


def install_pear_vllm_kernels() -> Dict[str, Any]:
    """Install PEAR fused attention/MLP/FP32-RoPE kernels and M-RoPE MTP.

    Safe and idempotent to call multiple times in a vLLM worker process.
    """
    global _KERNELS_INSTALLED
    if _KERNELS_INSTALLED:
        return {'installed': True, 'already_installed': True}

    import torch
    import torch.nn.functional as F
    from vllm.config.compilation import CUDAGraphMode
    from vllm.model_executor.models import ModelRegistry
    try:
        from vllm.model_executor.models.qwen3_next import Qwen3NextMLP
    except ImportError:
        from vllm.model_executor.models.qwen2_moe import (  # noqa: E501
            Qwen2MoeMLP as Qwen3NextMLP, )
    import vllm.v1.worker.gpu.spec_decode.mtp.speculator as mtp_spec_mod
    from vllm.model_executor.models.qwen3_5 import \
        Qwen3_5ForConditionalGeneration
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model

    try:
        from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MTP
    except ImportError:
        from vllm.models.qwen3_5 import Qwen3_5MTP  # type: ignore[no-redef]

    @triton.jit
    def _fused_silu_and_mul_kernel(
        gate_up_ptr,
        out_ptr,
        d_half,
        gate_up_stride_t,
        out_stride_t,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < d_half

        row_ptr = gate_up_ptr + row * gate_up_stride_t
        gate = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(
            row_ptr + d_half + offs, mask=mask, other=0.0).to(tl.float32)
        out = (gate * tl.sigmoid(gate)) * up
        tl.store(
            out_ptr + row * out_stride_t + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    def _fused_silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
        d_total = gate_up.shape[-1]
        d_half = d_total // 2
        if not gate_up.is_cuda or d_half == 0 or gate_up.stride(-1) != 1:
            gate, up = gate_up.chunk(2, dim=-1)
            return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)

        orig_shape = gate_up.shape[:-1]
        gate_up_2d = gate_up.reshape(-1, d_total)
        num_tokens = gate_up_2d.shape[0]
        out_2d = gate_up_2d.new_empty(num_tokens, d_half)
        if d_half <= 1024:
            block = triton.next_power_of_2(d_half)
            num_warps = 4
        elif d_half <= 4096:
            block = 1024
            num_warps = 4
        else:
            block = 2048
            num_warps = 8
        grid = (num_tokens, triton.cdiv(d_half, block))
        _fused_silu_and_mul_kernel[grid](
            gate_up_2d,
            out_2d,
            d_half,
            gate_up_2d.stride(0),
            out_2d.stride(0),
            BLOCK=block,
            num_warps=num_warps,
        )
        return out_2d.view(*orig_shape, d_half)

    @triton.jit
    def _qk_norm_rope_gate_kernel(
        QKV,
        Q,
        K,
        GATE,
        Q_WEIGHT,
        K_WEIGHT,
        COS_SIN,
        POSITIONS,
        qkv_stride,
        positions_row_stride,
        positions_token_stride,
        Q_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD: tl.constexpr,
        HALF_ROTARY: tl.constexpr,
        SECTION_H: tl.constexpr,
        SECTION_W: tl.constexpr,
        EPS: tl.constexpr,
        NORM_BIAS: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        is_k = head >= Q_HEADS
        if is_k:
            x_row = (
                QKV + token * qkv_stride + 2 * Q_HEADS * HEAD +
                (head - Q_HEADS) * HEAD)
            weight = K_WEIGHT
            out_row = K + token * KV_HEADS * HEAD + (head - Q_HEADS) * HEAD
        else:
            x_row = QKV + token * qkv_stride + head * 2 * HEAD
            weight = Q_WEIGHT
            out_row = Q + token * Q_HEADS * HEAD + head * HEAD

        channels = tl.arange(0, HEAD)
        x = tl.load(x_row + channels).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD + EPS)
        w = tl.load(weight + channels).to(tl.float32) + NORM_BIAS
        tl.store(
            out_row + channels,
            x * rstd * w,
            mask=channels >= 2 * HALF_ROTARY,
        )

        pairs = tl.arange(0, HALF_ROTARY)
        w1 = tl.load(weight + pairs).to(tl.float32) + NORM_BIAS
        w2 = tl.load(weight + HALF_ROTARY + pairs).to(tl.float32) + NORM_BIAS
        x1 = tl.load(x_row + pairs).to(tl.float32) * rstd * w1
        x2 = tl.load(x_row + HALF_ROTARY + pairs).to(tl.float32) * rstd * w2

        token_positions = POSITIONS + token * positions_token_stride
        t_position = tl.load(token_positions)
        h_position = tl.load(token_positions + positions_row_stride)
        w_position = tl.load(token_positions + 2 * positions_row_stride)
        is_h = (pairs % 3 == 1) & (pairs < 3 * SECTION_H)
        is_w = (pairs % 3 == 2) & (pairs < 3 * SECTION_W)
        position = tl.where(is_h, h_position,
                            tl.where(is_w, w_position,
                                     t_position)).to(tl.int64)
        cos = tl.load(COS_SIN + position * 2 * HALF_ROTARY + pairs)
        sin = tl.load(COS_SIN + position * 2 * HALF_ROTARY + HALF_ROTARY +
                      pairs)
        tl.store(out_row + pairs, x1 * cos - x2 * sin)
        tl.store(out_row + HALF_ROTARY + pairs, x2 * cos + x1 * sin)

        if not is_k:
            gate = tl.load(x_row + HEAD + channels)
            tl.store(GATE + token * Q_HEADS * HEAD + head * HEAD + channels,
                     gate)

    @triton.jit
    def _fused_sigmoid_mul_kernel(
        attn_ptr,
        gate_ptr,
        out_ptr,
        hidden,
        attn_stride_t,
        gate_stride_t,
        out_stride_t,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < hidden

        attn = tl.load(
            attn_ptr + row * attn_stride_t + offs, mask=mask,
            other=0.0).to(tl.float32)
        gate = tl.load(
            gate_ptr + row * gate_stride_t + offs, mask=mask,
            other=0.0).to(tl.float32)
        out = attn * tl.sigmoid(gate)
        tl.store(
            out_ptr + row * out_stride_t + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    def _fused_sigmoid_gate_mul(attn_output: torch.Tensor,
                                gate: torch.Tensor) -> torch.Tensor:
        hidden = attn_output.shape[-1]
        if (not attn_output.is_cuda or hidden == 0
                or attn_output.shape != gate.shape
                or attn_output.stride(-1) != 1 or gate.stride(-1) != 1):
            return (attn_output.float() * torch.sigmoid(gate.float())).to(
                attn_output.dtype)

        orig_shape = attn_output.shape[:-1]
        attn_2d = attn_output.reshape(-1, hidden)
        gate_2d = gate.reshape(-1, hidden)
        num_tokens = attn_2d.shape[0]
        out_2d = torch.empty_like(attn_2d)
        if hidden <= 1024:
            block = triton.next_power_of_2(hidden)
            num_warps = 4
        elif hidden <= 4096:
            block = 1024
            num_warps = 4
        else:
            block = 2048
            num_warps = 8
        grid = (num_tokens, triton.cdiv(hidden, block))
        _fused_sigmoid_mul_kernel[grid](
            attn_2d,
            gate_2d,
            out_2d,
            hidden,
            attn_2d.stride(0),
            gate_2d.stride(0),
            out_2d.stride(0),
            BLOCK=block,
            num_warps=num_warps,
        )
        return out_2d.view(*orig_shape, hidden)

    class PearFp32Rope:
        """Keep Qwen3.5 rotary cos/sin caches and rotation compute in FP32."""

        @classmethod
        def install(cls, model: torch.nn.Module) -> None:
            ropes = {
                id(m.rotary_emb): m.rotary_emb
                for m in model.modules()
                if getattr(m, 'rotary_emb', None) is not None
            }
            for rope in ropes.values():
                rope.cos_sin_cache = rope._compute_cos_sin_cache().to(
                    rope.cos_sin_cache.device, torch.float32)
                rope._match_cos_sin_cache_dtype = types.MethodType(
                    cls._cache, rope)
                if hasattr(rope, 'apply_rotary_emb'):
                    rope.apply_rotary_emb.enable_fp32_compute = True

        @staticmethod
        def _cache(rope, query: torch.Tensor) -> torch.Tensor:
            del query
            return rope.cos_sin_cache

    class PearQwen3_5RolloutAttention(Qwen3NextAttention):
        """Fused FP32 QK-RMSNorm + 3D M-RoPE + Gate split & output gate."""

        NORM_BIAS = 1.0
        WARPS = 4

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.use_fused_output_gate = True

        def _project_qkv_gate(self, qkv: torch.Tensor,
                              positions: torch.Tensor):
            if not self.attn_output_gate or not qkv.is_cuda:
                return super()._project_qkv_gate(qkv, positions)
            tokens = qkv.shape[0]
            if positions.ndim == 1:
                pos_2d = positions.unsqueeze(0).expand(3, -1)
            else:
                pos_2d = positions

            q = qkv.new_empty(tokens, self.q_size)
            k = qkv.new_empty(tokens, self.kv_size)
            gate = qkv.new_empty(tokens, self.q_size)

            _qk_norm_rope_gate_kernel[(
                tokens, self.num_heads + self.num_kv_heads)](
                    qkv,
                    q,
                    k,
                    gate,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.rotary_emb.cos_sin_cache,
                    pos_2d,
                    qkv.stride(0),
                    pos_2d.stride(0),
                    pos_2d.stride(1),
                    Q_HEADS=self.num_heads,
                    KV_HEADS=self.num_kv_heads,
                    HEAD=self.head_dim,
                    HALF_ROTARY=(self.rotary_emb.rotary_dim // 2),
                    SECTION_H=(self.rotary_emb.mrope_section[1]),
                    SECTION_W=(self.rotary_emb.mrope_section[2]),
                    EPS=self.q_norm.variance_epsilon,
                    NORM_BIAS=self.NORM_BIAS,
                    num_warps=self.WARPS,
                )
            return q, k, qkv[:, 2 * self.q_size + self.kv_size:], gate

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            attn_output = self.attn(q, k, v)
            if gate is not None:
                attn_output = _fused_sigmoid_gate_mul(attn_output, gate)
            output, _ = self.o_proj(attn_output)
            return output

    class PearQwen3_5RolloutMLP(Qwen3NextMLP):
        """Dense Qwen3.5 SwiGLU MLP with single-store FP32 silu_and_mul."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate_up, _ = self.gate_up_proj(x)
            output, _ = self.down_proj(_fused_silu_and_mul(gate_up))
            return output

    def _rebase_qwen3_5_layers(layers: Sequence[torch.nn.Module]) -> None:
        for layer in layers:
            self_attn = getattr(layer, 'self_attn', None)
            if self_attn is not None and isinstance(self_attn,
                                                    Qwen3NextAttention):
                self_attn.__class__ = PearQwen3_5RolloutAttention
                self_attn.use_fused_output_gate = True
            mlp = getattr(layer, 'mlp', None)
            if mlp is not None and type(mlp) is Qwen3NextMLP:
                mlp.__class__ = PearQwen3_5RolloutMLP

    class PearQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
        """Qwen3.5 VLM target model with PEAR fused rollout kernels."""

        def __init__(self, *, vllm_config, prefix: str = ''):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            _rebase_qwen3_5_layers(self.language_model.model.layers)
            PearFp32Rope.install(self.language_model)

    class PearQwen3_5RolloutMTP(Qwen3_5MTP):
        """Qwen3.5 MTP draft model with PEAR fused rollout kernels."""

        has_own_embed_tokens = False
        has_own_lm_head = False

        def __init__(self, *, vllm_config, prefix: str = ''):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            _rebase_qwen3_5_layers(self.model.layers)
            PearFp32Rope.install(self)

        def load_weights(self, weights):

            def _normalize_names(raw_weights):
                for name, weight in raw_weights:
                    if name == 'model.language_model.lm_head.weight':
                        name = 'lm_head.weight'
                    yield name, weight

            loaded = set(super().load_weights(_normalize_names(weights)))
            # load_eagle_model immediately replaces embed_tokens & lm_head with
            # target_model's GPU params, allowing mtp.safetensors-only dirs.
            loaded.add('model.embed_tokens.weight')
            loaded.add('lm_head.weight')
            return loaded

    @triton.jit
    def _advance_mrope_from_last_tokens_kernel(
        MROPE,
        mrope_stride,
        LAST_TOKEN_INDICES,
        max_model_len,
        num_reqs,
        DIMS: tl.constexpr,
        REQ_BLOCK: tl.constexpr,
    ):
        r = tl.arange(0, REQ_BLOCK)
        mask = r < num_reqs
        columns = tl.load(LAST_TOKEN_INDICES + r, mask=mask, other=0)
        limit = tl.maximum(max_model_len - 1, 0)
        for d in tl.static_range(DIMS):
            mrope = tl.load(
                MROPE + d * mrope_stride + columns, mask=mask, other=0)
            tl.debug_barrier()
            tl.store(
                MROPE + d * mrope_stride + r,
                tl.minimum(mrope + 1, limit),
                mask=mask,
            )

    @triton.jit
    def _update_draft_inputs_mrope_v028_kernel(
        output_draft_tokens_ptr,
        output_draft_tokens_stride,
        next_input_hidden_states_ptr,
        next_input_hidden_states_stride,
        input_ids_ptr,
        positions_ptr,
        seq_lens_ptr,
        draft_tokens_ptr,
        current_draft_step_ptr,
        hidden_states_ptr,
        hidden_states_stride,
        mrope_ptr,
        mrope_stride,
        hidden_size,
        max_model_len,
        num_speculative_steps,
        BLOCK_SIZE: tl.constexpr,
        ADVANCE_DRAFT_POSITIONS: tl.constexpr,
        DIMS: tl.constexpr,
    ):
        req_idx = tl.program_id(0)
        draft_token = tl.load(draft_tokens_ptr + req_idx)
        step = tl.load(current_draft_step_ptr)
        tl.store(
            output_draft_tokens_ptr + req_idx * output_draft_tokens_stride +
            step,
            draft_token,
        )
        if step >= num_speculative_steps - 1:
            return

        tl.store(input_ids_ptr + req_idx, draft_token)
        for i in range(0, hidden_size, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < hidden_size
            hs = tl.load(
                hidden_states_ptr + req_idx * hidden_states_stride + block,
                mask=mask,
            )
            tl.store(
                next_input_hidden_states_ptr +
                req_idx * next_input_hidden_states_stride + block,
                hs,
                mask=mask,
            )

        if ADVANCE_DRAFT_POSITIONS:
            limit = max_model_len - 1
            position = tl.load(positions_ptr + req_idx)
            tl.store(positions_ptr + req_idx, tl.minimum(position + 1, limit))
            seq_len = tl.load(seq_lens_ptr + req_idx)
            tl.store(seq_lens_ptr + req_idx,
                     tl.minimum(seq_len + 1, max_model_len))
            for d in tl.static_range(DIMS):
                mrope = tl.load(mrope_ptr + d * mrope_stride + req_idx)
                tl.store(
                    mrope_ptr + d * mrope_stride + req_idx,
                    tl.minimum(mrope + 1, limit),
                )

    BaseMTPSpeculator = mtp_spec_mod.MTPSpeculator

    class PearQwen3_5MTPSpeculator(BaseMTPSpeculator):
        """3-D M-RoPE aware MTPSpeculator supporting vLLM 0.28.x and 0.34.x."""

        def __init__(self, vllm_config, device: torch.device):
            super().__init__(vllm_config, device)
            mrope_dims = int(
                getattr(vllm_config.model_config, 'mrope_num_dims', 0) or 3)
            cg_sizes = (
                getattr(vllm_config.compilation_config,
                        'cudagraph_capture_sizes', None) or [0])
            max_cg_tokens = max(cg_sizes) * (self.num_speculative_steps + 1)
            buf_cols = max(self.max_num_tokens, max_cg_tokens,
                           self.max_num_reqs) + 1
            self.mrope_positions = torch.zeros(
                (mrope_dims, buf_cols),
                dtype=torch.int64,
                device=device,
            )
            self._uses_mrope = bool(
                getattr(vllm_config.model_config, 'uses_mrope', True))
            self._req_block = triton.next_power_of_2(max(self.max_num_reqs, 1))

        def load_draft_model(
            self,
            target_model: torch.nn.Module,
            target_attn_layer_names: set[str],
        ) -> torch.nn.Module:
            del target_attn_layer_names
            drafter_vllm_config = copy.copy(self.vllm_config)
            drafter_vllm_config.model_config = self.draft_model_config
            draft_model = load_eagle_model(target_model, drafter_vllm_config)
            draft_hf_config = self.draft_model_config.hf_config
            self.share_mtp_topk_indices = (
                getattr(draft_hf_config, 'index_share_for_mtp_iteration',
                        False) and hasattr(draft_model.model, 'set_skip_topk')
                and hasattr(draft_model.model, 'compact_topk_indices'))
            return draft_model

        def _sync_target_mrope(self, num_tokens: int) -> None:
            if not self._uses_mrope:
                return
            model_state = getattr(self, 'model_state', None)
            rope_state = getattr(model_state, 'rope_state', None)
            if rope_state is not None and num_tokens > 0:
                self.mrope_positions[:, :num_tokens].copy_(
                    rope_state.get_positions(num_tokens))

        def prepare_propose(self, input_batch, num_sampled, num_rejected,
                            sampler) -> None:
            if hasattr(super(), 'prepare_propose'):
                super().prepare_propose(input_batch, num_sampled, num_rejected,
                                        sampler)
            self._sync_target_mrope(input_batch.num_tokens_after_padding)

        def propose(self,
                    input_batch,
                    *args,
                    dummy_run: bool = False,
                    **kwargs):
            if not dummy_run and not hasattr(BaseMTPSpeculator,
                                             'prepare_propose'):
                self._sync_target_mrope(input_batch.num_tokens_after_padding)
            return super().propose(
                input_batch, *args, dummy_run=dummy_run, **kwargs)

        def _copy_request_inputs(
            self,
            num_reqs: int,
            idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            *extra_args,
            **extra_kwargs,
        ) -> None:
            if not (self.use_local_argmax_reduction
                    and self.draft_logits is None):
                super()._copy_request_inputs(num_reqs, idx_mapping,
                                             temperature, seeds, *extra_args,
                                             **extra_kwargs)
                return
            dummy_run = bool(extra_kwargs.get('dummy_run', False))
            if extra_args:
                dummy_run = bool(extra_args[0])
            if dummy_run:
                self.idx_mapping.fill_(-1)
            else:
                self.idx_mapping[:num_reqs].copy_(idx_mapping)
                self.idx_mapping[num_reqs:].fill_(-1)

        def on_multi_step_decode_begin(self, num_reqs: int) -> None:
            super().on_multi_step_decode_begin(num_reqs)
            if self._uses_mrope and num_reqs > 0:
                _advance_mrope_from_last_tokens_kernel[(1, )](
                    self.mrope_positions,
                    self.mrope_positions.stride(0),
                    self.last_token_indices,
                    self.max_model_len,
                    num_reqs,
                    DIMS=self.mrope_positions.shape[0],
                    REQ_BLOCK=self._req_block,
                )

        @torch.inference_mode()
        def _run_model(
            self,
            num_tokens: int,
            attn_metadata: dict[str, Any] | None,
            slot_mappings: dict[str, torch.Tensor] | None,
            num_tokens_across_dp: torch.Tensor | None,
            cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
            **extra_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            from vllm.forward_context import (BatchDescriptor,
                                              set_forward_context)

            batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
            with set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=num_tokens,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    num_tokens_across_dp=num_tokens_across_dp,
                    slot_mapping=slot_mappings,
                    batch_descriptor=batch_descriptor,
            ):
                inputs_embeds = None
                if self.supports_mm_inputs:
                    assert self.inputs_embeds is not None
                    mm_embeds, is_mm_embed = mm_inputs or (None, None)
                    num_in = (
                        is_mm_embed.shape[0]
                        if is_mm_embed is not None else num_tokens)
                    in_ids = self.input_buffers.input_ids[:num_in]
                    self.inputs_embeds[:num_in] = self.model.embed_input_ids(
                        in_ids,
                        multimodal_embeddings=mm_embeds,
                        is_multimodal=is_mm_embed,
                    )
                    inputs_embeds = self.inputs_embeds[:num_tokens]

                positions = (
                    self.mrope_positions[:, :num_tokens] if self._uses_mrope
                    else self.input_buffers.positions[:num_tokens])
                model_inputs: Dict[str, Any] = dict(
                    input_ids=self.input_buffers.input_ids[:num_tokens],
                    positions=positions,
                    hidden_states=self.hidden_states[:num_tokens],
                    inputs_embeds=inputs_embeds,
                )
                if 'sample_rows' in extra_kwargs and extra_kwargs[
                        'sample_rows'] is not None:
                    model_inputs['sample_rows'] = extra_kwargs['sample_rows']

                if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                    assert self.prefill_cudagraph_manager is not None
                    ret_hidden_states = (
                        self.prefill_cudagraph_manager.run_pw_graph(
                            self.model, model_inputs))
                else:
                    ret_hidden_states = self.model(**model_inputs)

            if isinstance(ret_hidden_states, tuple):
                last_hidden_states, hidden_states = ret_hidden_states
            else:
                last_hidden_states = ret_hidden_states
                hidden_states = ret_hidden_states
            return last_hidden_states, hidden_states

        if hasattr(BaseMTPSpeculator, '_generate_draft'):

            def _generate_draft(
                self,
                num_reqs: int,
                num_tokens_padded: int,
                attn_metadata: dict[str, Any] | None,
                slot_mappings: dict[str, torch.Tensor] | None,
                num_tokens_across_dp: torch.Tensor | None,
                cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
            ) -> None:
                self._prepare_eplb_forward(num_reqs)
                idx_mapping = self.idx_mapping[:num_reqs]
                positions = self.input_buffers.positions[:num_reqs]
                last_hidden_states, hidden_states = self._run_model(
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
                last_hidden_states = last_hidden_states[:num_reqs]
                sample_positions = (
                    positions if self.advance_draft_positions else positions +
                    self.current_draft_step)
                draft_tokens = self.sample_draft(
                    last_hidden_states,
                    sample_positions,
                    idx_mapping,
                    self.temperature,
                    self.seeds,
                    self.current_draft_step,
                    self.draft_logits,
                )
                _update_draft_inputs_mrope_v028_kernel[(num_reqs, )](
                    self.draft_tokens,
                    self.draft_tokens.stride(0),
                    self.hidden_states,
                    self.hidden_states.stride(0),
                    self.input_buffers.input_ids,
                    self.input_buffers.positions,
                    self.input_buffers.seq_lens,
                    draft_tokens,
                    self.current_draft_step,
                    hidden_states,
                    hidden_states.stride(0),
                    self.mrope_positions,
                    self.mrope_positions.stride(0),
                    hidden_states.shape[1],
                    self.max_model_len,
                    self.num_speculative_steps,
                    BLOCK_SIZE=1024,
                    ADVANCE_DRAFT_POSITIONS=self.advance_draft_positions,
                    DIMS=self.mrope_positions.shape[0],
                )

        elif hasattr(BaseMTPSpeculator, '_decode'):

            def _decode(
                self,
                num_reqs: int,
                num_tokens_padded: int,
                attn_metadata: dict[str, Any] | None,
                slot_mappings: dict[str, torch.Tensor] | None,
                num_tokens_across_dp: torch.Tensor | None,
                cudagraph_runtime_mode: CUDAGraphMode,
                num_speculative_steps: int,
            ) -> None:
                self._prepare_eplb_forward(num_reqs)
                last_hidden_states, hidden_states = self._run_model(
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
                sampled = self.sample_draft(
                    last_hidden_states[:num_reqs],
                    self.sample_src_positions[:num_reqs],
                    self.idx_mapping[:num_reqs],
                    self.temperature,
                    self.seeds,
                    self.current_draft_step,
                    self.draft_logits,
                )
                self.sample_src_positions[:num_reqs].add_(1)
                _update_draft_inputs_mrope_v028_kernel[(num_reqs, )](
                    self.draft_tokens,
                    self.draft_tokens.stride(0),
                    self.hidden_states,
                    self.hidden_states.stride(0),
                    self.input_buffers.input_ids,
                    self.input_buffers.positions,
                    self.input_buffers.seq_lens,
                    sampled,
                    self.current_draft_step,
                    hidden_states,
                    hidden_states.stride(0),
                    self.mrope_positions,
                    self.mrope_positions.stride(0),
                    hidden_states.shape[1],
                    self.max_model_len,
                    num_speculative_steps,
                    BLOCK_SIZE=1024,
                    ADVANCE_DRAFT_POSITIONS=self.advance_draft_positions,
                    DIMS=self.mrope_positions.shape[0],
                )

    ModelRegistry.register_model('Qwen3_5ForConditionalGeneration',
                                 PearQwen3_5ForConditionalGeneration)
    ModelRegistry.register_model('Qwen3_5MTP', PearQwen3_5RolloutMTP)

    mtp_spec_mod.MTPSpeculator = PearQwen3_5MTPSpeculator
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import \
            register_speculative_method

        register_speculative_method(
            'mtp',
            force=True)(lambda vllm_config, device: PearQwen3_5MTPSpeculator(
                vllm_config, device))
    except ImportError:
        pass

    _KERNELS_INSTALLED = True
    logger.info(
        'Installed FluxVLA PEAR fused Triton kernels '
        '(FP32 QK-RMSNorm+mRoPE+Gate, FP32 fused output gate, '
        'FP32 single-store SwiGLU, FP32 RoPE) and M-RoPE MTPSpeculator.')
    return {
        'installed': True,
        'triton_fused_swiglu': True,
    }


class PearVLLMWorkerExtension:
    """vLLM ``--worker-extension-cls`` installing PEAR fused kernels & MTP.

    ``WorkerWrapperBase.init_worker`` resolves ``worker_extension_cls`` before
    instantiating ``GPUWorker`` / ``GPUModelRunner`` / ``MTPSpeculator``. We
    install the model & speculator registrations immediately upon worker import
    when ``vllm`` is present.
    """

    def pear_kernel_status(self) -> Dict[str, Any]:
        return install_pear_vllm_kernels()


# Auto-install inside vLLM GPU worker processes when resolved via
# --worker-extension-cls pear_vllm_kernels.PearVLLMWorkerExtension.
if any(
        mod_name.startswith(('vllm.v1.worker', 'vllm.worker'))
        for mod_name in __import__('sys').modules):
    install_pear_vllm_kernels()
