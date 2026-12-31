#!/usr/bin/env python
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
"""Export a PEAR RL actor checkpoint to a vLLM-ready HuggingFace directory.

Supports two backends:
1. ``verl`` (default when ``--pear-root`` / ``PEAR_ROOT`` is given and the
   checkpoint contains distributed shards under ``actor/``): delegates backend
   selection (VeOmni or FSDP) and FP32 module handling to the run's config via
   ``pear.utils.model_merger``.
2. ``consolidated``: exports a consolidated PyTorch/safetensors actor state
   dict + base HuggingFace tokenizer/config/chat-template files so ``vllm
   serve`` and ``PearVLA`` can immediately serve the exported stage policy.
"""

from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

DEFAULT_FP32_MODULES = ('visual', 'A_log')
_METADATA_GLOBS = (
    '*.json',
    '*.jinja',
    '*.txt',
    '*.model',
    '*.tiktoken',
    '*.py',
)


def _should_keep_fp32(tensor_name: str, fp32_modules: Sequence[str]) -> bool:
    return any(sub in tensor_name for sub in fp32_modules)


def _copy_hf_metadata(base_model_dir: Path, target_dir: Path) -> list[str]:
    copied: list[str] = []
    for pattern in _METADATA_GLOBS:
        for src in sorted(base_model_dir.glob(pattern)):
            if src.name == 'model.safetensors.index.json':
                continue
            dst = target_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                copied.append(src.name)
    return copied


def export_consolidated_pear_checkpoint(
    checkpoint: str | os.PathLike,
    target_dir: str | os.PathLike,
    *,
    base_model_dir: str | os.PathLike | None = None,
    fp32_modules: Sequence[str] = DEFAULT_FP32_MODULES,
    default_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, int]:
    """Export a consolidated actor checkpoint while preserving FP32 modules."""
    src = Path(checkpoint).expanduser().resolve()
    dst = Path(target_dir).expanduser().resolve()
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(
            f'Target export directory already exists and is non-empty: {dst}')

    if src.is_dir():
        candidates = [
            src / 'actor' / 'model_state_dict' / 'full_weights.pt',
            src / 'actor' / 'model.safetensors',
            src / 'full_weights.pt',
            src / 'model.safetensors',
        ]
        resolved = next((p for p in candidates if p.is_file()), None)
        if resolved is None:
            raise FileNotFoundError(
                f'No consolidated weights found under {src}; pass '
                '--pear-root to merge shards via pear.utils.model_merger.')
        src = resolved
    elif not src.is_file():
        raise FileNotFoundError(f'Checkpoint file not found: {src}')

    if src.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(src), device='cpu')
    else:
        loaded = torch.load(src, map_location='cpu', weights_only=True)
        state = (
            loaded.get('model', loaded.get('state_dict', loaded))
            if isinstance(loaded, dict) else loaded)

    if not isinstance(state, dict) or not state:
        raise ValueError('Expected a non-empty actor state dict.')

    exported: dict[str, torch.Tensor] = {}
    fp32_count = 0
    cast_count = 0
    removed_critic = 0
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError('Actor state dict must map names to tensors.')
        if any('_flat_param' in part for part in key.split('.')):
            raise ValueError(
                'Consolidated export cannot read unmerged FSDP _flat_param.')
        if key.startswith('value_head.') or '.mtp.' in f'.{key}.':
            removed_critic += 1
            continue
        if value.is_floating_point():
            if _should_keep_fp32(key, fp32_modules):
                exported[key] = value.detach().to(dtype=torch.float32).cpu()
                fp32_count += 1
            else:
                exported[key] = value.detach().to(dtype=default_dtype).cpu()
                cast_count += 1
        else:
            exported[key] = value.detach().cpu()

    if not exported:
        raise ValueError('No policy tensors left after filtering.')

    dst.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file(exported, str(dst / 'model.safetensors'))

    copied_meta = 0
    if base_model_dir is not None:
        base_dir = Path(base_model_dir).expanduser().resolve(strict=True)
        copied_meta = len(_copy_hf_metadata(base_dir, dst))

    return {
        'total_exported': len(exported),
        'fp32_tensors': fp32_count,
        'cast_tensors': cast_count,
        'removed_auxiliary': removed_critic,
        'copied_metadata_files': copied_meta,
    }


def export_via_pear_merger(
    checkpoint: str | os.PathLike,
    target_dir: str | os.PathLike,
    *,
    pear_root: str | os.PathLike,
    base_model_dir: str | os.PathLike | None = None,
    run_config: str | os.PathLike | None = None,
    verl_python: str | None = None,
) -> None:
    """Merge actor shards using the backend recorded by Hydra."""
    ckpt_dir = Path(checkpoint).expanduser().resolve(strict=True)
    actor_dir = ckpt_dir if ckpt_dir.name == 'actor' else ckpt_dir / 'actor'
    if not actor_dir.is_dir():
        raise FileNotFoundError(f'Missing actor directory: {actor_dir}')
    pear_dir = Path(pear_root).expanduser().resolve(strict=True)
    dst = Path(target_dir).expanduser().resolve()
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise FileExistsError(f'Export destination is not empty: {dst}')
    base_args = []
    if base_model_dir is not None:
        base = Path(base_model_dir).expanduser().resolve(strict=True)
        if not base.is_dir():
            raise NotADirectoryError(base)
        base_args = ['--base-model', str(base)]

    resolved_cfg: Path | None = None
    if run_config is not None:
        resolved_cfg = Path(run_config).expanduser().resolve(strict=True)
    else:
        hydra_cfgs = sorted(
            (actor_dir.parents[2] / 'hydra').glob('*/.hydra/config.yaml'))
        if hydra_cfgs:
            resolved_cfg = hydra_cfgs[-1]
    if resolved_cfg is None or not resolved_cfg.is_file():
        raise FileNotFoundError(
            'Could not locate Hydra config.yaml for pear.utils.model_merger; '
            'pass --run-config explicitly.')

    py_bin = verl_python or os.environ.get('VERL_PYTHON') or sys.executable
    env = dict(os.environ)
    verl_src = pear_dir / '3rdparty' / 'verl' / 'src'
    py_parts = [str(pear_dir), str(verl_src)]
    if env.get('PYTHONPATH'):
        py_parts.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = ':'.join(py_parts)

    subprocess.run(
        [
            py_bin,
            '-m',
            'pear.utils.model_merger',
            '--config',
            str(resolved_cfg),
            *base_args,
            'merge',
            '--trust-remote-code',
            '--local_dir',
            str(actor_dir),
            '--target_dir',
            str(dst),
        ],
        cwd=str(pear_dir),
        env=env,
        check=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'checkpoint',
        help='PEAR global_step_N directory, its actor/ or consolidated file.')
    parser.add_argument(
        'target_dir',
        help='Destination HuggingFace model directory for vLLM serving.')
    parser.add_argument(
        '--backend',
        choices=('auto', 'consolidated', 'verl'),
        default='auto',
        help='Export backend (default: auto).')
    parser.add_argument(
        '--base-model-dir',
        default=None,
        help='Original HF base for VeOmni merge or consolidated metadata.')
    parser.add_argument(
        '--pear-root',
        default=None,
        help='mit-han-lab/pear root for the distributed checkpoint merger.')
    parser.add_argument(
        '--run-config',
        default=None,
        help='Hydra config.yaml path when using --backend=verl.')
    parser.add_argument(
        '--verl-python',
        default=None,
        help='Python interpreter with pear + verl installed.')
    parser.add_argument(
        '--fp32-modules',
        nargs='+',
        default=list(DEFAULT_FP32_MODULES),
        help='Module name substrings preserved in float32 (default: visual '
        'A_log).')
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pear_root = args.pear_root or os.environ.get('PEAR_ROOT')
    use_verl = args.backend == 'verl'
    if args.backend == 'auto':
        ckpt_path = Path(args.checkpoint).expanduser()
        has_consolidated = ckpt_path.is_file() or any(
            (ckpt_path / rel).is_file() for rel in (
                'full_weights.pt',
                'model.safetensors',
                'actor/model_state_dict/full_weights.pt',
                'actor/model.safetensors',
            ))
        use_verl = (not has_consolidated) and bool(pear_root)

    if use_verl:
        if not pear_root:
            raise ValueError('--pear-root or PEAR_ROOT is required for verl.')
        export_via_pear_merger(
            args.checkpoint,
            args.target_dir,
            pear_root=pear_root,
            base_model_dir=args.base_model_dir,
            run_config=args.run_config,
            verl_python=args.verl_python,
        )
        print(f'Merged PEAR actor checkpoint into {args.target_dir}.')
        return 0

    stats = export_consolidated_pear_checkpoint(
        args.checkpoint,
        args.target_dir,
        base_model_dir=args.base_model_dir,
        fp32_modules=args.fp32_modules,
    )
    print(f'Exported PEAR HF directory {args.target_dir}: {stats}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
