#!/usr/bin/env python3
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
"""Prepare the frozen Qwen3.8-27B MTP draft head and serve PEAR on vLLM.

Examples::

    # 1) Serve Qwen3.8-27B-PEAR with MTP speculative decoding
    #    (SPECULATIVE_TOKENS=3) and FluxVLA's custom fused Triton kernels:
    python scripts/pear_vllm_serve.py \\
        --model /path/to/Qwen3.8-27B-PEAR \\
        --mtp-draft-dir /path/to/Qwen3.8-27B-PEAR-mtp-draft \\
        --tensor-parallel-size 2 \\
        --port 8000

    # 2) Stage/verify only the ~849 MB MTP draft checkpoint without vLLM:
    python scripts/pear_vllm_serve.py \\
        --model /path/to/Qwen3.8-27B-PEAR \\
        --mtp-draft-dir /path/to/Qwen3.8-27B-PEAR-mtp-draft \\
        --prepare-only
"""

from __future__ import annotations
import argparse
import os
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VLAS_DIR = REPO_ROOT / 'fluxvla' / 'models' / 'vlas'
if str(VLAS_DIR) not in sys.path:
    sys.path.insert(0, str(VLAS_DIR))

import pear_vllm_kernels as kernels  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare MTP draft weights and launch vLLM for Qwen3.8-27B-PEAR '
            'with SPECULATIVE_TOKENS=3 and custom fused kernels.'))
    parser.add_argument(
        '--model',
        default=os.environ.get('PEAR_MODEL_PATH',
                               'mit-han-lab/Qwen3.8-27B-PEAR'),
        help='Local directory or HuggingFace repo ID for the PEAR checkpoint.')
    parser.add_argument(
        '--served-model-name',
        default=os.environ.get('PEAR_MODEL', 'qwen3_8_27b'),
        help='OpenAI served model name.')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument(
        '--tensor-parallel-size',
        '-tp',
        type=int,
        default=int(os.environ.get('PEAR_TP_SIZE', '2')),
    )
    parser.add_argument('--max-model-len', type=int, default=260096)
    parser.add_argument('--max-num-seqs', type=int, default=16)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.88)
    parser.add_argument(
        '--speculative-tokens',
        type=int,
        default=int(
            os.environ.get('SPECULATIVE_TOKENS',
                           str(kernels.DEFAULT_SPECULATIVE_TOKENS))),
        help='Number of MTP speculative draft tokens (0 disables MTP).',
    )
    parser.add_argument(
        '--mtp-draft-dir',
        default=os.environ.get('PEAR_MTP_DRAFT_DIR'),
        help=(
            'Directory for the extracted ~1.05 GB MTP draft checkpoint. '
            'Defaults to <model>-mtp-draft when --model is a local directory, '
            'or ~/.cache/fluxvla/pear_mtp_draft otherwise.'),
    )
    parser.add_argument(
        '--mtp-source',
        default=os.environ.get('PEAR_MTP_SOURCE',
                               kernels.DEFAULT_BASE_MTP_REPO),
        help=(
            'HuggingFace repo ID, local directory, or safetensors shard path '
            'providing the frozen Qwen3.8-27B mtp.* weights.'),
    )
    parser.add_argument(
        '--mtp-revision',
        default=os.environ.get('PEAR_MTP_REVISION',
                               kernels.OFFICIAL_QWEN3_8_27B_REVISION),
        help='HuggingFace revision when downloading --mtp-source.',
    )
    parser.add_argument(
        '--mtp-shard-filename',
        default=kernels.DEFAULT_BASE_MTP_SHARD,
        help='Shard filename inside --mtp-source containing mtp.* weights.',
    )
    parser.add_argument(
        '--cache-dir',
        default=os.environ.get('HF_HUB_CACHE'),
        help='Optional HuggingFace download cache directory.',
    )
    parser.add_argument(
        '--force-prepare-mtp',
        action='store_true',
        help='Rebuild --mtp-draft-dir even if it already passes validation.',
    )
    parser.add_argument(
        '--no-local-argmax-reduction',
        action='store_true',
        help='Disable vocab-parallel local argmax reduction on the MTP head.',
    )
    parser.add_argument(
        '--no-custom-kernels',
        action='store_true',
        help='Do not attach PearVLLMWorkerExtension.',
    )
    parser.add_argument(
        '--cudagraph-mode',
        default='FULL_AND_PIECEWISE',
        help='vLLM compilation cudagraph_mode (empty string to omit).',
    )
    parser.add_argument('--limit-images-per-prompt', type=int, default=1016)
    parser.add_argument('--vllm-bin', default='vllm')
    parser.add_argument(
        '--prepare-only',
        action='store_true',
        help='Prepare/validate the MTP draft checkpoint and exit.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print environment variables and vllm serve command without '
        'executing (also skips downloading MTP weights if missing).',
    )
    parser.add_argument(
        'extra_vllm_args',
        nargs=argparse.REMAINDER,
        help='Additional arguments forwarded verbatim to vllm serve.',
    )
    return parser.parse_args(argv)


def _default_mtp_draft_dir(model: str) -> Path:
    model_path = Path(model)
    if model_path.is_dir():
        resolved = model_path.resolve()
        return resolved.parent / f'{resolved.name}-mtp-draft'
    return (Path.home() / '.cache' / 'fluxvla' /
            'qwen3_8_27b_pear_mtp_draft').resolve()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    extra = list(args.extra_vllm_args or [])
    if extra and extra[0] == '--':
        extra = extra[1:]

    mtp_draft_dir: Path | None = None
    if args.speculative_tokens > 0:
        mtp_draft_dir = (
            Path(args.mtp_draft_dir).resolve()
            if args.mtp_draft_dir else _default_mtp_draft_dir(args.model))
        if not args.dry_run:
            mtp_draft_dir = kernels.prepare_pear_mtp_draft(
                args.model,
                mtp_draft_dir,
                mtp_source=args.mtp_source,
                mtp_revision=args.mtp_revision or None,
                shard_filename=args.mtp_shard_filename,
                cache_dir=args.cache_dir,
                force=args.force_prepare_mtp,
            )
            print(
                f'[PEAR MTP] Ready draft checkpoint: {mtp_draft_dir}',
                flush=True)

    if args.prepare_only:
        return 0

    env = kernels.build_pear_vllm_serve_env()

    cmd = kernels.build_pear_vllm_serve_command(
        args.model,
        served_model_name=args.served_model_name,
        host=args.host,
        port=args.port,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        mtp_draft_dir=mtp_draft_dir,
        num_speculative_tokens=args.speculative_tokens,
        use_local_argmax_reduction=not args.no_local_argmax_reduction,
        enable_custom_kernels=not args.no_custom_kernels,
        cudagraph_mode=args.cudagraph_mode,
        limit_images_per_prompt=args.limit_images_per_prompt,
        vllm_bin=args.vllm_bin,
        extra_args=extra,
    )

    exported = ' '.join(f'{k}={shlex.quote(env[k])}' for k in (
        'VLLM_USE_V2_MODEL_RUNNER',
        'VLLM_GDN_DECODE_KERNEL',
        'VLLM_ALLREDUCE_USE_FLASHINFER',
        'PYTHONPATH',
    ) if k in env)
    print(f'[PEAR vLLM] {exported} {shlex.join(cmd)}', flush=True)
    if args.dry_run:
        return 0

    os.execvpe(cmd[0], cmd, env)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
