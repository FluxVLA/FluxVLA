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
"""Launch or dry-run MIT PEAR Agentic RL post-training via FluxVLA."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from mmengine import Config, DictAction


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Launch or inspect a FluxVLA PEAR Agentic RL stage.')
    parser.add_argument(
        '--config',
        required=True,
        help='Path to a PEAR RL config under configs/pear/rl/.')
    parser.add_argument(
        '--work-dir',
        default=None,
        help='Override runner.run_dir for checkpoints, logs, and dumps.')
    parser.add_argument(
        '--pear-root',
        default=None,
        help='Path to a mit-han-lab/pear checkout (or set PEAR_ROOT).')
    parser.add_argument(
        '--mode',
        choices=('train', ),
        default='train',
        help='Launch the native PEAR trainer (default: train).')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate config and print derived sizes + Hydra command JSON.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        default=None,
        help='Override config fields using key=value pairs.')
    parser.add_argument(
        '--hydra-overrides',
        nargs='*',
        default=None,
        help='Additional raw Hydra overrides appended to pear.trainer.main.')
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from fluxvla.engines import build_runner_from_cfg

    config_path = Path(args.config).expanduser().resolve(strict=True)
    cfg = Config.fromfile(str(config_path))
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    runner_type = cfg.get('runner', {}).get('type', 'PearRLTrainRunner')
    runner = build_runner_from_cfg({
        'type': runner_type,
        'cfg': cfg,
        'mode': args.mode,
        'work_dir': args.work_dir,
        'pear_root': args.pear_root,
    })
    spec = runner.run(
        dry_run=args.dry_run, extra_overrides=args.hydra_overrides)
    if args.dry_run:
        print(json.dumps(spec, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    from pear_entry import register_pear

    register_pear('rl')
    raise SystemExit(main())
