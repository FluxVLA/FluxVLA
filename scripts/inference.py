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

import argparse
import os

from mmengine import Config, DictAction

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train a model with the given configuration.')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to the configuration file.',
    )
    parser.add_argument('--runtime', choices=('full', 'remote-franka'),
                        default='full',
                        help='Load only the ROS Franka client for remote inference.')
    parser.add_argument(
        '--ckpt-path',
        type=str,
        default=None,
        help='Path to the checkpoint file.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help=  # noqa: E251
        'override some settings in the used config, the key-value pair in xxx=yyy format'  # noqa: E501
    )
    args, unknown = parser.parse_known_args()
    return args, unknown


if __name__ == '__main__':
    args, _ = parse_args()
    os.environ['FLUXVLA_RUNTIME'] = args.runtime
    from fluxvla.engines import build_runner_from_cfg
    from fluxvla.engines.utils.torch_utils import \
        configure_inference_attention_defaults
    configure_inference_attention_defaults()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    cfg.inference.cfg = cfg
    cfg.inference.ckpt_path = args.ckpt_path
    if args.runtime == 'remote-franka' and (
            cfg.inference.type != 'FrankaInferenceRunner'
            or cfg.inference.get('remote_inference') is None):
        raise ValueError('remote-franka runtime requires a remote Franka runner')
    inference_runner = build_runner_from_cfg(cfg.inference)
    try:
        inference_runner.run_setup()
        inference_runner.run()
    finally:
        inference_runner.cleanup()
