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
import gc
import json
import os
import random
import socket
import sys
from pathlib import Path

import draccus
import numpy as np
import torch
import torch.distributed as dist
import yaml
from mmengine import Config, DictAction

from fluxvla.datasets.utils import (save_dataset_statistics,
                                    save_grouped_dataset_statistics)
from fluxvla.datasets.utils.transformed_statistics import \
    compute_statistics_from_dataset_config
from fluxvla.engines import (build_dataset_from_cfg, build_runner_from_cfg,
                             initialize_overwatch)
from fluxvla.engines.utils.torch_utils import set_global_seed

overwatch = initialize_overwatch(__name__)

_DISTRIBUTED_ENV_KEYS = (
    'GROUP_RANK',
    'GROUP_WORLD_SIZE',
    'LOCAL_RANK',
    'LOCAL_WORLD_SIZE',
    'MASTER_ADDR',
    'MASTER_PORT',
    'NODE_RANK',
    'RANK',
    'ROLE_NAME',
    'ROLE_RANK',
    'ROLE_WORLD_SIZE',
    'TORCHELASTIC_ERROR_FILE',
    'TORCHELASTIC_MAX_RESTARTS',
    'TORCHELASTIC_RESTART_COUNT',
    'TORCHELASTIC_RUN_ID',
    'WORLD_SIZE',
)


def parse_args():
    # ``allow_abbrev=False`` keeps Megatron flags (forwarded verbatim by
    # ``parse_known_args``) from being consumed as prefixes of FluxVLA flags.
    parser = argparse.ArgumentParser(
        description='Train a model with the given configuration.',
        allow_abbrev=False)
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to the configuration file.',
    )
    parser.add_argument(
        '--work-dir',
        type=str,
        default=None,
        help='The directory to save logs and checkpoints.',
    )
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help=  # noqa: E251
        'override some settings in the used config, the key-value pair in xxx=yyy format'  # noqa: E501
    )
    parser.add_argument(
        '--eval-after-train',
        action='store_true',
        help=  # noqa: E251
        'Whether to run evaluation after training. If set, the evaluation will be performed using the latest checkpoint.'  # noqa: E501
    )
    parser.add_argument(
        '--resume-from',
        type=str,
        default=None,
        help='Path to the checkpoint file to resume training from.',
    )
    args, unknown = parser.parse_known_args()
    return args, unknown


def _sync_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _clear_cuda_memory():
    gc.collect()
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        ipc_collect = getattr(torch.cuda, 'ipc_collect', None)
        if callable(ipc_collect):
            try:
                ipc_collect()
            except RuntimeError:
                pass


def _destroy_distributed_process_group():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _save_resolved_config(cfg, work_dir):
    config_yaml_path = os.path.join(work_dir, 'config.yaml')
    config_json_path = os.path.join(work_dir, 'config.json')

    with open(config_yaml_path, 'w') as f_yaml:
        draccus.dump(cfg.to_dict(), f_yaml)

    with open(config_yaml_path, 'r') as f_yaml, open(config_json_path,
                                                     'w') as f_json:
        yaml_cfg = yaml.safe_load(f_yaml)
        json.dump(yaml_cfg, f_json, indent=2)


def _resolve_eval_config_path(args):
    for candidate in (os.path.join(args.work_dir, 'config.json'),
                      os.path.join(args.work_dir, 'config.yaml'), args.config):
        if candidate is not None and os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(args.config)


def _get_clean_eval_relaunch_env():
    env = os.environ.copy()
    for key in _DISTRIBUTED_ENV_KEYS:
        env.pop(key, None)
    return env


def _get_int_env(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _is_torchrun_worker():
    return all(
        key in os.environ for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE'))


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('', 0))
        return sock.getsockname()[1]


def _get_eval_relaunch_spec():
    if not _is_torchrun_worker():
        return dict(distributed=False)

    world_size = _get_int_env('WORLD_SIZE', 1)
    local_world_size = _get_int_env('LOCAL_WORLD_SIZE', 1)
    rank = _get_int_env('RANK', 0)
    local_rank = _get_int_env('LOCAL_RANK', 0)
    nnodes = max(1, world_size // max(1, local_world_size))
    node_rank = _get_int_env(
        'GROUP_RANK',
        _get_int_env('NODE_RANK', rank // max(1, local_world_size)))

    master_port = None
    if dist.is_available() and dist.is_initialized() and nnodes > 1:
        port_holder = [_find_free_port() if rank == 0 else None]
        dist.broadcast_object_list(port_holder, src=0)
        master_port = str(port_holder[0])

    return dict(
        distributed=True,
        local_rank=local_rank,
        local_world_size=local_world_size,
        nnodes=nnodes,
        node_rank=node_rank,
        master_addr=os.environ.get('MASTER_ADDR', 'localhost'),
        master_port=master_port,
    )


def _should_launch_eval(relaunch_spec):
    return (not relaunch_spec.get('distributed', False)
            or relaunch_spec.get('local_rank', 0) == 0)


def _relaunch_eval_in_fresh_process(args, eval_ckpt_path, relaunch_spec):
    """Replace training workers with a clean evaluation torchrun job."""
    eval_script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), 'eval.py'))
    eval_config_path = _resolve_eval_config_path(args)
    eval_args = [
        eval_script_path, '--config', eval_config_path, '--ckpt-path',
        os.path.abspath(eval_ckpt_path)
    ]

    if relaunch_spec.get('distributed', False):
        eval_argv = [sys.executable, '-m', 'torch.distributed.run']
        nnodes = relaunch_spec['nnodes']
        if nnodes == 1:
            eval_argv.extend(['--standalone', '--nnodes', '1'])
        else:
            eval_argv.extend([
                '--nnodes',
                str(nnodes),
                '--node_rank',
                str(relaunch_spec['node_rank']),
                '--master_addr',
                relaunch_spec['master_addr'],
                '--master_port',
                relaunch_spec['master_port'],
            ])
        eval_argv.extend([
            '--nproc-per-node',
            str(relaunch_spec['local_world_size']),
            *eval_args,
        ])
        overwatch.info(
            'Re-launching evaluation in a fresh distributed job with '
            f"{relaunch_spec['local_world_size']} worker(s) per node.")
        os.execvpe(sys.executable, eval_argv, _get_clean_eval_relaunch_env())

    eval_argv = [
        sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nnodes', '1', '--nproc-per-node', '1', *eval_args
    ]
    overwatch.info(
        'Re-launching evaluation in a fresh single-worker process to '
        'fully release training CUDA/FSDP state before eval.')
    os.execvpe(sys.executable, eval_argv, _get_clean_eval_relaunch_env())


def _close_dataset(dataset):
    if dataset is None:
        return
    for method_name in ('cleanup', 'close'):
        method = getattr(dataset, method_name, None)
        if callable(method):
            method()
            break


def _release_training_resources(runner, dataset, eval_dataset=None):
    """Release training state before building evaluation objects."""
    overwatch.info('Cleaning up training resources before evaluation.')
    _sync_distributed()

    if runner is not None and hasattr(runner, 'cleanup'):
        runner.cleanup()

    _close_dataset(dataset)
    if eval_dataset is not dataset:
        _close_dataset(eval_dataset)

    runner = None
    dataset = None
    eval_dataset = None
    # Two rounds of gc to break any residual reference cycles between the
    # runner, FSDP handles, optimizer state and the config object.
    _clear_cuda_memory()

    _sync_distributed()
    return runner, dataset, eval_dataset


def _get_optional_training_eval_dataset_cfg(cfg):
    """Return an optional in-training eval dataset config.

    The preferred FluxVLA-style entry is ``val_dataloader.dataset``. The
    shorter ``eval_dataset`` form is also accepted for jobs that only need the
    dataset object used by the lightweight training eval hook.
    """
    if hasattr(cfg, 'val_dataloader') and cfg.val_dataloader is not None:
        val_dataloader = cfg.val_dataloader
        if 'dataset' not in val_dataloader:
            raise KeyError('`val_dataloader` must contain a `dataset` field.')
        return val_dataloader.dataset, 'val_dataloader.dataset'

    if hasattr(cfg, 'eval_dataset') and cfg.eval_dataset is not None:
        return cfg.eval_dataset, 'eval_dataset'

    return None, None


def _build_optional_training_eval_dataset(cfg):
    dataset_cfg, source = _get_optional_training_eval_dataset_cfg(cfg)
    if dataset_cfg is None:
        return None
    if overwatch.is_rank_zero():
        overwatch.info(f'Building training eval dataset from `{source}`.')
    return build_dataset_from_cfg(dataset_cfg)


def _resolve_eval_ckpt_path(ckpt_path):
    """Prefer the .safetensors sibling of a .pt checkpoint for evaluation.

    The .pt file produced during training contains the full optimizer state
    (AdamW fp32 momentum + variance) and scheduler state, which are not
    needed for inference. When eval-after-train spawns the eval runner on
    every rank, each rank would otherwise ``torch.load`` the entire .pt on
    CPU. On multi-GPU single-node setups this can easily exhaust system RAM
    and trigger the OOM killer (SIGKILL / exit code -9). The matching
    ``.safetensors`` file only stores model weights and is dramatically
    cheaper to load.
    """
    if ckpt_path is None:
        return ckpt_path
    if ckpt_path.endswith('.safetensors'):
        return ckpt_path
    if ckpt_path.endswith('.pt'):
        sf_candidate = ckpt_path[:-len('.pt')] + '.safetensors'
        if os.path.exists(sf_candidate):
            overwatch.info(
                f'Using safetensors checkpoint for evaluation: {sf_candidate} '
                f'(replaces {ckpt_path} to avoid loading optimizer state on '
                f'every rank).')
            return sf_candidate
    return ckpt_path


def _get_nested_value(obj, path):
    for key in path:
        if obj is None:
            return None
        if isinstance(obj, dict):
            obj = obj.get(key)
        else:
            obj = getattr(obj, key, None)
    return obj


def _resolve_train_seed(cfg):
    """Resolve an explicit training seed from existing config fields."""
    # Dataset-level seeds control dataset sampling order and may already exist
    # in older configs; do not promote them to global training seeds.
    for path in (
        ('runner', 'seed'),
        ('train_dataloader', 'seed'),
        ('seed', ),
    ):
        seed = _get_nested_value(cfg, path)
        if seed is not None:
            return int(seed)
    return None


def _set_rank_training_seed(seed, data_parallel_rank=None):
    rank = overwatch.rank(
    ) if data_parallel_rank is None else data_parallel_rank
    rank_seed = int(seed) + int(rank)
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)
    return rank_seed


def _prepare_automatic_dataset_statistics(cfg, work_dir):
    """Resolve optional transformed statistics before dataset construction.

    Explicit inline statistics have highest priority, followed by an explicit
    statistics file. Automatic computation is used only when neither is set
    and ``auto_compute_statistics`` is present in the dataset config.
    """
    dataset_cfg = cfg.train_dataloader.dataset
    configured_stats = _get_nested_value(dataset_cfg, ('dataset_statistics', ))
    configured_path = _get_nested_value(dataset_cfg,
                                        ('dataset_statistics_path', ))
    auto_options = _get_nested_value(dataset_cfg,
                                     ('auto_compute_statistics', ))

    if configured_stats is not None:
        if overwatch.is_rank_zero():
            overwatch.info('Using dataset statistics specified in config.')
        return
    if configured_path is not None:
        if overwatch.is_rank_zero():
            overwatch.info(f'Using configured dataset statistics file: '
                           f'{configured_path}')
        return
    if not auto_options:
        return

    options = {} if auto_options is True else dict(auto_options)
    stats_path = Path(work_dir).resolve() / 'dataset_statistics.json'
    metadata_path = (
        Path(work_dir).resolve() / 'dataset_statistics_metadata.json')
    if overwatch.is_rank_zero():
        overwatch.info(
            'No dataset statistics were configured; computing transformed '
            'statistics from the training parquet data.')
        stats, metadata = compute_statistics_from_dataset_config(
            dataset_cfg,
            options=options,
            default_temp_dir=Path(work_dir).resolve())
        save_dataset_statistics(stats, work_dir)
        with open(metadata_path, 'w', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2)
        overwatch.info(
            f'Saved automatic statistics metadata at {metadata_path}')

    _sync_distributed()
    if not stats_path.is_file():
        raise FileNotFoundError(
            f'Automatic dataset statistics were not created at {stats_path}')
    dataset_cfg['dataset_statistics_path'] = str(stats_path)


def _is_mcore_runner(cfg) -> bool:
    """Whether the config selects Megatron's native training lifecycle."""
    runner_cfg = cfg.get('runner', None) if hasattr(cfg, 'get') else None
    if runner_cfg is None or not hasattr(runner_cfg, 'get'):
        return False
    runner_type = runner_cfg.get('type', None)
    if isinstance(runner_type, str):
        return runner_type == 'MegatronTrainRunner'
    return getattr(runner_type, '__name__', None) == 'MegatronTrainRunner'


def _has_megatron_save_flag(argv) -> bool:
    return any(arg == '--save' or arg.startswith('--save=') for arg in argv)


def _train_mcore(args, cfg, extra_args=()):
    """Run one MCore recipe through Megatron's native ``pretrain`` loop.

    The FluxVLA dataset/metric/optimizer config keys are intentionally not
    consumed here: Megatron's argument namespace and ``pretrain`` own those.
    Unsupported FluxVLA flags fail explicitly instead of being ignored.
    """
    if args.resume_from is not None:
        raise SystemExit(
            'MCore runs resume through Megatron checkpoint flags; pass '
            '--load <checkpoint> after the config instead of --resume-from.')
    if getattr(args, 'eval_after_train', False):
        raise SystemExit(
            '--eval-after-train is not supported for MCore configs; run the '
            'evaluation entry separately after training.')
    ignored = [
        key for key in ('train_dataloader', 'model', 'optimizer',
                        'lr_scheduler', 'metric', 'eval')
        if cfg.get(key, None) is not None
    ]
    if ignored:
        overwatch.warning('MCore config ignores FluxVLA-only keys: %s',
                          ', '.join(ignored))
    if overwatch.is_rank_zero():
        _save_resolved_config(cfg, args.work_dir)
    cfg.runner.cfg = cfg
    cfg.runner.args = args
    runner = build_runner_from_cfg(cfg.runner)
    runner.mcore_args.extend(str(arg) for arg in extra_args)
    if runner.mcore_save and not _has_megatron_save_flag(runner.mcore_args):
        runner.mcore_args.extend(['--save', args.work_dir])
    if not _has_megatron_save_flag(runner.mcore_args):
        overwatch.warning('MCore run has no checkpoint output; set '
                          'mcore_save=True in the config or pass --save.')
    if overwatch.is_rank_zero():
        # Keep the executed Megatron argument list next to the resolved config
        # so config-only inspection still reproduces the run.
        with open(
                os.path.join(args.work_dir, 'mcore_argv.json'),
                'w',
                encoding='utf-8') as handle:
            json.dump(
                {
                    'recipe': runner.mcore_recipe,
                    'argv': runner.mcore_args
                },
                handle,
                indent=2)
    runner.run_setup()
    return runner.run()


def train(args, cfg, extra_args=()):
    """Train the model with the given configuration.

    Args:
        args: Parsed FluxVLA command-line arguments.
        cfg (Config): The configuration object containing training settings.
        extra_args: Additional command-line arguments not consumed by the
            FluxVLA parser; forwarded to Megatron for MCore configs.
    """
    seed = _resolve_train_seed(cfg)
    if seed is not None:
        set_global_seed(seed)
        if overwatch.is_rank_zero():
            overwatch.info(f'Training seed set to {seed}.')

    os.makedirs(args.work_dir, exist_ok=True)
    if _is_mcore_runner(cfg):
        return _train_mcore(args, cfg, extra_args=extra_args)
    _prepare_automatic_dataset_statistics(cfg, args.work_dir)
    dataset = build_dataset_from_cfg(cfg.train_dataloader.dataset)
    eval_dataset = _build_optional_training_eval_dataset(cfg)
    if overwatch.is_rank_zero() and hasattr(dataset, 'dataset_statistics'):
        save_dataset_statistics(dataset.dataset_statistics, args.work_dir)
    elif overwatch.is_rank_zero() and hasattr(dataset,
                                              'grouped_dataset_statistics'):
        # Handle grouped dataset statistics
        save_grouped_dataset_statistics(dataset.grouped_dataset_statistics,
                                        args.work_dir)
    if overwatch.is_rank_zero():
        _save_resolved_config(cfg, args.work_dir)
    if overwatch.is_rank_zero() and hasattr(
            dataset, 'batch_transform') and hasattr(
                dataset.batch_transform, 'base_tokenizer'):  # noqa: E501
        tokenizer = dataset.batch_transform.base_tokenizer
        tokenizer.save_pretrained(args.work_dir)
        overwatch.info(f'Saved tokenizer to {args.work_dir}')
    if hasattr(cfg.runner, 'metric'):
        cfg.runner.metric.run_dir = args.work_dir
    cfg.runner.cfg = cfg
    cfg.runner.args = args
    if args.resume_from is not None:
        cfg.runner.resume_from = args.resume_from
    runner = build_runner_from_cfg(cfg.runner)  # noqa: F841
    runner.run_setup(n_train_examples=len(dataset))
    if seed is not None:
        rank_seed = _set_rank_training_seed(
            seed, data_parallel_rank=runner._data_parallel_rank())
        if overwatch.is_rank_zero():
            overwatch.info('Training RNG reset after model setup; '
                           f'rank-local base seed is {rank_seed}.')
    ckpt_path = runner.run(dataset, eval_dataset=eval_dataset)
    if args.eval_after_train:
        if not hasattr(cfg, 'eval'):
            overwatch.warning(
                'No evaluation configuration found. Skipping evaluation.')
            return
        runner, dataset, eval_dataset = _release_training_resources(
            runner, dataset, eval_dataset)
        overwatch.info('Evaluation after training is enabled.')
        eval_ckpt_path = _resolve_eval_ckpt_path(ckpt_path)
        relaunch_spec = _get_eval_relaunch_spec()
        _destroy_distributed_process_group()
        _clear_cuda_memory()
        if not _should_launch_eval(relaunch_spec):
            return
        assert eval_ckpt_path is not None, (
            'Evaluation checkpoint path is missing after training.')
        _relaunch_eval_in_fresh_process(args, eval_ckpt_path, relaunch_spec)


if __name__ == '__main__':
    args, extra_args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    train(args, cfg, extra_args=extra_args)
