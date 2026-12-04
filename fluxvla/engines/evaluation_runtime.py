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
"""Setup-time loading and assembly of native evaluation runtimes.

Runner construction stores configuration only. Each backend prepares its
device/environment before invoking the same runtime construction boundary.
Policy configuration is resolved here, never in simulator rollout loops.
"""

from pathlib import Path

from fluxvla.policies.eval_io import (LiberoInferenceIO, RobocasaInferenceIO,
                                      RobotwinInferenceIO)
from fluxvla.policies.runtime import (build_action_predictor, copy_options,
                                      predictor_fingerprint,
                                      resolve_policy_options)


def _common_io_settings(runner, unnorm_key, init_args):
    return dict(
        vla=runner.vla,
        dataset=runner.dataset,
        denormalize_action=runner.denormalize_action,
        execute_horizon=runner.eval_chunk_size,
        unnorm_key=unnorm_key,
        mixed_precision_dtype=runner.mixed_precision_dtype,
        enable_mixed_precision=(
            runner.enable_mixed_precision_training and init_args.get(
                'model_build_device',
                getattr(runner, 'model_build_device', None)) != 'cpu'))


def _libero_io(runner, options, init_args):
    composed = any(
        options.get(key) is not None
        for key in ('policy', 'observation_adapter'))
    return LiberoInferenceIO(
        **_common_io_settings(runner, runner.task_suite_name, init_args),
        norm_stats_key=runner.norm_stats_key,
        controller_use_delta=getattr(runner, 'controller_use_delta', None),
        num_inference_steps=runner.num_inference_steps,
        inference_seed=runner.inference_seed,
        prefetch_observations=runner.preprocess_every_step and not composed,
        record_history=composed)


def _robocasa_io(runner, options, init_args):
    grouped = runner.grouped_norm_stats
    return RobocasaInferenceIO(
        **_common_io_settings(runner, runner.unnorm_key, init_args),
        group_names=runner.norm_stats_group_names,
        group_stats=runner._stats_full_by_group if grouped else None,
        group_denormalizers=runner._denorm_by_group if grouped else None)


_IO_FACTORIES = {'libero': _libero_io, 'robocasa': _robocasa_io}


def build_eval_predictor(runner, options=None, init_args=None):
    """Compatibility assembly for components that are already loaded."""
    options = options or {}
    factory = _IO_FACTORIES[runner.inference_backend]
    io = factory(runner, options, init_args or {})
    return build_action_predictor(io, **options)


def build_libero_runtime(runner, options):
    from .evaluation_loaders import load_libero_components, place_libero_model

    load_libero_components(runner)
    place_libero_model(runner)
    return build_eval_predictor(runner, options)


def build_robocasa_runtime(runner, options):
    from .evaluation_loaders import (load_robocasa_components,
                                     place_robocasa_model)

    load_robocasa_components(runner)
    place_robocasa_model(runner)
    return build_eval_predictor(runner, options)


def build_robotwin_model(cfg, settings, options=None):
    """Shared by the native runner and the standalone RoboTwin entrypoint."""
    from fluxvla.engines.runners.robotwin_eval_runner import LocalFluxVLAPolicy

    model = LocalFluxVLAPolicy(cfg=cfg, **settings)
    try:
        io = RobotwinInferenceIO(
            vla=model.vla,
            dataset=model.dataset,
            denormalize_action=model.denormalize_action,
            execute_horizon=model.eval_chunk_size,
            unnorm_key=model.unnorm_key,
            mixed_precision_dtype=model.mixed_precision_dtype,
            enable_mixed_precision=(model.enable_mixed_precision_training
                                    and model.device.type == 'cuda'),
            device=model.device)
        model.predictor = build_action_predictor(io, **(options or {}))
        return model
    except BaseException:
        model.close()
        raise


def resolve_robotwin_settings(usr_args):
    """Resolve standalone hook configuration outside environment runners."""
    cfg = usr_args.get('_fluxvla_cfg')
    if cfg is None:
        config_path = usr_args.get('fluxvla_config')
        if not config_path:
            raise ValueError(
                'Unified RoboTwin evaluation requires _fluxvla_cfg or '
                'fluxvla_config')
        from mmengine import Config
        cfg = Config.fromfile(config_path)

    dataset = usr_args.get('dataset')
    denormalize_action = usr_args.get('denormalize_action')
    if dataset is None or denormalize_action is None:
        # Standalone use through ``fluxvla_config``: read the runner section.
        eval_cfg = getattr(cfg, 'eval', None) or {}
        dataset = dataset if dataset is not None else eval_cfg.get('dataset')
        denormalize_action = (
            denormalize_action if denormalize_action is not None else
            eval_cfg.get('denormalize_action'))

    options = resolve_policy_options(cfg, 'eval', overrides=usr_args)
    eval_chunk_size = usr_args.get('eval_chunk_size', 32)

    settings = dict(
        ckpt_path=str(Path(usr_args['ckpt_path']).expanduser().resolve()),
        dataset=dataset,
        denormalize_action=denormalize_action,
        eval_chunk_size=eval_chunk_size,
        unnorm_key=usr_args.get('unnorm_key', 'private'),
        device=usr_args.get('device', 'cuda:0'),
        mixed_precision_dtype=usr_args.get('mixed_precision_dtype', 'bf16'),
        enable_mixed_precision_training=usr_args.get(
            'enable_mixed_precision_training', True),
        norm_stats_path=usr_args.get('norm_stats_path'),
        max_episode_steps=usr_args.get('max_episode_steps'),
        enable_model_dtype_cast=usr_args.get('enable_model_dtype_cast', False))
    # Include preprocessing/statistics overrides, not only model weights.
    key = (id(cfg), repr(settings), predictor_fingerprint(options))
    return cfg, settings, options, key


def build_robotwin_runtime(runner, options):
    settings = dict(
        ckpt_path=runner.ckpt_path,
        dataset=copy_options(runner.dataset_cfg),
        denormalize_action=copy_options(runner.denormalize_action_cfg),
        eval_chunk_size=runner.eval_chunk_size,
        unnorm_key=runner.unnorm_key,
        device=f'cuda:{runner.device_id}',
        mixed_precision_dtype=runner.mixed_precision_dtype,
        enable_mixed_precision_training=runner.enable_mixed_precision_training,
        norm_stats_path=runner.norm_stats_path,
        max_episode_steps=runner.max_episode_steps,
        enable_model_dtype_cast=runner.enable_model_dtype_cast)
    model = build_robotwin_model(runner.cfg, settings, options)
    model.fingerprint = predictor_fingerprint(options)
    runner.vla = model.vla
    runner.dataset = model.dataset
    runner.denormalize_action = model.denormalize_action
    return model


EVAL_RUNTIME_FACTORIES = {
    'libero': build_libero_runtime,
    'robocasa': build_robocasa_runtime,
    'robotwin': build_robotwin_runtime,
}


class EvaluationRuntimeFactory:
    """Carry resolved options without constructing models or planners."""

    def __init__(self, options):
        self.options = copy_options(options)
        self.fingerprint = predictor_fingerprint(self.options)

    def __call__(self, runner):
        return EVAL_RUNTIME_FACTORIES[runner.inference_backend](runner,
                                                                self.options)


def build_default_eval_predictor(runner):
    """Use the same setup-time factory for builder and direct callers."""
    factory = getattr(runner, '_runtime_factory', None)
    if factory is None:
        factory = EvaluationRuntimeFactory(
            resolve_policy_options(runner.cfg, 'eval'))
        runner._runtime_factory = factory
    return factory(runner)


def eval_predictor_fingerprint(runner):
    """Identify direct-call configs before RoboTwin selects a resume folder."""
    predictor = getattr(runner, 'predictor', None)
    if predictor is not None:
        return getattr(predictor, 'fingerprint', None)
    factory = getattr(runner, '_runtime_factory', None)
    if factory is not None:
        return factory.fingerprint
    return predictor_fingerprint(
        resolve_policy_options(getattr(runner, 'cfg', None), 'eval'))


def build_native_eval_runner(runner_cfg, default_args=None):
    """Inject a setup-time factory; never load models in the builder."""
    from fluxvla.engines.utils.builder import build_from_cfg
    from fluxvla.engines.utils.root import RUNNERS

    args = dict(default_args or {})
    args.update(runner_cfg)
    options = resolve_policy_options(args.get('cfg'), 'eval', args)
    args.pop('policy', None)
    args.pop('observation_adapter', None)
    args.setdefault('runtime_factory', EvaluationRuntimeFactory(options))
    return build_from_cfg(args, RUNNERS)
