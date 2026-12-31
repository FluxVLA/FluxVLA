"""Launch one PEAR evaluation replica without a trainer or simulator pool."""

import argparse
import asyncio
import json
import os
from pathlib import Path

REPLICA_GPUS = {'h100': 4, 'gb300': 2}
PROMPT_TOKENS = 4096
IMAGE_TOKENS = (640 // 32) * round(360 / 32)


def replica_overrides(gpu,
                      gpus,
                      *,
                      sessions=32,
                      memory=0.85,
                      attention_backend=None,
                      enforce_eager=False):
    expected = gpus if gpu == 'custom' else REPLICA_GPUS[gpu]
    if gpus < 1 or sessions < 1 or not 0 < memory <= 1:
        raise ValueError('Invalid GPU count, session count or memory fraction')
    if gpu != 'custom' and (attention_backend or enforce_eager):
        raise ValueError('Engine overrides require --gpu custom')
    if gpus != expected:
        raise ValueError(f'One {gpu} PEAR replica requires {expected} GPUs')
    budget = int(os.environ.get('PEAR_RESPONSE_BUDGET') or 256000)
    context = int(os.environ.get('PEAR_MAX_MODEL_LEN') or 260096)
    if budget <= 0 or PROMPT_TOKENS + budget > context:
        raise ValueError('Invalid PEAR response budget or context length')
    overrides = [
        '+qwen3_5=config',
        'actor_rollout_ref.model.trust_remote_code=true',
        '+data.apply_chat_template_kwargs.enable_thinking=true',
        f'data.max_prompt_length={PROMPT_TOKENS}',
        f'data.max_response_length={budget}',
        'actor_rollout_ref.rollout.nnodes=1',
        f'actor_rollout_ref.rollout.n_gpus_per_node={gpus}',
        f'actor_rollout_ref.rollout.tensor_model_parallel_size={gpus}',
        'actor_rollout_ref.rollout.n=1',
        'actor_rollout_ref.rollout.load_format=auto',
        f'actor_rollout_ref.rollout.max_model_len={context}',
        f'+actor_rollout_ref.rollout.limit_images={context // IMAGE_TOKENS}',
        '+actor_rollout_ref.rollout.custom.lmcache={enable: false}',
        ('actor_rollout_ref.rollout.standalone_gpu_memory_utilization='
         f'{memory}'),
        f'run_sizes.sessions_per_replica={sessions}',
    ]
    if gpu == 'custom':
        overrides.append('actor_rollout_ref.rollout.kernels=null')
        if enforce_eager:
            overrides.append('actor_rollout_ref.rollout.enforce_eager=true')
        if attention_backend:
            if not attention_backend.isidentifier():
                raise ValueError('Invalid attention backend name')
            overrides.append(
                '+actor_rollout_ref.rollout.engine_kwargs.vllm.'
                f'attention_config={{backend: {attention_backend}}}')
        return overrides
    attention = (
        'flash_attention_4' if gpu == 'gb300' else
        '{text_config: flash_attention_3, vision_config: flash_attention_2}')
    overrides.append(
        ('+actor_rollout_ref.model.override_config.attn_implementation='
         f'{attention}'))
    if gpu == 'gb300':
        overrides.append('+actor_rollout_ref.rollout.engine_kwargs.vllm.'
                         'attention_config={use_trtllm_attention: true}')
    return overrides


def compose_config(root, model, run_dir, gpu, gpus, **options):
    from hydra import compose, initialize_config_dir

    overrides = replica_overrides(gpu, gpus, **options)
    with initialize_config_dir(
            config_dir=str(root / 'pear/configs'), version_base=None):
        config = compose(config_name='embodied', overrides=overrides)
    config.run_dir = str(run_dir)
    config.actor_rollout_ref.model.path = str(model)
    rollout = config.actor_rollout_ref.rollout
    rollout.gpu_memory_utilization = rollout.standalone_gpu_memory_utilization
    return config


async def serve(config, root, address, namespace):
    import ray
    from omegaconf import OmegaConf
    from pear.rollout.server import PearVLLMReplica, PearVLLMServer
    from pear.trainer.config import RunConfig
    from verl.plugin.platform import get_platform
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    class EvaluationServer(PearVLLMServer):

        async def pear_identity(self):
            return dict(
                actor=ray.get_runtime_context().get_actor_name(),
                model=str(Path(self.engine.model_config.model).resolve()),
                load_format=self.config.load_format,
                max_model_len=self.engine.model_config.max_model_len)

    RunConfig(config).prepare()
    rollout = config.actor_rollout_ref.rollout
    PearVLLMReplica.require_registered(rollout.name)
    runtime = OmegaConf.merge(
        get_ppo_ray_runtime_env(config),
        get_platform().get_ray_init_kwargs().get('runtime_env', {}),
        config.ray_kwargs.ray_init.runtime_env, {
            'env_vars': {
                'VERL_USE_EXTERNAL_MODULES':
                os.environ['VERL_USE_EXTERNAL_MODULES'],
                'PYTHONPATH':
                os.pathsep.join(
                    map(str, (root / 'pear/utils/sitecustomize', root,
                              root / '3rdparty/verl/src'))),
            }
        })
    ray.init(
        address=address,
        namespace=namespace,
        runtime_env=OmegaConf.to_container(runtime, resolve=True))
    try:
        replica = PearVLLMReplica(
            replica_rank=0,
            config=rollout,
            model_config=config.actor_rollout_ref.model,
            gpus_per_node=rollout.n_gpus_per_node)
        replica.server_class = ray.remote(EvaluationServer)
        await replica.init_standalone()
        identity = await replica.servers[0].pear_identity.remote()
        if (identity['model'] != config.actor_rollout_ref.model.path
                or identity['load_format'] != 'auto'
                or identity['max_model_len'] != rollout.max_model_len):
            raise RuntimeError(f'Unexpected PEAR engine: {identity}')
        print(json.dumps(dict(namespace=namespace, **identity)), flush=True)
        await asyncio.Event().wait()
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument(
        '--gpu', choices=(*REPLICA_GPUS, 'custom'), required=True)
    parser.add_argument('--gpus', type=int, required=True)
    parser.add_argument('--sessions-per-replica', type=int, default=32)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--attention-backend')
    parser.add_argument('--enforce-eager', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['PEAR_ROOT']).resolve(strict=True)
    model = args.model.resolve(strict=True)
    if not (model / 'config.json').is_file() or not any(
            model.glob('*.safetensors')):
        raise ValueError(f'Expected a Hugging Face checkpoint in {model}')
    os.environ['VERL_USE_EXTERNAL_MODULES'] = (
        'pear.rollout.server,pear.models.qwen3_5.tool_parser')
    config = compose_config(
        root,
        model,
        args.run_dir.resolve(),
        args.gpu,
        args.gpus,
        sessions=args.sessions_per_replica,
        memory=args.gpu_memory_utilization,
        attention_backend=args.attention_backend,
        enforce_eager=args.enforce_eager)
    if args.dry_run:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(config.actor_rollout_ref.rollout))
        return
    address = os.environ['PEAR_RAY_ADDRESS']
    namespace = os.environ['PEAR_RAY_NAMESPACE']
    if not address or address == 'local' or not namespace.strip():
        raise ValueError(
            'An existing Ray cluster and a run namespace are required')
    asyncio.run(serve(config, root, address, namespace))


if __name__ == '__main__':
    main()
