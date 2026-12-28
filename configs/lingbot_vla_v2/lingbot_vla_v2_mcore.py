"""Native Megatron-Core LingBot-VLA-v2 recipe for the single training entry.

Launch with ``WORK_DIR=/path/to/out bash scripts/train_mcore.sh <this
config>`` plus extra Megatron-Core flags. Only the recipe selection and the
Megatron argument namespace live here: ``MegatronTrainRunner`` forwards them to
``run_mcore``, which delegates initialization and the training loop to
Megatron's ``pretrain``. Online and replay data modes keep their previous
environment variables and defaults.
"""

import os  # noqa: E402


def _env(name, default=''):
    return os.getenv(name, default)


def _flag_on(name, default='0'):
    return _env(name, default) == '1'


def _data_args():
    mode = _env('LINGBOT_DATA_MODE', 'online')
    args = ['--lingbot-data-mode', mode]
    if mode == 'online':
        args += [
            '--lingbot-data-path',
            _env('LINGBOT_DATA_PATH'),
            '--lingbot-norm-stats',
            _env('LINGBOT_NORM_STATS',
                 '{{fileDirname}}/assets/robotwin_norm_stats.json'),
            '--lingbot-video-backend',
            _env('LINGBOT_VIDEO_BACKEND', 'torchcodec'),
            '--lingbot-resize-dtype',
            _env('LINGBOT_RESIZE_DTYPE', 'float32'),
            # Zero isolates parity diagnostics; tune workers on real workloads.
            '--lingbot-num-workers',
            _env('LINGBOT_NUM_WORKERS', '0'),
            '--lingbot-online-teacher-mode',
            _env('LINGBOT_ONLINE_TEACHER_MODE', 'disabled'),
        ]
    elif mode == 'replay':
        args += ['--lingbot-manifest', _env('LINGBOT_MANIFEST')]
    else:
        raise ValueError(f'Unsupported LINGBOT_DATA_MODE: {mode}')
    return args


def _precision_args():
    if not _flag_on('LINGBOT_USE_PRECISION_AWARE_OPTIMIZER'):
        return []
    # Precision-aware Adam keeps the parameter remainder state in the
    # optimizer. It is opt-in: it requires a matching Transformer Engine
    # extension and changes optimizer-state dtypes versus the baseline.
    return [
        '--use-precision-aware-optimizer',
        '--main-params-dtype',
        _env('LINGBOT_PRECISION_MAIN_PARAMS_DTYPE', 'fp16'),
        '--main-grads-dtype',
        _env('LINGBOT_PRECISION_MAIN_GRADS_DTYPE', 'bf16'),
        '--exp-avg-dtype',
        _env('LINGBOT_PRECISION_EXP_AVG_DTYPE', 'bf16'),
        '--exp-avg-sq-dtype',
        _env('LINGBOT_PRECISION_EXP_AVG_SQ_DTYPE', 'bf16'),
    ]


def _moe_args():
    if _env('EP', '1') == '1':
        return []
    return [
        '--num-experts',
        _env('NUM_EXPERTS', '32'),
        '--moe-router-topk',
        _env('MOE_TOPK', '4'),
        '--moe-router-pre-softmax',
        '--disable-bias-linear',
    ]


def _mcore_args():
    args = [
        '--tensor-model-parallel-size',
        _env('TP', '1'),
        '--pipeline-model-parallel-size',
        '1',
        '--context-parallel-size',
        '1',
        '--expert-model-parallel-size',
        _env('EP', '1'),
    ]
    if _flag_on('SP'):
        args.append('--sequence-parallel')
    args += [
        '--micro-batch-size',
        _env('MB', '1'),
        '--global-batch-size',
        _env('GB', '2'),
        '--train-iters',
        _env('STEPS', '2'),
        '--eval-iters',
        _env('EVAL_ITERS', '0'),
        '--hidden-size',
        '2560',
        '--ffn-hidden-size',
        '9728',
        '--num-layers',
        '36',
        '--num-attention-heads',
        '32',
        '--seq-length',
        '2048',
        '--max-position-embeddings',
        '32768',
    ]
    args += _moe_args()
    args += ['--bf16', '--no-gradient-accumulation-fusion']
    if _flag_on('LINGBOT_DDP_AVERAGE_IN_COLLECTIVE', '1'):
        args.append('--ddp-average-in-collective')
    if _flag_on('LINGBOT_USE_DISTRIBUTED_OPTIMIZER', '1'):
        args.append('--use-distributed-optimizer')
    args += [
        '--optimizer',
        'adam',
        '--lr',
        '1e-4',
        '--min-lr',
        '5e-5',
        '--lr-decay-style',
        'cosine',
        '--lr-decay-iters',
        _env('LR_DECAY_ITERS', '100'),
        '--adam-beta1',
        '0.9',
        '--adam-beta2',
        '0.95',
        '--adam-eps',
        '1e-8',
        '--weight-decay',
        '0',
        '--clip-grad',
        '1.0',
        '--seed',
        '42',
    ]
    args += _precision_args()
    args += [
        '--lingbot-native-config',
        _env('LINGBOT_NATIVE_CONFIG'),
        '--lingbot-checkpoint',
        _env('LINGBOT_CHECKPOINT'),
        '--lingbot-tokenizer-path',
        _env('LINGBOT_TOKENIZER_PATH'),
    ]
    args += _data_args()
    args += [
        '--lingbot-train-scope',
        _env('LINGBOT_TRAIN_SCOPE', 'all'),
        '--lingbot-expert-lr-multiplier',
        _env('LINGBOT_EXPERT_LR_MULTIPLIER', '2.8284271247461903'),
        '--lingbot-moe-implementation',
        _env('LINGBOT_MOE_IMPLEMENTATION', 'auto'),
        '--lingbot-flow-rng-seed',
        _env('LINGBOT_FLOW_RNG_SEED', '42'),
        '--lingbot-sampler-seed',
        _env('LINGBOT_SAMPLER_SEED', '42'),
    ]
    for name in ('LINGBOT_TP_ATTENTION', 'LINGBOT_TP_MLP',
                 'LINGBOT_TP_ROUTED_EXPERTS', 'LINGBOT_TP_SHARED_EXPERT',
                 'LINGBOT_TP_MLP_COLUMN', 'LINGBOT_TP_MLP_ROW'):
        if not _flag_on(name, '1'):
            flag = name.lower().replace('lingbot_', '--no-lingbot-')
            args.append(flag.replace('_', '-'))
    if _flag_on('LINGBOT_TP_PARITY_REFERENCE'):
        args.append('--lingbot-tp-parity-reference')
    if not _flag_on('LINGBOT_PRESERVE_FSDP2_FP32_MODULES', '1'):
        args.append('--no-lingbot-preserve-fsdp2-fp32-modules')
    if _flag_on('LINGBOT_FSDP2_STRICT_DP_REDUCTION'):
        args.append('--lingbot-fsdp2-strict-dp-reduction')
    return args


_REQUIRED_ENV = [
    'LINGBOT_NATIVE_CONFIG',
    'LINGBOT_CHECKPOINT',
    'LINGBOT_TOKENIZER_PATH',
]
_REQUIRED_FILES = [_env('LINGBOT_NATIVE_CONFIG')]
_REQUIRED_DIRS = [_env('LINGBOT_CHECKPOINT'), _env('LINGBOT_TOKENIZER_PATH')]
if _env('LINGBOT_DATA_MODE', 'online') == 'online':
    _REQUIRED_ENV.append('LINGBOT_DATA_PATH')
    _REQUIRED_DIRS.append(_env('LINGBOT_DATA_PATH'))
else:
    _REQUIRED_ENV.append('LINGBOT_MANIFEST')
    _REQUIRED_FILES.append(_env('LINGBOT_MANIFEST'))

runner = dict(
    type='MegatronTrainRunner',
    mcore_recipe='lingbot-vla-v2',
    # Persist Megatron checkpoints under the run's WORK_DIR.
    mcore_save=True,
    mcore_args=_mcore_args(),
    mcore_required_env=_REQUIRED_ENV,
    mcore_required_files=_REQUIRED_FILES,
    mcore_required_dirs=_REQUIRED_DIRS,
)
