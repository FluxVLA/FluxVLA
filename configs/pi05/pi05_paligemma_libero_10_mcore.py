"""Native Megatron-Core PI0.5 recipe for the single training entry.

Launch with ``WORK_DIR=/path/to/out bash scripts/train_mcore.sh <this
config>`` plus extra Megatron-Core flags. Only the recipe selection and the
Megatron argument namespace live here: ``MegatronTrainRunner`` forwards them to
``run_mcore``, which delegates initialization and the training loop to
Megatron's ``pretrain``.
"""

import os  # noqa: E402

runner = dict(
    type='MegatronTrainRunner',
    mcore_recipe='pi05',
    # Persist Megatron checkpoints under the run's WORK_DIR.
    mcore_save=True,
    mcore_args=[
        '--tensor-model-parallel-size',
        os.getenv('TP', '1'),
        '--pipeline-model-parallel-size',
        os.getenv('PP', '1'),
        '--micro-batch-size',
        os.getenv('MB', '1'),
        '--global-batch-size',
        os.getenv('GB', '1'),
        '--train-iters',
        os.getenv('STEPS', '10'),
        '--hidden-size',
        '2048',
        '--ffn-hidden-size',
        '16384',
        '--num-layers',
        '18',
        '--num-attention-heads',
        '8',
        '--seq-length',
        '512',
        '--max-position-embeddings',
        '8192',
        '--bf16',
        '--no-gradient-accumulation-fusion',
        '--use-distributed-optimizer',
    ],
)
