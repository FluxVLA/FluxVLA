"""100-step Native FSDP run on the FluxVLA-owned online LeRobot pipeline.

This is the fair first-stage baseline: flow loss only, with auxiliary teacher
targets disabled in all three runners until the production teacher path is
migrated into FluxVLA.
"""

_base_ = ['./lingbot_vla_v2_robotwin_dense_finetune.py']
import os  # noqa: E402

from fluxvla.datasets.lingbot_vla_v2 import parquet_reader_type  # noqa: E402

_LINGBOT_DATA_PATH = os.getenv('LINGBOT_DATA_PATH', '')

model = dict(
    action_fp32=False,
    attention_implementation='eager',
    vit_attn_implementation='eager',
    moe_implementation='fused',
    align_params={},
    attention=dict(implementation='eager', vit_implementation='eager'),
)

train_dataloader = dict(
    per_device_batch_size=1,
    # Tune with real video/processor workloads; zero remains the parity
    # default.
    per_device_num_workers=int(os.getenv('LINGBOT_NUM_WORKERS', '0')),
    # Config-level composition: the shared Parquet reader builds the action
    # and frame windows, then LingBot inputs and sampling run as transforms.
    dataset=dict(
        _delete_=True,
        type=parquet_reader_type(_LINGBOT_DATA_PATH),
        data_root_path=_LINGBOT_DATA_PATH,
        action_key='action',
        action_window_size=50,
        window_start_idx=0,
        frame_window_size=2,
        frame_sample_stride=49,
        expose_index=True,
        task_filter_policy='preserve',
        # Keep worker seeding identical across Native and MCore by seeding from
        # the logical data-parallel rank.
        seed_workers_by_dp_rank=True,
        transforms=[
            dict(
                type='LingBotParquetInputs',
                video_backend=os.getenv('LINGBOT_VIDEO_BACKEND', 'torchcodec'),
                resize_dtype=os.getenv('LINGBOT_RESIZE_DTYPE', 'float32'),
                action_horizon=50,
                image_size=256,
                use_future_images=True),
            dict(
                type='LingBotSampleTransform',
                norm_stats_path=os.getenv(
                    'LINGBOT_NORM_STATS',
                    '{{fileDirname}}/assets/robotwin_norm_stats.json'),
                tokenizer_path=os.getenv('LINGBOT_TOKENIZER_PATH', ''),
                action_horizon=50,
                tokenizer_max_length=72,
                return_teacher_images=False,
                model_dtype='bfloat16',
                flow_rng_seed=42),
        ],
    ),
)

runner = dict(
    max_steps=100,
    seed=42,
    sharding_strategy='global-shard-grad-op',
    fsdp_api_version=2,
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        foreach=True,
        fused=False,
    ),
    max_grad_norm=1.0,
    enable_mixed_precision_training=True,
    # MCore executes the policy under BF16 autocast. Keep the Native parity
    # baseline on the same compute path instead of inheriting the production
    # base config's explicit autocast disable.
    enable_forward_autocast=True,
    mixed_precision_dtype='bf16',
    keep_params_fp32=False,
    reduce_in_full_precision=True,
    enable_gradient_checkpointing=True,
    collator=dict(
        type='DictCollator',
        keys=[
            'images',
            'img_masks',
            'image_grid_thw',
            'lang_tokens',
            'lang_masks',
            'state',
            'state_joint_mask',
            'actions',
            'action_joint_mask',
            'joint_mask',
            'action_is_pad',
            'sample_index',
            'noise',
            'time',
        ],
    ),
    metric=dict(
        type='VLAMetric',
        active_trackers=('jsonl', ),
        run_dir=os.getenv('WORK_DIR', 'work_dirs/lingbot_online'),
        window_size=1,
    ),
    lr_scheduler=dict(
        type='linear-warmup+cosine-decay',
        warmup_ratio=0.0,
        min_lr=5e-5,
    ),
    save_iter_interval=10000,
    max_keep_ckpts=1,
    report_dp_mean_metrics=True,
    deterministic_algorithms=False,
    change_key_name=False,
)
