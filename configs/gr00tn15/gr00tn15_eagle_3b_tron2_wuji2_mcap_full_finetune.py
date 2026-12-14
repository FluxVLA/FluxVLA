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

# GR00T N1.5 fine-tuning directly on raw MCAP teleoperation recordings of a
# TRON2 dual 7-DoF arm robot with two 20-joint WUJI hands (see
# docs/mcap_dataset.md for the expected topics).

model = dict(
    type='LlavaVLA',
    pretrained_name_or_path=  # noqa: E251
    './checkpoints/GR00T-N1.5-3B',
    vlm_backbone=dict(
        type='EagleBackbone',
        vlm_path=  # noqa: E251
        'fluxvla/models/third_party_models/eagle2_hg_model'),
    vla_head=dict(
        type='FlowMatchingHead',
        state_dim=64,
        hidden_size=1024,
        input_embedding_dim=1536,
        num_inference_timesteps=4,
        num_steps=32,
        # 54 = 7 + 7 arm joints + 20 + 20 hand joints. Action layers whose
        # shape differs from the checkpoint keep their initialization.
        action_dim=64,
        ori_action_dim=54),
    freeze_vlm_backbone=False,
    name_mapping={
        'vlm_backbone.vlm': 'backbone.eagle_model',
        'vla_head': 'action_head'
    },
    freeze_projector=False)

train_dataloader = dict(
    per_device_batch_size=8,
    per_device_num_workers=4,
    dataset=dict(
        type='DistributedRepeatingDataset',
        name_mappings={'observation.state': ['proprio']},
        statistic_keys=['observation.state', 'action'],
        datasets=[
            dict(
                type='McapDataset',
                data_root_path=['./datasets/tron2_wuji2_mcap'],
                state_features=[
                    '/left_arm_joints', '/right_arm_joints', '/executor_left',
                    '/executor_right'
                ],
                action_features=[
                    '/left_arm_joints_cmd', '/right_arm_joints_cmd',
                    '/executor_left_cmd', '/executor_right_cmd'
                ],
                camera_topics=[
                    '/camera_high', '/camera_left', '/camera_right'
                ],
                fps=30,
                max_age_s=0.1,
                camera_max_age_s=0.1,
                action_window_size=32,
                window_start_idx=0,
                task_map={'declutter_desk': 'declutter the desk'},
                transforms=[
                    dict(
                        type='ProcessMcapInputs',
                        embodiment_id=30,
                        mcap_keys=[
                            'observation.state', 'timestamp', 'actions',
                            'info', 'stats', 'action_masks'
                        ],
                        name_mappings={'observation.state': ['states']}),
                    dict(type='ParquetPrompter'),
                    dict(
                        type='ProcessPromptsWithImage',
                        max_len=900,
                        num_images=3,
                        tokenizer=dict(
                            type='PretrainedTokenizer',
                            model_path=  # noqa: E251
                            'fluxvla/models/third_party_models/eagle2_hg_model',  # noqa: E501
                        )),
                    dict(type='ResizeImages', height=224, width=224),
                    dict(
                        type='NormalizeImages',
                        means=[[123.515625, 116.04492188, 103.59375],
                               [123.515625, 116.04492188, 103.59375],
                               [123.515625, 116.04492188, 103.59375]],
                        stds=[[58.27148438, 57.02636719, 57.27539062],
                              [58.27148438, 57.02636719, 57.27539062],
                              [58.27148438, 57.02636719, 57.27539062]]),
                    dict(
                        type='NormalizeStatesAndActions',
                        state_dim=64,
                        action_dim=64,
                        state_key='proprio',
                        action_key='action',
                        norm_type='mean_std')
                ])
        ]))

runner = dict(
    type='FSDPTrainRunner',
    max_epochs=7,
    optimizer=dict(lr=2e-5, type='AdamW', weight_decay=0.0),
    max_grad_norm=1.0,
    sampler=None,
    tokenizer=dict(
        type='PretrainedTokenizer',
        model_path=  # noqa: E251
        'fluxvla/models/third_party_models/eagle2_hg_model',  # noqa: E501
    ),
    collator=dict(
        type='DictCollator',
        keys=[
            'states', 'timestamp', 'images', 'img_masks', 'lang_tokens',
            'lang_masks', 'actions', 'action_masks', 'embodiment_ids'
        ],
        meta_keys=['task_description', 'prompt', 'info', 'stats']),
    metric=dict(
        type='VLAMetric',
        active_trackers=('jsonl', 'wandb'),
        run_dir='work_dirs',
        window_size=1),
    lr_scheduler=dict(type='constant'),
    enable_gradient_checkpointing=False,
    enable_mixed_precision_training=True,
    mixed_precision_dtype='bf16',
    change_key_name=False)
