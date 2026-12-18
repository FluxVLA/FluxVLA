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
"""One DROID H32 configuration for training and RoboLab serving."""

import os

_TOKENIZER = os.getenv('FLUXVLA_PI05_TOKENIZER',
                       './checkpoints/pi05_base/tokenizer.model')
_MANIFEST = os.getenv('FLUXVLA_PI05_DROID_MANIFEST')
_MANIFEST_SHA = os.getenv('FLUXVLA_PI05_DROID_MANIFEST_SHA256')
_DROID_ROOT = os.getenv('FLUXVLA_PI05_DROID_ROOT')

_STATISTIC_NAME = 'robolab_droid'
_JOINT_DELTA_MASK = [True] * 7 + [False]
_IMAGE_KEYS = ['over_shoulder_left_camera', 'wrist_cam']

# Measured on DROID H32 training windows: seven relative arm
# commands, absolute gripper, and supervised terminal repeats.
_PI05_DROID_STATS = {
    'robolab_droid': {
        'state': {
            'mean': [
                0.013029872684652131, 0.2662416974133329,
                -0.015288498625563238, -2.0209447115159254,
                -0.031101071358613237, 2.3463473518587827, 0.08728333485651432,
                0.3883997375309322
            ],
            'std': [
                0.3206776869121921, 0.4876869870660038, 0.2834306048280924,
                0.48639612324320347, 0.5310386410583496, 0.4558380796934558,
                0.7478970438273749, 0.4062127232823082
            ],
            'q01': [
                -0.9027387243509293, -0.8504813313484192, -0.8962952834367752,
                -2.770979926586151, -1.7885966110229492, 1.2103001964092255,
                -2.0465201854705812, 0.0
            ],
            'q99': [
                0.9502001821994805, 1.4191022765636458, 0.7860040467977598,
                -0.45355262786149975, 1.708738825321201, 3.5092297506332404,
                2.2100428962707532, 0.9911894202232361
            ]
        },
        'action': {
            'mean': [
                0.0001739156240378171, 0.031031140379727335,
                -0.0007581606609759853, 0.024119022804582883,
                -0.0009902968023160793, 0.012351276750612126,
                0.004595152940629847, 0.4355069962260364
            ],
            'std': [
                0.14167581246666655, 0.26499058190046354, 0.13713241107377577,
                0.2363579384445701, 0.21905493296621376, 0.23302930000080035,
                0.2600955006822291, 0.44107141456206483
            ],
            'q01': [
                -0.4294141027331352, -0.6786869764328003, -0.41737300157546997,
                -0.7003717422485352, -0.7001753449440002, -0.6567816734313965,
                -0.8003333806991577, 0.0
            ],
            'q99': [
                0.42739991962909585, 0.8060756921768188, 0.41401218682527485,
                0.7147148573398567, 0.689869092106818, 0.721969723701477,
                0.8074875336885441, 1.0
            ]
        }
    }
}

train_seed = 42

inference_model = {
    'action_in_proj': {
        'in_dim': 32,
        'out_dim': 1024,
        'type': 'LinearProjector'
    },
    'action_out_proj': {
        'in_dim': 1024,
        'out_dim': 32,
        'type': 'LinearProjector'
    },
    'attention_implementation': 'sdpa',
    'enable_mixed_precision_training': True,
    'freeze_llm_backbone': False,
    'freeze_vision_backbone': False,
    'llm_backbone': {
        'adarms_cond_dim': None,
        'attention_bias': False,
        'attention_dropout': 0.0,
        'bos_token_id': 2,
        'eos_token_id': 1,
        'head_dim': 256,
        'hidden_act': 'gelu_pytorch_tanh',
        'hidden_activation': 'gelu_pytorch_tanh',
        'hidden_size': 2048,
        'initializer_range': 0.02,
        'intermediate_size': 16384,
        'max_position_embeddings': 8192,
        'model_type': 'gemma',
        'num_attention_heads': 8,
        'num_hidden_layers': 18,
        'num_key_value_heads': 1,
        'rms_norm_eps': 1e-06,
        'rope_theta': 10000.0,
        'torch_dtype': 'float32',
        'type': 'ConditionGemmaModel',
        'use_cache': True,
        'vocab_size': 257152
    },
    'llm_expert': {
        'adarms_cond_dim': 1024,
        'attention_bias': False,
        'attention_dropout': 0.0,
        'bos_token_id': 2,
        'eos_token_id': 1,
        'head_dim': 256,
        'hidden_act': 'gelu_pytorch_tanh',
        'hidden_activation': 'gelu_pytorch_tanh',
        'hidden_size': 1024,
        'initializer_range': 0.02,
        'intermediate_size': 4096,
        'max_position_embeddings': 8192,
        'model_type': 'gemma',
        'num_attention_heads': 8,
        'num_hidden_layers': 18,
        'num_key_value_heads': 1,
        'pad_token_id': 0,
        'rms_norm_eps': 1e-06,
        'rope_theta': 10000.0,
        'torch_dtype': 'float32',
        'transformers_version': '4.48.1',
        'type': 'ConditionGemmaModel',
        'use_adarms': True,
        'use_cache': True,
        'vocab_size': 257152
    },
    'max_action_dim': 32,
    'n_action_steps': 32,
    'name_mapping': {
        'action_in_proj.projector':
        'action_in_proj',
        'action_out_proj.projector':
        'action_out_proj',
        'llm_backbone':
        'paligemma_with_expert.paligemma.model.language_model',
        'llm_backbone.embed_tokens':
        'paligemma_with_expert.paligemma.lm_head',
        'llm_expert':
        'paligemma_with_expert.gemma_expert.model',
        'llm_expert.embed_tokens':
        'paligemma_with_expert.gemma_expert.lm_head',
        'projector.projector':
        'paligemma_with_expert.paligemma.model.multi_modal_projector.linear',
        'time_mlp_in.projector':
        'time_mlp_in',
        'time_mlp_out.projector':
        'time_mlp_out',
        'vision_backbone.vision':
        'paligemma_with_expert.paligemma.model.vision_tower'
    },
    'num_steps': 10,
    'openpi_fp32_flow': True,
    'ori_action_dim': 8,
    'pretrained_name_or_path': None,
    'proj_width': 1024,
    'projector': {
        'in_dim': 1152,
        'out_dim': 2048,
        'type': 'LinearProjector'
    },
    'state_proj': None,
    'strict_mapping': True,
    'time_mlp_in': {
        'in_dim': 1024,
        'out_dim': 1024,
        'type': 'LinearProjector'
    },
    'time_mlp_out': {
        'in_dim': 1024,
        'out_dim': 1024,
        'type': 'LinearProjector'
    },
    'type': 'PI05FlowMatching',
    'vision_backbone': {
        'openpi_stem_fp32': True,
        'type': 'SigLIPViTBackbone',
        'vision_backbone_id': 'siglip_224',
        'vision_config': {
            '_attn_implementation': 'eager',
            'attention_dropout': 0.0,
            'hidden_act': 'gelu_pytorch_tanh',
            'hidden_size': 1152,
            'image_size': 224,
            'intermediate_size': 4304,
            'layer_norm_eps': 1e-06,
            'model_type': 'siglip_vision_model',
            'num_attention_heads': 16,
            'num_channels': 3,
            'num_hidden_layers': 27,
            'patch_size': 14,
            'projection_dim': 2048,
            'projector_hidden_act': 'gelu_fast',
            'torch_dtype': 'float32',
            'vision_use_head': False
        }
    }
}

_training_model_options = {
    'loss_action_dim': 32,
    'time_beta_alpha': 1.5,
    'time_beta_beta': 1.0,
    'time_sampler': 'beta'
}

model = dict(inference_model, **_training_model_options)
model['pretrained_name_or_path'] = os.getenv(
    'FLUXVLA_PI05_BASE', './checkpoints/pi05_base/model.safetensors')

train_dataloader = dict(
    per_device_batch_size=16,
    per_device_num_workers=1,
    dataset=dict(
        type='DistributedRepeatingDataset',
        shuffle=True,
        reshuffle_each_epoch=True,
        seed=train_seed,
        statistic_keys=['observation.state', 'action'],
        statistic_name=_STATISTIC_NAME,
        dataset_statistics=_PI05_DROID_STATS,
        datasets=dict(
            type='DroidParquetDataset',
            manifest_path=_MANIFEST,
            manifest_sha256=_MANIFEST_SHA,
            data_root=_DROID_ROOT,
            split='train',
            selection_seed=train_seed,
            statistic_name=_STATISTIC_NAME,
            transforms=[
                dict(
                    type='ProcessParquetInputs',
                    parquet_keys=[
                        'observation.state',
                        'timestamp',
                        'actions',
                        'info',
                        'stats',
                        'action_masks',
                    ],
                    video_keys=[
                        'observation.images.exterior_1_left',
                        'observation.images.wrist_left',
                    ],
                    name_mappings={
                        'observation.state': ['states'],
                        'actions': ['actions'],
                    },
                    num_padding_imgs=1,
                    video_backend='pyav'),
                dict(
                    type='RelativeActions',
                    mask=_JOINT_DELTA_MASK,
                    state_key='states',
                    action_key='actions'),
                dict(
                    type='NormalizeStatesAndActions',
                    state_key='state',
                    action_key='action',
                    norm_type='quantile',
                    clip_norm=False,
                    normalization_epsilon=1e-6,
                    output_dtype='float32'),
                dict(
                    type='PreparePromptWithState',
                    task_key='task_description',
                    lowercase_task_description=False,
                    add_action_prefix=True),
                dict(
                    type='ProcessPrompts',
                    max_len=200,
                    tokenizer=dict(
                        type='PaligemmaTokenizer',
                        model_path=_TOKENIZER,
                        preformatted=True)),
                dict(type='PadStatesAndActions', model_action_dim=32),
                dict(
                    type='ResizeImagesWithPad',
                    width=224,
                    height=224,
                    backend='pil'),
                dict(type='SimpleNormalizeImages'),
                dict(type='OpenPIImageAugment', base_camera_indices=[0]),
            ])))

_train = train_dataloader['dataset']
_source = _train['datasets']
val_dataloader = dict(
    dataset=dict(
        _train,
        shuffle=False,
        reshuffle_each_epoch=False,
        datasets=dict(
            _source, split='val', transforms=_source['transforms'][:-1])))

runner = {
    'change_key_name': False,
    'checkpoint_storage': 'streaming',
    'collator': {
        'keys': [
            'states', 'timestamp', 'images', 'img_masks', 'lang_tokens',
            'lang_masks', 'actions', 'action_masks'
        ],
        'meta_keys': ['task_description', 'prompt', 'info', 'stats'],
        'type':
        'DictCollator'
    },
    'deterministic_algorithms': True,
    'ema_decay': 0.99,
    'enable_gradient_checkpointing': True,
    'enable_mixed_precision_training': True,
    'expected_global_batch_size': 256,
    'fsdp_wrap_policy': 'execution-block',
    'grad_accumulation_steps': 1,
    'keep_params_fp32': True,
    'lr_scheduler': {
        'decay_steps': 258663,
        'min_lr': 1e-10,
        'schedule_style': 'openpi',
        'type': 'linear-warmup+cosine-decay',
        'warmup_steps': 7759
    },
    'max_epochs': None,
    'max_grad_norm': 1.0,
    'max_keep_ckpts': 2,
    'max_steps': 172442,
    'metric': {
        'active_trackers': ['jsonl'],
        'run_dir': 'work_dirs',
        'type': 'VLAMetric',
        'window_size': 1
    },
    'milestone_interval': 66564,
    'mixed_precision_dtype': 'bf16',
    'optimizer': {
        'betas': [0.9, 0.95],
        'eps': 1e-08,
        'foreach': False,
        'fused': True,
        'lr': 5e-05,
        'type': 'AdamW',
        'weight_decay': 1e-10,
        'weight_decay_all_params': True
    },
    'reduce_in_full_precision': True,
    'resume_data_progress': True,
    'sampler': None,
    'save_epoch_interval': 1,
    'save_iter_interval': 5000,
    'seed': 42,
    'sharding_strategy': 'full-shard',
    'strict_training_state': True,
    'tokenizer': None,
    'type': 'FSDPTrainRunner'
}

eval = dict(
    report_kind='robolab',
    task_suite_name='robolab',
    model_family='pi05',
    num_trials_per_task=10,
    dataset=dict(
        type='RoboLabEvalDataset',
        img_keys=_IMAGE_KEYS,
        norm_stats=_PI05_DROID_STATS,
        unnorm_key=_STATISTIC_NAME,
        transforms=[
            dict(
                type='ProcessEvalInputs',
                img_keys=_IMAGE_KEYS,
                num_padding_imgs=1),
            dict(
                type='StateFromInputs',
                stat_key='state',
                state_dim=None,
                norm_type='quantile',
                clip_norm=False,
                preserve_input_dtype=True),
            dict(
                type='PreparePromptWithState',
                task_key='task_description',
                lowercase_task_description=False,
                add_action_prefix=True),
            dict(
                type='ProcessPrompts',
                max_len=200,
                tokenizer=dict(
                    type='PaligemmaTokenizer',
                    model_path=_TOKENIZER,
                    preformatted=True)),
            dict(type='PadStatesAndActions', model_action_dim=32),
            dict(
                type='TransformImage',
                image_resize_strategy='letterbox',
                input_sizes=[[3, 224, 224]] * 3,
                letterbox_fill=[0, 0, 0],
                letterbox_pad_position='center',
                letterbox_resize_rounding='floor',
                means=[[127.5, 127.5, 127.5]] * 3,
                stds=[[127.5, 127.5, 127.5]] * 3),
            dict(
                type='PackModelInputs',
                add_batch_dim=True,
                key_mapping=dict(
                    images='pixel_values',
                    img_masks='img_masks',
                    lang_masks='lang_masks',
                    lang_tokens='lang_tokens',
                    states='states'),
                dtypes=dict(
                    images='float32',
                    img_masks='bool',
                    lang_masks='bool',
                    lang_tokens='int64',
                    states='float32')),
        ]),
    denormalize_action=dict(
        type='DenormalizeDeltaAction',
        norm_stats=_PI05_DROID_STATS,
        statistic_name=_STATISTIC_NAME,
        action_dim=8,
        delta_action_mask=_JOINT_DELTA_MASK,
        norm_type='quantile',
        quantile_epsilon=1e-6,
        preserve_intermediate_dtype=True,
        clip_normalized_action=False,
        normalize_gripper_action=False,
        invert_gripper_action=False))

themis = dict(
    transport=dict(
        image_keys=_IMAGE_KEYS,
        state_keys=['states'],
        unnorm_key=_STATISTIC_NAME),
    server=dict(
        dataset_section='eval',
        evaluation_reporting=dict(enabled=True),
        denormalize_context=dict(task_suite_name=_STATISTIC_NAME),
        device='cuda:0',
        enable_mixed_precision=True,
        keep_params_fp32=True,
        mixed_precision_dtype='bf16',
        runner=dict(
            type='FluxVLAServingRunner',
            sampling_mode='process_noise_stream_v1',
            process_seed=0)))
