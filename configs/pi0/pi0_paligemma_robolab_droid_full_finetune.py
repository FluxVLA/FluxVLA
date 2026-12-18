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
"""DROID H10 training and RoboLab serving with one frozen statistics set.

Training consumes all mapped starts, including the original validation split.
Serving needs only the selected EMA and tokenizer; training mounts and the
initial pi0_base checkpoint are not accessed while importing this config.
"""
import os

_TOKENIZER = os.getenv('FLUXVLA_PI0_TOKENIZER',
                       './checkpoints/pi0_base/tokenizer.model')
_MANIFEST = os.getenv('FLUXVLA_PI0_DROID_MANIFEST')
_MANIFEST_SHA = os.getenv('FLUXVLA_PI0_DROID_MANIFEST_SHA256')
_DROID_ROOT = os.getenv('FLUXVLA_PI0_DROID_ROOT')
_STATISTIC_NAME = 'robolab_droid'
_JOINT_DELTA_MASK = [True] * 7 + [False]
_IMAGE_KEYS = ['over_shoulder_left_camera', 'wrist_cam']

# DROID H10 windows, including terminal repeated supervision.
_PI0_DROID_STATS = {
    'robolab_droid': {
        'state': {
            'mean': [
                0.013115499503678699, 0.26634650611815686, -0.0153465966270697,
                -2.0209008191256523, -0.03118715507481171, 2.3463434247375603,
                0.08741151114555512, 0.38837615427945715
            ],
            'std': [
                0.3206064027890376, 0.48772482398704076, 0.2834206432251768,
                0.4864789327836115, 0.5309597347133508, 0.455863028803565,
                0.747906613262118, 0.4061976294461307
            ]
        },
        'action': {
            'mean': [
                -0.0005983954461680757, 0.015342839627268033,
                5.2007769695254505e-05, 0.013186645550636275,
                -0.00020981103985654297, 0.0065582387333033825,
                0.002321095173944324, 0.4339612408580465
            ],
            'std': [
                0.07734157154712422, 0.142323617093773, 0.07664416919431617,
                0.12912243763986148, 0.11765142784718788, 0.1281729240518933,
                0.13720943608505975, 0.4412929712468849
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
    'action_time_mlp_in': {
        'in_dim': 2048,
        'out_dim': 1024,
        'type': 'LinearProjector'
    },
    'action_time_mlp_out': {
        'in_dim': 1024,
        'out_dim': 1024,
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
        'adarms_cond_dim': None,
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
        'use_adarms': False,
        'use_cache': True,
        'vocab_size': 257152
    },
    'max_action_dim': 32,
    'n_action_steps': 10,
    'name_mapping': {
        'action_in_proj.projector':
        'action_in_proj',
        'action_out_proj.projector':
        'action_out_proj',
        'action_time_mlp_in.projector':
        'action_time_mlp_in',
        'action_time_mlp_out.projector':
        'action_time_mlp_out',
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
        'state_proj.projector':
        'state_proj',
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
    'state_proj': {
        'in_dim': 32,
        'out_dim': 1024,
        'type': 'LinearProjector'
    },
    'strict_mapping': True,
    'type': 'PI0FlowMatching',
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

model = dict(
    inference_model,
    loss_action_dim=32,
    time_sampler='beta',
    time_beta_alpha=1.5,
    time_beta_beta=1.0)
model['pretrained_name_or_path'] = os.getenv(
    'FLUXVLA_PI0_BASE', './checkpoints/pi0_base/model.safetensors')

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
        dataset_statistics=_PI0_DROID_STATS,
        datasets=dict(
            type='DroidParquetDataset',
            manifest_path=_MANIFEST,
            manifest_sha256=_MANIFEST_SHA,
            data_root=_DROID_ROOT,
            action_window_size=10,
            split='train',
            selection_seed=train_seed,
            statistic_name=_STATISTIC_NAME,
            transforms=[
                dict(
                    type='ProcessParquetInputs',
                    parquet_keys=[
                        'observation.state', 'timestamp', 'actions', 'info',
                        'stats', 'action_masks'
                    ],
                    video_keys=[
                        'observation.images.exterior_1_left',
                        'observation.images.wrist_left'
                    ],
                    name_mappings={
                        'observation.state': ['states'],
                        'actions': ['actions']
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
                    state_dim=32,
                    action_dim=32,
                    norm_type='mean_std',
                    clip_norm=False,
                    normalization_epsilon=1e-6,
                    preserve_input_dtype=True,
                    output_dtype='float32'),
                dict(type='ParquetPrompter', use_conversation=False),
                dict(
                    type='ProcessPrompts',
                    max_len=48,
                    tokenizer=dict(
                        type='PaligemmaTokenizer',
                        model_path=_TOKENIZER,
                        preserve_prompt_format=False)),
                dict(
                    type='ResizeImagesWithPad',
                    width=224,
                    height=224,
                    backend='pil'),
                dict(type='SimpleNormalizeImages'),
                dict(type='OpenPIImageAugment', base_camera_indices=[0]),
            ])))

# The exact training population includes the original validation trajectories.
# No held-out validation set or synthetic copy of train is implied here.
val_dataloader = None

# Stop at 75k on the reference 100k LR curve; do not compress the schedule.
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
        'decay_steps': 100000,
        'min_lr': 2.5e-06,
        'schedule_style': 'openpi',
        'type': 'linear-warmup+cosine-decay',
        'warmup_steps': 1000
    },
    'max_epochs': None,
    'max_grad_norm': 1.0,
    'max_keep_ckpts': 2,
    'max_steps': 75000,
    'metric': {
        'active_trackers': ['jsonl'],
        'run_dir': 'work_dirs',
        'type': 'VLAMetric',
        'window_size': 1
    },
    'milestone_interval': 60000,
    'mixed_precision_dtype': 'bf16',
    'optimizer': {
        'betas': [0.9, 0.95],
        'eps': 1e-08,
        'foreach': False,
        'fused': True,
        'lr': 2.5e-05,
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

eval = {
    'dataset': {
        'img_keys':
        _IMAGE_KEYS,
        'norm_stats':
        _PI0_DROID_STATS,
        'transforms': [{
            'img_keys': _IMAGE_KEYS,
            'num_padding_imgs': 1,
            'type': 'ProcessEvalInputs'
        }, {
            'clip_norm': False,
            'norm_type': 'mean_std',
            'preserve_input_dtype': True,
            'stat_key': 'state',
            'state_dim': 32,
            'type': 'StateFromInputs'
        }, {
            'max_len': 48,
            'tokenizer': {
                'model_path': _TOKENIZER,
                'preserve_prompt_format': False,
                'type': 'PaligemmaTokenizer'
            },
            'type': 'LiberoPromptFromInputs',
            'use_conversation': False
        }, {
            'image_resize_strategy':
            'letterbox',
            'input_sizes': [[3, 224, 224], [3, 224, 224], [3, 224, 224]],
            'letterbox_fill': [0, 0, 0],
            'letterbox_pad_position':
            'center',
            'letterbox_resize_rounding':
            'floor',
            'means': [[127.5, 127.5, 127.5], [127.5, 127.5, 127.5],
                      [127.5, 127.5, 127.5]],
            'stds': [[127.5, 127.5, 127.5], [127.5, 127.5, 127.5],
                     [127.5, 127.5, 127.5]],
            'type':
            'TransformImage'
        }, {
            'add_batch_dim': True,
            'dtypes': {
                'images': 'float32',
                'img_masks': 'bool',
                'lang_masks': 'bool',
                'lang_tokens': 'int64',
                'states': 'float32'
            },
            'key_mapping': {
                'images': 'pixel_values',
                'img_masks': 'img_masks',
                'lang_masks': 'lang_masks',
                'lang_tokens': 'lang_tokens',
                'states': 'states'
            },
            'type': 'PackModelInputs'
        }],
        'type':
        'RoboLabEvalDataset',
        'unnorm_key':
        _STATISTIC_NAME
    },
    'denormalize_action': {
        'action_dim': 8,
        'action_horizon': 10,
        'allowed_action_dims': [8, inference_model['max_action_dim']],
        'clip_normalized_action': False,
        'delta_action_mask': _JOINT_DELTA_MASK,
        'invert_gripper_action': False,
        'norm_stats': _PI0_DROID_STATS,
        'norm_type': 'mean_std',
        'normalize_gripper_action': False,
        'preserve_intermediate_dtype': True,
        'statistic_name': _STATISTIC_NAME,
        'type': 'DenormalizeDeltaAction',
        'mean_std_epsilon': 1e-06,
        'gripper_threshold': 0.5
    },
    'model_family': 'pi0',
    'num_trials_per_task': 10,
    'report_kind': 'robolab',
    'task_suite_name': 'robolab'
}

themis = {
    'transport': {
        'image_keys': _IMAGE_KEYS,
        'state_keys': ['states'],
        'unnorm_key': _STATISTIC_NAME
    },
    'server': {
        'dataset_section': 'eval',
        'evaluation_reporting': {
            'enabled': True
        },
        'denormalize_context': {
            'task_suite_name': _STATISTIC_NAME
        },
        'device': 'cuda:0',
        'enable_mixed_precision': True,
        'keep_params_fp32': True,
        'mixed_precision_dtype': 'bf16',
        'runner': {
            'type': 'FluxVLAServingRunner',
            'sampling_mode': 'process_noise_stream_v1',
            'process_seed': 0
        }
    }
}
