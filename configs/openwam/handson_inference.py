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
"""FluxVLA ZMQ inference for HandsOn OpenWAM-E2 70k, in camera-frame EEF58."""

# Resolve deployment paths when MMEngine loads the recipe.
_base_ = []
import os  # noqa: E402

_weights = '{{$FLUXVLA_WAM_DIR:checkpoints/fluxvla_wam_handson_70k}}'
_foundation = os.environ.get('OPENWAM_FOUNDATION_DIR')
_tokenizer = os.environ.get(
    'FLUXVLA_WAM_TOKENIZER',
    f'{_foundation}/tokenizer/google/umt5-xxl/spiece.model'
    if _foundation else 'checkpoints/umt5-xxl/spiece.model')

_attention = dict(
    num_heads=24,
    attn_head_dim=128,
    num_layers=30,
    text_dim=4096,
    freq_dim=256,
    eps=1e-6)

inference_model = dict(
    type='HandsOnOpenWAM',
    vla_head=dict(
        proprio_dim=80,
        video_dit_config=dict(
            hidden_dim=3072,
            ffn_dim=14336,
            in_dim=48,
            out_dim=48,
            patch_size=(1, 2, 2),
            has_image_input=False,
            seperated_timestep=True,
            fuse_vae_embedding_in_latents=True,
            video_attention_mask_mode='first_frame_causal',
            **_attention),
        action_dit_config=dict(
            action_dim=80, hidden_dim=1024, ffn_dim=4096, **_attention)),
    action_horizon=32,
    num_video_frames=9,
    denoising_steps=10,
    scheduler_shift=5.0)
eval = dict(
    task_suite_name='handson',
    model_family='openwam_e2',
    num_trials_per_task=100,
    dataset=dict(type='HandsOnOpenWAMInputs', tokenizer_path=_tokenizer),
    denormalize_action=dict(type='DenormalizeHandsOnOpenWAM'))

themis = dict(
    transport=dict(
        image_keys=['front', 'wrist_left', 'wrist_right'],
        state_keys=['state'],
        unnorm_key='handson'),
    server=dict(
        ckpt_path=_weights + '/model.safetensors',
        norm_stats_path=_weights + '/norm_stats.json',
        runner=dict(type='FluxVLAServingRunner'),
        mixed_precision_dtype='bf16',
        evaluation_reporting=dict(enabled=True, report_kind='handson')))
