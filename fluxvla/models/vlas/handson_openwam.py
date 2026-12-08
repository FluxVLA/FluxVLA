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
"""FluxVLA inference for the HandsOn OpenWAM-E2 70k checkpoint."""

import secrets

import torch
from accelerate import init_empty_weights

from fluxvla.engines import HEADS, VLAS
from ..heads.fastwam_head import FastWAMJointHead
from .fastwam_vla import FastWAMVLA


@HEADS.register_module()
class HandsOnOpenWAMHead(FastWAMJointHead):
    """Joint FastWAM experts with E2 mutual attention and masked denoising."""

    def _build_mot_attention_mask(self, video_seq_len, action_seq_len,
                                  video_tokens_per_frame, device):
        mask = super()._build_mot_attention_mask(video_seq_len, action_seq_len,
                                                 video_tokens_per_frame,
                                                 device)
        # Future video sees actions. The observed frame remains independent.
        mask[video_tokens_per_frame:video_seq_len, video_seq_len:] = True
        return mask

    @torch.no_grad()
    def predict_action(self, first_frame_latents, context, context_mask,
                       action_horizon, video_latent_shape, num_inference_steps,
                       *, proprio, active_mask, seed):
        """Denoise both streams and return the packed [B, T, D] actions."""
        if num_inference_steps <= 0:
            raise ValueError('num_inference_steps must be positive')
        context, context_mask = self._append_proprio_to_context(
            context, context_mask, proprio)
        batch = first_frame_latents.shape[0]
        device, dtype = first_frame_latents.device, first_frame_latents.dtype

        def noise(shape):
            # E2 starts each stream from the same request seed.
            generator = torch.Generator(device='cpu').manual_seed(seed)
            return torch.randn(
                shape, generator=generator, device='cpu',
                dtype=dtype).to(device)

        video = noise((batch, *video_latent_shape))
        action = noise((batch, action_horizon, self.action_expert.action_dim))
        inactive_noise = action[..., ~active_mask].clone()
        scheduler = self.video_inference_scheduler
        grid = torch.linspace(
            1.0,
            0.0,
            num_inference_steps + 1,
            device=device,
            dtype=torch.float32)
        # E2 scales padding by the original sigma. Recovering it from a
        # rounded timestep changes the next denoising input on CUDA.
        sigmas = scheduler._phi(grid, scheduler.shift).tolist()
        for sigma, next_sigma in zip(sigmas, sigmas[1:]):
            video[:, :, :1] = first_frame_latents
            time = first_frame_latents.new_full(
                (batch, ), sigma * scheduler.num_train_timesteps)
            video_flow, action_flow = self._predict_joint_noise(
                video, action, time, time, context, context_mask,
                self.video_expert.fuse_vae_embedding_in_latents)
            delta = next_sigma - sigma
            video = video + video_flow * delta
            action = action + action_flow * delta
            action[..., ~active_mask] = inactive_noise * next_sigma
        return action


@VLAS.register_module()
class HandsOnOpenWAM(FastWAMVLA):
    """Predict absolute camera-frame actions with the HandsOn E2 policy.

    Args:
        vla_head: Video and action expert configs and packed state width.
        action_horizon: Number of action targets per model prediction.
        num_video_frames: Number of video frames including the observation.
        denoising_steps: Number of synchronous Euler updates.
        scheduler_shift: Flow schedule shift for both diffusion streams.

    Reference: https://github.com/TsinghuaC3I/HandsOn
    Weights and evaluation recipe:
    https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fluxvla_wam_handson_70k
    """

    def __init__(self, vla_head, action_horizon, num_video_frames,
                 denoising_steps, scheduler_shift):
        head = dict(
            vla_head,
            type=HandsOnOpenWAMHead.__name__,
            video_scheduler=dict(infer_shift=scheduler_shift))
        proprio_dim = head.pop('proprio_dim')
        # Keep RoPE frequencies and VAE scales on CPU while the serving
        # runner materializes the parameters from the E2 checkpoint.
        with init_empty_weights(include_buffers=False):
            super().__init__(
                vla_head=head,
                proprio_dim=proprio_dim,
                action_horizon=action_horizon,
                frame_window_size=num_video_frames,
                num_inference_steps=denoising_steps,
                device='meta',
                torch_dtype=torch.bfloat16)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Materialize the E2 modules from the native FluxVLA checkpoint."""
        return super().load_state_dict(
            state_dict,
            strict=strict,
            assign=assign or next(self.parameters()).is_meta)

    @torch.inference_mode()
    def predict_action(self, image, lang_tokens, lang_masks, proprio,
                       active_mask, **kwargs):
        """Predict a normalized [1, action_horizon, 80] action chunk."""
        backbone = self.vlm_backbone
        dtype = next(backbone.vae.parameters()).dtype
        first_frame = backbone.encode_input_image_latents(image.to(dtype))
        context = backbone.encode_prompt_embeddings(
            lang_tokens, lang_masks, output_dtype=dtype)
        return self.vla_head.predict_action(
            first_frame,
            context,
            lang_masks,
            self.action_horizon,
            self._build_video_latent_shape(image, self.frame_window_size),
            self.num_inference_steps,
            proprio=proprio,
            active_mask=active_mask,
            # E2 draws fresh noise independently of simulator trial seeds.
            seed=secrets.randbits(63))
