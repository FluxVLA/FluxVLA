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
"""Shared MIT PEAR Agentic RL post-training defaults for FluxVLA.

Matches ``mit-han-lab/pear``'s ``pear/configs/base.yaml``,
``pear/configs/training.yaml``, and ``pear/models/qwen3_5/config.yaml``:
critic-free GRPO with DAPO zero-variance group filtering, bypass-mode
REINFORCE with top-k score centering, VeOmni + Ulysses sequence parallelism,
and standalone async vLLM replicas with FP32 vision tower & Gated DeltaNet
``A_log`` weights.
"""

stage = 'base'

cluster = dict(
    pear_root=None,
    verl_python=None,
    ray_address='auto',
    trainer_nnodes=4,
    rollout_nnodes=4,
    sim_nnodes=0,
)

hardware = dict(
    gpu_arch='h100',
    gpus_per_node=None,
    tensor_model_parallel_size=None,
    ulysses_sequence_parallel_size=None,
    fsdp_size=None,
    lmcache_enable=None,
    lmcache_l1_size_gb=700,
    activation_offload=None,
    retain_attention=None,
    tq_node_resource=None,
)

model = dict(
    repo_id='Qwen/Qwen3.8-27B',
    revision='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0',
    path='checkpoints/Qwen3.8-27B',
    draft_model=None,
    family_config='qwen3_5=config',
    external_modules='pear.rollout.server,pear.models.qwen3_5.tool_parser',
    trust_remote_code=True,
    enable_thinking=True,
    use_liger=True,
)

data = dict(
    train_episodes=['pear/envs/libero/configs/libero_gso_all.json'],
    val_episodes=['pear/envs/libero/configs/libero_goal_val.json'],
    max_prompt_length=4096,
    max_response_length=160000,
    train_batch_size=128,
    min_image_resolution=(512, 512),
)

algorithm = dict(
    adv_estimator='grpo',
    length_penalty_coeff=None,
    use_kl_in_reward=False,
    filter_groups=dict(
        enable=True,
        metric='reward',
        max_num_gen_batches=0,
    ),
    rollout_correction=dict(
        bypass_mode=True,
        loss_type='reinforce',
        score_centering=True,
    ),
)

actor = dict(
    strategy='veomni',
    use_kl_loss=False,
    loss_agg_mode='token-mean',
    entropy_coeff=0.0,
    lr=1e-6,
    ppo_mini_batch_size=128,
    fp32_modules=['model.visual'],
    fp32_residual=True,
)

rollout = dict(
    hybrid_engine=False,
    n_samples_per_prompt=8,
    temperature=1.0,
    top_p=1.0,
    top_k=-1,
    topk_log_probs=32,
    sessions_per_replica=32,
    seqs_per_session=2,
    seqs_per_agent_worker=8,
    speculative_tokens=3,
    standalone_gpu_memory_utilization=0.85,
    fp32_modules=['visual', 'A_log'],
    tool_config_path='pear/envs/libero/configs/tool_config.yaml',
)

sim_env = dict(
    libero_config_path=None,
    libero_python=None,
    libero_mesa_dir=None,
    robodojo_apps_per_gpu=None,
    robodojo_response_budget=None,
)

runner = dict(
    type='PearRLTrainRunner',
    run_dir='work_dirs/pear_rl',
    experiment_name=None,
    total_training_steps=1000,
    total_epochs=100,
    save_freq=1,
    max_actor_ckpt_to_keep=2,
    resume_from_path=None,
    logger=['console', 'file', 'tensorboard'],
)
