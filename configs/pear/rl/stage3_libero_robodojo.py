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
"""PEAR Stage 3 RL: joint LIBERO + RoboDojo bimanual ARX-X5 post-training.

Repeats RoboDojo ``pickup_align_all.json`` (328 layouts) 6x alongside
``libero_all.json`` (2000 episodes) for ~1:1 sampling before DAPO filtering,
producing ``mit-han-lab/Qwen3.8-27B-PEAR``.
"""

_base_ = './default.py'

stage = 'stage3_libero_robodojo'

cluster = dict(
    trainer_nnodes=4,
    rollout_nnodes=4,
    sim_nnodes=2,
)

model = dict(
    path='work_dirs/pear_rl_stage2_exported_hf',
    draft_model='checkpoints/Qwen3.8-27B',
)

data = dict(
    train_episodes=[
        dict(path='pear/envs/libero/configs/libero_all.json', repeat=1),
        dict(
            path='pear/envs/robodojo/configs/pickup_align_all.json', repeat=6),
    ],
    val_episodes=[
        'pear/envs/libero/configs/libero_goal_val.json',
        'pear/envs/robodojo/configs/official_smoke.json',
    ],
    max_prompt_length=4096,
    max_response_length=256000,
    train_batch_size=128,
)

rollout = dict(
    sessions_per_replica=32,
    tool_config_path=('examples/models/qwen3_8_27b_pear/train/'
                      'libero_robodojo_tool_config.yaml'),
)

sim_env = dict(
    robodojo_apps_per_gpu=8,
    robodojo_response_budget=160000,
)

runner = dict(
    run_dir='work_dirs/pear_rl_stage3_libero_robodojo',
    experiment_name='qwen3_8_27b_pear_stage3_libero_robodojo',
)
