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
"""PEAR Stage 2 RL: all 4 LIBERO suites incl. LIBERO-10 (256k budget).

Starts from an exported HuggingFace directory of Stage 1 and produces the
``Qwen3.8-27B-PEAR-LIBERO_only`` policy.
"""

_base_ = './default.py'

stage = 'stage2_libero_all'

model = dict(
    path='work_dirs/pear_rl_stage1_exported_hf',
    # Exported stage checkpoints omit the frozen MTP head; keep base weights
    # as the speculative draft model.
    draft_model='checkpoints/Qwen3.8-27B',
)

data = dict(
    train_episodes=['pear/envs/libero/configs/libero_all.json'],
    val_episodes=['pear/envs/libero/configs/libero_goal_val.json'],
    max_prompt_length=4096,
    max_response_length=256000,
    train_batch_size=128,
)

rollout = dict(
    sessions_per_replica=32,
    tool_config_path='pear/envs/libero/configs/tool_config.yaml',
)

runner = dict(
    run_dir='work_dirs/pear_rl_stage2_libero',
    experiment_name='qwen3_8_27b_pear_stage2_libero',
)
