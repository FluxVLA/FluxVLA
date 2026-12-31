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
"""Optional PEAR length-penalized GRPO after Stage 3.

Resumes from a Stage 3 checkpoint with ``grpo_length_penalty``.
Successes receive ``1 + 5000 / generated_tokens``. Center each group's
rewards without dividing by the group standard deviation.
"""

_base_ = './stage3_libero_robodojo.py'

stage = 'stage4_length_penalty_fast'

model = dict(
    path='checkpoints/Qwen3.8-27B',
    draft_model='checkpoints/Qwen3.8-27B',
)

algorithm = dict(
    adv_estimator='grpo_length_penalty',
    length_penalty_coeff=5000.0,
)

runner = dict(
    run_dir='work_dirs/pear_rl_stage4_fast',
    experiment_name='qwen3_8_27b_pear_stage4_fast',
    resume_from_path=(
        'work_dirs/pear_rl_stage3_libero_robodojo/ckpt/global_step_100'),
)
