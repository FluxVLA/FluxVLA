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
"""PEAR Stage 1 RL: Qwen3.8-27B on LIBERO Goal/Spatial/Object (160k budget)."""

_base_ = './default.py'

stage = 'stage1_libero_gso'

rollout = dict(sessions_per_replica=64)

runner = dict(
    run_dir='work_dirs/pear_rl_stage1_libero',
    experiment_name='qwen3_8_27b_pear_stage1_libero',
)
