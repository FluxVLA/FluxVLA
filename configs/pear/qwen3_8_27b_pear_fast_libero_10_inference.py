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
"""Length-penalized Qwen3.8-27B-PEAR-Fast evaluation on LIBERO-10."""

_base_ = './qwen3_8_27b_pear_libero_10_inference.py'

_environ = __import__('os').environ
_PEAR_FAST_MODEL = _environ.get('PEAR_MODEL') or 'qwen3_8_27b_fast'
_PEAR_RAW_MAX_OUT = (_environ.get('PEAR_MAX_OUTPUT_TOKENS') or '').strip()
_PEAR_MAX_OUTPUT_TOKENS = (
    int(_PEAR_RAW_MAX_OUT) if _PEAR_RAW_MAX_OUT else None)

inference_model = dict(
    model=_PEAR_FAST_MODEL,
    max_output_tokens=_PEAR_MAX_OUTPUT_TOKENS,
)

del _environ, _PEAR_FAST_MODEL, _PEAR_RAW_MAX_OUT, _PEAR_MAX_OUTPUT_TOKENS

eval = dict(
    model_family='qwen3.8-27b-pear-fast',
    output_dir='work_dirs/qwen3_8_27b_pear_fast_libero_10',
)
