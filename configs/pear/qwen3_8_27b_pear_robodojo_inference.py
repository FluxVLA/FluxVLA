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
"""FluxVLA model service for FluxThemis configs/pear/pickup_align.py.

Each prediction returns one PEAR action in native schema order. FluxThemis
executes it in the simulator and supplies the next observation.
"""

_environ = __import__('os').environ

_PEAR_BASE_URL = _environ.get('PEAR_BASE_URL') or 'http://127.0.0.1:8000/v1'
_PEAR_MODEL = _environ.get('PEAR_MODEL') or 'qwen3_8_27b'
_PEAR_API_KEY_ENV = _environ.get('PEAR_API_KEY_ENV') or 'PEAR_API_KEY'
_PEAR_RAW_MAX_OUT = (_environ.get('PEAR_MAX_OUTPUT_TOKENS') or '').strip()
_PEAR_MAX_OUTPUT_TOKENS = (
    int(_PEAR_RAW_MAX_OUT) if _PEAR_RAW_MAX_OUT else None)
_PEAR_RAW_BUDGET = (_environ.get('PEAR_RESPONSE_BUDGET') or '').strip()
_PEAR_RESPONSE_BUDGET = (int(_PEAR_RAW_BUDGET) if _PEAR_RAW_BUDGET else 256000)
_PEAR_RAW_MAX_MODEL_LEN = (_environ.get('PEAR_MAX_MODEL_LEN') or '').strip()
_PEAR_MAX_MODEL_LEN = (
    int(_PEAR_RAW_MAX_MODEL_LEN) if _PEAR_RAW_MAX_MODEL_LEN else 260096)

inference_model = dict(
    type='PearVLA',
    embodiment='robodojo',
    model=_PEAR_MODEL,
    base_url=_PEAR_BASE_URL,
    api_key_env=_PEAR_API_KEY_ENV,
    require_api_key=False,
    reasoning_effort='xhigh',
    enable_thinking=True,
    preserve_thinking=True,
    assistant_reasoning_field='reasoning',
    temperature=1.0,
    top_p=0.95,
    top_k=-1,
    repetition_penalty=1.0,
    max_output_tokens=_PEAR_MAX_OUTPUT_TOKENS,
    response_budget=_PEAR_RESPONSE_BUDGET,
    max_model_len=_PEAR_MAX_MODEL_LEN,
    request_timeout=1200.0,
    max_retries=3,
    retry_backoff=1.5,
    action_parse_retries=0,
    image_format='PNG',
    image_horizon=None,
    use_image_uuid_cache=False,
    use_cache_salt=False,
    # Each valid JSON action consumes at least one response token.
    max_llm_calls=_PEAR_RESPONSE_BUDGET,
    max_active_sessions=64,
    camera_names=['head', 'left_wrist', 'right_wrist'],
    action_mode='pear',
)

del (_environ, _PEAR_BASE_URL, _PEAR_MODEL, _PEAR_API_KEY_ENV,
     _PEAR_RAW_MAX_OUT, _PEAR_MAX_OUTPUT_TOKENS, _PEAR_RAW_BUDGET,
     _PEAR_RESPONSE_BUDGET, _PEAR_RAW_MAX_MODEL_LEN, _PEAR_MAX_MODEL_LEN)

eval = dict(
    report_kind='pear',
    task_suite_name='pickup_align_all',
    model_family='qwen3.8-27b-pear',
    action_order='fluxvla',
    dataset=dict(
        type='PearRobodojoDataset',
        img_keys=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
        camera_names=['head', 'left_wrist', 'right_wrist'],
        resize_size=None,
    ),
)

themis = dict(
    transport=dict(
        image_keys=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
        state_keys=['pear_state'],
        unnorm_key='pear_pickup_align',
    ),
    server=dict(
        runner=dict(type='FluxVLAServingRunner'),
        device='cpu',
        checkpoint_required=False,
        model_outputs_environment_actions=True,
        preserve_episode_history=True,
        sticky_episodes=True,
        enable_mixed_precision=False,
        mixed_precision_dtype='fp32',
        keep_params_fp32=True,
        evaluation_reporting=dict(
            enabled=True,
            result_output_dir='work_dirs/qwen3_8_27b_pear_pickup_align',
        ),
    ),
)
