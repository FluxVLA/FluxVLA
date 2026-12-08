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
"""Checkpoint-free MIT PEAR remote ZMQ serving & evaluation on RoboDojo ARX-X5.

Launch the FluxVLA ZMQ server (no local ``--ckpt-path`` needed) against a
running PEAR vLLM endpoint::

    PEAR_BASE_URL=http://127.0.0.1:8000/v1 \\
    PEAR_MODEL=qwen3_8_27b \\
    python scripts/distributed_zmq_server.py \\
        --config configs/pear/qwen3_8_27b_pear_robodojo_inference.py

Then run FluxThemis's RoboDojo evaluation pointing at this config. Each ZMQ
``predict_action`` turn plans a bimanual ARX-X5 16D EE trajectory chunk
(SLERP + 15-step hold, capped at 100 steps) while preserving multi-turn
episode context per ``episode_id``.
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

_ROBODOJO_GENERALIZATION_BASE_TASKS = (
    'stack_bowls',
    'push_T',
    'pack_objects_into_box',
    'fold_clothes',
    'hang_mugs',
    'sweep_blocks',
    'pour_liquid_into_cup',
    'make_toast',
    'arrange_largest_number',
    'sort_nesting_dolls_by_size',
    'store_laptop_and_headphones',
    'stack_blocks',
)
_ROBODOJO_EPISODE_OVERRIDES = {
    task_name: 25
    for base_task in _ROBODOJO_GENERALIZATION_BASE_TASKS
    for task_name in (base_task, f'{base_task}_random')
}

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
    action_parse_retries=2,
    jpeg_quality=90,
    image_horizon=None,
    use_image_uuid_cache=False,
    use_cache_salt=False,
    max_llm_calls=80,
    max_active_sessions=64,
    camera_names=['head', 'left_wrist', 'right_wrist'],
    settle_steps=15,
    max_chunk_steps=100,
    action_mode='ee',
)

del (_environ, _PEAR_BASE_URL, _PEAR_MODEL, _PEAR_API_KEY_ENV,
     _PEAR_RAW_MAX_OUT, _PEAR_MAX_OUTPUT_TOKENS, _PEAR_RAW_BUDGET,
     _PEAR_RESPONSE_BUDGET, _PEAR_RAW_MAX_MODEL_LEN, _PEAR_MAX_MODEL_LEN)

eval = dict(
    report_kind='robodojo',
    task_suite_name='robodojo',
    model_family='qwen3.8-27b-pear',
    action_order='fluxvla',
    num_trials_per_task=50,
    num_trials_per_task_overrides=_ROBODOJO_EPISODE_OVERRIDES,
    dataset=dict(
        type='PearRobodojoDataset',
        img_keys=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
        camera_names=['head', 'left_wrist', 'right_wrist'],
        resize_size=(480, 640),
    ),
)

themis = dict(
    transport=dict(
        image_keys=['cam_high', 'cam_left_wrist', 'cam_right_wrist'],
        state_keys=[
            'states',
            'left_ee_pose',
            'right_ee_pose',
            'left_gripper_qpos',
            'right_gripper_qpos',
        ],
        unnorm_key='robodojo_arx_x5_pear_ee',
    ),
    evaluation=dict(
        environment=dict(
            type='RoboDojoEnvironment',
            task_name='all',
            env_cfg_type='arx_x5',
            device_id=1,
            action_mode='ee',
            headless=True,
            save_videos=False,
        ),
        policy_client=dict(type='FluxVLAPolicyClient'),
        reporter=dict(type='FluxVLAEvaluationReporter'),
        evaluator=dict(type='SuccessRateEvaluator'),
        base_seed=0,
        episodes_per_task=50,
        episodes_per_task_overrides=_ROBODOJO_EPISODE_OVERRIDES,
        max_episode_steps=2000,
        execute_horizon=100,
        stop_on_success=True,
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
            result_output_dir='work_dirs/qwen3_8_27b_pear_robodojo',
        ),
    ),
)

del _ROBODOJO_GENERALIZATION_BASE_TASKS, _ROBODOJO_EPISODE_OVERRIDES
