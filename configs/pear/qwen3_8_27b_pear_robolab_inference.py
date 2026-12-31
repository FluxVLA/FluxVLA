"""Serve PEAR and evaluate DROID RoboLab through FluxThemis.

Token rollout uses PEAR_TOKENIZER_PATH, PEAR_RAY_ADDRESS,
PEAR_RAY_NAMESPACE and PEAR_ROLLOUT_ACTOR. Only the optional chat path
(use_official_rollout=False) uses PEAR_MODEL and PEAR_BASE_URL.
Set PEAR_RESPONSE_BUDGET and PEAR_MAX_MODEL_LEN on both rollout and client.
"""

_environ = __import__('os').environ
_budget = int(_environ.get('PEAR_RESPONSE_BUDGET') or 256000)

inference_model = dict(
    type='PearVLA',
    embodiment='robolab',
    model=_environ.get('PEAR_MODEL') or 'qwen3_8_27b',
    base_url=_environ.get('PEAR_BASE_URL') or 'http://127.0.0.1:8000/v1',
    reasoning_effort=None,
    use_official_rollout=True,
    tokenizer_path=_environ.get('PEAR_TOKENIZER_PATH'),
    ray_address=_environ.get('PEAR_RAY_ADDRESS'),
    ray_namespace=_environ.get('PEAR_RAY_NAMESPACE'),
    rollout_actor=_environ.get('PEAR_ROLLOUT_ACTOR'),
    max_prompt_tokens=4096,
    response_budget=_budget,
    max_model_len=int(_environ.get('PEAR_MAX_MODEL_LEN') or 260096),
    max_llm_calls=_budget,
    max_active_sessions=64,
    request_timeout=1200.0,
    action_parse_retries=0,
    temperature=1.0,
    top_p=0.95,
    top_k=-1,
    image_format='PNG',
    use_image_uuid_cache=False,
    use_cache_salt=False,
    camera_names=['over_shoulder', 'wrist'],
)

del _environ, _budget

eval = dict(
    report_kind='robolab',
    count_control_failures=True,
    task_suite_name='robolab',
    model_family='qwen3.8-27b-pear',
    action_order='fluxvla',
    dataset=dict(
        type='PearRoboLabDataset',
        img_keys=['over_shoulder_left_camera', 'wrist_cam'],
        camera_names=['over_shoulder', 'wrist'],
        resize_size=[360, 640],
    ),
)

themis = dict(
    transport=dict(
        image_keys=['over_shoulder_left_camera', 'wrist_cam'],
        state_keys=['states'],
        unnorm_key='robolab_pear',
        request_timeout_s=1500,
    ),
    evaluation=dict(
        base_seed=0,
        environment=dict(
            type='RoboLabEnvironment',
            task_name='all',
            num_envs=1,
            simulator_seed=0,
            control_mode='abs_ik',
            reuse_task_environment=False,
            control_backend=(
                'fluxthemis.environments.sim.pear.PearRoboLabController'),
        ),
        episodes_per_task=1,
        execute_horizon=1,
        max_episode_steps=4500,
        evaluator=dict(type='SuccessRateEvaluator'),
        policy_client=dict(
            type='FluxVLAPolicyClient', accept_policy_stop=True),
        reporter=dict(type='FluxVLAEvaluationReporter'),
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
            result_output_dir='work_dirs/qwen3_8_27b_pear_robolab',
        ),
    ),
)
