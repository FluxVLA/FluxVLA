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
"""Checkpoint-free MIT PEAR (Qwen3.8-27B-PEAR) evaluation on LIBERO.

Serve a PEAR checkpoint with MTP speculative decoding
(``SPECULATIVE_TOKENS=3``) and FluxVLA's custom fused Triton kernels first::

    python scripts/pear_vllm_serve.py \\
        --model mit-han-lab/Qwen3.8-27B-PEAR \\
        --served-model-name qwen3_8_27b \\
        --tensor-parallel-size 2 \\
        --speculative-tokens 3 \\
        --port 8000

Override ``PEAR_BASE_URL``, ``PEAR_MODEL``, ``PEAR_MAX_OUTPUT_TOKENS``, or
``PEAR_API_KEY`` via environment variables or
``--cfg-options inference_model.base_url=...``.
"""

_environ = __import__('os').environ

_PEAR_BASE_URL = _environ.get('PEAR_BASE_URL') or 'http://127.0.0.1:8000/v1'
_PEAR_MODEL = _environ.get('PEAR_MODEL') or 'qwen3_8_27b'
_PEAR_API_KEY_ENV = _environ.get('PEAR_API_KEY_ENV') or 'PEAR_API_KEY'
_PEAR_RAW_MAX_OUT = (_environ.get('PEAR_MAX_OUTPUT_TOKENS') or '').strip()
_PEAR_MAX_OUTPUT_TOKENS = (
    int(_PEAR_RAW_MAX_OUT) if _PEAR_RAW_MAX_OUT else None)
_PEAR_RAW_BUDGET = (_environ.get('PEAR_RESPONSE_BUDGET') or '').strip()
_PEAR_RESPONSE_BUDGET = (int(_PEAR_RAW_BUDGET) if _PEAR_RAW_BUDGET else 65536)

inference_model = dict(
    type='PearVLA',
    embodiment='libero',
    model=_PEAR_MODEL,
    base_url=_PEAR_BASE_URL,
    api_key_env=_PEAR_API_KEY_ENV,
    require_api_key=False,
    reasoning_effort='xhigh',
    enable_thinking=True,
    preserve_thinking=True,
    assistant_reasoning_field='reasoning',
    # Matches official PearAgentLoop + Qwen3.8-27B-PEAR recommended 65,536
    # episode token budget: no single turn is capped at 8,192
    # (max_output_tokens=None), while each episode shares a 65,536-token
    # response_budget so deep <think> chains complete without truncation and
    # rare cyclic loops terminate cleanly at the episode budget.
    temperature=1.0,
    top_p=0.95,
    top_k=-1,
    repetition_penalty=1.0,
    max_output_tokens=_PEAR_MAX_OUTPUT_TOKENS,
    response_budget=_PEAR_RESPONSE_BUDGET,
    request_timeout=1200.0,
    max_retries=3,
    retry_backoff=1.5,
    action_parse_retries=2,
    jpeg_quality=90,
    image_horizon=None,
    use_image_uuid_cache=True,
    use_cache_salt=False,
    max_llm_calls=60,
    mirror_instruction_sides=True,
    camera_names=['agentview', 'wrist'],
    action_horizon=1,
    # Save per-episode <think> CoT JSON/Markdown, success_videos/ links, and
    # interactive <run_dir>/pear_eval_viewer.html alongside rollout .mp4 files.
    save_cot_traces=True,
    cot_subdir='cot_traces',
    link_success_videos=True,
)

del (_environ, _PEAR_BASE_URL, _PEAR_MODEL, _PEAR_API_KEY_ENV,
     _PEAR_RAW_MAX_OUT, _PEAR_MAX_OUTPUT_TOKENS, _PEAR_RAW_BUDGET,
     _PEAR_RESPONSE_BUDGET)

eval = dict(
    type='LiberoEvalRunner',
    task_suite_name='libero_object',
    task_ids=None,
    model_family='qwen3.8-27b-pear',
    # Closed-loop 20 Hz execution: step PearLiberoMotionController every frame
    # and query vLLM only when the active relative motion finishes or stalls.
    eval_chunk_size=1,
    resize_size=512,
    num_trials_per_task=50,
    num_steps_wait=10,
    max_steps=280,
    seed=7,
    norm_stats_path=None,
    requires_dataset_stats=False,
    dataset=dict(
        type='PearLiberoDataset',
        img_keys=['agentview_image', 'robot0_eye_in_hand_image'],
        camera_names=['agentview', 'wrist'],
        resize_size=512,
    ),
    denormalize_action=dict(type='IdentityLiberoAction', action_dim=7),
    model_build_device='cpu',
    enable_mixed_precision_training=False,
    preprocess_every_step=True,
    save_rollout_videos=True,
    save_failed_rollout_videos=False,
    save_multi_view_rollout_videos=True,
    output_dir='work_dirs/qwen3_8_27b_pear_libero_object',
)
