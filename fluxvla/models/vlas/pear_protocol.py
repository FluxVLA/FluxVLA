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
# Origin: Modified from mit-han-lab/pear
# Upstream-Ref: 88675f7f3bea834d474fe33d41bb294b1798a1bc
# SPDX-License-Identifier: Apache-2.0
# See fluxvla/models/third_party_models/pear/ for the LICENSE and NOTICE.
"""PEAR JsonBlockProtocol, prompt templates, and multi-turn conversation state.

Adapted from MIT Han Lab's PEAR (``mit-han-lab/pear``, Apache-2.0):
- ``pear/agent_loop/protocol.py``
- ``pear/envs/system_prompt.md``
- ``pear/envs/libero/environment_prompt.md``
- ``pear/envs/robodojo/environment_prompt.md``
- ``pear/envs/tool.py``
"""

from __future__ import annotations
import base64
import io
import json
import re
import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

DEFAULT_PEAR_SYSTEM_PROMPT_TEMPLATE = (
    'You are controlling a robot. Each turn you see the robot\'s current '
    'state and its camera images, and you respond with the next action.\n\n'
    '## OBSERVATION\n\n'
    'The robot is made of named parts, and each part has named quantities you '
    'can set. Every turn begins with the current value of every such '
    'quantity, grouped by part, followed by the camera images:\n\n'
    '{"<part>": {"<quantity>": <value>, ...}, ...}\n\n'
    'Lengths are in centimeters and angles in radians; any other quantity is '
    'a plain number. Nothing beyond these names is given about what each '
    'quantity corresponds to.\n\n'
    '## ACTION\n\n'
    'The action changes the listed quantities by these amounts:\n\n'
    '{"<part>": {"<quantity>": <change>, ...}, ...}\n\n'
    'Write the change of every quantity; 0 leaves a quantity as it is.\n\n'
    '## EXECUTION\n\n'
    'The action ends once every target is reached and the robot is at rest. '
    'If something keeps a target from being reached, the robot stops there '
    'and the action ends. Either way, you then receive the next '
    'observation.\n\n'
    '## RESPONSE FORMAT\n\n'
    'End your response with exactly one fenced json block containing the '
    'action, and nothing after it:\n\n'
    '```json\n'
    '<action>\n'
    '```\n\n'
    '{environment}## TASK\n\n'
    '{instruction}\n')

DEFAULT_PEAR_LIBERO_ENV_PROMPT = (
    '- agentview: a fixed camera; the robot\'s base is at the top of its '
    'image, +x points toward the bottom of the image and +y toward its '
    'left.\n'
    '- wrist: a camera on the gripper; with the gripper pointing straight '
    'down at yaw 0, +x points toward the top of its image and +y toward its '
    'right.\n'
    '- the episode ends by itself as soon as the task is done: while '
    'observations keep coming, the task is not done yet.')

DEFAULT_PEAR_ROBODOJO_ENV_PROMPT = (
    'Robot and frame:\n'
    '- left_arm and right_arm share one frame. The origin is midway between '
    'the two arms\' bases, at the height they are mounted at; +x points '
    'forward, +y to the robot\'s left, +z up.\n'
    '- left_arm works on the +y side, right_arm on the -y side.\n\n'
    'Gripper orientation:\n'
    '- Both grippers start pointing forward (roll -1.57, pitch 0, '
    'yaw 1.57).\n'
    '- To grasp from above, first turn the gripper to point down: from the '
    'start, a roll change of +1.57 points it straight down.\n'
    '- Pointing down, yaw turns the gripper about the vertical: at yaw 1.57 '
    'its fingers sit on its left and right and pinch along y; at yaw 0 they '
    'sit in front and behind and pinch along x.\n\n'
    'Cameras:\n'
    '- head: fixed above the robot, looking forward and down. Up in the image '
    'is +x (farther from the robot), left is +y.\n'
    '- left_wrist, right_wrist: one on each gripper, looking along its '
    'fingers, which show at the left and right edges of the image. With the '
    'gripper pointing straight down at yaw 1.57, up in the image is +x and '
    'left is +y.\n\n'
    'Ending:\n'
    '- The episode ends by itself as soon as the task is done: while '
    'observations keep coming, the task is not done yet.\n'
    '- Unless the task is to end up holding something, it is done only once '
    'both arms are back near the values they started with.\n\n'
    'Answer format:\n'
    '- Every action lists all four parts with every quantity; write 0 for '
    'whatever should not change. For example, this action only lowers the '
    'right gripper by 5 and closes it:\n'
    '```json\n'
    '{"left_arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, '
    '"right_arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, '
    '"left_gripper": {"width": 0}, "right_gripper": {"width": -1}}\n'
    '```')

PEAR_TURN_REMINDER = (
    'The current camera frames follow. End your response with one json block '
    'containing the next action.')

PEAR_SINGLE_CAMERA_REMINDER = (
    'The current camera frame follows. End your response with one json block '
    'containing the next action.')

JSON_BLOCK_PATTERN = re.compile(r'```json\s*(\{.*?\})\s*```', re.DOTALL)
THINK_TAG_PATTERN = re.compile(r'^\s*<think>(.*?)</think>\s*', re.DOTALL)
MIRRORED_SIDE_BY_SIDE = {'left': 'right', 'right': 'left'}


class InvalidPearActionError(ValueError):
    """Raised when a model response violates PEAR's JsonBlockProtocol."""


_VLLM_MAX_CTX_RE = re.compile(
    r'(?:maximum context length is|max_model_len[=:\s]+)\s*(\d+)',
    re.IGNORECASE,
)
_VLLM_INPUT_TOK_RE = re.compile(
    r'(?:contains(?:\s+at\s+least)?\s+(\d+)\s+input\s+tokens'
    r'|(\d+)\s+input\s+tokens'
    r'|prompt\s+is\s+(\d+)\s+tokens)',
    re.IGNORECASE,
)


def parse_vllm_context_length_error(
        error_text: str) -> Optional[tuple[int, int]]:
    """Extract ``(max_context_len, input_tokens)`` from a vLLM 400 error."""
    if not error_text:
        return None
    ctx_match = _VLLM_MAX_CTX_RE.search(error_text)
    inp_match = _VLLM_INPUT_TOK_RE.search(error_text)
    if ctx_match is None or inp_match is None:
        return None
    max_ctx = int(ctx_match.group(1))
    in_tok = next(int(g) for g in inp_match.groups() if g is not None)
    if max_ctx <= 0 or in_tok < 0:
        return None
    return max_ctx, in_tok


def swap_libero_left_right(instruction: str) -> str:
    """Mirror 'left' and 'right' words for 180-degree rotated LIBERO frames."""
    return re.sub(
        r'\b(left|right)\b',
        lambda match: MIRRORED_SIDE_BY_SIDE[match.group(1)],
        str(instruction),
    )


def render_pear_system_prompt(
    instruction: str,
    environment_prompt: Optional[str] = None,
    template: str = DEFAULT_PEAR_SYSTEM_PROMPT_TEMPLATE,
) -> str:
    """Render PEAR's system prompt without str.format brace collisions."""
    env_text = (environment_prompt or '').strip()
    section = f'## ENVIRONMENT\n\n{env_text}\n\n' if env_text else ''
    return (template.replace('{environment}',
                             section).replace('{instruction}',
                                              str(instruction)))


def round_pear_state(
    values_by_part: Mapping[str, Mapping[str, float]],
    decimals_by_quantity: Mapping[str, int],
) -> Dict[str, Dict[str, float]]:
    """Round state quantities for JSON display while avoiding ``-0.0``."""
    rounded: Dict[str, Dict[str, float]] = {}
    for part, quantities in values_by_part.items():
        rounded[part] = {
            name: round(float(val), int(decimals_by_quantity[name])) + 0.0
            for name, val in quantities.items()
        }
    return rounded


def format_pear_turn_text(
    state: Mapping[str, Mapping[str, float]],
    num_cameras: int = 2,
    feedback: Optional[str] = None,
) -> str:
    """Build PEAR's user turn text block."""
    reminder = (
        PEAR_SINGLE_CAMERA_REMINDER
        if num_cameras == 1 else PEAR_TURN_REMINDER)
    text = f'{json.dumps(state)}\n\n{reminder}'
    if feedback:
        text += f'\n\nPrevious execution: {feedback}'
    return text


def validate_pear_action(
    action: Any,
    schema: Mapping[str, Tuple[str, ...]],
) -> Dict[str, Dict[str, float]]:
    """Validate a parsed JSON object against an embodiment's part schema."""
    if not isinstance(action, Mapping) or set(action) != set(schema):
        expected_parts = ', '.join(schema)
        raise InvalidPearActionError(
            f'the json block must map exactly the parts {expected_parts} '
            'to their quantities')

    validated: Dict[str, Dict[str, float]] = {}
    for part, expected_keys in schema.items():
        quantities = action[part]
        if (not isinstance(quantities, Mapping)
                or set(quantities) != set(expected_keys)):
            expected = ', '.join(expected_keys)
            raise InvalidPearActionError(
                f'{part!r} must give exactly its quantities {expected}')
        validated_part: Dict[str, float] = {}
        for name in expected_keys:
            value = quantities[name]
            if (type(value) not in (int, float)
                    or not abs(value) <= sys.float_info.max):
                raise InvalidPearActionError(
                    f'{part}.{name} must be a finite number')
            validated_part[name] = float(value)
        validated[part] = validated_part
    return validated


def split_reasoning_and_answer(message: Mapping[str, Any]) -> Tuple[str, str]:
    """Extract ``(reasoning, answer)`` from vLLM or raw ``<think>`` output."""
    raw_content = message.get('content')
    if isinstance(raw_content, list):
        pieces: List[str] = []
        reasoning_pieces: List[str] = []
        for item in raw_content:
            if not isinstance(item, Mapping):
                continue
            item_type = item.get('type')
            if item_type in ('reasoning', 'thinking'):
                text = item.get('text') or item.get('reasoning') or ''
                if text:
                    reasoning_pieces.append(str(text))
            elif item.get('text'):
                pieces.append(str(item['text']))
        content = ''.join(pieces)
        list_reasoning = ''.join(reasoning_pieces)
    else:
        content = '' if raw_content is None else str(raw_content)
        list_reasoning = ''

    explicit_reasoning = (
        message.get('reasoning') or message.get('reasoning_content')
        or list_reasoning or '')
    explicit_reasoning = str(explicit_reasoning)

    if explicit_reasoning:
        return explicit_reasoning, content

    think_match = THINK_TAG_PATTERN.match(content)
    if think_match is not None:
        reasoning = think_match.group(1)
        answer = content[think_match.end():]
        return reasoning, answer

    if '</think>' in content:
        reasoning, answer = content.split('</think>', 1)
        reasoning = re.sub(r'^\s*<think>', '', reasoning)
        return reasoning, answer.lstrip()

    return '', content


def parse_pear_response(
    response: Mapping[str, Any],
    schema: Mapping[str, Tuple[str, ...]],
) -> Tuple[Dict[str, Dict[str, float]], str, str]:
    """Parse a vLLM Chat Completions response into ``(action, answer, think)``.

    Verifies that the assistant response finishes with a single trailing
    ````json ... ```` fenced object matching ``schema`` and nothing after it.
    """
    choices = response.get('choices')
    if not isinstance(choices, Sequence) or len(choices) == 0:
        raise InvalidPearActionError(
            f'Chat completion response contains no choices: {response!r}')
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise InvalidPearActionError(
            f'Invalid choice entry in completion response: {choice!r}')
    finish_reason = choice.get('finish_reason')
    if finish_reason == 'length':
        raise InvalidPearActionError(
            'vLLM generation hit max_tokens / context length before '
            'completing the JSON action block.')
    message = choice.get('message')
    if not isinstance(message, Mapping):
        raise InvalidPearActionError(
            f'Choice is missing assistant message mapping: {choice!r}')

    reasoning, answer = split_reasoning_and_answer(message)
    matches = list(JSON_BLOCK_PATTERN.finditer(answer))
    if not matches:
        raise InvalidPearActionError(
            f'Model response did not contain a ```json ... ``` block: '
            f'{answer!r}')
    last_match = matches[-1]
    trailing = answer[last_match.end():].strip()
    if trailing:
        raise InvalidPearActionError(
            f'Unexpected trailing text after JSON action block: {trailing!r}')
    if len(matches) > 1:
        raise InvalidPearActionError(
            'Expected exactly one fenced ```json ... ``` block in the answer, '
            f'found {len(matches)}.')

    raw_json = last_match.group(1)
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InvalidPearActionError(
            f'Invalid JSON inside action block: {exc}') from exc

    validated = validate_pear_action(parsed, schema)
    return validated, answer, reasoning


def encode_pear_image_data_url(
    image: Any,
    *,
    image_format: str = 'JPEG',
    jpeg_quality: int = 90,
) -> str:
    """Encode a PEAR camera frame for the chat endpoint."""
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
    else:
        array = np.asarray(image)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        max_val = float(np.max(array)) if array.size else 0.0
        if max_val <= 1.0:
            array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            array = np.clip(array, 0.0, 255.0).astype(np.uint8)
    pil_image = Image.fromarray(np.ascontiguousarray(array), mode='RGB')
    buffer = io.BytesIO()
    options = {'quality': int(jpeg_quality)} if image_format == 'JPEG' else {}
    pil_image.save(buffer, format=image_format, **options)
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'data:image/{image_format.lower()};base64,{encoded}'


def encode_pear_jpeg_data_url(image: Any, *, jpeg_quality: int = 90) -> str:
    return encode_pear_image_data_url(image, jpeg_quality=jpeg_quality)


@dataclass
class PearTurnFrame:
    """Encoded camera frame for one turn in a PEAR episode."""

    camera_name: str
    data_url: str
    frame_uuid: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class PearUserTurn:
    """User observation turn stored in a PEAR episode session."""

    text: str
    frames: Tuple[PearTurnFrame, ...]


@dataclass
class PearAssistantTurn:
    """Assistant reasoning + JSON action turn stored in a PEAR session."""

    content: str
    reasoning: str = ''


class PearEpisodeSession:
    """Multi-turn conversation state for one robot episode."""

    def __init__(
        self,
        system_prompt: str,
        *,
        episode_id: Optional[str] = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.episode_id = episode_id or uuid.uuid4().hex
        self.cache_salt = f'pear-{self.episode_id}-{uuid.uuid4().hex[:8]}'
        self.turns: List[Tuple[PearUserTurn, PearAssistantTurn]] = []
        self.used_input_tokens: int = 0
        self.used_output_tokens: int = 0
        self.committed_output_tokens: int = 0
        self.initial_prompt_tokens: Optional[int] = None
        self.last_completed_prompt_tokens: int = 0
        self.last_completed_output_tokens: int = 0
        self.max_user_turn_tokens: int = 0
        self.pending_prompt_tokens: Optional[int] = None

    def record_attempt_usage(
        self,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
    ) -> None:
        """Record token usage from one Chat Completions response attempt."""
        in_tok = max(0, int(prompt_tokens or 0))
        out_tok = max(0, int(completion_tokens or 0))
        self.used_input_tokens += in_tok
        self.used_output_tokens += out_tok
        if in_tok > 0:
            self.pending_prompt_tokens = in_tok
            if self.initial_prompt_tokens is None and not self.turns:
                self.initial_prompt_tokens = in_tok
            elif self.turns:
                prev_total = (
                    self.last_completed_prompt_tokens +
                    self.last_completed_output_tokens)
                if prev_total > 0:
                    delta_user = in_tok - prev_total
                    if delta_user > 0:
                        self.max_user_turn_tokens = max(
                            self.max_user_turn_tokens, delta_user)

    def compute_turn_max_tokens(
        self,
        *,
        response_budget: Optional[int],
        max_output_tokens: Optional[int] = None,
        max_model_len: Optional[int] = None,
        safety_margin: int = 128,
    ) -> Tuple[Optional[int], str]:
        """Compute ``(max_tokens, limit_reason)`` matching ``PearAgentLoop``.

        In upstream ``PearAgentLoop``, ``response_mask`` spans every token
        appended after Turn 1's initial prompt — both generated assistant
        tokens and subsequent multi-turn user observation/image tokens — so
        ``prompt_tokens + max_tokens`` stays within ``max_model_len`` across
        long multi-turn episodes.
        """
        if (response_budget is None and max_output_tokens is None
                and max_model_len is None):
            return None, ''

        if self.pending_prompt_tokens is not None:
            exact_est_prompt = int(self.pending_prompt_tokens)
            safe_est_prompt = exact_est_prompt + 16
            has_exact_obs = True
            has_ctx_estimate = True
        elif not self.turns:
            exact_est_prompt = 0
            safe_est_prompt = 0
            has_exact_obs = False
            has_ctx_estimate = False
        else:
            prev_total = (
                self.last_completed_prompt_tokens +
                self.last_completed_output_tokens)
            if prev_total > 0 and self.max_user_turn_tokens > 0:
                exact_est_prompt = prev_total + int(self.max_user_turn_tokens)
                safe_est_prompt = exact_est_prompt + max(0, int(safety_margin))
                has_exact_obs = True
                has_ctx_estimate = True
            elif prev_total > 0:
                turn2_obs_est = min(
                    1024, max(256, int(self.last_completed_prompt_tokens)))
                exact_est_prompt = prev_total
                safe_est_prompt = prev_total + turn2_obs_est
                has_exact_obs = False
                has_ctx_estimate = True
            else:
                exact_est_prompt = 0
                safe_est_prompt = 0
                has_exact_obs = False
                has_ctx_estimate = False

        remaining_budget: Optional[int] = None
        if response_budget is not None:
            uncommitted_out = max(
                0,
                int(self.used_output_tokens) -
                int(self.committed_output_tokens),
            )
            if has_exact_obs and self.initial_prompt_tokens is not None:
                post_initial = max(
                    int(self.used_output_tokens),
                    max(0, exact_est_prompt - int(self.initial_prompt_tokens))
                    + uncommitted_out,
                )
            else:
                post_initial = int(self.used_output_tokens)
            remaining_budget = int(response_budget) - post_initial
            if remaining_budget <= 0:
                return 0, 'budget'

        remaining_ctx: Optional[int] = None
        if max_model_len is not None and int(max_model_len) > 0:
            ctx_cap = int(max_model_len)
            if has_ctx_estimate:
                remaining_ctx = ctx_cap - safe_est_prompt
            else:
                turn1_reserve = min(4096, max(256, ctx_cap // 8))
                remaining_ctx = ctx_cap - turn1_reserve
            if remaining_ctx <= 0:
                return 0, 'context_length'

        candidates = [
            v for v in (max_output_tokens, remaining_budget, remaining_ctx)
            if v is not None
        ]
        if not candidates:
            return None, ''
        return min(candidates), ''

    def build_messages(
        self,
        pending_user: PearUserTurn,
        *,
        image_horizon: Optional[int] = None,
        use_image_uuid_cache: bool = False,
        resend_cached_images: bool = False,
        reasoning_field: str = 'reasoning',
    ) -> List[Dict[str, Any]]:
        """Render the OpenAI-compatible ``messages`` list up to ``pending``."""
        messages: List[Dict[str, Any]] = [{
            'role': 'system',
            'content': self.system_prompt,
        }]
        total_user_turns = len(self.turns) + 1
        for idx, (user_turn, assistant_turn) in enumerate(self.turns):
            keep_images = (
                image_horizon is None
                or (total_user_turns - idx) <= int(image_horizon))
            sends_data = (not use_image_uuid_cache) or resend_cached_images
            messages.append(
                self._render_user_turn(
                    user_turn,
                    keep_images=keep_images,
                    use_image_uuid=use_image_uuid_cache,
                    sends_data=sends_data,
                ))
            assistant_msg: Dict[str, Any] = {
                'role': 'assistant',
                'content': assistant_turn.content,
            }
            if assistant_turn.reasoning:
                assistant_msg[reasoning_field] = assistant_turn.reasoning
            messages.append(assistant_msg)

        messages.append(
            self._render_user_turn(
                pending_user,
                keep_images=True,
                use_image_uuid=use_image_uuid_cache,
                sends_data=True,
            ))
        return messages

    def append_completed_turn(
        self,
        user_turn: PearUserTurn,
        assistant_turn: PearAssistantTurn,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
    ) -> None:
        resolved_prompt = (
            max(0, int(prompt_tokens))
            if prompt_tokens is not None else self.pending_prompt_tokens)
        resolved_out = max(0, int(completion_tokens or 0))
        if resolved_prompt is not None and resolved_prompt > 0:
            if self.initial_prompt_tokens is None and not self.turns:
                self.initial_prompt_tokens = resolved_prompt
            self.last_completed_prompt_tokens = resolved_prompt
        self.last_completed_output_tokens = resolved_out
        self.committed_output_tokens += resolved_out
        self.pending_prompt_tokens = None
        self.turns.append((user_turn, assistant_turn))

    @staticmethod
    def _render_user_turn(
        turn: PearUserTurn,
        *,
        keep_images: bool,
        use_image_uuid: bool,
        sends_data: bool,
    ) -> Dict[str, Any]:
        parts: List[Dict[str, Any]] = [{'type': 'text', 'text': turn.text}]
        if keep_images:
            for frame in turn.frames:
                parts.append({
                    'type': 'text',
                    'text': f'[{frame.camera_name}]',
                })
                if use_image_uuid:
                    img_part: Dict[str, Any] = {
                        'type': 'image_url',
                        'image_url': {
                            'url': frame.data_url
                        } if sends_data else None,
                        'uuid': frame.frame_uuid,
                    }
                else:
                    img_part = {
                        'type': 'image_url',
                        'image_url': {
                            'url': frame.data_url,
                        },
                    }
                parts.append(img_part)
        return {'role': 'user', 'content': parts}
