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
"""PEAR (MIT Han Lab) vLLM OpenAI-compatible VLA policies for FluxVLA.

Supports ``embodiment='libero'`` (closed-loop 20 Hz OSC motion controller with
180-degree camera mirroring) and ``embodiment='robodojo'`` (bimanual ARX X5
world-TCP SLERP trajectory planner for FluxThemis ``action_mode='ee'`` or
optional ``action_mode='joint'``).
"""

from __future__ import annotations
import json
import os
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from fluxvla.engines import VLAS, initialize_overwatch
from fluxvla.policies.vla_policy import PolicyStop
from . import pear_protocol as pear
from .openai_trace import OpenAITraceWriter
from .pear_controllers import (PearLiberoMotionController,
                               PearRobodojoMotionController,
                               quat_wxyz_to_matrix)
from .pear_cot_recorder import PearTurnTrace, write_pear_episode_artifacts
from .pear_protocol import (InvalidPearActionError, PearAssistantTurn,
                            PearEpisodeSession, PearTurnFrame, PearUserTurn,
                            encode_pear_image_data_url, format_pear_turn_text,
                            parse_pear_response,
                            parse_vllm_context_length_error,
                            render_pear_system_prompt, swap_libero_left_right)
from .tool_calling_vla import _HostedToolCallingVLA

__all__ = [
    'PearVLA',
    'PearLiberoPolicy',
    'PearRobodojoPolicy',
]

overwatch = initialize_overwatch(__name__)

_CACHE_MISS_PHRASES = ('cache miss for image', 'data is not provided')


@dataclass
class _LiberoEpisodeState:
    session: PearEpisodeSession
    task_description: str
    prompt_instruction: str = ''
    llm_calls: int = 0
    sim_steps: int = 0
    budget_warned: bool = False
    controller: Optional[PearLiberoMotionController] = None
    last_action: Optional[Dict[str, Dict[str, float]]] = None
    turns: List[PearTurnTrace] = field(default_factory=list)


@dataclass
class _RobodojoEpisodeState:
    session: PearEpisodeSession
    task_description: str
    llm_calls: int = 0
    budget_warned: bool = False
    left_grip_cmd: Optional[float] = None
    right_grip_cmd: Optional[float] = None
    last_action: Optional[Dict[str, Dict[str, float]]] = field(default=None)
    turns: List[PearTurnTrace] = field(default_factory=list)


class _PearVLLMBasePolicy(nn.Module):
    """Shared vLLM OpenAI-compatible Chat Completions transport for PEAR."""

    UNUSED_API_KEY = 'unused'
    requires_checkpoint = False
    stateful_episode = True

    def __init__(
        self,
        *,
        model: str = 'qwen3_8_27b',
        base_url: str = 'http://127.0.0.1:8000/v1',
        api_key_env: str = 'PEAR_API_KEY',
        require_api_key: bool = False,
        reasoning_effort: Optional[str] = 'xhigh',
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
        assistant_reasoning_field: str = 'reasoning',
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = -1,
        repetition_penalty: float = 1.0,
        max_output_tokens: Optional[int] = None,
        response_budget: Optional[int] = None,
        max_model_len: Optional[int] = None,
        request_timeout: float = 180.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        action_parse_retries: int = 1,
        jpeg_quality: int = 90,
        image_format: str = 'JPEG',
        image_horizon: Optional[int] = None,
        use_image_uuid_cache: bool = False,
        use_cache_salt: bool = False,
        max_llm_calls: int = 60,
        max_active_sessions: int = 32,
        system_prompt_template: str = pear.DEFAULT_PEAR_SYSTEM_PROMPT_TEMPLATE,
        environment_prompt: Optional[str] = None,
        trace_dir: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: Any = None,
    ) -> None:
        super().__init__()
        del device, torch_dtype
        if not isinstance(model, str) or not model.strip():
            raise ValueError('model must be a non-empty string.')
        if isinstance(base_url, (list, tuple)):
            raw_urls = [
                str(u).strip().rstrip('/') for u in base_url if str(u).strip()
            ]
        elif isinstance(base_url, str):
            raw_urls = [
                u.strip().rstrip('/') for u in base_url.split(',')
                if u.strip()
            ]
        else:
            raw_urls = []
        if not raw_urls:
            raise ValueError('base_url must be a non-empty URL string.')
        if not 0.0 <= float(temperature) <= 2.0:
            raise ValueError('temperature must be in [0.0, 2.0].')
        if not 0.0 < float(top_p) <= 1.0:
            raise ValueError('top_p must be in (0.0, 1.0].')
        if float(repetition_penalty) <= 0.0:
            raise ValueError('repetition_penalty must be > 0.')
        if int(max_llm_calls) <= 0:
            raise ValueError('max_llm_calls must be positive.')
        if int(max_active_sessions) <= 0:
            raise ValueError('max_active_sessions must be positive.')
        if image_horizon is not None and int(image_horizon) <= 0:
            raise ValueError('image_horizon must be None or a positive int.')

        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            worker_rank = int(torch.distributed.get_rank())
        elif os.environ.get('RANK') is not None:
            worker_rank = int(os.environ['RANK'])
        elif os.environ.get('LOCAL_RANK') is not None:
            worker_rank = int(os.environ['LOCAL_RANK'])
        else:
            worker_rank = 0
        self.model = model.strip()
        self.base_urls = tuple(raw_urls)
        self.base_url = self.base_urls[worker_rank % len(self.base_urls)]
        self.api_key_env = str(api_key_env)
        self.require_api_key = bool(require_api_key)
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = bool(enable_thinking)
        self.preserve_thinking = bool(preserve_thinking)
        self.assistant_reasoning_field = str(assistant_reasoning_field)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        if max_output_tokens is None or int(max_output_tokens) <= 0:
            self.max_output_tokens = None
        else:
            self.max_output_tokens = int(max_output_tokens)
        if response_budget is None or int(response_budget) <= 0:
            self.response_budget = None
        else:
            self.response_budget = int(response_budget)
        if max_model_len is None or int(max_model_len) <= 0:
            self.max_model_len = None
        else:
            self.max_model_len = int(max_model_len)
        self._discovered_max_model_len: Optional[int] = None
        self._primary_url_idx = worker_rank % len(self.base_urls)
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.action_parse_retries = max(0, int(action_parse_retries))
        self.image_format = image_format.upper()
        if self.image_format not in ('JPEG', 'PNG'):
            raise ValueError('PEAR image_format must be JPEG or PNG')
        self.jpeg_quality = int(jpeg_quality)
        self.image_horizon = (None
                              if image_horizon is None else int(image_horizon))
        self.use_image_uuid_cache = bool(use_image_uuid_cache)
        self.use_cache_salt = bool(use_cache_salt)
        self.max_llm_calls = int(max_llm_calls)
        self.max_active_sessions = int(max_active_sessions)
        self.system_prompt_template = str(system_prompt_template)
        self.environment_prompt = environment_prompt
        self.trace_writer = (
            OpenAITraceWriter(trace_dir, self.model, console=False)
            if trace_dir else None)
        self.register_buffer(
            '_device_anchor', torch.zeros(0), persistent=False)

        self._llm_calls = 0
        self.last_reasoning = ''
        self.last_answer = ''
        self.last_action: Optional[Dict[str, Dict[str, float]]] = None
        self._last_trace_call = None
        self.last_response_metadata: Dict[str, Any] = {}
        self.norm_stats: Dict[str, Any] = {}

    @staticmethod
    def _unbatch_text(value: Any) -> str:
        if isinstance(value, (list, tuple)):
            return str(value[0]) if value else ''
        return '' if value is None else str(value)

    @staticmethod
    def _unbatch_array(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
        else:
            arr = np.asarray(value)
        if arr.ndim >= 2 and arr.shape[0] == 1:
            return arr[0]
        return arr

    @staticmethod
    def _unbatch_images(images: Sequence[Any]) -> List[Any]:
        if (isinstance(images, (list, tuple)) and len(images) == 1
                and isinstance(images[0], (list, tuple))):
            return list(images[0])
        return list(images)

    @staticmethod
    def _unbatch_names(
        image_names: Optional[Sequence[Any]],
        default_names: Sequence[str],
        count: int,
    ) -> List[str]:
        if image_names is None:
            if len(default_names) == count:
                return list(default_names)
            return [f'camera_{idx}' for idx in range(count)]
        if (isinstance(image_names, (list, tuple)) and len(image_names) == 1
                and isinstance(image_names[0], (list, tuple))):
            image_names = image_names[0]
        return [str(name) for name in image_names]

    def _resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, '').strip()
        if key:
            return key
        if self.require_api_key:
            raise RuntimeError(
                f'Missing PEAR vLLM API key in environment variable '
                f'{self.api_key_env!r}.')
        return self.UNUSED_API_KEY

    def _build_request_body(
        self,
        session: PearEpisodeSession,
        pending_user: PearUserTurn,
        *,
        resend_cached_images: bool = False,
    ) -> Dict[str, Any]:
        messages = session.build_messages(
            pending_user,
            image_horizon=self.image_horizon,
            use_image_uuid_cache=self.use_image_uuid_cache,
            resend_cached_images=resend_cached_images,
            reasoning_field=self.assistant_reasoning_field,
        )
        chat_template_kwargs: Dict[str, Any] = {
            'enable_thinking': self.enable_thinking,
            'preserve_thinking': self.preserve_thinking,
        }
        if self.reasoning_effort is not None:
            chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

        extra_body: Dict[str, Any] = {
            'top_k': self.top_k,
            'repetition_penalty': self.repetition_penalty,
            'chat_template_kwargs': chat_template_kwargs,
        }
        if self.use_cache_salt:
            extra_body['cache_salt'] = session.cache_salt

        body: Dict[str, Any] = {
            'model': self.model,
            'messages': messages,
            'temperature': self.temperature,
            'top_p': self.top_p,
            'stream': False,
            **extra_body,
            'extra_body': extra_body,
        }
        effective_max_tokens, limit_reason = session.compute_turn_max_tokens(
            response_budget=self.response_budget,
            max_output_tokens=self.max_output_tokens,
            max_model_len=self.max_model_len or self._discovered_max_model_len,
        )
        if limit_reason == 'budget':
            raise _PearEpisodeExhaustedError(
                f'PEAR episode exhausted response_budget '
                f'({self.response_budget} tokens).',
                finish_reason='budget',
            )
        if limit_reason == 'context_length':
            raise _PearEpisodeExhaustedError(
                'PEAR episode exhausted model context window.',
                finish_reason='context_length',
            )
        if effective_max_tokens is not None:
            body['max_tokens'] = effective_max_tokens
        return body

    def _post_json(
        self,
        body: Dict[str, Any],
        *,
        session: Optional[PearEpisodeSession] = None,
    ) -> Dict[str, Any]:
        api_key = self._resolve_api_key()
        headers = {
            'Content-Type': 'application/json',
            'User-Agent': 'FluxVLA/PearVLA',
            'Authorization': f'Bearer {api_key}',
        }
        req_body = dict(body)
        payload = json.dumps(req_body).encode('utf-8')
        clamped_once = False

        attempt = 0
        while attempt <= self.max_retries:
            target_url = self.base_urls[(self._primary_url_idx + attempt) %
                                        len(self.base_urls)]
            url = f'{target_url}/chat/completions'
            request = urllib.request.Request(
                url, data=payload, headers=headers, method='POST')
            try:
                with urllib.request.urlopen(
                        request, timeout=self.request_timeout) as resp:
                    return json.loads(resp.read().decode('utf-8'))
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode('utf-8', errors='replace')
                if exc.code == 400 and self._is_image_cache_miss(error_body):
                    raise _PearImageCacheMissError(error_body) from exc
                if exc.code == 400 and self._is_context_limit(error_body):
                    parsed_ctx = parse_vllm_context_length_error(error_body)
                    if parsed_ctx is not None and not clamped_once:
                        max_ctx, actual_in_tok = parsed_ctx
                        self._discovered_max_model_len = max_ctx
                        if session is not None:
                            session.pending_prompt_tokens = actual_in_tok
                        avail = max_ctx - actual_in_tok - 16
                        cur_max = req_body.get('max_tokens')
                        if avail > 0 and (cur_max is None
                                          or int(cur_max) > avail):
                            req_body['max_tokens'] = avail
                            payload = json.dumps(req_body).encode('utf-8')
                            clamped_once = True
                            continue
                    raise _PearEpisodeExhaustedError(
                        f'PEAR vLLM context window exhausted: '
                        f'{error_body[:500]}',
                        finish_reason='context_length',
                    ) from exc
                retryable = exc.code in (408, 429) or 500 <= exc.code < 600
                if not retryable or attempt >= self.max_retries:
                    raise RuntimeError(
                        f'PEAR vLLM Chat Completions returned HTTP '
                        f'{exc.code}: {error_body[:1000]}') from exc
            except TimeoutError as exc:
                raise _PearEpisodeExhaustedError(
                    f'PEAR vLLM generation timed out after '
                    f'{self.request_timeout:.1f}s: {exc}',
                    finish_reason='timeout',
                ) from exc
            except (urllib.error.URLError, ConnectionResetError) as exc:
                reason = getattr(exc, 'reason', None)
                if isinstance(reason, TimeoutError):
                    raise _PearEpisodeExhaustedError(
                        f'PEAR vLLM generation timed out after '
                        f'{self.request_timeout:.1f}s: {exc}',
                        finish_reason='timeout',
                    ) from exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f'PEAR vLLM Chat Completions request failed: '
                        f'{exc}') from exc
            time.sleep(self.retry_backoff * (2**attempt))
            attempt += 1
        raise AssertionError('unreachable')

    @staticmethod
    def _is_image_cache_miss(error_text: str) -> bool:
        lowered = error_text.lower()
        return all(phrase in lowered for phrase in _CACHE_MISS_PHRASES)

    @staticmethod
    def _is_context_limit(error_text: str) -> bool:
        lowered = error_text.lower()
        return ('maximum context length' in lowered
                or 'context length is' in lowered
                or ('max_tokens' in lowered and 'input tokens' in lowered))

    def _query_pear_action(
        self,
        *,
        session: PearEpisodeSession,
        state_json: Mapping[str, Mapping[str, float]],
        images: Sequence[Any],
        camera_names: Sequence[str],
        schema: Mapping[str, Tuple[str, ...]],
        task_description: str,
    ) -> Dict[str, Dict[str, float]]:
        frames = tuple(
            PearTurnFrame(
                camera_name=name,
                data_url=encode_pear_image_data_url(
                    img,
                    image_format=self.image_format,
                    jpeg_quality=self.jpeg_quality),
            ) for name, img in zip(camera_names, images))
        user_turn = PearUserTurn(
            text=format_pear_turn_text(state_json, num_cameras=len(frames)),
            frames=frames,
        )

        del task_description
        last_err: Optional[Exception] = None
        for _parse_attempt in range(self.action_parse_retries + 1):
            del _parse_attempt
            started = time.monotonic()
            trace_call = None
            try:
                body = self._build_request_body(
                    session, user_turn, resend_cached_images=False)
                trace_call = (
                    self.trace_writer.begin_call(body)
                    if self.trace_writer is not None else None)
                try:
                    response = self._post_json(body, session=session)
                except _PearImageCacheMissError:
                    body = self._build_request_body(
                        session, user_turn, resend_cached_images=True)
                    response = self._post_json(body, session=session)
            except _PearEpisodeExhaustedError as exc:
                latency = time.monotonic() - started
                self.last_reasoning = ''
                self.last_answer = ''
                self.last_response_metadata = {
                    'id': None,
                    'model': self.model,
                    'finish_reason': exc.finish_reason,
                    'latency_seconds': latency,
                    'input_tokens': None,
                    'output_tokens': None,
                    'cached_tokens': None,
                }
                if trace_call is not None and self.trace_writer is not None:
                    self.trace_writer.fail_call(trace_call, exc)
                raise
            except Exception as exc:
                if trace_call is not None and self.trace_writer is not None:
                    self.trace_writer.fail_call(trace_call, exc)
                raise
            latency = time.monotonic() - started
            self._llm_calls += 1

            usage = response.get('usage') or {}
            prompt_details = usage.get('prompt_tokens_details') or {}
            choices = response.get('choices') or []
            finish_reason = (
                choices[0].get('finish_reason') if choices else None)
            in_tokens = usage.get('prompt_tokens')
            out_tokens = usage.get('completion_tokens')
            session.record_attempt_usage(in_tokens, out_tokens)
            self.last_response_metadata = {
                'id': response.get('id'),
                'model': response.get('model', self.model),
                'finish_reason': finish_reason,
                'latency_seconds': latency,
                'input_tokens': in_tokens,
                'output_tokens': out_tokens,
                'cached_tokens': prompt_details.get('cached_tokens'),
            }
            raw_msg = (choices[0].get('message') or {}) if choices else {}
            self.last_answer = str(raw_msg.get('content') or '')
            self.last_reasoning = str(
                raw_msg.get('reasoning') or raw_msg.get('reasoning_content')
                or '')
            if trace_call is not None and self.trace_writer is not None:
                self.trace_writer.save_response(trace_call, response,
                                                self.last_response_metadata)
            try:
                action, answer, reasoning = parse_pear_response(
                    response, schema)
            except InvalidPearActionError as exc:
                if trace_call is not None and self.trace_writer is not None:
                    self.trace_writer.fail_call(trace_call, exc)
                last_err = exc
                overwatch.warning(
                    f'PEAR response failed JsonBlockProtocol validation: '
                    f'{exc}')
                _, next_limit = session.compute_turn_max_tokens(
                    response_budget=self.response_budget,
                    max_output_tokens=self.max_output_tokens,
                    max_model_len=(self.max_model_len
                                   or self._discovered_max_model_len),
                )
                budget_done = next_limit in ('budget', 'context_length') or (
                    self.response_budget is not None
                    and session.used_output_tokens >= self.response_budget)
                if finish_reason == 'length' and (
                        self.temperature == 0.0
                        or self.max_output_tokens is None or budget_done):
                    break
                continue

            if trace_call is not None and self.trace_writer is not None:
                self.trace_writer.save_arguments(trace_call, {
                    'targets': action,
                    'note': reasoning,
                })
            session.append_completed_turn(
                user_turn,
                PearAssistantTurn(content=answer, reasoning=reasoning),
                prompt_tokens=in_tokens,
                completion_tokens=out_tokens,
            )
            self._last_trace_call = trace_call
            self.last_action = action
            self.last_answer = answer
            self.last_reasoning = reasoning
            return action

        assert last_err is not None
        raise last_err


class _PearImageCacheMissError(RuntimeError):
    """Internal signal to resend image payloads when vLLM evicts a UUID."""


class _PearEpisodeExhaustedError(InvalidPearActionError):
    """Non-retryable per-episode budget, context-limit, or timeout failure."""

    def __init__(self, message: str, *, finish_reason: str) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason


class PearLiberoPolicy(_PearVLLMBasePolicy):
    """PEAR LIBERO policy with closed-loop 20 Hz OSC motion execution."""

    DEFAULT_CAMERA_NAMES = ('agentview', 'wrist')
    _CAMERA_ALIASES = {
        'agentview_image': 'agentview',
        'robot0_eye_in_hand_image': 'wrist',
    }

    def __init__(
        self,
        *,
        environment_prompt: str = pear.DEFAULT_PEAR_LIBERO_ENV_PROMPT,
        mirror_instruction_sides: bool = True,
        camera_names: Sequence[str] = DEFAULT_CAMERA_NAMES,
        default_base_pos: Sequence[float] = (0.0, 0.0, 0.0),
        action_horizon: int = 1,
        save_cot_traces: bool = True,
        cot_subdir: str = 'cot_traces',
        link_success_videos: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(environment_prompt=environment_prompt, **kwargs)
        if int(action_horizon) <= 0:
            raise ValueError('action_horizon must be >= 1.')
        self.mirror_instruction_sides = bool(mirror_instruction_sides)
        self.camera_names = tuple(str(name) for name in camera_names)
        self.default_base_pos = tuple(float(v) for v in default_base_pos)
        self.action_horizon = int(action_horizon)
        self.save_cot_traces = bool(save_cot_traces)
        self.cot_subdir = str(cot_subdir)
        self.link_success_videos = bool(link_success_videos)
        self._episodes: OrderedDict[str, _LiberoEpisodeState] = OrderedDict()
        self._last_episode_key: str = 'default'

    def build_eval_predict_action_kwargs(
        self,
        batch: Mapping[str, Any],
        *,
        env: Any = None,
    ) -> Dict[str, Any]:
        del batch
        return {'_libero_env': env}

    def _get_or_reset_episode(
        self,
        *,
        episode_key: str,
        task_description: str,
        reset_history: bool,
    ) -> _LiberoEpisodeState:
        existing = self._episodes.get(episode_key)
        if (reset_history or existing is None
                or existing.task_description != task_description):
            if reset_history:
                self._llm_calls = 0
            prompt_instruction = (
                swap_libero_left_right(task_description)
                if self.mirror_instruction_sides else task_description)
            system_prompt = render_pear_system_prompt(
                instruction=prompt_instruction,
                environment_prompt=self.environment_prompt,
                template=self.system_prompt_template,
            )
            state = _LiberoEpisodeState(
                session=PearEpisodeSession(
                    system_prompt, episode_id=episode_key),
                task_description=task_description,
                prompt_instruction=prompt_instruction,
            )
            self._episodes[episode_key] = state
            self._episodes.move_to_end(episode_key)
            while len(self._episodes) > self.max_active_sessions:
                self._episodes.popitem(last=False)
            return state
        self._episodes.move_to_end(episode_key)
        return existing

    def get_episode_cot_turns(
        self,
        episode_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return serialized per-turn CoT traces for ``episode_id``."""
        ep_key = str(episode_id or self._last_episode_key or 'default')
        episode = self._episodes.get(ep_key)
        if episode is None:
            return []
        return [{
            'turn_index': t.turn_index,
            'sim_step_start': t.sim_step_start,
            'sim_steps_executed': t.sim_steps_executed,
            'controller_outcome': t.controller_outcome,
            'state': t.state,
            'reasoning': t.reasoning,
            'answer': t.answer,
            'action': t.action,
            'latency_seconds': t.latency_seconds,
            'input_tokens': t.input_tokens,
            'output_tokens': t.output_tokens,
            'cached_tokens': t.cached_tokens,
        } for t in episode.turns]

    def on_eval_episode_end(
        self,
        *,
        task_id: int,
        trial_id: int,
        task_description: str,
        task_suite_name: str = 'libero',
        success: bool,
        steps: int,
        duration_seconds: float = 0.0,
        video_path: Optional[str] = None,
        run_dir: Optional[str] = None,
        rank: int = 0,
        episode_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist episode CoT JSON/Markdown, success video link & HTML."""
        if not self.save_cot_traces or not run_dir:
            return None
        ep_key = str(episode_id or self._last_episode_key or 'default')
        episode = self._episodes.get(ep_key)
        if episode is None:
            return None
        if episode.turns and episode.turns[
                -1].controller_outcome == 'in_progress':
            episode.turns[-1].controller_outcome = ('episode_done' if success
                                                    else 'episode_end')
        return write_pear_episode_artifacts(
            run_dir=run_dir,
            cot_subdir=self.cot_subdir,
            link_success_videos=self.link_success_videos,
            task_suite_name=task_suite_name,
            task_id=task_id,
            trial_id=trial_id,
            task_description=task_description,
            prompt_instruction=(episode.prompt_instruction
                                or task_description),
            system_prompt=episode.session.system_prompt,
            model=self.model,
            success=bool(success),
            steps=int(steps),
            duration_seconds=float(duration_seconds),
            turns=episode.turns,
            video_path=video_path,
            rank=int(rank),
        )

    @torch.inference_mode()
    def predict_action(
        self,
        images: Sequence[Any],
        task_description: str,
        eef_pos: Any = None,
        eef_quat: Any = None,
        gripper_qpos: Any = None,
        joint_pos: Any = None,
        image_names: Optional[Sequence[str]] = None,
        reset_history: bool = False,
        episode_id: Optional[str] = None,
        _libero_env: Any = None,
        **kwargs,
    ) -> torch.Tensor:
        del joint_pos
        if eef_pos is None:
            eef_pos = kwargs.pop('eef_position', None)
        if eef_quat is None:
            eef_quat = kwargs.pop('eef_quaternion', None)
        if gripper_qpos is None:
            gripper_qpos = kwargs.pop('gripper_position', None)
        if eef_pos is None or eef_quat is None or gripper_qpos is None:
            raise ValueError(
                'PearLiberoPolicy requires eef_pos/eef_position, '
                'eef_quat/eef_quaternion, and gripper_qpos/gripper_position.')
        del kwargs
        task_text = self._unbatch_text(task_description)
        ep_key = str(episode_id or 'default')
        self._last_episode_key = ep_key
        episode = self._get_or_reset_episode(
            episode_key=ep_key,
            task_description=task_text,
            reset_history=bool(reset_history),
        )

        obs = {
            'eef_pos': self._unbatch_array(eef_pos),
            'eef_quat': self._unbatch_array(eef_quat),
            'gripper_qpos': self._unbatch_array(gripper_qpos),
        }

        if episode.controller is not None:
            outcome = episode.controller.update_after_step(
                obs, scene=_libero_env)
            if outcome is not None:
                if episode.turns:
                    episode.turns[-1].controller_outcome = str(outcome)
                episode.controller = None

        if episode.controller is None:
            if episode.llm_calls >= self.max_llm_calls:
                if not episode.budget_warned:
                    overwatch.warning(
                        f'PEAR LIBERO turn budget ({self.max_llm_calls}) '
                        'exhausted; holding position.')
                    episode.budget_warned = True
                zero = np.zeros((1, self.action_horizon, 7), dtype=np.float32)
                return torch.from_numpy(zero)

            raw_images = self._unbatch_images(images)
            cam_names = [
                self._CAMERA_ALIASES.get(name, name)
                for name in self._unbatch_names(image_names, self.camera_names,
                                                len(raw_images))
            ]
            state_json = PearLiberoMotionController.state(
                obs,
                scene=_libero_env,
                default_base_pos=self.default_base_pos,
            )
            try:
                action = self._query_pear_action(
                    session=episode.session,
                    state_json=state_json,
                    images=raw_images,
                    camera_names=cam_names,
                    schema=PearLiberoMotionController.SCHEMA,
                    task_description=task_text,
                )
            except InvalidPearActionError as exc:
                zero_action = {
                    part: {q: 0.0
                           for q in keys}
                    for part, keys in
                    PearLiberoMotionController.SCHEMA.items()
                }
                meta = self.last_response_metadata
                episode.turns.append(
                    PearTurnTrace(
                        turn_index=episode.llm_calls + 1,
                        sim_step_start=episode.sim_steps,
                        state={k: dict(v)
                               for k, v in state_json.items()},
                        reasoning=self.last_reasoning,
                        answer=self.last_answer,
                        action=zero_action,
                        latency_seconds=float(
                            meta.get('latency_seconds') or 0.0),
                        input_tokens=meta.get('input_tokens'),
                        output_tokens=meta.get('output_tokens'),
                        cached_tokens=meta.get('cached_tokens'),
                        controller_outcome='parse_exhausted',
                    ))
                episode.llm_calls = self.max_llm_calls
                episode.budget_warned = True
                overwatch.warning(
                    f'PEAR LIBERO episode {ep_key!r} exhausted '
                    f'action_parse_retries ({self.action_parse_retries}); '
                    f'holding position for remaining steps: {exc}')
                zero = np.zeros((1, self.action_horizon, 7), dtype=np.float32)
                return torch.from_numpy(zero)
            episode.llm_calls += 1
            episode.last_action = action
            meta = self.last_response_metadata
            episode.turns.append(
                PearTurnTrace(
                    turn_index=episode.llm_calls,
                    sim_step_start=episode.sim_steps,
                    state={k: dict(v)
                           for k, v in state_json.items()},
                    reasoning=self.last_reasoning,
                    answer=self.last_answer,
                    action=action,
                    latency_seconds=float(meta.get('latency_seconds') or 0.0),
                    input_tokens=meta.get('input_tokens'),
                    output_tokens=meta.get('output_tokens'),
                    cached_tokens=meta.get('cached_tokens'),
                ))
            overwatch.info(
                f'PEAR LIBERO turn {episode.llm_calls}/{self.max_llm_calls}: '
                f'{action}')
            episode.controller = PearLiberoMotionController(
                obs,
                action,
                scene=_libero_env,
                default_base_pos=self.default_base_pos,
            )

        if self.action_horizon == 1:
            step_action = episode.controller.next_native_action()
            episode.sim_steps += 1
            if episode.turns:
                episode.turns[-1].sim_steps_executed += 1
            step_arr = np.asarray(step_action, dtype=np.float32).reshape(1, 7)
            if (self._last_trace_call is not None
                    and self.trace_writer is not None):
                self.trace_writer.finish_call(self._last_trace_call, step_arr)
                self._last_trace_call = None
            return torch.from_numpy(step_arr).view(1, 1, 7)

        # Open-loop multi-step rollout when called without per-step env
        steps = [
            episode.controller.next_native_action()
            for _ in range(self.action_horizon)
        ]
        episode.sim_steps += len(steps)
        if episode.turns:
            episode.turns[-1].sim_steps_executed += len(steps)
            episode.turns[-1].controller_outcome = 'open_loop_chunk'
        episode.controller = None
        chunk_arr = np.stack(steps, axis=0).astype(np.float32)
        if (self._last_trace_call is not None
                and self.trace_writer is not None):
            self.trace_writer.finish_call(self._last_trace_call, chunk_arr)
            self._last_trace_call = None
        return torch.from_numpy(chunk_arr).unsqueeze(0)


class PearRobodojoPolicy(_PearVLLMBasePolicy):
    """PEAR RoboDojo bimanual ARX X5 policy for FluxThemis serving."""

    DEFAULT_CAMERA_NAMES = ('head', 'left_wrist', 'right_wrist')
    _CAMERA_ALIASES = {
        'cam_high': 'head',
        'cam_left_wrist': 'left_wrist',
        'cam_right_wrist': 'right_wrist',
    }

    def __init__(
        self,
        *,
        environment_prompt: str = pear.DEFAULT_PEAR_ROBODOJO_ENV_PROMPT,
        camera_names: Sequence[str] = DEFAULT_CAMERA_NAMES,
        settle_steps: int = PearRobodojoMotionController.HOLD_SETTLE_STEP_N,
        max_chunk_steps: int = 100,
        action_mode: str = 'ee',
        urdf_path: Optional[str] = None,
        left_arm_joints: Sequence[str] = (
            'fl_joint1',
            'fl_joint2',
            'fl_joint3',
            'fl_joint4',
            'fl_joint5',
            'fl_joint6',
        ),
        right_arm_joints: Sequence[str] = (
            'fr_joint1',
            'fr_joint2',
            'fr_joint3',
            'fr_joint4',
            'fr_joint5',
            'fr_joint6',
        ),
        left_ee_link: str = 'fl_link6',
        right_ee_link: str = 'fr_link6',
        **kwargs,
    ) -> None:
        super().__init__(environment_prompt=environment_prompt, **kwargs)
        action_mode = str(action_mode).strip().lower()
        if action_mode not in ('ee', 'joint', 'pear'):
            raise ValueError(
                f'Unsupported RoboDojo action_mode {action_mode!r}; '
                "expected 'ee', 'joint' or 'pear'.")
        if int(settle_steps) < 0:
            raise ValueError('settle_steps must be >= 0.')
        if int(max_chunk_steps) <= 0:
            raise ValueError('max_chunk_steps must be >= 1.')
        self.camera_names = tuple(str(name) for name in camera_names)
        self.settle_steps = int(settle_steps)
        self.max_chunk_steps = int(max_chunk_steps)
        self.action_mode = action_mode
        self.urdf_path = urdf_path
        self._left_kin = None
        self._right_kin = None
        if action_mode == 'joint' or urdf_path is not None:
            if not urdf_path:
                raise ValueError(
                    "urdf_path is required when action_mode='joint'.")
            from fluxvla.transforms.kinematics import URDFKinematics
            self._left_kin = URDFKinematics(
                urdf_path=urdf_path,
                arm_joint_names=list(left_arm_joints),
                ee_link_name=left_ee_link,
            )
            self._right_kin = URDFKinematics(
                urdf_path=urdf_path,
                arm_joint_names=list(right_arm_joints),
                ee_link_name=right_ee_link,
            )
        self._episodes: OrderedDict[str, _RobodojoEpisodeState] = OrderedDict()

    def _get_or_reset_episode(
        self,
        *,
        episode_key: str,
        task_description: str,
        reset_history: bool,
    ) -> _RobodojoEpisodeState:
        existing = self._episodes.get(episode_key)
        if (reset_history or existing is None
                or existing.task_description != task_description):
            if reset_history:
                self._llm_calls = 0
            system_prompt = render_pear_system_prompt(
                instruction=task_description,
                environment_prompt=self.environment_prompt,
                template=self.system_prompt_template,
            )
            state = _RobodojoEpisodeState(
                session=PearEpisodeSession(
                    system_prompt, episode_id=episode_key),
                task_description=task_description,
            )
            self._episodes[episode_key] = state
            self._episodes.move_to_end(episode_key)
            while len(self._episodes) > self.max_active_sessions:
                self._episodes.popitem(last=False)
            return state
        self._episodes.move_to_end(episode_key)
        return existing

    def _ee_chunk_to_joint_chunk(
        self,
        ee_chunk: np.ndarray,
        states: Optional[Any],
    ) -> np.ndarray:
        if states is None or self._left_kin is None or self._right_kin is None:
            raise RuntimeError(
                "RoboDojo action_mode='joint' requires 'states' (14D) and "
                'configured URDFKinematics.')
        q_cur = self._unbatch_array(states).astype(np.float64).reshape(14)
        q_left = q_cur[:6].copy()
        q_right = q_cur[7:13].copy()
        joint_rows: List[np.ndarray] = []
        for row in ee_chunk:
            t_left = np.eye(4, dtype=np.float64)
            t_left[:3, :3] = quat_wxyz_to_matrix(row[3:7])
            t_left[:3, 3] = row[:3]
            q_left = self._left_kin.inverse_kinematics(t_left, q_init=q_left)

            t_right = np.eye(4, dtype=np.float64)
            t_right[:3, :3] = quat_wxyz_to_matrix(row[11:15])
            t_right[:3, 3] = row[8:11]
            q_right = self._right_kin.inverse_kinematics(
                t_right, q_init=q_right)

            joint_rows.append(
                np.concatenate([
                    q_left,
                    [float(row[7])],
                    q_right,
                    [float(row[15])],
                ]).astype(np.float32))
        return np.stack(joint_rows, axis=0)

    @torch.inference_mode()
    def predict_action(
        self,
        images: Sequence[Any],
        task_description: str,
        left_ee_pose: Any = None,
        right_ee_pose: Any = None,
        left_gripper_qpos: Any = None,
        right_gripper_qpos: Any = None,
        states: Any = None,
        image_names: Optional[Sequence[str]] = None,
        reset_history: bool = False,
        episode_id: Optional[str] = None,
        pear_state: Any = None,
        **kwargs,
    ) -> torch.Tensor | PolicyStop:
        del kwargs
        task_text = self._unbatch_text(task_description)
        ep_key = str(episode_id or 'default')
        episode = self._get_or_reset_episode(
            episode_key=ep_key,
            task_description=task_text,
            reset_history=bool(reset_history),
        )

        controller = PearRobodojoMotionController
        native = self.action_mode == 'pear'
        if native:
            values = self._unbatch_array(pear_state)
            if values.shape != (14, ) or not np.isfinite(values).all():
                raise ValueError(
                    'pear_state must contain 14 finite quantities')
            it = iter(values)
            state_json = pear.round_pear_state(
                {
                    part: {key: next(it)
                           for key in keys}
                    for part, keys in controller.SCHEMA.items()
                }, controller.DECIMAL_N_BY_QUANTITY)
        else:
            left_pose = self._unbatch_array(left_ee_pose).reshape(7)
            right_pose = self._unbatch_array(right_ee_pose).reshape(7)
            left_grip = float(self._unbatch_array(left_gripper_qpos).flat[0])
            right_grip = float(self._unbatch_array(right_gripper_qpos).flat[0])
            state_json = controller.state(
                left_link_pose=left_pose,
                right_link_pose=right_pose,
                left_gripper_01=left_grip,
                right_gripper_01=right_grip)

        action = None
        if episode.llm_calls >= self.max_llm_calls:
            if native:
                return PolicyStop('blocked', 'pear_turn_limit')
            if not episode.budget_warned:
                overwatch.warning(
                    f'PEAR episode {ep_key!r} reached its turn limit')
                episode.budget_warned = True
        else:
            raw_images = self._unbatch_images(images)
            cam_names = [
                self._CAMERA_ALIASES.get(name, name)
                for name in self._unbatch_names(image_names, self.camera_names,
                                                len(raw_images))
            ]
            try:
                action = self._query_pear_action(
                    session=episode.session,
                    state_json=state_json,
                    images=raw_images,
                    camera_names=cam_names,
                    schema=controller.SCHEMA,
                    task_description=task_text,
                )
            except InvalidPearActionError as exc:
                episode.llm_calls = self.max_llm_calls
                overwatch.warning(f'PEAR episode {ep_key!r}: {exc}')
                if native:
                    if isinstance(exc, _PearEpisodeExhaustedError):
                        if exc.finish_reason == 'timeout':
                            # Transport failures have no benchmark outcome.
                            raise TimeoutError(
                                'PEAR inference deadline exceeded') from exc
                        return PolicyStop('blocked', exc.finish_reason)
                    if self.last_response_metadata.get(
                            'finish_reason') == 'length':
                        return PolicyStop('blocked', 'pear_length_limit')
                    return PolicyStop('failed', 'pear_invalid_action')
            else:
                episode.llm_calls += 1
                episode.last_action = action

        if native:
            # The upstream loop tests the response mask before executing
            # even a valid JSON block. Include subsequent observation tokens.
            session = episode.session
            if (self.response_budget is not None
                    and session.initial_prompt_tokens is not None
                    and session.last_completed_prompt_tokens +
                    session.last_completed_output_tokens -
                    session.initial_prompt_tokens >= self.response_budget):
                return PolicyStop('blocked', 'pear_response_budget')
            out_chunk = np.asarray([[
                action[part][key] for part, keys in controller.SCHEMA.items()
                for key in keys
            ]],
                                   dtype=np.float32)
        else:
            hold = action is None
            if hold:
                action = {
                    part: dict.fromkeys(keys, 0.0)
                    for part, keys in controller.SCHEMA.items()
                }
            ee_chunk, left_cmd, right_cmd = controller.plan_ee_chunk(
                left_link_pose=left_pose,
                right_link_pose=right_pose,
                left_gripper_01=left_grip,
                right_gripper_01=right_grip,
                action=action,
                prev_left_grip_cmd=episode.left_grip_cmd,
                prev_right_grip_cmd=episode.right_grip_cmd,
                settle_steps=0 if hold else self.settle_steps,
                max_steps=1 if hold else self.max_chunk_steps)
            if not hold:
                episode.left_grip_cmd = left_cmd
                episode.right_grip_cmd = right_cmd
            out_chunk = (
                self._ee_chunk_to_joint_chunk(ee_chunk, states)
                if self.action_mode == 'joint' else ee_chunk)
        if (self._last_trace_call is not None
                and self.trace_writer is not None):
            self.trace_writer.finish_call(self._last_trace_call, out_chunk)
            self._last_trace_call = None
        return torch.from_numpy(out_chunk).unsqueeze(0)


@VLAS.register_module()
class PearVLA(_HostedToolCallingVLA):
    """Run a hosted PEAR policy with the controller for its embodiment.

    Reference implementation
    https://github.com/mit-han-lab/pear at revision
    88675f7f3bea834d474fe33d41bb294b1798a1bc
    Weights: https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR
    """

    requires_checkpoint = False
    stateful_episode = True

    POLICY_TYPES = {
        'libero': PearLiberoPolicy,
        'robodojo': PearRobodojoPolicy,
    }
