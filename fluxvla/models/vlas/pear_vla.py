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

from __future__ import annotations
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from fluxvla.engines import VLAS, initialize_overwatch
from fluxvla.policies.vla_policy import PolicyStop
from . import pear_protocol as pear
from .openai_trace import OpenAITraceWriter
from .pear_protocol import (InvalidPearActionError, PearAssistantTurn,
                            PearEpisodeSession, PearTurnFrame, PearUserTurn,
                            encode_pear_image_data_url, format_pear_turn_text,
                            parse_pear_response,
                            parse_vllm_context_length_error,
                            render_pear_system_prompt)
from .pear_robolab_tokens import (PearRoboLabTokenRuntime,
                                  PearRoboLabTokenSession)
from .tool_calling_vla import _HostedToolCallingVLA

__all__ = ['PearVLA']

overwatch = initialize_overwatch(__name__)

_CACHE_MISS_PHRASES = ('cache miss for image', 'data is not provided')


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
        if not 0.0 < float(repetition_penalty) < float('inf'):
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

    def _encode_user_turn(self, state_json, images, camera_names):
        frames = tuple(
            PearTurnFrame(
                camera_name=name,
                data_url=encode_pear_image_data_url(
                    img,
                    image_format=self.image_format,
                    jpeg_quality=self.jpeg_quality),
            ) for name, img in zip(camera_names, images))
        return PearUserTurn(
            text=format_pear_turn_text(state_json, num_cameras=len(frames)),
            frames=frames,
        )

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
        user_turn = self._encode_user_turn(state_json, images, camera_names)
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


class PearRoboLabPolicy(_PearVLLMBasePolicy):
    """Emit one relative decision for RoboLab's simulator controller."""

    SCHEMA = {
        'arm': ('x', 'y', 'z', 'roll', 'pitch', 'yaw'),
        'gripper': ('width', )
    }
    CAMERAS = ('over_shoulder', 'wrist')

    def __init__(self,
                 *,
                 environment_prompt=pear.DEFAULT_PEAR_ROBOLAB_ENV_PROMPT,
                 camera_names=CAMERAS,
                 action_mode='pear',
                 use_official_rollout=False,
                 tokenizer_path=None,
                 ray_address=None,
                 ray_namespace=None,
                 rollout_actor=None,
                 max_prompt_tokens=4096,
                 **kwargs):
        super().__init__(environment_prompt=environment_prompt, **kwargs)
        if action_mode != 'pear' or tuple(camera_names) != self.CAMERAS:
            raise ValueError(
                'Expected native PEAR actions and RoboLab cameras')
        if not isinstance(use_official_rollout, bool):
            raise TypeError('use_official_rollout must be a boolean')
        if use_official_rollout and (
                self.response_budget is None or self.max_model_len is None or
                max_prompt_tokens + self.response_budget > self.max_model_len
                or self.max_output_tokens is not None or
                not self.enable_thinking or self.reasoning_effort is not None):
            raise ValueError(
                'Invalid token or thinking settings for official PEAR rollout')
        self.use_official_rollout = use_official_rollout
        self.tokenizer_path = tokenizer_path
        self.ray_address = ray_address
        self.ray_namespace = ray_namespace
        self.rollout_actor = rollout_actor
        self.max_prompt_tokens = max_prompt_tokens
        self._token_runtime = None
        self._sessions: OrderedDict[str, PearEpisodeSession
                                    | PearRoboLabTokenSession] = OrderedDict()

    def _query_robolab_tokens(self, session, state, views, names, episode_id):
        if self._token_runtime is None:
            self._token_runtime = PearRoboLabTokenRuntime(
                tokenizer_path=self.tokenizer_path
                or os.getenv('PEAR_TOKENIZER_PATH'),
                ray_address=self.ray_address or os.getenv('PEAR_RAY_ADDRESS'),
                ray_namespace=self.ray_namespace
                or os.getenv('PEAR_RAY_NAMESPACE'),
                actor_name=self.rollout_actor
                or os.getenv('PEAR_ROLLOUT_ACTOR'),
                max_model_len=self.max_model_len,
                timeout_s=self.request_timeout)
        runtime = self._token_runtime
        history_size = len(session.prompt_ids)
        session.build_input(runtime.builder, state, views, names,
                            self.max_prompt_tokens)
        remaining = session.remaining(self.response_budget)
        if remaining <= 0:
            raise _PearEpisodeExhaustedError(
                'PEAR response budget exhausted', finish_reason='budget')
        sampling = dict(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            logprobs=True,
            max_tokens=remaining)
        trace = self.trace_writer
        call = None
        if trace is not None:
            history = np.asarray(
                session.prompt_ids[:history_size], dtype='<i4')
            turn = self._encode_user_turn(state, views, names)
            call = trace.begin_call({
                'messages':
                PearEpisodeSession(session.system_prompt).build_messages(turn),
                'episode_id':
                episode_id,
                'history_tokens':
                history_size,
                'history_sha256':
                hashlib.sha256(history.tobytes()).hexdigest(),
                'appended_token_ids':
                session.prompt_ids[history_size:],
                'frame_count':
                len(session.images),
                'sampling_params':
                sampling,
                'state':
                state,
                'image_sha256': [
                    hashlib.sha256(frame.tobytes()).hexdigest()
                    for frame in session.images[-len(views):]
                ],
            })
        started = time.monotonic()
        try:
            output_ids, stop_reason = runtime.generate(session.prompt_ids,
                                                       session.images,
                                                       sampling)
            metadata = dict(
                stop_reason=stop_reason,
                input_tokens=len(session.prompt_ids),
                output_tokens=len(output_ids),
                latency_seconds=time.monotonic() - started)
            self.last_response_metadata = metadata
            if call is not None:
                trace.save_response(call, dict(token_ids=output_ids), metadata)
            self._llm_calls += 1
            if len(output_ids) > remaining:
                raise RuntimeError('PEAR rollout exceeded its token limit')
            if len(output_ids) == remaining:
                raise _PearEpisodeExhaustedError(
                    'PEAR response budget exhausted', finish_reason='budget')
            if stop_reason == 'length':
                raise _PearEpisodeExhaustedError(
                    'PEAR rollout reached its context limit',
                    finish_reason='context_length')
            action = session.accept_response(runtime.builder,
                                             runtime.tokenizer, output_ids,
                                             self.SCHEMA)
            if call is not None:
                trace.save_arguments(call, dict(targets=action))
            self._last_trace_call = call
            return action
        except Exception as exc:
            if call is not None:
                trace.fail_call(call, exc)
            raise

    def predict_action(self,
                       images,
                       task_description,
                       pear_state,
                       image_names=None,
                       reset_history=False,
                       episode_id=None,
                       **kwargs):
        del kwargs
        if not episode_id:
            raise ValueError('PEAR RoboLab requires an episode ID')
        task = self._unbatch_text(task_description)
        prompt = render_pear_system_prompt(task, self.environment_prompt,
                                           self.system_prompt_template)
        views = self._unbatch_images(images)
        names = self._unbatch_names(image_names, self.CAMERAS, len(views))
        if len(views) != 2 or tuple(names) != self.CAMERAS:
            raise ValueError('Expected the RoboLab shoulder and wrist images')
        state = self._unbatch_array(pear_state)
        if (state.shape != (7, ) or state.dtype.kind not in 'fiu'
                or not np.isfinite(state).all()):
            raise ValueError('Expected seven finite PEAR RoboLab state values')
        values = iter(state)
        state_json = {
            part: {name: float(next(values))
                   for name in fields}
            for part, fields in self.SCHEMA.items()
        }
        if reset_history:
            self._sessions[episode_id] = (
                PearRoboLabTokenSession(prompt) if self.use_official_rollout
                else PearEpisodeSession(prompt, episode_id=episode_id))
        session = self._sessions.get(episode_id)
        if session is None or session.system_prompt != prompt:
            raise RuntimeError(
                'PEAR RoboLab episode history is missing or changed')
        self._sessions.move_to_end(episode_id)
        if len(self._sessions) > self.max_active_sessions:
            self._sessions.popitem(last=False)
        token_mode = isinstance(session, PearRoboLabTokenSession)
        if not token_mode and len(session.turns) >= self.max_llm_calls:
            self._sessions.pop(episode_id)
            return PolicyStop('blocked', 'pear_turn_limit')
        try:
            if token_mode:
                decision = self._query_robolab_tokens(session, state_json,
                                                      views, names, episode_id)
            else:
                decision = self._query_pear_action(
                    session=session,
                    state_json=state_json,
                    images=views,
                    camera_names=names,
                    schema=self.SCHEMA,
                    task_description=task)
        except InvalidPearActionError as exc:
            self._sessions.pop(episode_id)
            if isinstance(exc, _PearEpisodeExhaustedError):
                if exc.finish_reason == 'timeout':
                    raise TimeoutError(
                        'PEAR inference deadline exceeded') from exc
                return PolicyStop('blocked', exc.finish_reason)
            if (not token_mode
                    and self.last_response_metadata.get('finish_reason')
                    == 'length'):
                return PolicyStop('blocked', 'pear_length_limit')
            return PolicyStop('failed', 'pear_invalid_action')
        except Exception:
            self._sessions.pop(episode_id)
            raise
        if (not token_mode and self.response_budget is not None
                and session.initial_prompt_tokens is not None
                and session.last_completed_prompt_tokens +
                session.last_completed_output_tokens -
                session.initial_prompt_tokens >= self.response_budget):
            self._sessions.pop(episode_id)
            return PolicyStop('blocked', 'pear_response_budget')

        with np.errstate(over='ignore'):
            row = np.asarray([[
                decision[part][name] for part, fields in self.SCHEMA.items()
                for name in fields
            ]],
                             dtype=np.float32)
        if not np.isfinite(row).all():
            self._sessions.pop(episode_id)
            return PolicyStop('failed', 'pear_invalid_action')
        if self._last_trace_call is not None and self.trace_writer is not None:
            self.trace_writer.finish_call(self._last_trace_call, row)
            self._last_trace_call = None
        return torch.from_numpy(row).unsqueeze(0)


@VLAS.register_module()
class PearVLA(_HostedToolCallingVLA):
    """Run a hosted PEAR policy with the controller for its embodiment.

    Protocol adapted from mit-han-lab/pear at 88675f7f.
    For the runtime checkout and patched verl, see docs/pear.md.
    Weights: https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR
    """

    requires_checkpoint = False
    stateful_episode = True

    POLICY_TYPES = {
        'robolab': PearRoboLabPolicy,
    }
