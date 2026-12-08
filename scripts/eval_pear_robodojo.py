#!/usr/bin/env python3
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
"""Closed-loop MIT PEAR evaluation on RoboDojo (Isaac Sim + ARX-X5).

Faithfully reproduces ``examples/eval/eval_robodojo.sh`` from
``mit-han-lab/pear`` (one episode per Isaac Sim ``AppLauncher`` process from a
pre-warmed portable Kit template + shared UJITSO cooked-mesh store, 32-seed
cuRobo IK closed-loop ``PearRobodojoClosedLoopController``, ``MAX_RESTARTS=2``
on ``EpisodeLost``, ``response_budget=256000``) while saving:
- multi-camera rollout ``.mp4`` videos (``head | left_wrist | right_wrist``),
- turn-by-turn ``<think>`` Chain-of-Thought JSON + Markdown transcripts,
- ``<output_dir>/pear_eval_viewer.html``, and
- ``<output_dir>/robodojo_summary.json`` broken down by task and split.

Designed to run directly inside RoboDojo's Isaac Sim Python environment
without requiring ``mmengine`` or FluxVLA's custom CUDA extensions.
"""

from __future__ import annotations
import argparse
import ctypes
import importlib.util
import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
import urllib.error
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image


def _load_vlas_modules() -> Tuple[Any, Any, Any]:
    """Load standalone PEAR protocol/controller/recorder modules directly."""
    vlas_dir = (
        Path(__file__).resolve().parents[1] / 'fluxvla' / 'models' / 'vlas')
    pkg_name = '_fluxvla_pear_standalone'
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(vlas_dir)]
        sys.modules[pkg_name] = pkg

    loaded = []
    for mod_stem in ('pear_protocol', 'pear_controllers', 'pear_cot_recorder'):
        full_name = f'{pkg_name}.{mod_stem}'
        if full_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full_name, vlas_dir / f'{mod_stem}.py')
            if spec is None or spec.loader is None:
                raise RuntimeError(f'Cannot load {vlas_dir / mod_stem}.py')
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
        loaded.append(sys.modules[full_name])
    return loaded[0], loaded[1], loaded[2]


pear_protocol, pear_controllers, pear_cot_recorder = _load_vlas_modules()

EPISODE_LOST_EXIT_CODE = 75
SERVER_ERROR_EXIT_CODE = 76
FAILED_EXIT_CODE = 1
MAX_RESTARTS = 2

CAMERA_NAME_BY_KEY: Dict[str, str] = {
    'cam_head': 'head',
    'cam_left_wrist': 'left_wrist',
    'cam_right_wrist': 'right_wrist',
}
CAMERA_NAMES: Tuple[str, ...] = tuple(CAMERA_NAME_BY_KEY.values())

SPLIT_LABEL_BY_SET: Dict[int, str] = {
    0: 'In-Distribution',
    1: 'Object Generalization',
    2: 'Environment Generalization',
}
TASK_GROUP_ID_BY_KEY: Dict[Tuple[str, int], int] = {
    ('general_pickup', 0): 0,
    ('general_pickup', 1): 1,
    ('general_pickup', 2): 2,
    ('align_blocks', 0): 3,
    ('align_blocks', 1): 4,
    ('align_blocks', 2): 5,
}

CACHE_MISS_PHRASES = ('cache miss for image', 'data is not provided')
CONTEXT_LIMIT_PHRASES = (
    'maximum context length',
    'max_model_len',
    'context length is',
    'context length exceeded',
)

CRASH_KIT_ARGS = (' --/crashreporter/url= --/structuredLog/enable=false'
                  ' --/crashreporter/log=false')
DENOISER_KIT_ARGS = (' --/log/level=warn --/log/outputStreamLevel=info'
                     ' --/log/channels/rtx.optixdenoising.plugin=info')
DENOISER_CREATED_LINE = b'Creating Optix'
DENOISER_FAILED_LINE = b'Failed to initialize OptixDenoiserContext'
OPENEXR_LIBRARIES = (
    'libcarb.imaging.plugin.so',
    '_omni_replicator_exrwriter.so',
)
OPENEXR_SET_THREAD_COUNT = '_ZN7Imf_3_220setGlobalThreadCountEi'
KIT_SUBDIRS = ('kit', 'xdg_cache', 'cuda', 'glcache', 'optix')


class _ImageCacheMissError(Exception):
    """Raised when vLLM evicted a previously cached image UUID."""


class _EpisodeTokenLimitError(Exception):
    """Raised when an episode reaches response_budget or context limit."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class _VLLMServerUnavailableError(RuntimeError):
    """Raised when all vLLM endpoints fail transport or 5xx retries."""


def task_group_id_and_label(
    task_name: str,
    layout_set: int,
) -> Tuple[int, str]:
    """Stable ``(task_id, label)`` for ``PearCotRecorder`` and HTML viewer."""
    key = (str(task_name), int(layout_set))
    if key in TASK_GROUP_ID_BY_KEY:
        tid = TASK_GROUP_ID_BY_KEY[key]
    else:
        tid = abs(hash(key)) % 90 + 10
    split_label = SPLIT_LABEL_BY_SET.get(
        int(layout_set), f'layout_set={int(layout_set)}')
    return tid, f'{task_name} (set {int(layout_set)}: {split_label})'


def _parse_int_ranges(ranges: str) -> List[int]:
    """Expand comma-separated inclusive ranges such as ``0-28,30-54``."""
    numbers: List[int] = []
    for part in str(ranges).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            first, last = part.split('-', 1)
            numbers.extend(range(int(first), int(last) + 1))
        else:
            numbers.append(int(part))
    return numbers


def load_robodojo_episodes(
    manifest_path: Path | str,
    *,
    tasks: Optional[Sequence[str]] = None,
    episode_indices: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Load and index RoboDojo episodes from PEAR's ``pickup_align_all.json``
    Cartesian-product schema (``{"env_class": ..., "env": [...]}``) or a flat
    list of ``{"env_args": {...}}`` records."""
    import itertools

    raw = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    raw_env_args: List[Dict[str, Any]] = []
    if isinstance(raw, Mapping) and 'env' in raw:
        products = (
            raw['env'] if isinstance(raw['env'], list) else [raw['env']])
        for product in products:
            keys = list(product.keys())
            values = [
                _parse_int_ranges(v) if isinstance(v, str) else list(v)
                for v in product.values()
            ]
            for combo in itertools.product(*values):
                raw_env_args.append(dict(zip(keys, combo)))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and 'env_args' in item:
                raw_env_args.append(dict(item['env_args']))
            elif isinstance(item, Mapping):
                raw_env_args.append(dict(item))
            else:
                raise ValueError(f'Unsupported episode entry: {item!r}')
    else:
        raise ValueError(
            f'Expected PEAR episode dict or JSON list in {manifest_path}')

    task_filter = {t.strip() for t in tasks if t.strip()} if tasks else None
    index_filter = ({int(i)
                     for i in episode_indices}
                    if episode_indices is not None else None)
    indexed_all: List[Dict[str, Any]] = []
    for global_idx, env_args in enumerate(raw_env_args):
        if index_filter is not None and global_idx not in index_filter:
            continue
        if task_filter and env_args['task_name'] not in task_filter:
            continue
        tid, group_label = task_group_id_and_label(env_args['task_name'],
                                                   int(env_args['layout_set']))
        indexed_all.append({
            'episode_index': global_idx,
            'task_group_id': tid,
            'task_group_label': group_label,
            'env_args': env_args,
        })
    if offset > 0:
        indexed_all = indexed_all[int(offset):]
    if limit is not None and int(limit) > 0:
        indexed_all = indexed_all[:int(limit)]
    return indexed_all


def aggregate_robodojo_results(
    results: Sequence[Mapping[str, Any]],
    *,
    expected_total: Optional[int] = None,
    model: str = '',
) -> Dict[str, Any]:
    """Compute overall, per-task, and per-layout-set success rates."""
    by_task: Dict[str, Dict[str, Any]] = {}
    by_split: Dict[str, Dict[str, Any]] = {}
    end_reasons: Dict[str, int] = {}
    total = len(results)
    successes = 0
    total_turns = 0
    total_steps = 0
    total_out_tokens = 0

    for rec in results:
        env_args = rec.get('env_args') or {}
        task_name = str(env_args.get('task_name', rec.get('task_name', '')))
        layout_set = int(env_args.get('layout_set', rec.get('layout_set', 0)))
        ok = bool(rec.get('success', False))
        reason = str(rec.get('end_reason') or 'unknown')
        end_reasons[reason] = end_reasons.get(reason, 0) + 1
        successes += int(ok)
        total_turns += int(rec.get('num_turns', 0))
        total_steps += int(rec.get('executed_steps', 0))
        total_out_tokens += int(rec.get('output_tokens', 0))

        t_bucket = by_task.setdefault(task_name, {
            'episodes': 0,
            'successes': 0,
            'by_layout_set': {},
        })
        t_bucket['episodes'] += 1
        t_bucket['successes'] += int(ok)

        ls_key = str(layout_set)
        ls_bucket = t_bucket['by_layout_set'].setdefault(
            ls_key, {
                'layout_set': layout_set,
                'label': SPLIT_LABEL_BY_SET.get(layout_set, ls_key),
                'episodes': 0,
                'successes': 0,
            })
        ls_bucket['episodes'] += 1
        ls_bucket['successes'] += int(ok)

        sp_key = f'{task_name}:set{layout_set}'
        sp_bucket = by_split.setdefault(
            sp_key, {
                'task_name': task_name,
                'layout_set': layout_set,
                'label': SPLIT_LABEL_BY_SET.get(layout_set, ls_key),
                'episodes': 0,
                'successes': 0,
            })
        sp_bucket['episodes'] += 1
        sp_bucket['successes'] += int(ok)

    for bucket in by_task.values():
        ep = max(1, int(bucket['episodes']))
        bucket['success_rate'] = round(100.0 * bucket['successes'] / ep, 3)
        for ls_bucket in bucket['by_layout_set'].values():
            lep = max(1, int(ls_bucket['episodes']))
            ls_bucket['success_rate'] = round(
                100.0 * ls_bucket['successes'] / lep, 3)

    for sp_bucket in by_split.values():
        sep = max(1, int(sp_bucket['episodes']))
        sp_bucket['success_rate'] = round(100.0 * sp_bucket['successes'] / sep,
                                          3)

    task_rates = [b['success_rate'] for b in by_task.values() if b['episodes']]
    return {
        'updated_at':
        time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model':
        model,
        'expected_episodes':
        expected_total,
        'completed_episodes':
        total,
        'successes':
        successes,
        'overall_episode_success_rate':
        (round(100.0 * successes / total, 3) if total else 0.0),
        'mean_task_success_rate':
        (round(float(np.mean(task_rates)), 3) if task_rates else 0.0),
        'avg_turns':
        round(total_turns / total, 2) if total else 0.0,
        'avg_control_steps':
        round(total_steps / total, 2) if total else 0.0,
        'avg_output_tokens':
        (round(total_out_tokens / total, 1) if total else 0.0),
        'by_task':
        by_task,
        'by_split':
        by_split,
        'end_reasons':
        end_reasons,
    }


def compose_robodojo_triptych(vision_dict: Mapping[str, Any], ) -> np.ndarray:
    """Tile ``head | left_wrist | right_wrist`` into an even-sized frame."""
    panels: List[np.ndarray] = []
    target_h: Optional[int] = None
    for cam_key in CAMERA_NAME_BY_KEY:
        arr = np.asarray(vision_dict[cam_key]['color'], dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if target_h is None:
            target_h = arr.shape[0]
        elif arr.shape[0] != target_h:
            new_w = max(2, int(round(arr.shape[1] * target_h / arr.shape[0])))
            arr = np.asarray(
                Image.fromarray(arr).resize((new_w, target_h)),
                dtype=np.uint8,
            )
        panels.append(arr)
    tiled = np.concatenate(panels, axis=1)
    h, w = tiled.shape[:2]
    tiled = tiled[:h - (h % 2), :w - (w % 2)]
    return np.ascontiguousarray(tiled)


class _PearVLLMHttpClient:
    """Lightweight OpenAI Chat Completions client matching ``PearVLA``."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = -1,
        repetition_penalty: float = 1.0,
        reasoning_effort: Optional[str] = 'xhigh',
        response_budget: int = 256000,
        max_output_tokens: Optional[int] = None,
        max_model_len: Optional[int] = 260096,
        jpeg_quality: int = 90,
        use_image_uuid_cache: bool = True,
        request_timeout: float = 2400.0,
        max_retries: int = 3,
        action_parse_retries: int = 2,
    ) -> None:
        raw_urls = [
            u.strip().rstrip('/') for u in str(base_url).split(',')
            if u.strip()
        ]
        if not raw_urls:
            raise ValueError('base_url must specify at least one endpoint')
        self.base_urls: Tuple[str, ...] = tuple(raw_urls)
        self.base_url = self.base_urls[0]
        self.model = str(model)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.reasoning_effort = reasoning_effort
        self.response_budget = int(response_budget)
        self.max_output_tokens = (None if max_output_tokens is None
                                  or int(max_output_tokens) <= 0 else
                                  int(max_output_tokens))
        self.max_model_len = (None if max_model_len is None or
                              int(max_model_len) <= 0 else int(max_model_len))
        self.jpeg_quality = int(jpeg_quality)
        self.use_image_uuid_cache = bool(use_image_uuid_cache)
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)
        self.action_parse_retries = int(action_parse_retries)

    def query_turn(
        self,
        session: Any,
        *,
        state: Mapping[str, Mapping[str, float]],
        images: Sequence[Image.Image],
        schema: Mapping[str, Tuple[str, ...]],
    ) -> Dict[str, Any]:
        frames = tuple(
            pear_protocol.PearTurnFrame(
                camera_name=cam_name,
                data_url=pear_protocol.encode_pear_jpeg_data_url(
                    img, jpeg_quality=self.jpeg_quality),
            ) for cam_name, img in zip(CAMERA_NAMES, images))
        pending_user = pear_protocol.PearUserTurn(
            text=pear_protocol.format_pear_turn_text(
                state, num_cameras=len(frames)),
            frames=frames,
        )

        last_err: Optional[Exception] = None
        for _parse_attempt in range(self.action_parse_retries + 1):
            max_tokens, limit_reason = session.compute_turn_max_tokens(
                response_budget=self.response_budget,
                max_output_tokens=self.max_output_tokens,
                max_model_len=self.max_model_len,
            )
            if limit_reason or max_tokens is None or int(max_tokens) <= 0:
                raise _EpisodeTokenLimitError(
                    limit_reason or 'budget',
                    f'Episode exhausted {limit_reason or "budget"} '
                    f'(response_budget={self.response_budget}, '
                    f'used_output={session.used_output_tokens})')

            t0 = time.monotonic()
            try:
                resp = self._send(
                    session,
                    pending_user,
                    max_tokens=max_tokens,
                    resend_cached_images=False)
            except _ImageCacheMissError:
                max_tokens_retry, retry_limit = (
                    session.compute_turn_max_tokens(
                        response_budget=self.response_budget,
                        max_output_tokens=self.max_output_tokens,
                        max_model_len=self.max_model_len,
                    ))
                if retry_limit or (max_tokens_retry or 0) <= 0:
                    raise _EpisodeTokenLimitError(
                        retry_limit or 'context_length',
                        'Episode exhausted context window on image resend')
                resp = self._send(
                    session,
                    pending_user,
                    max_tokens=max_tokens_retry,
                    resend_cached_images=True)
            latency = time.monotonic() - t0

            choice = (resp.get('choices') or [{}])[0]
            finish_reason = choice.get('finish_reason')
            usage = resp.get('usage') or {}
            in_tok = int(usage.get('prompt_tokens') or 0)
            out_tok = int(usage.get('completion_tokens') or 0)
            prompt_details = usage.get('prompt_tokens_details') or {}
            cached_tok = prompt_details.get('cached_tokens')

            session.record_attempt_usage(in_tok, out_tok)

            try:
                action, answer, reasoning = pear_protocol.parse_pear_response(
                    resp, schema)
            except pear_protocol.InvalidPearActionError as exc:
                last_err = exc
                _, next_limit = session.compute_turn_max_tokens(
                    response_budget=self.response_budget,
                    max_output_tokens=self.max_output_tokens,
                    max_model_len=self.max_model_len,
                )
                budget_done = next_limit in ('budget', 'context_length') or (
                    int(session.used_output_tokens) >= self.response_budget)
                if finish_reason == 'length' and budget_done:
                    raise _EpisodeTokenLimitError(
                        next_limit or 'budget',
                        f'Turn reached {next_limit or "budget"} limit '
                        f'(response_budget={self.response_budget})') from exc
                if finish_reason == 'length' and (
                        self.temperature == 0.0
                        or self.max_output_tokens is None or budget_done):
                    break
                continue

            session.append_completed_turn(
                pending_user,
                pear_protocol.PearAssistantTurn(
                    content=answer,
                    reasoning=reasoning,
                ),
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
            )
            return {
                'action':
                action,
                'reasoning':
                reasoning,
                'answer':
                answer,
                'latency_seconds':
                latency,
                'input_tokens':
                in_tok,
                'output_tokens':
                out_tok,
                'cached_tokens':
                (int(cached_tok) if cached_tok is not None else None),
                'finish_reason':
                finish_reason,
            }

        assert last_err is not None
        raise last_err

    def _send(
        self,
        session: Any,
        pending_user: Any,
        *,
        max_tokens: int,
        resend_cached_images: bool,
    ) -> Dict[str, Any]:
        messages = session.build_messages(
            pending_user,
            image_horizon=None,
            use_image_uuid_cache=self.use_image_uuid_cache,
            resend_cached_images=resend_cached_images,
            reasoning_field='reasoning',
        )
        chat_template_kwargs: Dict[str, Any] = {
            'enable_thinking': True,
            'preserve_thinking': True,
        }
        if self.reasoning_effort is not None:
            chat_template_kwargs['reasoning_effort'] = self.reasoning_effort

        extra_body = {
            'top_k': self.top_k,
            'repetition_penalty': self.repetition_penalty,
            'chat_template_kwargs': chat_template_kwargs,
        }
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': self.temperature,
            'top_p': self.top_p,
            'max_tokens': int(max_tokens),
            'stream': False,
            **extra_body,
            'extra_body': extra_body,
        }
        payload = json.dumps(body).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'Authorization': 'Bearer unused',
            'User-Agent': 'FluxVLA/PearRoboDojoEval',
        }
        clamped_once = False
        total_attempts = max(self.max_retries, len(self.base_urls) - 1)

        attempt = 0
        while attempt <= total_attempts:
            endpoint = self.base_urls[attempt % len(self.base_urls)]
            url = f'{endpoint}/chat/completions'
            req = urllib.request.Request(
                url, data=payload, headers=headers, method='POST')
            try:
                with urllib.request.urlopen(
                        req, timeout=self.request_timeout) as resp:
                    if endpoint != self.base_url:
                        self.base_url = endpoint
                    return json.loads(resp.read().decode('utf-8'))
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode('utf-8', errors='replace')
                low = err_txt.lower()
                if exc.code == 400 and all(p in low
                                           for p in CACHE_MISS_PHRASES):
                    raise _ImageCacheMissError(err_txt) from exc
                if exc.code == 400 and any(p in low
                                           for p in CONTEXT_LIMIT_PHRASES):
                    parsed_ctx = pear_protocol.parse_vllm_context_length_error(
                        err_txt)
                    if parsed_ctx is not None and not clamped_once:
                        max_ctx, actual_in_tok = parsed_ctx
                        self.max_model_len = max_ctx
                        session.pending_prompt_tokens = actual_in_tok
                        avail = max_ctx - actual_in_tok - 16
                        if avail > 0 and int(body['max_tokens']) > avail:
                            body['max_tokens'] = avail
                            payload = json.dumps(body).encode('utf-8')
                            clamped_once = True
                            continue
                    raise _EpisodeTokenLimitError('context_length',
                                                  err_txt[:500]) from exc
                retryable = exc.code in (408, 429) or 500 <= exc.code < 600
                if not retryable or attempt >= total_attempts:
                    if 500 <= exc.code < 600:
                        raise _VLLMServerUnavailableError(
                            f'vLLM HTTP {exc.code} from {endpoint}: '
                            f'{err_txt[:600]}') from exc
                    raise RuntimeError(
                        f'vLLM HTTP {exc.code}: {err_txt[:600]}') from exc
            except (urllib.error.URLError, TimeoutError,
                    ConnectionResetError) as exc:
                if attempt >= total_attempts:
                    raise _VLLMServerUnavailableError(
                        f'vLLM request failed across {self.base_urls}: '
                        f'{exc}') from exc
            time.sleep(1.5 * (2**min(attempt, 4)))
            attempt += 1
        raise AssertionError('unreachable')


# ---------------------------------------------------------------------------
# Worker mode: runs ONE Isaac Sim App (either warm-up or one RoboDojo episode)
# ---------------------------------------------------------------------------


def _configure_omni_mirror(mirror_url: str) -> None:
    if not mirror_url:
        return
    import omni.client
    for host in (
            'https://omniverse-content-production.s3.us-west-2.amazonaws.com',
            'https://omniverse-content-production.s3-us-west-2.amazonaws.com',
    ):
        res = omni.client.set_s3_configuration(
            host,
            bucket='omniverse-content-production',
            region='us-west-2',
            cloudfrontUrl=mirror_url,
            cloudfrontForList=False,
            writeConfig=False,
        )
        if res != omni.client.Result.OK:
            raise RuntimeError(
                f'omni.client.set_s3_configuration failed: {res}')


def _shrink_openexr_pools_best_effort() -> None:
    try:
        with open('/proc/self/maps', encoding='utf-8') as maps_f:
            paths = sorted({
                ln.split()[-1]
                for ln in maps_f if ln.rstrip().endswith(OPENEXR_LIBRARIES)
            })
        for path in paths:
            fn = getattr(
                ctypes.CDLL(path, mode=os.RTLD_NOLOAD),
                OPENEXR_SET_THREAD_COUNT,
                None,
            )
            if fn is not None:
                fn(2)
    except Exception:
        pass


def _wait_for_optix_denoiser(log_fd: int, app: Any) -> None:
    try:
        log_path = Path(os.readlink(f'/proc/self/fd/{log_fd}'))
        if not log_path.is_file():
            app.update()
            return
    except OSError:
        app.update()
        return

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        try:
            data = log_path.read_bytes()
        except OSError:
            break
        if DENOISER_CREATED_LINE in data:
            return
        if DENOISER_FAILED_LINE in data:
            raise RuntimeError(
                f'OptiX denoiser failed to init; see {log_path}')
        time.sleep(0.1)
    app.update()


def _build_robodojo_config(
    *,
    task_name: str,
    config_name: str,
    layout_set: int,
    random_seed: int,
) -> Any:
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, f'{config_name}.yml'))
    eval_cfg.update(
        task_name=task_name,
        num_envs=1,
        device_id=0,
        eval_batch=False,
        policy_name='external',
        seed=int(layout_set),
        physx_monitor_enabled=True,
        eval_num=1,
    )
    config = {
        name: load_yaml(
            os.path.join(ENV_CONFIG_PATH, name,
                         eval_cfg['config'][name] + '.yml'))
        for name in ('sim', 'scene', 'camera', 'robot')
    }
    config['task_env'] = load_yaml(
        task_registry.task_config_path(
            os.path.join(ROOT_DIR, 'task', BENCHMARK, 'config'), task_name))
    config['eval_cfg'] = eval_cfg
    config['deploy_cfg'] = {
        'policy_name': 'external',
        'port': 0,
        'host': '127.0.0.1',
    }
    cfg = OmegaConf.create(config)
    cfg.sim.scene.num_envs = 1
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=task_name)
    OmegaConf.update(
        cfg,
        'camera.default_frequency',
        cfg.eval_cfg.observation.collect_freq,
        force_add=True,
    )
    cfg.sim.seed = [int(random_seed)]
    return cfg


def _observe_checked(env: Any) -> Dict[str, Any]:
    from env.camera_manager.capture.render_sync import dispatcher_time
    prev_time = dispatcher_time()
    obs = env.get_obs()
    if dispatcher_time() in (None, prev_time):
        raise RuntimeError('RoboDojo camera dispatcher delivered no new frame')
    return obs


def _run_worker(args: argparse.Namespace) -> int:
    robodojo_root = Path(args.repo_root).resolve()
    sys.path[:0] = [str(robodojo_root), str(robodojo_root / 'XPolicyLab')]
    import utils.load_file
    expected_loader = (robodojo_root / 'utils' / 'load_file.py').resolve()
    if Path(utils.load_file.__file__).resolve() != expected_loader:
        raise RuntimeError(
            f'RoboDojo utils shadowed by {utils.load_file.__file__}')

    kit_args = (
        f' --portable --portable-root {Path(args.app_dir) / "kit"}'
        f' --/exts/omni.kit.registry.nucleus/cachePath='
        f'{Path(args.app_dir) / "kit" / "registry"}'
        f' --/UJITSO/datastore/localCachePath={args.mesh_store}'
        ' --/plugins/carb.tasking.plugin/suppressTaskException=false'
        f' --/renderer/multiGpu/enabled=false --/renderer/activeGpu={args.gpu}'
        ' --/physics/cudaDevice=0'
        ' --enable isaacsim.replicator.behavior'
        ' --enable isaacsim.sensors.camera'
        ' --/app/hangDetector/enabled=false' + DENOISER_KIT_ARGS +
        CRASH_KIT_ARGS)

    launcher_argv = [
        '--headless',
        '--device',
        'cpu',
        '--enable_cameras',
        '--kit_args',
        kit_args,
    ]
    sys.argv[1:] = launcher_argv
    os.chdir(robodojo_root)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from isaaclab.app import AppLauncher
    from src.eval_client.physx_warning_monitor import get_monitor

    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    kit_ns = app_parser.parse_args(launcher_argv)
    add_zero_delay_kit_args(kit_ns)

    stderr_fd = os.dup(2)
    monitor = get_monitor()
    monitor.start(enabled=True)
    read_fd, write_fd = os.pipe()
    subprocess.Popen(
        ['tee', '-a', monitor._mirror_path],
        stdin=read_fd,
        stdout=stderr_fd,
        stderr=stderr_fd,
        start_new_session=True,
    )
    for fd in (1, 2):
        os.dup(fd)
        os.dup2(write_fd, fd)
    os.close(read_fd)
    os.close(write_fd)

    orig_signal = signal.signal

    def _keep_crash_signals(signum: int, handler: Any) -> Any:
        if signum in (signal.SIGSEGV, signal.SIGABRT):
            return signal.getsignal(signum)
        return orig_signal(signum, handler)

    signal.signal = _keep_crash_signals
    try:
        launcher = AppLauncher(kit_ns)
    finally:
        signal.signal = orig_signal

    env = None
    video_writer = None
    try:
        _configure_omni_mirror(args.nvidia_mirror_url)
        _shrink_openexr_pools_best_effort()
        _wait_for_optix_denoiser(stderr_fd, launcher.app)

        from src.eval_client import eval_env
        from src.eval_client.physx_warning_monitor import PhysXBrokenError
        from utils.cluttered_generator import UnStableError
        from utils.save_file import VideoStreamWriter

        spec = json.loads(Path(args.episode_json).read_text(encoding='utf-8'))
        env_args = spec['env_args']
        task_name = str(env_args['task_name'])
        config_name = str(env_args['config_name'])
        layout_set = int(env_args['layout_set'])
        layout_id = int(env_args['layout_id'])
        random_seed = int(env_args['random_seed'])

        eval_env.WsModelClient = (
            lambda **kw: types.SimpleNamespace(call=lambda **ckw: None))
        cfg = _build_robodojo_config(
            task_name=task_name,
            config_name=config_name,
            layout_set=layout_set,
            random_seed=random_seed,
        )
        env = eval_env.create_eval_env(cfg, launcher.app)
        env._stream_vision = lambda env_idx, frame: None

        try:
            env.reset(seed=[layout_id])
        except (PhysXBrokenError, UnStableError) as exc:
            os.write(
                stderr_fd,
                f'EPISODE_LOST on reset: {exc}\n'.encode('utf-8'),
            )
            if env is not None:
                env.close()
            os._exit(EPISODE_LOST_EXIT_CODE)

        env.run_reward()
        if hasattr(env, 'get_score'):
            env.get_score()
        if env.is_episode_end():
            raise RuntimeError('reset produced a terminal initial scene')

        obs = _observe_checked(env)
        if args.warm_up:
            Path(args.result_json).write_text(
                json.dumps({
                    'warm_up': True,
                    'ok': True
                }) + '\n',
                encoding='utf-8',
            )
            env.close()
            env = None
            launcher.app.close()
            return 0

        controller = pear_controllers.PearRobodojoClosedLoopController(
            env, obs)
        instruction = str(obs['instruction'])
        system_prompt = pear_protocol.render_pear_system_prompt(
            instruction,
            environment_prompt=pear_protocol.DEFAULT_PEAR_ROBODOJO_ENV_PROMPT,
        )
        session = pear_protocol.PearEpisodeSession(system_prompt=system_prompt)
        client = _PearVLLMHttpClient(
            base_url=args.base_url,
            model=args.model,
            response_budget=args.response_budget,
            max_output_tokens=args.max_output_tokens,
            max_model_len=args.max_model_len,
            jpeg_quality=args.jpeg_quality,
            use_image_uuid_cache=not args.no_image_uuid_cache,
            request_timeout=args.request_timeout,
        )

        out_root = Path(args.output_dir).resolve()
        videos_dir = out_root / 'rollout_videos'
        videos_dir.mkdir(parents=True, exist_ok=True)
        ep_idx = int(spec['episode_index'])
        tmp_video_path = (
            videos_dir / f'.ep{ep_idx:03d}_{task_name}_set{layout_set}'
            f'_id{layout_id}.tmp.mp4')
        first_panel = compose_robodojo_triptych(obs['vision'])
        video_writer = VideoStreamWriter(
            str(tmp_video_path),
            height=first_panel.shape[0],
            width=first_panel.shape[1],
            channels=3,
            fps=12.0,
            is_rgb=True,
        )
        video_writer.append(first_panel)

        def _maybe_capture_motion_frame(step_i: int) -> None:
            if video_writer is None or (step_i + 1) % 4 != 0:
                return
            if bool(env.end_flag[0]) or (0 in env.unstable_envs):
                return
            try:
                env.obs_manager.render_for_capture()
                snap = env.obs_manager.get_obs(env_idx_list=[0])[0]
                video_writer.append(compose_robodojo_triptych(snap['vision']))
            except Exception:
                pass

        turns: List[Any] = []
        total_sim_steps = 0
        scene_broken = False
        end_reason = 'env'
        started_t = time.monotonic()

        for turn_idx in range(1, int(args.max_turns) + 1):
            cur_state = controller.state()
            cur_images = [
                Image.fromarray(obs['vision'][k]['color'])
                for k in CAMERA_NAME_BY_KEY
            ]
            try:
                turn_out = client.query_turn(
                    session,
                    state=cur_state,
                    images=cur_images,
                    schema=controller.SCHEMA,
                )
            except pear_protocol.InvalidPearActionError as exc:
                os.write(
                    stderr_fd,
                    f'PARSE_FAILURE ep={ep_idx} turn={turn_idx}: {exc}\n'.
                    encode('utf-8'),
                )
                end_reason = 'parse'
                break
            except _EpisodeTokenLimitError as exc:
                os.write(
                    stderr_fd,
                    f'BUDGET_LIMIT ep={ep_idx} turn={turn_idx}: {exc}\n'.
                    encode('utf-8'),
                )
                end_reason = exc.reason
                break

            action = turn_out['action']
            step_start = total_sim_steps
            try:
                outcome = controller.move(
                    action, step_callback=_maybe_capture_motion_frame)
                total_sim_steps += int(controller.last_steps_executed)
                if outcome != 'done':
                    obs = _observe_checked(env)
                    video_writer.append(
                        compose_robodojo_triptych(obs['vision']))
                elif not (0 in env.unstable_envs):
                    try:
                        env.obs_manager.render_for_capture()
                        snap = env.obs_manager.get_obs(env_idx_list=[0])[0]
                        video_writer.append(
                            compose_robodojo_triptych(snap['vision']))
                    except Exception:
                        pass
            except PhysXBrokenError:
                total_sim_steps += max(1, int(controller.last_steps_executed))
                outcome = 'done'
                scene_broken = True

            scene_unstable = scene_broken or (0 in env.unstable_envs)
            done = bool(env.end_flag[0]) or scene_unstable
            turns.append(
                pear_cot_recorder.PearTurnTrace(
                    turn_index=turn_idx,
                    sim_step_start=step_start,
                    state=cur_state,
                    reasoning=turn_out['reasoning'],
                    answer=turn_out['answer'],
                    action=action,
                    latency_seconds=float(turn_out['latency_seconds']),
                    input_tokens=turn_out['input_tokens'],
                    output_tokens=turn_out['output_tokens'],
                    cached_tokens=turn_out['cached_tokens'],
                    sim_steps_executed=int(controller.last_steps_executed),
                    controller_outcome=('done' if done else outcome),
                ))
            if done:
                end_reason = 'env'
                break
        else:
            end_reason = 'max_turns'

        duration_s = time.monotonic() - started_t
        scene_unstable = scene_broken or (0 in env.unstable_envs)
        done = bool(env.end_flag[0]) or scene_unstable
        success = bool(done and not scene_unstable and bool(env.success[0]))
        if scene_unstable:
            env_end_reason = 'unstable'
        elif success:
            env_end_reason = 'success'
        elif done and env.take_action_cnt[0] >= env.step_lim:
            env_end_reason = 'time_limit'
        elif done:
            env_end_reason = 'task_failure'
        else:
            env_end_reason = end_reason

        video_writer.close()
        video_writer = None
        final_video_path: Optional[Path] = None
        if success or args.save_failed_videos:
            final_video_path = (
                videos_dir /
                f'ep{ep_idx:03d}--{task_name}--set{layout_set}--id{layout_id}'
                f'--success={success}.mp4')
            os.replace(tmp_video_path, final_video_path)
        elif tmp_video_path.exists():
            tmp_video_path.unlink()

        pear_cot_recorder.write_pear_episode_artifacts(
            run_dir=str(out_root),
            cot_subdir='cot_traces',
            link_success_videos=True,
            rebuild_gallery=False,
            task_suite_name='robodojo_pickup_align',
            task_id=int(spec['task_group_id']),
            trial_id=layout_id,
            task_description=str(spec['task_group_label']),
            prompt_instruction=instruction,
            system_prompt=system_prompt,
            model=args.model,
            success=success,
            steps=total_sim_steps,
            duration_seconds=duration_s,
            turns=turns,
            video_path=str(final_video_path) if final_video_path else None,
            rank=int(args.gpu),
        )

        result_payload = {
            'episode_index': ep_idx,
            'env_args': env_args,
            'instruction': instruction,
            'success': success,
            'done': done,
            'end_reason': end_reason,
            'env_end_reason': env_end_reason,
            'num_turns': len(turns),
            'executed_steps': total_sim_steps,
            'take_action_cnt': int(env.take_action_cnt[0]),
            'duration_seconds': round(duration_s, 2),
            'input_tokens': int(session.used_input_tokens),
            'output_tokens': int(session.used_output_tokens),
            'video_path': str(final_video_path) if final_video_path else None,
        }
        Path(args.result_json).write_text(
            json.dumps(result_payload, indent=2) + '\n',
            encoding='utf-8',
        )
        env.close()
        env = None
    except _VLLMServerUnavailableError as exc:
        if video_writer is not None:
            try:
                video_writer.abort()
            except Exception:
                pass
        os.write(
            stderr_fd,
            f'VLLM_SERVER_UNAVAILABLE: {exc}\n{traceback.format_exc()}'.encode(
                'utf-8'),
        )
        os._exit(SERVER_ERROR_EXIT_CODE)
    except BaseException:
        if video_writer is not None:
            try:
                video_writer.abort()
            except Exception:
                pass
        os.write(
            stderr_fd,
            f'Worker failed:\n{traceback.format_exc()}'.encode('utf-8'),
        )
        os._exit(FAILED_EXIT_CODE)

    launcher.app.close()
    return 0


# ---------------------------------------------------------------------------
# Supervisor mode: runs local NVIDIA material mirror, template warm-up,
# 1-episode preflight, and parallel worker pool across all Sim GPUs
# ---------------------------------------------------------------------------


def _start_local_nvidia_mirror(
    mirror_root: Optional[Path],
) -> Tuple[Optional[ThreadingHTTPServer], str, set[str]]:
    missing: set[str] = set()
    if mirror_root is None or not mirror_root.is_dir():
        return None, '', missing

    class _MirrorHandler(SimpleHTTPRequestHandler):

        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def send_error(
            self,
            code: int,
            message: Optional[str] = None,
            explain: Optional[str] = None,
        ) -> None:
            if code == 404:
                missing.add(unquote(urlsplit(self.path).path))
            return super().send_error(code, message, explain)

    srv = ThreadingHTTPServer(
        ('127.0.0.1', 0),
        partial(_MirrorHandler, directory=str(mirror_root)),
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f'http://127.0.0.1:{srv.server_port}/', missing


def _query_gpu_uuids() -> Dict[int, str]:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True,
        timeout=15,
    )
    mapping: Dict[int, str] = {}
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        idx_s, uuid_s = [p.strip() for p in line.split(',', 1)]
        mapping[int(idx_s)] = uuid_s
    return mapping


def _try_start_mps_for_gpu(
    gpu_idx: int,
    gpu_uuid: str,
    mps_root: Path,
) -> Optional[Dict[str, str]]:
    mps_bin = shutil.which('nvidia-cuda-mps-control')
    if not mps_bin:
        return None
    pipe_dir = mps_root / f'gpu{gpu_idx}' / 'pipe'
    log_dir = mps_root / f'gpu{gpu_idx}' / 'log'
    pipe_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        'CUDA_VISIBLE_DEVICES': gpu_uuid,
        'CUDA_MPS_PIPE_DIRECTORY': str(pipe_dir),
        'CUDA_MPS_LOG_DIRECTORY': str(log_dir),
    }
    try:
        subprocess.run(
            [mps_bin, '-d'],
            env=env,
            check=True,
            timeout=15,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return {
            'CUDA_MPS_PIPE_DIRECTORY': str(pipe_dir),
            'CUDA_MPS_LOG_DIRECTORY': str(log_dir),
        }
    except Exception as exc:
        print(
            f'[supervisor] MPS unavailable on GPU {gpu_idx} ({exc}); '
            'using standard CUDA context sharing.',
            flush=True,
        )
        return None


def _prepare_app_dir(app_dir: Path, template_dir: Optional[Path]) -> None:
    shutil.rmtree(app_dir, ignore_errors=True)
    if template_dir is not None and template_dir.is_dir():
        shutil.copytree(template_dir, app_dir, symlinks=True)
    else:
        for sub in KIT_SUBDIRS:
            (app_dir / sub).mkdir(parents=True, exist_ok=True)
        (app_dir / 'kit' / 'registry').mkdir(parents=True, exist_ok=True)


def _spawn_worker_once(
    *,
    python_exe: str,
    script_path: Path,
    repo_root: Path,
    gpu_idx: int,
    gpu_uuid: str,
    mps_vars: Optional[Mapping[str, str]],
    app_dir: Path,
    mesh_store: Path,
    nvidia_mirror_url: str,
    spec: Mapping[str, Any],
    base_url: str,
    model: str,
    output_dir: Path,
    work_dir: Path,
    warm_up: bool,
    response_budget: int,
    max_output_tokens: Optional[int],
    max_model_len: Optional[int],
    max_turns: int,
    request_timeout: float,
    jpeg_quality: int,
    no_image_uuid_cache: bool,
    save_failed_videos: bool,
    timeout_s: float,
    attempt: int,
) -> Tuple[int, Optional[Dict[str, Any]], Path]:
    ep_idx = int(spec['episode_index'])
    tag = 'warmup' if warm_up else f'ep{ep_idx:03d}_try{attempt}'
    spec_file = work_dir / 'specs' / f'{tag}.json'
    res_file = work_dir / 'raw_results' / f'{tag}.json'
    log_file = output_dir / 'worker_logs' / f'{tag}_gpu{gpu_idx}.log'
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    res_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if res_file.exists():
        res_file.unlink()
    spec_file.write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')

    xdg_runtime = work_dir / 'xdg_runtime'
    xdg_runtime.mkdir(mode=0o700, parents=True, exist_ok=True)

    env = {
        **os.environ,
        **(mps_vars or {}),
        'CUDA_VISIBLE_DEVICES': gpu_uuid,
        'XDG_CACHE_HOME': str(app_dir / 'xdg_cache'),
        'CUDA_CACHE_PATH': str(app_dir / 'cuda'),
        '__GL_SHADER_DISK_CACHE_PATH': str(app_dir / 'glcache'),
        'OPTIX_CACHE_PATH': str(app_dir / 'optix'),
        'XDG_RUNTIME_DIR': str(xdg_runtime),
        'PYTHONPATH': f'{repo_root}:{repo_root / "XPolicyLab"}',
        'PYTHONNOUSERSITE': '1',
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'OMP_NUM_THREADS': '2',
        'MKL_NUM_THREADS': '2',
        'ACCEPT_EULA': 'Y',
        'OMNI_KIT_ACCEPT_EULA': 'YES',
        'NVIDIA_DRIVER_CAPABILITIES': 'all',
        'ROBODOJO_RUN_ID': f'pear_{tag}_{os.getpid()}',
    }

    cmd = [
        python_exe,
        '-u',
        str(script_path),
        '--mode',
        'worker',
        '--repo-root',
        str(repo_root),
        '--gpu',
        str(gpu_idx),
        '--app-dir',
        str(app_dir),
        '--mesh-store',
        str(mesh_store),
        '--nvidia-mirror-url',
        nvidia_mirror_url,
        '--episode-json',
        str(spec_file),
        '--result-json',
        str(res_file),
        '--output-dir',
        str(output_dir),
        '--base-url',
        base_url,
        '--model',
        model,
        '--response-budget',
        str(response_budget),
        '--max-turns',
        str(max_turns),
        '--request-timeout',
        str(request_timeout),
        '--jpeg-quality',
        str(jpeg_quality),
    ]
    if max_output_tokens is not None and int(max_output_tokens) > 0:
        cmd.extend(['--max-output-tokens', str(max_output_tokens)])
    if max_model_len is not None and int(max_model_len) > 0:
        cmd.extend(['--max-model-len', str(max_model_len)])
    if no_image_uuid_cache:
        cmd.append('--no-image-uuid-cache')
    if save_failed_videos:
        cmd.append('--save-failed-videos')
    if warm_up:
        cmd.append('--warm-up')

    with log_file.open('wb') as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return EPISODE_LOST_EXIT_CODE, None, log_file

    payload = None
    if rc == 0 and res_file.is_file():
        payload = json.loads(res_file.read_text(encoding='utf-8'))
    return rc, payload, log_file


def _run_supervisor(args: argparse.Namespace) -> int:
    python_exe = args.python_exe or sys.executable
    script_path = Path(__file__).resolve()
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    work_dir = Path(args.local_work_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    base_urls = [
        u.strip().rstrip('/') for u in str(args.base_url).split(',')
        if u.strip()
    ]
    if not base_urls:
        raise ValueError('--base-url must specify at least one endpoint')

    gpu_uuids = _query_gpu_uuids()
    if args.gpus:
        gpu_list = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    else:
        gpu_list = sorted(gpu_uuids.keys())
    for g in gpu_list:
        if g not in gpu_uuids:
            raise ValueError(f'GPU {g} not in visible NVML GPUs {gpu_uuids}')

    ep_indices = (
        _parse_int_ranges(args.episode_indices)
        if args.episode_indices else None)
    episodes = load_robodojo_episodes(
        args.episodes_json,
        tasks=(args.tasks.split(',') if args.tasks else None),
        episode_indices=ep_indices,
        limit=args.limit,
        offset=args.offset,
    )
    if not episodes:
        raise ValueError('No episodes matched the requested filter.')

    expected_ep_ids = {int(ep['episode_index']) for ep in episodes}
    # Resume support: skip episodes whose per-episode result JSON already
    # exists
    ep_results_dir = output_dir / 'episode_results'
    ep_results_dir.mkdir(parents=True, exist_ok=True)
    completed_by_idx: Dict[int, Dict[str, Any]] = {}
    for existing in sorted(ep_results_dir.glob('ep*.json')):
        try:
            rec = json.loads(existing.read_text(encoding='utf-8'))
            rec_idx = int(rec['episode_index'])
            if rec_idx not in expected_ep_ids:
                continue
            if args.retry_lost and str(rec.get('end_reason',
                                               '')).startswith('episode_lost'):
                continue
            completed_by_idx[rec_idx] = rec
        except Exception:
            continue

    pending = [
        ep for ep in episodes
        if int(ep['episode_index']) not in completed_by_idx
    ]
    print(
        f'[supervisor] Loaded {len(episodes)} RoboDojo episodes '
        f'({len(completed_by_idx)} already completed, {len(pending)} pending) '
        f'across GPUs={gpu_list} x apps_per_gpu={args.apps_per_gpu} '
        f'against {len(base_urls)} vLLM endpoint(s).',
        flush=True,
    )

    mirror_srv, mirror_url, missing_materials = _start_local_nvidia_mirror(
        args.nvidia_mirror_dir)
    if mirror_url:
        print(
            f'[supervisor] Local NVIDIA material mirror at {mirror_url}',
            flush=True)

    mesh_store = work_dir / 'mesh_store'
    mesh_store.mkdir(parents=True, exist_ok=True)

    mps_by_gpu: Dict[int, Optional[Dict[str, str]]] = {
        g: (_try_start_mps_for_gpu(g, gpu_uuids[g], work_dir / 'mps') if
            (args.enable_mps and int(args.apps_per_gpu) > 1) else None)
        for g in gpu_list
    }

    try:
        template_dir = work_dir / 'template_app'
        if pending:
            print(
                f'[supervisor] Warming up template Kit/OptiX/mesh cache on '
                f'GPU {gpu_list[0]}...',
                flush=True,
            )
            _prepare_app_dir(template_dir, None)
            t_warm = time.monotonic()
            rc, _, warm_log = _spawn_worker_once(
                python_exe=python_exe,
                script_path=script_path,
                repo_root=repo_root,
                gpu_idx=gpu_list[0],
                gpu_uuid=gpu_uuids[gpu_list[0]],
                mps_vars=mps_by_gpu[gpu_list[0]],
                app_dir=template_dir,
                mesh_store=mesh_store,
                nvidia_mirror_url=mirror_url,
                spec=pending[0],
                base_url=base_urls[0],
                model=args.model,
                output_dir=output_dir,
                work_dir=work_dir,
                warm_up=True,
                response_budget=args.response_budget,
                max_output_tokens=args.max_output_tokens,
                max_model_len=args.max_model_len,
                max_turns=args.max_turns,
                request_timeout=args.request_timeout,
                jpeg_quality=args.jpeg_quality,
                no_image_uuid_cache=args.no_image_uuid_cache,
                save_failed_videos=args.save_failed_videos,
                timeout_s=900.0,
                attempt=0,
            )
            if rc != 0:
                tail = (
                    warm_log.read_text(encoding='utf-8',
                                       errors='replace')[-4000:]
                    if warm_log.is_file() else '')
                raise RuntimeError(
                    f'Warm-up failed with exit={rc}; log={warm_log}\n{tail}')
            print(
                f'[supervisor] Template Kit cache warmed up in '
                f'{time.monotonic() - t_warm:.1f}s '
                f'(missing_materials={len(missing_materials)}).',
                flush=True,
            )
            if missing_materials:
                raise RuntimeError(f'Missing NVIDIA mirror materials: '
                                   f'{sorted(missing_materials)[:10]}')

        lock = threading.Lock()
        ep_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        for ep in pending:
            ep_queue.put(ep)
        fatal_errors: List[str] = []
        start_sem = threading.Semaphore(
            min(4,
                len(gpu_list) * args.apps_per_gpu))

        def _persist_summary(rebuild_html: bool = False) -> Dict[str, Any]:
            ordered = [
                completed_by_idx[k] for k in sorted(completed_by_idx.keys())
            ]
            summary = aggregate_robodojo_results(
                ordered,
                expected_total=len(episodes),
                model=args.model,
            )
            tmp_s = output_dir / '.robodojo_summary.json.tmp'
            tmp_s.write_text(
                json.dumps(summary, indent=2) + '\n', encoding='utf-8')
            os.replace(tmp_s, output_dir / 'robodojo_summary.json')
            if rebuild_html:
                pear_cot_recorder.rebuild_pear_eval_gallery(
                    output_dir, cot_subdir='cot_traces')
            return summary

        def _run_one_episode(
            slot_name: str,
            gpu_idx: int,
            spec: Dict[str, Any],
        ) -> None:
            ep_idx = int(spec['episode_index'])
            start_u = ep_idx % len(base_urls)
            ordered_urls = ','.join(base_urls[start_u:] + base_urls[:start_u])
            slot_app_dir = work_dir / 'slots' / slot_name
            last_log: Optional[Path] = None
            last_rc = -1

            for attempt in range(MAX_RESTARTS + 1):
                with start_sem:
                    _prepare_app_dir(slot_app_dir, template_dir)
                rc, payload, wlog = _spawn_worker_once(
                    python_exe=python_exe,
                    script_path=script_path,
                    repo_root=repo_root,
                    gpu_idx=gpu_idx,
                    gpu_uuid=gpu_uuids[gpu_idx],
                    mps_vars=mps_by_gpu[gpu_idx],
                    app_dir=slot_app_dir,
                    mesh_store=mesh_store,
                    nvidia_mirror_url=mirror_url,
                    spec=spec,
                    base_url=ordered_urls,
                    model=args.model,
                    output_dir=output_dir,
                    work_dir=work_dir,
                    warm_up=False,
                    response_budget=args.response_budget,
                    max_output_tokens=args.max_output_tokens,
                    max_model_len=args.max_model_len,
                    max_turns=args.max_turns,
                    request_timeout=args.request_timeout,
                    jpeg_quality=args.jpeg_quality,
                    no_image_uuid_cache=args.no_image_uuid_cache,
                    save_failed_videos=args.save_failed_videos,
                    timeout_s=float(args.episode_timeout),
                    attempt=attempt,
                )
                last_rc, last_log = rc, wlog
                if rc == 0 and payload is not None:
                    ep_out = ep_results_dir / f'ep{ep_idx:03d}.json'
                    ep_out.write_text(
                        json.dumps(payload, indent=2) + '\n',
                        encoding='utf-8',
                    )
                    with lock:
                        completed_by_idx[ep_idx] = payload
                        done_n = len(completed_by_idx)
                        summary = _persist_summary(
                            rebuild_html=(done_n %
                                          10 == 0 or done_n == len(episodes)))
                    env_args = payload['env_args']
                    print(
                        f'[EPISODE {done_n}/{len(episodes)}] '
                        f'ep={ep_idx:03d} {env_args["task_name"]} '
                        f'set={env_args["layout_set"]} '
                        f'id={env_args["layout_id"]} '
                        f'success={payload["success"]} '
                        f'turns={payload["num_turns"]} '
                        f'steps={payload["executed_steps"]} '
                        f'tok_out={payload["output_tokens"]} '
                        f'dt={payload["duration_seconds"]:.1f}s | '
                        f'running_sr='
                        f'{summary["overall_episode_success_rate"]:.2f}% '
                        'mean_task_sr='
                        f'{summary["mean_task_success_rate"]:.2f}%',
                        flush=True,
                    )
                    return

                print(
                    f'[WARN] ep={ep_idx:03d} ({spec["env_args"]}) failed/lost '
                    f'on {slot_name} (rc={rc}, attempt={attempt + 1}/'
                    f'{MAX_RESTARTS + 1}); log={wlog}',
                    flush=True,
                )
                if rc == SERVER_ERROR_EXIT_CODE:
                    time.sleep(5.0 * (attempt + 1))

            if last_rc == SERVER_ERROR_EXIT_CODE:
                raise RuntimeError(
                    f'vLLM server unavailable on ep={ep_idx:03d} after '
                    f'{MAX_RESTARTS + 1} attempts (not writing poisoned '
                    f'episode_lost result); log={last_log}')

            # After MAX_RESTARTS + 1 unstable/lost runs in a row, record as
            # unstable failure (never silently dropping an official episode)
            fallback = {
                'episode_index': ep_idx,
                'env_args': spec['env_args'],
                'instruction': '',
                'success': False,
                'done': True,
                'end_reason': f'episode_lost_rc{last_rc}',
                'env_end_reason': 'unstable',
                'num_turns': 0,
                'executed_steps': 0,
                'take_action_cnt': 0,
                'duration_seconds': 0.0,
                'input_tokens': 0,
                'output_tokens': 0,
                'video_path': None,
                'last_log': str(last_log) if last_log else None,
            }
            (ep_results_dir / f'ep{ep_idx:03d}.json').write_text(
                json.dumps(fallback, indent=2) + '\n', encoding='utf-8')
            with lock:
                completed_by_idx[ep_idx] = fallback
                _persist_summary(rebuild_html=False)

        # Preflight 1 full episode end-to-end before fanning out all workers
        if pending and not args.skip_preflight_episode:
            first_ep = ep_queue.get_nowait()
            print(
                f'[supervisor] Running 1-episode end-to-end preflight '
                f'(ep={first_ep["episode_index"]}, {first_ep["env_args"]})...',
                flush=True,
            )
            _run_one_episode(f'gpu{gpu_list[0]}_app0', gpu_list[0], first_ep)
            ep0_rec = completed_by_idx.get(int(first_ep['episode_index']))
            if (ep0_rec is None or str(ep0_rec.get(
                    'end_reason', '')).startswith('episode_lost')):
                log_tail = ''
                llog = ep0_rec.get('last_log') if ep0_rec else None
                if llog and Path(llog).is_file():
                    lines = Path(llog).read_text(
                        encoding='utf-8', errors='replace').splitlines()
                    log_tail = '\n--- worker log tail ---\n' + '\n'.join(
                        lines[-40:])
                raise RuntimeError(
                    f'Preflight episode failed: {ep0_rec}{log_tail}')
            print(
                '[supervisor] Preflight passed. Starting workers.', flush=True)

        def _slot_daemon(slot_name: str, gpu_idx: int) -> None:
            while not fatal_errors:
                try:
                    spec = ep_queue.get_nowait()
                except queue.Empty:
                    return
                try:
                    _run_one_episode(slot_name, gpu_idx, spec)
                except Exception as exc:
                    with lock:
                        fatal_errors.append(
                            f'{slot_name}: {exc}\n{traceback.format_exc()}')
                    return

        threads: List[threading.Thread] = []
        for gpu_idx in gpu_list:
            for app_i in range(int(args.apps_per_gpu)):
                sname = f'gpu{gpu_idx}_app{app_i}'
                t = threading.Thread(
                    target=_slot_daemon, args=(sname, gpu_idx), daemon=True)
                t.start()
                threads.append(t)

        for t in threads:
            t.join()

        if fatal_errors:
            raise RuntimeError('Worker fatal error:\n' +
                               '\n'.join(fatal_errors))

        final_summary = _persist_summary(rebuild_html=True)
        print(
            'ROBODOJO_FINAL_SUMMARY: ' + json.dumps(final_summary),
            flush=True,
        )
        return 0
    finally:
        if mirror_srv is not None:
            mirror_srv.shutdown()
            mirror_srv.server_close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--mode', choices=('supervisor', 'worker'), default='supervisor')
    p.add_argument(
        '--repo-root', required=True, help='Path to RoboDojo checkout')
    p.add_argument('--output-dir', required=True)
    p.add_argument(
        '--base-url',
        default='http://127.0.0.1:8000/v1',
        help='Comma-separated vLLM /v1 URLs')
    p.add_argument('--model', default='qwen3_8_27b')
    p.add_argument('--response-budget', type=int, default=256000)
    p.add_argument('--max-output-tokens', type=int, default=None)
    p.add_argument('--max-model-len', type=int, default=260096)
    p.add_argument('--max-turns', type=int, default=120)
    p.add_argument('--jpeg-quality', type=int, default=90)
    p.add_argument('--no-image-uuid-cache', action='store_true')
    p.add_argument('--save-failed-videos', action='store_true')
    p.add_argument('--request-timeout', type=float, default=2400.0)

    # Supervisor options
    p.add_argument('--episodes-json', default='')
    p.add_argument(
        '--tasks',
        default='',
        help='Optional comma-separated task_name filter')
    p.add_argument(
        '--episode-indices',
        default='',
        help='Optional global episode index filter (e.g. "23" or "5,23,175")',
    )
    p.add_argument(
        '--retry-lost',
        action='store_true',
        help='Re-run episode_lost_* records when resuming --output-dir',
    )
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument(
        '--gpus',
        default='',
        help='Comma-separated NVML GPU indices (default: all)')
    p.add_argument('--apps-per-gpu', type=int, default=2)
    p.add_argument(
        '--enable-mps',
        action='store_true',
        help='Opt-in CUDA MPS daemon per GPU (disabled by default '
        'for Vulkan-CUDA interop compatibility)')
    p.add_argument('--local-work-dir', default='/tmp/pear_robodojo_work')
    p.add_argument(
        '--nvidia-mirror-dir',
        type=Path,
        help='Optional directory containing a local NVIDIA material mirror.',
    )
    p.add_argument('--python-exe', default='')
    p.add_argument('--episode-timeout', type=float, default=2700.0)
    p.add_argument('--skip-preflight-episode', action='store_true')

    # Worker options
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--app-dir', default='')
    p.add_argument('--mesh-store', default='')
    p.add_argument('--nvidia-mirror-url', default='')
    p.add_argument('--episode-json', default='')
    p.add_argument('--result-json', default='')
    p.add_argument('--warm-up', action='store_true')
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode == 'worker':
        return _run_worker(args)
    return _run_supervisor(args)


if __name__ == '__main__':
    raise SystemExit(main())
