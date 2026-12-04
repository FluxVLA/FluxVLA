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
"""Local, subtask-supervised VLM backend for the ordinary planner interface."""

import json
import math
import re
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from fluxvla.engines.utils.name_map import str_to_dtype
from fluxvla.engines.utils.root import PLANNERS
from .backends import _planner_camera_observation, _validate_image_keys


def _memory_count(record, key):
    value = record.get(key, 0)
    if type(value) is not int or value < 0:
        raise ValueError(f'Agent memory {key} must be a nonnegative integer')
    return value


def _memory_instruction(record, tokenizer):
    if not isinstance(record, Mapping):
        raise ValueError('Agent memory subtask must be a mapping')
    instruction = record.get('instruction')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Agent memory requires a literal subtask instruction')
    tokens = tokenizer.encode(instruction, add_special_tokens=False)
    if any(token in tokenizer.all_special_ids for token in tokens):
        raise ValueError('Agent memory instruction contains special tokens')
    return instruction


def _prepare_agent_memory(feedback, goal, tokenizer, image_keys, max_tokens):
    """Project owned execution evidence; prune records, never prompt tokens.

    No raw feedback, simulator facts, paths, bookkeeping IDs, or assumed
    completion enters the prompt. Current/pending instructions and total
    execution counters survive pruning; old optional records are dropped.
    """
    agent = feedback.get('agent_memory') if isinstance(feedback,
                                                       Mapping) else None
    memory = agent.get('memory') if isinstance(agent, Mapping) else None
    if (not isinstance(memory, Mapping)
            or type(memory.get('schema_version')) is not int
            or memory['schema_version'] != 1):
        raise ValueError('Memory-aware local planner requires '
                         "feedback['agent_memory'] from AgentHarness")
    if (not isinstance(memory.get('goal'), str)
            or memory['goal'].strip() != goal.strip()):
        raise ValueError('Agent memory goal does not match the current goal')
    active = agent.get('active_candidate')
    if active is not None:
        active = dict(
            instruction=_memory_instruction(active, tokenizer),
            confirmed_chunks=_memory_count(agent, 'active_executed_chunks'),
            completion='unverified')
    pending = memory.get('pending')
    if pending is not None:
        pending = dict(
            instruction=_memory_instruction(pending, tokenizer),
            predicted_horizon=_memory_count(pending, 'horizon'),
            execution='unknown')
    summaries = memory.get('subtask_summaries', [])
    events = memory.get('recent_events', [])
    if not isinstance(summaries,
                      (list, tuple)) or not isinstance(events, (list, tuple)):
        raise ValueError('Agent memory summaries/events must be sequences')
    recent_subtasks = [
        dict(
            instruction=_memory_instruction(item, tokenizer),
            confirmed_chunks=_memory_count(item, 'executed_chunks'),
            confirmed_steps=_memory_count(item, 'executed_steps'),
            completion='unverified') for item in summaries[-8:]
    ]
    recent_actions = []
    for item in events[-8:]:
        if not isinstance(item, Mapping):
            raise ValueError('Agent memory event must be a mapping')
        event = item.get('event')
        if event not in ('actions_issued', 'actions_acknowledged',
                         'actions_cancelled'):
            continue
        action = dict(
            event=event, instruction=_memory_instruction(item, tokenizer))
        if event == 'actions_issued':
            action.update(
                predicted_horizon=_memory_count(item, 'horizon'),
                execution='unknown')
        else:
            action.update(
                confirmed_steps=_memory_count(item, 'executed_steps'),
                completion='unverified')
        recent_actions.append(action)
    evidence = memory.get('observation_evidence') or {}
    if not isinstance(evidence, Mapping):
        raise ValueError('Agent memory observation evidence must be a mapping')
    state = evidence.get('state', 'unknown')
    if state not in ('changed', 'no_observed_change', 'unknown'):
        raise ValueError('Invalid agent memory visual-change state')
    differences = evidence.get('camera_mean_absolute_change', {})
    if not isinstance(differences, Mapping):
        raise ValueError('Agent memory camera changes must be a mapping')
    changes = {}
    for key in image_keys:
        if key not in differences:
            continue
        value = differences[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError('Invalid agent memory camera-change value')
        changes[key] = round(value, 5)
    context = dict(
        active_subtask=active,
        issued_chunks=_memory_count(memory, 'issued_chunks'),
        confirmed_chunks=_memory_count(memory, 'executed_chunks'),
        confirmed_steps=_memory_count(memory, 'executed_steps'),
        pending_action=pending,
        recent_subtasks=recent_subtasks,
        recent_actions=recent_actions,
        visual_change=dict(state=state, camera_mean_absolute_change=changes),
        no_change_chunks=_memory_count(agent, 'no_change_chunks'),
        semantic_progress='unknown',
        completion='unknown',
        omitted_subtasks=max(0,
                             len(summaries) - len(recent_subtasks)),
        omitted_actions=sum(
            isinstance(item, Mapping) and item.get('event') in (
                'actions_issued', 'actions_acknowledged', 'actions_cancelled')
            for item in events[:-8]))
    while True:
        text = json.dumps(
            context,
            ensure_ascii=False,
            allow_nan=False,
            separators=(',', ':'))
        count = len(tokenizer.encode(text, add_special_tokens=False))
        if count <= max_tokens:
            return context, text, count
        if recent_subtasks:
            recent_subtasks.pop(0)
            context['omitted_subtasks'] += 1
        elif recent_actions:
            recent_actions.pop(0)
            context['omitted_actions'] += 1
        else:
            raise ValueError('Agent memory core exceeds memory_max_tokens; '
                             'increase the memory budget')


def resolve_planner_checkpoint(path):
    """Resolve a published FluxVLA checkpoint; never load base HF weights."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        published = path / 'latest-checkpoint.safetensors'
        if published.is_symlink() and published.is_file():
            return published.resolve()
        checkpoints = []
        for candidate in path.glob('step-*.safetensors'):
            match = re.fullmatch(r'step-(\d+)-.+\.safetensors', candidate.name)
            if match and candidate.is_file():
                checkpoints.append((int(match[1]), candidate.name, candidate))
        if not checkpoints:
            raise FileNotFoundError(f'No planner checkpoints in {path}')
        return max(checkpoints)[-1]
    if not path.is_file():
        raise FileNotFoundError(f'Planner checkpoint not found: {path}')
    if path.suffix != '.safetensors':
        raise ValueError('Local VLM planner requires a full FluxVLA '
                         '.safetensors checkpoint, not a LoRA adapter')
    return path


class _CandidateTrie:
    """Decode only literal candidate texts, not IDs or fuzzy replacements."""

    def __init__(self, tokenizer, candidates, eos_token_id, max_new_tokens):
        self.root = {}
        self.choices = {}
        self.texts = {}
        self.longest = 0
        seen_ids = set()
        for candidate in candidates:
            choice = candidate.get('choice')
            instruction = candidate.get('instruction')
            if (not isinstance(choice, str) or not choice
                    or choice in {'blocked', 'request_finish'}
                    or choice in seen_ids or not isinstance(instruction, str)
                    or not instruction.strip()):
                raise ValueError('Expected distinct candidate IDs and literal '
                                 'training instructions')
            seen_ids.add(choice)
            if instruction in self.texts:
                raise ValueError('Duplicate candidate instructions')
            ids = tokenizer.encode(instruction, add_special_tokens=False)
            if not ids or any(token in tokenizer.all_special_ids
                              for token in ids):
                raise ValueError('Candidate text contains special tokens')
            # No punctuation/case/semantic normalization: preserve VLA labels.
            decoded = tokenizer.decode(
                ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False)
            if decoded != instruction:
                raise ValueError('Candidate tokenizer does not preserve the '
                                 'literal training instruction')
            sequence = tuple(ids) + (eos_token_id, )
            if sequence in self.choices:
                raise ValueError('Candidates have ambiguous token sequences')
            self.choices[sequence] = choice
            self.texts[instruction] = choice
            self.longest = max(self.longest, len(sequence))
            node = self.root
            for token in sequence:
                node = node.setdefault(token, {})
        if not self.choices:
            raise ValueError('Local planner requires current-task candidates')
        if self.longest > max_new_tokens:
            raise ValueError(
                f'Training candidates need up to {self.longest} '
                f'tokens including EOS; raise max_new_tokens '
                f'above {max_new_tokens}. No labels were dropped.')

    def allowed_tokens(self, prompt_length):

        def allowed(batch_id, input_ids):
            if batch_id != 0:
                raise ValueError(
                    'Local planner supports one snapshot at a time')
            node = self.root
            for token in input_ids[prompt_length:].tolist():
                if token not in node:
                    raise ValueError(
                        'Generation left the candidate token trie')
                node = node[token]
            if not node:
                raise ValueError('Generation continued after candidate EOS')
            return list(node)

        return allowed


@PLANNERS.register_module()
class LocalVLMSubtaskPlanner:
    """Current cameras + goal (+ optional memory) -> literal subtask -> ID.

    Uses the saved native architecture/processor and strict full checkpoint
    loading. No API, simulator predicates, candidate list in the prompt, or
    training frame/episode index enters the VLM. The vocabulary constraint
    acts only during decoding. These SFT labels do not train task completion,
    so this backend deliberately supports completion_mode='disabled' only.
    AgentHarness can opt into bounded execution-memory text; ordinary SFT
    and per-request inference retain their original history-free prompt.
    """

    def __init__(self,
                 checkpoint_path,
                 assets_path=None,
                 image_keys=('cam_high', 'cam_left_wrist', 'cam_right_wrist'),
                 processor_type='qwen3_5',
                 image_max_pixels=262144,
                 max_input_tokens=4096,
                 max_new_tokens=256,
                 device=None,
                 torch_dtype='bf16',
                 attn_implementation='sdpa',
                 constrained_decoding=True,
                 completion_mode='disabled',
                 use_agent_memory=False,
                 memory_max_tokens=1024):
        if completion_mode != 'disabled':
            raise ValueError('Subtask-only VLM checkpoints cannot judge '
                             'completion; use completion_mode="disabled"')
        if type(max_new_tokens) is not int or max_new_tokens < 2:
            raise ValueError('max_new_tokens must be an integer of at least 2')
        if type(constrained_decoding) is not bool:
            raise ValueError('constrained_decoding must be a boolean')
        if type(use_agent_memory) is not bool:
            raise ValueError('use_agent_memory must be a boolean')
        if type(memory_max_tokens) is not int or memory_max_tokens < 1:
            raise ValueError('memory_max_tokens must be a positive integer')
        self.completion_mode = completion_mode
        self.image_keys = _validate_image_keys(image_keys)
        if not self.image_keys:
            raise ValueError('Local VLM planner requires camera image_keys')
        self.checkpoint_path = resolve_planner_checkpoint(checkpoint_path)
        self.assets_path = (
            Path(assets_path).expanduser().resolve() if assets_path else
            self.checkpoint_path.parent.parent / 'vlm_assets')
        if not (self.assets_path / 'config.json').is_file():
            raise FileNotFoundError(
                'Missing saved VLM architecture/processor '
                f'in {self.assets_path}; specify assets_path')
        self.device = torch.device(
            device or (f'cuda:{torch.cuda.current_device()}'
                       if torch.cuda.is_available() else 'cpu'))
        self.dtype = str_to_dtype(torch_dtype)
        if self.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError('Planner torch_dtype must be fp32, bf16 or fp16')
        self.max_new_tokens = max_new_tokens
        self.constrained_decoding = constrained_decoding
        self.use_agent_memory = use_agent_memory
        self.memory_max_tokens = memory_max_tokens
        self._candidate_key = None
        self._trie = None
        self.last_prediction = None
        self.last_memory_context = None
        from fluxvla.transforms.vlm_transforms import ProcessVLMSFTInputs
        self.processor = ProcessVLMSFTInputs(
            processor_path=str(self.assets_path),
            processor_type=processor_type,
            image_max_pixels=image_max_pixels,
            truncation_max_length=max_input_tokens,
            enable_thinking=False,
            processor_kwargs=dict(local_files_only=True))
        # Load the saved processor now; a worker must not claim ready until
        # both model weights and its tokenizer are usable.
        self.processor._get_processor()
        self.model = self._load_model(attn_implementation, torch_dtype)
        print(
            f'[FluxVLA][local-vlm] ready checkpoint={self.checkpoint_path} '
            f'device={self.device} dtype={self.dtype} '
            f'agent_memory={self.use_agent_memory}',
            flush=True)

    def _load_model(self, attn_implementation, torch_dtype):
        from fluxvla.engines.utils.builder import build_vla_from_cfg

        # Architecture only: do NOT reload the original pretrained HF weights.
        with (self.assets_path / 'config.json').open() as source:
            architecture = json.load(source)
        model = build_vla_from_cfg(
            dict(
                type='VLMWrapper',
                vlm_backbone=dict(
                    type='CausalVLMBackbone',
                    model_config=architecture,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_implementation)))
        state = load_file(str(self.checkpoint_path), device='cpu')
        model.load_state_dict(state, strict=True)
        del state
        return model.requires_grad_(False).eval().to(self.device)

    def reset(self):
        # Vocabulary/tokenizer caches are stateless; no images or KV cache
        # survive reset, including the existing per-request serving mode.
        self.last_prediction = None
        self.last_memory_context = None

    @torch.inference_mode()
    def choose(self, *, goal, observation, facts, candidates, history,
               feedback):
        from fluxvla.transforms.subtask_vlm_transforms import \
            build_subtask_vlm_messages

        self.last_prediction = None
        self.last_memory_context = None
        if facts:
            raise ValueError('Local subtask planner must not receive facts')
        cameras = _planner_camera_observation(self.image_keys, observation)
        tokenizer = self.processor._get_processor().tokenizer
        memory_context, memory_text, memory_tokens = None, None, 0
        if self.use_agent_memory:
            if not isinstance(goal, str) or not goal.strip():
                raise ValueError('A nonempty whole-task goal is required')
            memory_context, memory_text, memory_tokens = _prepare_agent_memory(
                feedback, goal, tokenizer, self.image_keys,
                self.memory_max_tokens)
        messages = build_subtask_vlm_messages(
            goal, [Image.fromarray(cameras[key]) for key in self.image_keys],
            self.image_keys,
            memory_text=memory_text)
        # Only owned, projected agent_memory is used; arbitrary history,
        # feedback and observation['info'] never enter the model prompt.
        eos = self.processor.eos_token_id
        if type(eos) is not int:
            raise ValueError('Local planner requires one EOS token ID')
        key = tuple((c['choice'], c['instruction']) for c in candidates)
        if key != self._candidate_key:
            self._trie = _CandidateTrie(tokenizer, candidates, eos,
                                        self.max_new_tokens)
            self._candidate_key = key
        inputs = self.processor.encode_messages(messages)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        self.last_memory_context = memory_context
        prompt_length = inputs['input_ids'].shape[-1]
        options = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=eos,
            pad_token_id=eos,
            use_cache=True)
        if self.constrained_decoding:
            options['prefix_allowed_tokens_fn'] = self._trie.allowed_tokens(
                prompt_length)
        started = time.monotonic()
        with torch.autocast(
                self.device.type,
                dtype=self.dtype,
                enabled=self.dtype != torch.float32):
            sequences = self.model.generate_text(**inputs, **options)
        ids = sequences[0, prompt_length:].tolist()
        # A truncated prefix is never a valid completed instruction, even if
        # it is textually equal to a shorter candidate. Require its EOS.
        if not ids or ids[-1] != eos:
            raise RuntimeError('Local VLM generation ended without EOS; '
                               'increase max_new_tokens')
        text = tokenizer.decode(
            ids[:-1],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False)
        choice = self._trie.texts.get(text)
        if choice is None or (self.constrained_decoding and
                              self._trie.choices.get(tuple(ids)) != choice):
            raise ValueError('Local VLM output is not a current-task training '
                             f'candidate: {text!r}; no fuzzy fallback applied')
        self.last_prediction = dict(
            text=text,
            choice=choice,
            generated_tokens=len(ids),
            inference_time_s=time.monotonic() - started,
            constrained_decoding=self.constrained_decoding,
            agent_memory_used=self.use_agent_memory,
            memory_tokens=memory_tokens,
            input_tokens=prompt_length)
        return dict(choice=choice)
