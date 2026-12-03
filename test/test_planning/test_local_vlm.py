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
"""Local planner contracts; no external API, checkpoint or simulator needed."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mmengine import Config
from PIL import Image
from safetensors.torch import save_file

from fluxvla.engines.utils.builder import build_from_cfg
from fluxvla.engines.utils.root import PLANNERS
from fluxvla.harness import AgentHarness
from fluxvla.planning.local_vlm import (LocalVLMSubtaskPlanner, _CandidateTrie,
                                        _prepare_agent_memory,
                                        resolve_planner_checkpoint)
from fluxvla.transforms import vlm_transforms
from fluxvla.transforms.subtask_vlm_transforms import \
    build_subtask_vlm_messages

CAMERAS = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
LABELS = [
    'The left arm grasped the block.',
    'The right arm placed the block on the bowl.'
]
CANDIDATES = [
    dict(choice=f'skill_{i:04d}', instruction=text)
    for i, text in enumerate(LABELS)
]
ROOT = Path(__file__).resolve().parents[2]


class Tokenizer:
    eos_token_id = 1
    all_special_ids = [0, 1]

    def encode(self, text, **kwargs):
        return [ord(char) + 2 for char in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(token - 2) for token in ids)


class Processor:
    tokenizer = Tokenizer()

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        ids = [101, 102]
        if getattr(self, 'encode_text', False):
            text = '\n'.join(part['text'] for message in messages
                             for part in message['content']
                             if part['type'] == 'text')
            ids = self.tokenizer.encode(text)
        return dict(
            input_ids=torch.tensor([ids]),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            pixel_values=torch.zeros(3, 12),
            image_grid_thw=torch.tensor([[1, 2, 2]] * 3),
            mm_token_type_ids=torch.zeros(1, len(ids), dtype=torch.long))


class Model:

    def __init__(self):
        self.calls = []
        self.text = LABELS[1]
        self.eos = True
        self.tokenizer = Tokenizer()

    def generate_text(self, **kwargs):
        self.calls.append(kwargs)
        ids = kwargs['input_ids'][0].tolist()
        target = self.tokenizer.encode(
            self.text, add_special_tokens=False) + ([1] if self.eos else [])
        for token in target:
            allowed = kwargs.get('prefix_allowed_tokens_fn')
            if allowed is not None:
                assert token in allowed(0, torch.tensor(ids))
            ids.append(token)
        return torch.tensor([ids])


@pytest.fixture
def local(tmp_path, monkeypatch, request):
    checkpoint = tmp_path / 'checkpoints/step-1-epoch-1.safetensors'
    checkpoint.parent.mkdir()
    checkpoint.touch()
    assets = tmp_path / 'vlm_assets'
    assets.mkdir()
    (assets / 'config.json').write_text('{}')
    processor, model = Processor(), Model()
    loads = Mock(return_value=processor)
    monkeypatch.setattr(vlm_transforms, 'get_processor_for_vlm', loads)
    model_loads = Mock(return_value=model)
    monkeypatch.setattr(LocalVLMSubtaskPlanner, '_load_model', model_loads)
    planner = build_from_cfg(
        dict(
            type='LocalVLMSubtaskPlanner',
            checkpoint_path=str(checkpoint),
            torch_dtype='fp32',
            device='cpu',
            **getattr(request, 'param', {})), PLANNERS)
    return planner, processor, model, loads, model_loads


def request(candidates=None):
    return dict(
        goal='Stack the blocks.',
        observation={
            name: np.full((4, 4, 3), index, dtype=np.uint8)
            for index, name in enumerate(CAMERAS)
        },
        facts={},
        candidates=candidates or CANDIDATES,
        history=[dict(instruction='do not put history into input')],
        feedback=dict(answer='do not put feedback into input'))


def test_registered_local_backend_matches_training_prompt_and_reuses_weights(
        local, monkeypatch):
    # An image object's address is not part of the model's text input.
    monkeypatch.setattr(Image.Image, '__repr__', lambda _: '<Image at 0x999>')
    planner, processor, model, loads, model_loads = local
    req = request()
    req['observation'].update(
        frame_index=999,
        reward=1,
        success=True,
        annotation='do not expose labels')
    output = planner.choose(**req)
    assert output == dict(choice='skill_0001')
    assert planner.last_prediction['text'] == LABELS[1]
    messages, options = processor.calls[-1]
    assert [message['role'] for message in messages] == ['user']
    content = messages[0]['content']
    assert [part['text'] for part in content if part['type'] == 'text'
            ] == ['Camera: ' + name for name in CAMERAS] + [
                build_subtask_vlm_messages(req['goal'], [
                    part['image']
                    for part in content if part['type'] == 'image'
                ], CAMERAS)[0]['content'][-1]['text']
            ]
    rendered = '\n'.join(part['text'] for message in messages
                         for part in message['content']
                         if part['type'] == 'text')
    assert all(text not in rendered for text in LABELS)
    assert 'skill_000' not in rendered and 'do not' not in rendered
    assert '999' not in rendered and 'success' not in rendered
    assert options['enable_thinking'] is False
    assert options['add_generation_prompt'] is True
    inputs = model.calls[0]
    assert 'labels' not in inputs
    assert inputs['image_grid_thw'].shape == (3, 3)
    assert inputs['mm_token_type_ids'].shape == (1, 2)
    assert inputs['do_sample'] is False and inputs['num_beams'] == 1
    original_trie = planner._trie
    planner.reset()
    assert planner.last_prediction is None
    planner.choose(**request())
    # Vocabulary cache, not episode state.
    assert planner._trie is original_trie
    assert len(processor.calls) == len(model.calls) == 2
    assert loads.call_count == model_loads.call_count == 1
    assert loads.call_args.kwargs['local_files_only'] is True


def test_task_candidate_switch_does_not_keep_previous_ids(local):
    planner, _, model, _, _ = local
    planner.choose(**request())
    planner.reset()
    changed = [dict(choice='different_task_id', instruction=LABELS[1])]
    assert planner.choose(**request(changed)) == dict(
        choice='different_task_id')
    assert len(model.calls) == 2


def test_harness_retains_execution_memory_without_changing_local_sft_prompt(
        local):
    planner, processor, model, loads, model_loads = local
    harness = AgentHarness(
        CAMERAS, min_subtask_chunks=1, switch_confirmations=1)
    harness.reset('Stack the blocks.')
    req = request()
    harness.observe(req['observation'], 0)
    choice = harness.choose(planner, **req)
    assert choice == dict(choice='skill_0001')
    harness.issue(CANDIDATES[1], 1, 8, 0)
    harness.acknowledge(3)
    harness.observe(req['observation'], 3)
    assert harness.choose(planner, **req) == choice
    assert harness.memory.executed_steps == 3
    assert harness.memory.outcomes['skill_0001']['completion'] == 'unverified'
    assert len(processor.calls) == len(model.calls) == 2
    for messages, _ in processor.calls:
        content = messages[0]['content']
        expected = build_subtask_vlm_messages(
            req['goal'],
            [part['image']
             for part in content if part['type'] == 'image'], CAMERAS)
        assert messages == expected
        assert 'agent_memory' not in repr(messages)
        assert 'skill_000' not in repr(messages) and 'do not' not in repr(
            messages)
    assert loads.call_count == model_loads.call_count == 1


@pytest.mark.parametrize(
    'local', [dict(use_agent_memory=True, memory_max_tokens=4096)],
    indirect=True)
def test_harness_memory_reaches_messages_and_model_input_tokens(local):
    planner, processor, model, loads, model_loads = local
    processor.encode_text = True
    harness = AgentHarness(
        CAMERAS, min_subtask_chunks=1, switch_confirmations=1)
    req = request()
    harness.reset(req['goal'])
    harness.observe(req['observation'], 0)
    choice = harness.choose(planner, **req)
    assert choice == dict(choice='skill_0001')
    first_length = model.calls[-1]['input_ids'].shape[-1]
    assert planner.last_memory_context['active_subtask'] is None
    harness.issue(CANDIDATES[1], 1, 8, 0)
    harness.acknowledge(3)
    harness.observe(req['observation'], 3)
    assert harness.choose(planner, **req) == choice
    context = planner.last_memory_context
    assert context['active_subtask']['instruction'] == LABELS[1]
    assert context['active_subtask']['confirmed_chunks'] == 1
    assert context['confirmed_steps'] == 3
    assert context['pending_action'] is None
    assert context['completion'] == 'unknown'
    assert context['recent_subtasks'][0]['completion'] == 'unverified'
    content = processor.calls[-1][0][0]['content']
    assert sum(part['type'] == 'image' for part in content) == 3
    memory_text = content[-2]['text'].split('\n', 1)[1]
    assert json.loads(memory_text) == context
    assert 'Using only the current' not in content[-1]['text']
    encoded = model.calls[-1]['input_ids'][0].tolist()
    actual_model_text = processor.tokenizer.decode(encoded)
    assert memory_text in actual_model_text
    assert '"confirmed_steps":3' in actual_model_text
    assert len(encoded) > first_length
    assert 'do not put' not in actual_model_text
    assert 'skill_000' not in actual_model_text
    assert planner.last_prediction['agent_memory_used']
    assert planner.last_prediction['input_tokens'] == len(encoded)
    assert planner.last_prediction['memory_tokens'] <= 4096
    assert len(model.calls) == len(processor.calls) == 2
    assert model.calls[-1]['image_grid_thw'].shape == (3, 3)
    # Episode reset removes model-visible history too, without reloading.
    harness.reset(req['goal'])
    planner.reset()
    assert planner.last_memory_context is None
    harness.observe(req['observation'], 0)
    harness.choose(planner, **req)
    assert planner.last_memory_context['confirmed_steps'] == 0
    assert planner.last_memory_context['recent_subtasks'] == []
    assert loads.call_count == model_loads.call_count == 1


@pytest.mark.parametrize('local', [dict(use_agent_memory=True)], indirect=True)
def test_native_multimodal_processor_encodes_memory_with_images(
        local, monkeypatch):
    from tokenizers import Tokenizer as NativeTokenizer
    from tokenizers import decoders, models, pre_tokenizers
    from transformers import (PreTrainedTokenizerFast, Qwen2VLImageProcessor,
                              Qwen3VLProcessor, Qwen3VLVideoProcessor)

    planner, _, model, _, _ = local
    special = [
        '[PAD]', '<|im_end|>', '<|im_start|>', '<|image_pad|>',
        '<|video_pad|>', '<|vision_start|>', '<|vision_end|>'
    ]
    words = special + sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = NativeTokenizer(
        models.BPE(dict(zip(words, range(len(words)))), merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=special[0],
        eos_token=special[1],
        additional_special_tokens=special[2:])
    template = ('{% for message in messages %}'
                "{{ '<|im_start|>' + message['role'] + '\n' }}"
                "{% for part in message['content'] %}"
                "{% if part['type'] == 'image' %}"
                "{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
                "{% else %}{{ part['text'] }}{% endif %}{% endfor %}"
                "{{ '<|im_end|>\n' }}{% endfor %}"
                '{% if add_generation_prompt %}'
                "{{ '<|im_start|>assistant\n' }}{% endif %}")
    processor = Qwen3VLProcessor(
        tokenizer=tokenizer,
        chat_template=template,
        image_processor=Qwen2VLImageProcessor(
            patch_size=2,
            temporal_patch_size=1,
            merge_size=2,
            min_pixels=16,
            max_pixels=16),
        video_processor=Qwen3VLVideoProcessor(
            patch_size=2,
            temporal_patch_size=2,
            merge_size=2,
            size=dict(shortest_edge=16, longest_edge=16)))
    monkeypatch.setattr(vlm_transforms, 'get_processor_for_vlm',
                        Mock(return_value=processor))
    planner.processor = vlm_transforms.ProcessVLMSFTInputs(
        processor_path=str(planner.assets_path),
        processor_type='qwen3_5',
        truncation_max_length=4096,
        enable_thinking=False)
    model.tokenizer = tokenizer
    harness = AgentHarness(CAMERAS)
    req = request()
    harness.reset(req['goal'])
    harness.observe(req['observation'], 0)
    harness.issue(CANDIDATES[0], 1, 8, 0)
    harness.acknowledge(3)
    harness.observe(req['observation'], 3)
    req['feedback']['agent_memory'] = harness.context()
    assert planner.choose(**req) == dict(choice='skill_0001')
    inputs = model.calls[-1]
    text = tokenizer.decode(inputs['input_ids'][0].tolist())
    assert 'Agent execution memory' in text
    assert '"confirmed_steps":3' in text and LABELS[0] in text
    assert 'Overall task: Stack the blocks.' in text
    assert text.count('<|vision_start|>') == 3
    assert inputs['image_grid_thw'].shape == (3, 3)
    assert inputs['pixel_values'].shape == (12, 12)
    assert planner.last_memory_context['active_subtask'][
        'instruction'] == LABELS[0]
    assert planner.last_prediction['agent_memory_used']


@pytest.mark.parametrize('local', [dict(use_agent_memory=True)], indirect=True)
def test_memory_projection_excludes_oracles_paths_ids_and_raw_feedback(
        local, monkeypatch):
    monkeypatch.setattr(Image.Image, '__repr__', lambda _: '<Image at 0x999>')
    planner, processor, _, _, _ = local
    harness = AgentHarness(CAMERAS)
    req = request()
    harness.reset(req['goal'])
    harness.observe(req['observation'], 0)
    agent = harness.context()
    agent.update(predicates='secret predicate', reward='secret reward')
    memory = agent['memory']
    memory.update(
        episode_id='secret episode ID',
        last_observation_id=999,
        trace_path='/secret/trace',
        completion='succeeded',
        keyframes=[dict(images=['/secret/frame.png'])],
        future_subtask='secret future label')
    memory['observation_evidence'].update(
        predicates='secret predicate', completion='succeeded')
    req['feedback'].update(
        agent_memory=agent, result='secret environment result')
    req['observation'].update(success=True, reward=999, info='secret info')
    before = copy.deepcopy(req['feedback'])
    planner.choose(**req)
    assert req['feedback'] == before
    rendered = '\n'.join(part['text'] for message in processor.calls[-1][0]
                         for part in message['content']
                         if part['type'] == 'text')
    for forbidden in ('secret', '999', 'skill_000', 'do not put', 'episode_id',
                      'keyframes', 'trace_path'):
        assert forbidden not in rendered
    assert 'succeeded' not in json.dumps(planner.last_memory_context)
    assert planner.last_memory_context['completion'] == 'unknown'


@pytest.mark.parametrize('local', [dict(use_agent_memory=True)], indirect=True)
@pytest.mark.parametrize('bad', [
    'missing', 'wrong_goal', 'bad_count', 'bad_schema', 'bad_summary',
    'bad_evidence', 'bad_change'
])
def test_memory_mode_fails_closed_before_model_call(local, bad):
    planner, _, model, _, _ = local
    req = request()
    harness = AgentHarness(CAMERAS)
    harness.reset(req['goal'])
    agent = harness.context()
    req['feedback']['agent_memory'] = agent
    memory = agent['memory']
    if bad == 'missing':
        req['feedback'].pop('agent_memory')
    elif bad == 'wrong_goal':
        memory['goal'] = 'A different episode goal.'
    elif bad == 'bad_count':
        memory['executed_steps'] = True
    elif bad == 'bad_schema':
        memory['schema_version'] = True
    elif bad == 'bad_summary':
        memory['subtask_summaries'] = 'not a sequence of subtasks'
    elif bad == 'bad_evidence':
        memory['observation_evidence'] = dict(state='succeeded')
    else:
        memory['observation_evidence'] = dict(
            camera_mean_absolute_change={'cam_high': float('nan')})
    with pytest.raises(ValueError):
        planner.choose(**req)
    assert not model.calls
    assert planner.last_prediction is None


def test_memory_budget_keeps_core_and_drops_whole_old_records():
    harness = AgentHarness(CAMERAS)
    harness.reset('Stack the blocks.')
    harness.issue(CANDIDATES[1], 1, 8, 0)
    agent = harness.context()
    memory = agent['memory']
    memory.update(issued_chunks=20, executed_chunks=19, executed_steps=152)
    memory['recent_events'] = []
    core, _, core_tokens = _prepare_agent_memory(
        dict(agent_memory=agent), memory['goal'], Tokenizer(), CAMERAS, 4096)
    # More than the retained window, followed by token-budget compaction.
    memory['subtask_summaries'] = [
        dict(instruction=LABELS[0], executed_chunks=1, executed_steps=8)
        for _ in range(16)
    ]
    memory['recent_events'] = [
        dict(
            event='actions_acknowledged',
            instruction=LABELS[0],
            executed_steps=index) for index in range(16)
    ]
    before = copy.deepcopy(agent)
    context, text, count = _prepare_agent_memory(
        dict(agent_memory=agent), memory['goal'], Tokenizer(), CAMERAS,
        core_tokens + 20)
    assert agent == before
    assert json.loads(text) == context
    assert count <= core_tokens + 20
    assert context['active_subtask'] == core['active_subtask']
    assert context['pending_action'] == core['pending_action']
    assert context['pending_action']['execution'] == 'unknown'
    assert context['confirmed_steps'] == 152
    assert context['recent_subtasks'] == context['recent_actions'] == []
    assert context['omitted_subtasks'] == context['omitted_actions'] == 16
    with pytest.raises(ValueError, match='core exceeds memory_max_tokens'):
        _prepare_agent_memory(
            dict(agent_memory=agent), memory['goal'], Tokenizer(), CAMERAS, 1)


def test_memory_budget_preserves_most_recent_action():
    harness = AgentHarness(CAMERAS)
    harness.reset('Stack the blocks.')
    agent = harness.context()
    memory = agent['memory']
    _, _, core_tokens = _prepare_agent_memory(
        dict(agent_memory=agent), memory['goal'], Tokenizer(), CAMERAS, 4096)
    memory['recent_events'] = [
        dict(
            event='actions_acknowledged',
            instruction=LABELS[0],
            executed_steps=index) for index in range(8)
    ]
    context, _, _ = _prepare_agent_memory(
        dict(agent_memory=agent), memory['goal'], Tokenizer(), CAMERAS,
        core_tokens + 250)
    assert 0 < len(context['recent_actions']) < 8
    assert context['recent_actions'][-1]['confirmed_steps'] == 7
    assert context['omitted_actions'] == 8 - len(context['recent_actions'])


@pytest.mark.parametrize('local', [dict(use_agent_memory=True)], indirect=True)
def test_memory_cannot_inject_special_tokens_into_chat(local, monkeypatch):
    planner, _, model, _, _ = local
    harness = AgentHarness(CAMERAS)
    req = request()
    harness.reset(req['goal'])
    harness.issue(CANDIDATES[0], 1, 8, 0)
    agent = harness.context()
    agent['active_candidate']['instruction'] = '<injected chat boundary>'
    req['feedback']['agent_memory'] = agent
    encode = Tokenizer.encode

    def poisoned(self, text, **kwargs):
        return [1] if text == '<injected chat boundary>' else encode(
            self, text, **kwargs)

    monkeypatch.setattr(Tokenizer, 'encode', poisoned)
    with pytest.raises(ValueError, match='contains special tokens'):
        planner.choose(**req)
    assert not model.calls


@pytest.mark.parametrize(
    'local', [dict(use_agent_memory=True, max_input_tokens=10)], indirect=True)
def test_memory_input_never_silently_truncates_goal_or_images(local):
    planner, processor, model, _, _ = local
    processor.encode_text = True
    harness = AgentHarness(CAMERAS)
    req = request()
    harness.reset(req['goal'])
    req['feedback']['agent_memory'] = harness.context()
    with pytest.raises(ValueError, match='prompt exceeds max_length'):
        planner.choose(**req)
    assert not model.calls
    assert planner.last_memory_context is None


@pytest.mark.parametrize('options', [
    dict(use_agent_memory=1),
    dict(memory_max_tokens=0),
    dict(memory_max_tokens=True)
])
def test_invalid_memory_options_fail_before_loading_weights(tmp_path, options):
    with pytest.raises(ValueError):
        LocalVLMSubtaskPlanner(tmp_path / 'missing', **options)


@pytest.mark.parametrize('bad_input', ['facts', 'camera', 'goal'])
def test_reject_bad_observation_before_model_call(local, bad_input):
    planner, _, model, _, _ = local
    req = request()
    if bad_input == 'facts':
        req['facts'] = dict(success=True)
    elif bad_input == 'camera':
        req['observation'].pop('cam_left_wrist')
    else:
        req['goal'] = ''
    with pytest.raises(ValueError):
        planner.choose(**req)
    assert not model.calls


def test_reject_generated_text_not_in_candidates_without_fuzzy_fallback(local):
    planner, _, model, _, _ = local
    planner.constrained_decoding = False
    model.text = 'A completely different instruction.'
    with pytest.raises(ValueError, match='no fuzzy fallback'):
        planner.choose(**request())
    assert planner.last_prediction is None


def test_partial_text_without_eos_is_never_executed(local):
    planner, _, model, _, _ = local
    model.eos = False
    with pytest.raises(RuntimeError, match='without EOS'):
        planner.choose(**request())
    assert planner.last_prediction is None


def test_trie_preserves_shared_prefix_and_requires_exact_end():
    tokenizer = Tokenizer()
    candidates = [
        dict(choice='short', instruction='Move'),
        dict(choice='long', instruction='Move left')
    ]
    trie = _CandidateTrie(tokenizer, candidates, 1, 32)
    allowed = trie.allowed_tokens(2)
    prefix = torch.tensor([101, 102] + tokenizer.encode('Move'))
    assert set(allowed(0, prefix)) == {1, ord(' ') + 2}
    with pytest.raises(ValueError, match='left the candidate'):
        allowed(0, torch.tensor([101, 102] + tokenizer.encode('INVALID')))
    with pytest.raises(ValueError, match='raise max_new_tokens'):
        _CandidateTrie(tokenizer, candidates, 1, 4)


@pytest.mark.parametrize(
    'candidates',
    [[], [CANDIDATES[0]] * 2, [dict(choice='blocked', instruction=LABELS[0])],
     [CANDIDATES[0],
      dict(choice='other', instruction=LABELS[0])]])
def test_bad_candidate_vocabulary_fails(candidates):
    with pytest.raises(ValueError):
        _CandidateTrie(Tokenizer(), candidates, 1, 128)


def test_subtask_checkpoint_cannot_enable_agent_completion(tmp_path):
    with pytest.raises(ValueError, match='cannot judge completion'):
        LocalVLMSubtaskPlanner(tmp_path / 'missing', completion_mode='agent')


def test_directory_resolution_uses_step_not_mtime(tmp_path):
    for name in ('step-9-epoch-1.safetensors', 'step-10-epoch-1.safetensors',
                 'step-20-epoch-1.safetensors.tmp'):
        (tmp_path / name).touch()
    assert resolve_planner_checkpoint(tmp_path).name.startswith('step-10-')
    (tmp_path / 'latest-checkpoint.safetensors').symlink_to(
        tmp_path / 'step-9-epoch-1.safetensors')
    assert resolve_planner_checkpoint(tmp_path).name.startswith('step-9-')
    with pytest.raises(FileNotFoundError):
        resolve_planner_checkpoint(tmp_path / 'missing')


def test_local_config_keeps_full_schedule_and_allows_unseen_goal_vocabulary(
        monkeypatch):
    for key in ('PI05_ROBODOJO_CHECKPOINT_DIR', 'PI05_ROBODOJO_CHECKPOINT',
                'ROBODOJO_VLM_PLANNER_DIR', 'ROBODOJO_VLM_PLANNER_CHECKPOINT',
                'ROBODOJO_VLM_PLANNER_ASSETS', 'ROBODOJO_SUBTASK_DATA_ROOT'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('OPENAI_PLANNER_MODEL', 'must-not-be-used')
    monkeypatch.setenv('OPENAI_BASE_URL', 'must-not-be-used')
    cfg = Config.fromfile(ROOT /
                          'configs/hierarchical/robodojo_pi05_qwen35.py')
    baseline = Config.fromfile(ROOT /
                               'configs/hierarchical/robodojo_pi05_gpt6.py')
    assert cfg.policy.planner.type == 'LocalVLMSubtaskPlanner'
    assert not {'model', 'base_url', 'max_retries', 'allow_request_finish'} & \
        cfg.policy.planner.keys()
    assert cfg.model == baseline.model and cfg.themis == baseline.themis
    assert cfg.eval == baseline.eval
    assert cfg.policy.subtask_source.data_root == \
        baseline.policy.subtask_source.data_root
    assert cfg.policy.subtask_source.subtask_prefix == 'dense'
    assert cfg.policy.subtask_source.max_candidates == 65536
    assert cfg.policy.subtask_source.unknown_task == 'all_training'
    assert cfg.policy.subtask_source.task_aliases == \
        baseline.policy.subtask_source.task_aliases
    assert baseline.policy.subtask_source.get('unknown_task',
                                              'error') == 'error'
    assert baseline.policy.subtask_source.max_candidates == 4096
    assert cfg.policy.completion_mode == 'disabled'
    assert cfg.themis.server.runner.policy_execution == 'per_request'
    assert cfg.policy.planner.checkpoint_path.endswith(
        'qwen35_4b_robodojo_subtask_d78c5a778_4node_bs64_old_'
        '20261116_dlcf6osrr2ymq9yd/checkpoints/'
        'step-007311-epoch-03-loss=0.0678.safetensors')
    assert cfg.themis.server.ckpt_path.endswith(
        'pi05_robodojo_subtask_d78c5a778_8node_bs128_old_'
        '20261116_dlc1wn1n2jhosfyh/checkpoints/'
        'step-060000-epoch-04-loss=0.0011.safetensors')
    pi05_root = Path(cfg.themis.server.ckpt_path).parent.parent
    assert cfg.themis.server.norm_stats_path == str(pi05_root /
                                                    'dataset_statistics.json')
    assert cfg.model.pretrained_name_or_path == cfg.themis.server.ckpt_path
    prompt = next(t for t in cfg.eval.dataset.transforms
                  if t.type == 'ProcessPrompts')
    assert prompt.tokenizer.model_path == str(pi05_root / 'tokenizer')
    qwen_root = Path(cfg.policy.planner.checkpoint_path).parent.parent
    assert cfg.policy.planner.assets_path == str(qwen_root / 'vlm_assets')
    assert cfg.policy.planner.image_keys == cfg.policy.planner_image_keys


def test_local_paths_can_be_overridden_without_editing_config(monkeypatch):
    monkeypatch.setenv('PI05_ROBODOJO_CHECKPOINT_DIR', '/tmp/pi05-run')
    monkeypatch.setenv('PI05_ROBODOJO_CHECKPOINT', '/tmp/pi05.safetensors')
    monkeypatch.setenv('ROBODOJO_SUBTASK_DATA_ROOT', '/tmp/training-data')
    monkeypatch.setenv('ROBODOJO_VLM_PLANNER_DIR', '/tmp/finetuned')
    monkeypatch.setenv('ROBODOJO_VLM_PLANNER_CHECKPOINT',
                       '/tmp/another.safetensors')
    monkeypatch.setenv('ROBODOJO_VLM_PLANNER_ASSETS', '/tmp/saved-assets')
    monkeypatch.setenv('ROBODOJO_VLM_PLANNER_DEVICE', 'cuda:1')
    cfg = Config.fromfile(ROOT /
                          'configs/hierarchical/robodojo_pi05_qwen35.py')
    assert cfg.policy.planner.checkpoint_path == '/tmp/another.safetensors'
    assert cfg.policy.planner.assets_path == '/tmp/saved-assets'
    assert cfg.policy.planner.device == 'cuda:1'
    assert cfg.themis.server.ckpt_path == '/tmp/pi05.safetensors'
    assert cfg.model.pretrained_name_or_path == '/tmp/pi05.safetensors'
    assert cfg.themis.server.norm_stats_path == \
        '/tmp/pi05-run/dataset_statistics.json'
    assert cfg.policy.subtask_source.data_root == '/tmp/training-data'


def test_strict_loading_uses_saved_architecture_without_base_weights(
        tmp_path, monkeypatch):
    import fluxvla.engines.utils.builder as builder
    checkpoint = tmp_path / 'checkpoints/step-1-epoch-1.safetensors'
    checkpoint.parent.mkdir()
    assets = tmp_path / 'vlm_assets'
    assets.mkdir()
    architecture = dict(model_type='qwen3_5', test_saved_architecture=True)
    (assets / 'config.json').write_text(json.dumps(architecture))
    model = torch.nn.Linear(2, 2)
    state = {k: torch.full_like(v, 3) for k, v in model.state_dict().items()}
    save_file(state, str(checkpoint))
    build = Mock(return_value=model)
    monkeypatch.setattr(builder, 'build_vla_from_cfg', build)
    monkeypatch.setattr(vlm_transforms, 'get_processor_for_vlm',
                        Mock(return_value=Processor()))
    planner = LocalVLMSubtaskPlanner(
        checkpoint, torch_dtype='fp32', device='cpu')
    assert build.call_args.args[0]['vlm_backbone'][
        'model_config'] == architecture
    assert 'model_path' not in build.call_args.args[0]['vlm_backbone']
    assert not planner.model.training
    for name, param in planner.model.named_parameters():
        assert not param.requires_grad
        torch.testing.assert_close(param, state[name])
    save_file({'unexpected': torch.zeros(1)}, str(checkpoint))
    with pytest.raises(RuntimeError, match='Missing key'):
        LocalVLMSubtaskPlanner(checkpoint, torch_dtype='fp32', device='cpu')


@pytest.mark.parametrize('goal, scope', [
    ('Stack the blocks.', 'task'),
    ('Stack the objects.', 'task'),
    ('A new task absent from training.', 'all_training'),
])
def test_local_planner_through_existing_action_only_serving(
        local, tmp_path, goal, scope):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fluxvla.engines.runners.serving.serving_runner import \
        FluxVLAServingRunner

    planner, processor, model, _, _ = local
    root = tmp_path / 'data/meta/episodes'
    root.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([
            dict(
                episode_index=0,
                length=2,
                tasks=['Stack the blocks.'],
                dense_subtask_names=LABELS,
                dense_subtask_start_frames=[0, 1],
                dense_subtask_end_frames=[1, 2])
        ]), root / 'episode.parquet')
    prompts = []

    def preprocess(observation):
        prompts.append(observation['task_description'])
        return {}

    class VLA(torch.nn.Module):

        def predict_action(self, **inputs):
            return torch.ones(1, 2, 14)

    runner = FluxVLAServingRunner(
        VLA(),
        dataset=preprocess,
        device='cpu',
        enable_mixed_precision=False,
        model_outputs_environment_actions=True,
        policy_execution='per_request',
        policy=dict(
            type='HierarchicalPolicy',
            planner=planner,
            subtask_source=dict(
                data_root=str(root.parents[1]),
                task_aliases={'Stack the objects.': 'Stack the blocks.'},
                unknown_task='all_training'),
            completion_mode='disabled',
            planner_image_keys=CAMERAS,
            monitor=None,
            goal_conditions=None))
    for _ in range(2):
        obs = request()['observation']
        obs['task_description'] = goal
        actions, _ = runner.predict_action(obs, '', policy_seed=42)
        assert actions.shape == (2, 14) and np.isfinite(actions).all()
        assert runner.last_prediction_metadata['subtask'][
            'instruction'] == LABELS[1]
        assert obs['task_description'] == goal
        assert runner.last_prediction_metadata['planning'][
            'candidate_scope'] == scope
        assert f'Overall task: {goal}' in repr(processor.calls[-1][0])
        assert runner.policy._pending_horizon is None
        assert runner.policy.controller.history == []
    assert prompts == [LABELS[1], LABELS[1]]
    assert len(
        model.calls) == 2  # Same loaded VLM, two independent observations.
