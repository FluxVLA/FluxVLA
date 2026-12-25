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
"""Training runner options used by RoboLab DROID recipes."""

import copy
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, StateDictType

from fluxvla.datasets.dataset_wrapper import DistributedRepeatingDataset
from fluxvla.engines.runners import base_train_runner, fsdp_train_runner
from fluxvla.engines.runners.fsdp_train_runner import FSDPTrainRunner


class _EpochRecorder:

    def __init__(self):
        self.epochs = []

    def set_sample_epoch(self, epoch):
        self.epochs.append(epoch)

    def __getitem__(self, index, statistics):
        return index


class _PlainDataset:

    def __getitem__(self, index, statistics):
        return index


def test_wrapper_forwards_epoch_only_to_opted_in_datasets():
    wrapper = object.__new__(DistributedRepeatingDataset)
    recorder = _EpochRecorder()
    wrapper.is_grouped = False
    wrapper.is_list = True
    wrapper.datasets = [recorder, _PlainDataset()]
    wrapper._set_inner_sample_epoch(3)
    assert recorder.epochs == [3]

    grouped = object.__new__(DistributedRepeatingDataset)
    grouped.is_grouped = True
    grouped.is_list = False
    grouped.grouped_datasets = {'a': [_PlainDataset()], 'b': [recorder]}
    grouped._set_inner_sample_epoch(5)
    assert recorder.epochs == [3, 5]


def test_wrapper_iteration_sets_runner_epoch_before_sampling():
    recorder = _EpochRecorder()
    wrapper = object.__new__(DistributedRepeatingDataset)
    wrapper.is_grouped = False
    wrapper.is_list = False
    wrapper.dataset = recorder
    wrapper.dataset_statistics = {}
    wrapper.total_len = 4
    wrapper.shuffle = False
    wrapper.reshuffle_each_epoch = True
    wrapper.seed = 0
    wrapper.rank = 0
    wrapper.world_size = 1
    wrapper._epoch = 0
    wrapper._sharding_strategy = 'round_robin'
    wrapper._runner_epoch = torch.full((), 2, dtype=torch.int64)
    iterator = iter(wrapper)
    assert [next(iterator) for _ in range(4)] == [0, 1, 2, 3]
    assert recorder.epochs == [2]


def test_global_batch_must_match_the_recipe():
    runner = object.__new__(FSDPTrainRunner)
    runner.per_device_batch_size = 32
    runner.grad_accumulation_steps = 1
    runner.global_batch_size = 128
    with mock.patch.object(
            base_train_runner.overwatch, 'world_size', return_value=4):
        with pytest.raises(ValueError, match='grad_accumulation_steps'):
            runner._check_global_batch_size(256)
        runner._check_global_batch_size(None)
        runner.grad_accumulation_steps = 2
        runner.global_batch_size = 256
        runner._check_global_batch_size(256)


@pytest.mark.parametrize('interval', [None, 10])
def test_cleanup_keeps_only_milestone_weights(tmp_path, interval):
    runner = object.__new__(FSDPTrainRunner)
    runner.max_keep_ckpts = 1
    runner.milestone_interval = interval
    for order, step in enumerate((5, 10, 15)):
        for suffix in ('.pt', '.safetensors'):
            path = tmp_path / f'step-{step:06d}-epoch-00-loss=1.0{suffix}'
            path.write_bytes(b'x')
            os.utime(path, (order, order))
    runner._cleanup_old_checkpoints(str(tmp_path))
    expected = {
        'step-000015-epoch-00-loss=1.0.pt',
        'step-000015-epoch-00-loss=1.0.safetensors'
    }
    if interval:
        expected.add('step-000010-epoch-00-loss=1.0.safetensors')
    assert {path.name for path in tmp_path.iterdir()} == expected


@pytest.mark.parametrize('max_steps, saved', [(7, [5, 7]), (10, [5, 10])])
def test_step_training_saves_the_final_update_once(tmp_path, max_steps, saved):

    class Metric:
        global_step = 0
        run_dir = tmp_path

        def commit(self, **values):
            self.global_step = values['global_step']

        def push(self):
            return ''

        def get_status(self):
            return ''

    dist.init_process_group(
        'gloo',
        init_method=f'file://{tmp_path}/rendezvous',
        rank=0,
        world_size=1)
    try:
        runner = object.__new__(FSDPTrainRunner)
        runner.vla = FSDP(
            torch.nn.Linear(2, 2),
            sharding_strategy=ShardingStrategy.NO_SHARD,
            device_id=torch.device('cpu'),
            use_orig_params=True)
        runner.ema_decay = 0.99
        runner._ema_params = {
            name: parameter.detach().clone()
            for name, parameter in runner.vla.named_parameters()
        }
        runner.metric = Metric()
        runner.max_steps = max_steps
        runner.steps_per_epoch = 50
        runner.current_epoch = 0
        runner._mixed_training = None
        runner._loss_accumulator = []
        runner.evaluator = None
        runner.save_iter_interval = 5
        runner.max_keep_ckpts = 3
        runner.optimizer = None
        runner.lr_scheduler = None
        runner.tokenizer = None
        runner.change_key_name = False
        runner.fsdp_state_dict_type = StateDictType.FULL_STATE_DICT
        runner.fsdp_save_policy = FullStateDictConfig(
            offload_to_cpu=True, rank0_only=True)
        runner._run_accumulated_training_step = lambda *args: (0.25, None)
        runner._get_log_lr = lambda: 0.0
        runner.save_checkpoint = mock.Mock(wraps=runner.save_checkpoint)
        with mock.patch.object(
                fsdp_train_runner.overwatch, 'is_rank_zero',
                return_value=True):
            latest = runner._run_step_based(None, None, None)
        steps = [
            call.args[1] for call in runner.save_checkpoint.call_args_list
        ]
        assert steps == saved
        payload = torch.load(latest, map_location='cpu', weights_only=True)
        assert payload['global_step'] == max_steps
        assert 'train_model' in payload
        pairs = sorted((tmp_path / 'checkpoints').glob('step-*.safetensors'))
        assert [int(f.name.split('-')[1]) for f in pairs] == saved
    finally:
        dist.destroy_process_group()


def test_checkpoint_cleanup_can_be_disabled_without_deleting_files(tmp_path):
    runner = object.__new__(FSDPTrainRunner)
    runner.max_keep_ckpts = None
    for step in (5000, 10000, 20000, 40000):
        for extension in ('pt', 'safetensors'):
            (tmp_path / f'step-{step:06d}.{extension}').write_bytes(
                str(step).encode())
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    runner._cleanup_old_checkpoints(str(tmp_path))
    assert {path.name: path.read_bytes()
            for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize('world,batch,expected,result', [(1, 8, 2048, 256),
                                                         (16, 8, 2048, 16),
                                                         (32, 16, 2048, 4),
                                                         (6, 16, None, 1)])
def test_auto_accumulation_uses_effective_training_layout(
        world, batch, expected, result):
    assert FSDPTrainRunner._resolve_grad_accumulation_steps(
        'auto', batch, world, expected) == result


def test_auto_accumulation_rejects_incompatible_layout_at_runtime():
    with pytest.raises(ValueError, match='automatic gradient accumulation'):
        FSDPTrainRunner._resolve_grad_accumulation_steps('auto', 8, 6, 2048)
    assert FSDPTrainRunner._resolve_grad_accumulation_steps(2, 8, 6, None) == 2


@pytest.mark.parametrize('enabled', [False, True])
def test_execution_checkpoint_recomputes_actual_pi05_joint_mlps(enabled):
    from fluxvla.engines.utils.model_utils import eager_attention_forward
    from fluxvla.models.backbones.llms.condition_gemma import \
        ConditionGemmaModel
    from fluxvla.models.vlas.pi05_flowmatching import PI05FlowMatching

    class VisionBlock(nn.Module):

        def forward(self, inputs):
            return inputs

    torch.manual_seed(312)
    model = object.__new__(PI05FlowMatching)
    nn.Module.__init__(model)
    options = dict(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        use_adarms=False,
        use_cache=False)
    model.llm_backbone = ConditionGemmaModel(**options).float()
    model.llm_expert = ConditionGemmaModel(**options).float()
    model.attention_interface = eager_attention_forward
    model.vision_backbone = nn.Module()
    node = model.vision_backbone
    for name in ('vision', 'vision_model', 'encoder'):
        child = nn.Module()
        setattr(node, name, child)
        node = child
    node.layers = nn.ModuleList([VisionBlock()])
    inputs = [torch.randn(2, 3, 16), torch.randn(2, 2, 16)]
    positions = torch.arange(5)[None].expand(2, -1)
    mask = torch.zeros(2, 1, 5, 5)
    reference = None
    for use_execution_policy in (False, True):
        runner = object.__new__(FSDPTrainRunner)
        runner.vla = copy.deepcopy(model)
        runner.enable_gradient_checkpointing = enabled
        counts = [0] * 4
        handles = []
        layers = [
            *runner.vla.llm_backbone.layers, *runner.vla.llm_expert.layers
        ]
        for index, layer in enumerate(layers):

            def before_forward(module, args, index=index):
                counts[index] += 1

            handles.append(layer.mlp.register_forward_pre_hook(before_forward))
        classes = {type(runner.vla.llm_backbone.layers[0])}
        policy = (
            runner.vla.get_fsdp_execution_block_wrapping_policy()
            if use_execution_policy else None)
        runner._apply_non_hf_gradient_checkpointing(classes, policy)
        assert runner.vla.state_dict().keys() == model.state_dict().keys()
        outputs = runner.vla._forward_transformer_layers(
            inputs, mask, positions,
            [runner.vla.llm_backbone, runner.vla.llm_expert], 2, [None, None])
        sum(value.square().mean() for value in outputs).backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in runner.vla.named_parameters()
            if parameter.grad is not None
        }
        gradients = {
            name.replace('._checkpoint_wrapped_module', ''): gradient
            for name, gradient in gradients.items()
        }
        for handle in handles:
            handle.remove()
        if reference is None:
            reference = outputs, gradients
            assert counts == [1] * 4  # Decoder forward is bypassed.
        else:
            assert counts == ([2] * 4 if enabled else [1] * 4)
            assert gradients.keys() == reference[1].keys()
            for output, expected in zip(outputs, reference[0]):
                torch.testing.assert_close(output, expected)
            for name, gradient in gradients.items():
                torch.testing.assert_close(gradient, reference[1][name])
