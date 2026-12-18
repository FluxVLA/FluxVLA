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
"""Serving runner contracts and request timeout diagnostics."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mmengine import Config

from fluxvla.collators.dict_collator import DictCollator
from fluxvla.engines.runners.serving import distributed_server as serving
from fluxvla.engines.runners.serving.serving_runner import FluxVLAServingRunner
from fluxvla.tokenizers.pretrained_tokenizer import PretrainedTokenizer
from fluxvla.transforms.modality_state_action import (
    DROID_EMBODIMENT, droid_normalization_statistics)
from fluxvla.transforms.transform_actions import (DenormalizeDroidJointActions,
                                                  PrepareDroidRelativeActions)
from fluxvla.transforms.transform_inputs import ProcessDroidEvalInputs


class _Policy:

    def __init__(self):
        self.seeds = []
        self.device = None
        self.dtype = None

    def eval(self):
        return self

    def to(self, device, dtype=None):
        self.device = device
        self.dtype = dtype
        return self

    def predict_action(self, **batch):
        self.seeds.append(batch['seed'])
        return torch.zeros(2, 3)


def test_serving_runner_receives_episode_seed():
    model = _Policy()
    runner = FluxVLAServingRunner(
        model,
        dataset=lambda observation: {},
        device='cpu',
        enable_mixed_precision=True,
        model_outputs_environment_actions=True,
    )

    actions, _ = runner.predict_action({}, '', policy_seed=17)

    assert actions.shape == (2, 3)
    assert model.seeds == [17]
    assert model.dtype == torch.bfloat16
    assert model.device == torch.device('cpu')


def test_serving_runner_can_keep_parameters_fp32():
    model = _Policy()

    FluxVLAServingRunner(
        model,
        dataset=lambda observation: {},
        device='cpu',
        enable_mixed_precision=True,
        keep_params_fp32=True,
        model_outputs_environment_actions=True,
    )

    assert model.dtype is None
    assert model.device == torch.device('cpu')


@pytest.mark.parametrize('server_timeout,client_timeout,expected', [
    (3600, 120, 120),
    (120, 3600, 120),
    (3600, 3600, 3600),
])
def test_timeout_reports_effective_budget_and_request(monkeypatch,
                                                      server_timeout,
                                                      client_timeout,
                                                      expected):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(serving.time, 'monotonic', lambda: clock.now)
    server = serving.FluxVLAInferenceServer(
        frontend_bind='inproc://front',
        backend_bind='inproc://back',
        request_timeout_s=server_timeout)
    errors = Mock()
    monkeypatch.setattr(server, '_send_frontend_error', errors)
    server._queue_prediction((b'client', ),
                             dict(
                                 request_id='slow-request',
                                 policy_seed=0,
                                 deadline_ms=client_timeout * 1000), b'')
    pending = server._pending_predictions.popleft()
    assert pending.timeout_s == expected
    assert pending.received_at == 100.0
    worker = serving._ModelWorker(
        identity=b'worker',
        worker_id='model-worker-0',
        node_id='test',
        device='cpu',
        prediction=pending)
    server._workers[worker.identity] = worker
    clock.now = pending.deadline + .1
    with pytest.raises(TimeoutError) as caught:
        server._expire_predictions()
    message = str(caught.value)
    assert 'request=slow-request' in message
    assert f'effective_budget={expected}s' in message
    assert f'server_limit={server_timeout}s' in message
    assert 'elapsed=' in message
    assert errors.call_args.args[2] is caught.value
    assert errors.call_args.kwargs['error_type'] == 'timeout'


@pytest.mark.parametrize('value', [-1, True, '60', float('inf'), float('nan')])
def test_bad_stack_dump_interval_fails_explicitly(value):
    cfg = dict(themis=dict(server=dict(debug_request_stacks_after_s=value)))
    with pytest.raises(ValueError, match='finite nonnegative'):
        serving._request_stack_dump_after(cfg)


def test_diagnostics_are_disabled_by_default(monkeypatch, capsys):
    assert serving._request_stack_dump_after({}) == 0
    assert serving._request_stack_dump_after(dict(themis=dict(server={}))) == 0
    dump, cancel = Mock(), Mock()
    monkeypatch.setattr(serving.faulthandler, 'dump_traceback_later', dump)
    monkeypatch.setattr(serving.faulthandler, 'cancel_dump_traceback_later',
                        cancel)
    with serving._prediction_diagnostics('worker', 'request', 0):
        pass
    dump.assert_not_called()
    cancel.assert_not_called()
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('fail', [False, True])
def test_stack_timer_is_cancelled_after_success_or_error(
        monkeypatch, capsys, fail):
    dump, cancel = Mock(), Mock()
    monkeypatch.setattr(serving.faulthandler, 'dump_traceback_later', dump)
    monkeypatch.setattr(serving.faulthandler, 'cancel_dump_traceback_later',
                        cancel)
    original = ValueError('original model error')

    def predict():
        with serving._prediction_diagnostics('worker', 'request', 60):
            if fail:
                raise original

    if fail:
        with pytest.raises(ValueError) as caught:
            predict()
        assert caught.value is original
    else:
        predict()
    dump.assert_called_once_with(60, repeat=False)
    cancel.assert_called_once_with()
    output = capsys.readouterr().out
    assert 'request begin worker=worker request=request' in output
    assert 'request leave worker=worker request=request' in output
    assert 'diagnostic, not a fatal timeout' in output


def test_process_sampling_does_not_reseed_each_request():

    class ProcessPolicy(_Policy):

        def predict_action(self, **batch):
            assert 'seed' not in batch
            return torch.rand(32, 8)

    runner = FluxVLAServingRunner(
        ProcessPolicy(),
        dataset=lambda observation: {},
        device='cpu',
        model_outputs_environment_actions=True,
        sampling_mode='process_noise_stream_v1',
        process_seed=17,
    )

    generator = torch.Generator().manual_seed(17)
    for seed in (91, 11):
        actions, _ = runner.predict_action({}, '', policy_seed=seed)
        expected = torch.rand(32, 8, generator=generator).numpy()
        assert (actions == expected).all()


@pytest.mark.parametrize('config_path', [
    'configs/pi05/pi05_paligemma_robolab_droid_full_finetune.py',
    'configs/pi0/pi0_paligemma_robolab_droid_full_finetune.py',
])
def test_robolab_droid_config_round_trips_actions(config_path):
    from fluxvla.engines import build_transform_from_cfg
    from fluxvla.transforms import transform_actions  # noqa: F401

    root = Path(__file__).resolve().parents[2]
    cfg = Config.fromfile(root / config_path)
    horizon = cfg.inference_model.n_action_steps
    train = cfg.train_dataloader.dataset
    options = {item.type: item for item in train.datasets.transforms}
    denormalize = build_transform_from_cfg(cfg.eval.denormalize_action)
    stats = train.dataset_statistics['robolab_droid']
    assert train.dataset_statistics == cfg.eval.dataset.norm_stats
    assert train.dataset_statistics == cfg.eval.denormalize_action.norm_stats

    state = np.linspace(-0.7, 0.7, 8, dtype=np.float32)
    expected = np.repeat(state[None], horizon, axis=0)
    expected[:, :7] += np.linspace(
        -0.25, 0.25, horizon, dtype=np.float32)[:, None]
    expected[:, 7] = np.linspace(0, 1, horizon, dtype=np.float32)
    sample = dict(states=state.copy(), actions=expected.copy(), stats=stats)

    sample = build_transform_from_cfg(options['RelativeActions'])(sample)
    relative = expected.copy()
    relative[:, :7] -= state[:7]
    np.testing.assert_array_equal(sample['actions'], relative)
    sample = build_transform_from_cfg(options['NormalizeStatesAndActions'])(
        sample)
    for name, raw in [('state', state), ('action', relative)]:
        if options['NormalizeStatesAndActions'].norm_type == 'quantile':
            low = np.asarray(stats[name]['q01'])
            high = np.asarray(stats[name]['q99'])
            normalized = 2 * (raw - low) / (high - low + 1e-6) - 1
        else:
            normalized = ((raw - np.asarray(stats[name]['mean'])) /
                          (np.asarray(stats[name]['std']) + 1e-6))
        field = {'state': 'states', 'action': 'actions'}[name]
        np.testing.assert_allclose(
            sample[field][..., :raw.shape[-1]],
            normalized,
            rtol=1e-6,
            atol=1e-6)
        np.testing.assert_array_equal(sample[field][..., raw.shape[-1]:], 0)

    if 'PadStatesAndActions' in options:
        sample = build_transform_from_cfg(options['PadStatesAndActions'])(
            sample)
    assert sample['actions'].shape == (horizon, 32)

    class FixedPolicy(torch.nn.Module):

        def predict_action(self, **batch):
            return torch.from_numpy(sample['actions']).unsqueeze(0)

    runner = FluxVLAServingRunner(
        FixedPolicy(),
        dataset=lambda observation: {},
        denormalize_action=denormalize,
        denormalize_context=cfg.themis.server.denormalize_context,
        expected_unnorm_key=cfg.themis.transport.unnorm_key,
        device='cpu',
        enable_mixed_precision=False)
    actual, _ = runner.predict_action({'states': state},
                                      cfg.themis.transport.unnorm_key,
                                      policy_seed=0)
    assert actual.shape == (horizon, 8)
    threshold = cfg.eval.denormalize_action.get('gripper_threshold')
    if threshold is not None:
        expected[:, -1] = expected[:, -1] > threshold
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-7)


def _delta_decoder(action_dim=8, horizon=10, **overrides):
    from fluxvla.transforms.normalize import DenormalizeDeltaAction

    stats = dict(
        mean=np.arange(action_dim) / 10, std=np.arange(action_dim) / 5 + .1)
    options = dict(
        delta_action_mask=[True] * (action_dim - 1) + [False],
        norm_stats={'private': {
            'action': stats
        }},
        action_dim=action_dim,
        action_horizon=horizon,
        allowed_action_dims=[action_dim, 32],
        mean_std_epsilon=1e-6,
        gripper_threshold=.5,
        preserve_intermediate_dtype=True)
    options.update(overrides)
    return DenormalizeDeltaAction(**options), stats


@pytest.mark.parametrize('action_dim', [3, 8])
@pytest.mark.parametrize('horizon', [1, 10])
@pytest.mark.parametrize('padded', [False, True])
@pytest.mark.parametrize('batched', [False, True])
def test_delta_decoder_preserves_native_columns_and_time_axis(
        action_dim, horizon, padded, batched):
    decoder, stats = _delta_decoder(action_dim, horizon)
    state = np.linspace(-.2, .3, action_dim)
    expected = np.arange(horizon * action_dim).reshape(horizon,
                                                       action_dim) / 100
    expected[:, -1] = np.where(np.arange(horizon) % 2, .9, .1)
    relative = expected.copy()
    relative[:, :-1] -= state[:-1]
    normalized = ((relative - stats['mean']) / (stats['std'] + 1e-6))
    if padded:
        normalized = np.pad(
            normalized, ((0, 0), (0, 32 - action_dim)), constant_values=-37)
    if batched:
        normalized = normalized[None]
    actual = decoder(dict(action=normalized, state=state))
    assert actual.shape == (horizon, action_dim)
    np.testing.assert_allclose(
        actual[:, :-1], expected[:, :-1], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(actual[:, -1], expected[:, -1] > .5)


@pytest.mark.parametrize('shape', [(10, 1), (10, 7), (10, 14), (9, 8), (11, 8),
                                   (2, 10, 8), (8, )])
def test_delta_decoder_rejects_raw_shape_before_normalization(shape):
    decoder, _ = _delta_decoder()
    with pytest.raises(ValueError, match='action'):
        decoder(dict(action=np.zeros(shape), state=np.zeros(8)))


@pytest.mark.parametrize('horizon', [None, 10])
@pytest.mark.parametrize('column', [2, 7, 31])
def test_delta_decoder_rejects_nonfinite_before_slice_or_threshold(
        horizon, column):
    decoder, _ = _delta_decoder(horizon=horizon)
    action = np.zeros((10, 32))
    action[0, column] = np.nan
    with pytest.raises(ValueError, match='finite'):
        decoder(dict(action=action, state=np.zeros(8)))


def test_delta_decoder_single_gripper_threshold_is_strict():
    decoder, _ = _delta_decoder(
        mean_std_epsilon=0,
        norm_stats={
            'private': {
                'action': {
                    'mean': [0.] * 8,
                    'std': [1.] * 8
                }
            }
        })
    action = np.zeros((10, 8))
    action[:, -1] = [.499, .5, .501, 0., 1.] * 2
    actual = decoder(dict(action=action, state=np.zeros(8)))
    np.testing.assert_array_equal(actual[:, -1], action[:, -1] > .5)


@pytest.mark.parametrize('options', [
    {
        'allowed_action_dims': []
    },
    {
        'allowed_action_dims': [True]
    },
    {
        'allowed_action_dims': [0]
    },
    {
        'allowed_action_dims': [7]
    },
    {
        'allowed_action_dims': [8.5]
    },
    {
        'action_horizon': 0
    },
    {
        'mean_std_epsilon': -1
    },
    {
        'gripper_threshold': np.inf
    },
])
def test_delta_decoder_rejects_invalid_explicit_contract(options):
    with pytest.raises((TypeError, ValueError)):
        _delta_decoder(**options)


def test_delta_decoder_threshold_alone_rejects_nonfinite_gripper():
    decoder, _ = _delta_decoder(horizon=None, allowed_action_dims=None)
    action = np.zeros((10, 8))
    action[0, -1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        decoder(dict(action=action, state=np.zeros(8)))


def published_layout():
    groups = dict(eef_9d=9, gripper_position=1, joint_position=7)
    state = {
        name: dict(q01=[-1.] * width, q99=[1.] * width)
        for name, width in groups.items()
    }
    relative = {}
    for name, width in [('joint_position', 7), ('eef_9d', 9)]:
        upper = np.arange(1, 40 * width + 1).reshape(40, width) / 100
        relative[name] = dict(min=(-upper).tolist(), max=upper.tolist())
    return {
        DROID_EMBODIMENT:
        dict(
            state=state,
            relative_action=relative,
            action=dict(gripper_position=dict(q01=[0.], q99=[1.])))
    }


def test_statistics_and_command_use_their_own_horizon_rows():
    source = published_layout()
    original = copy.deepcopy(source)
    stats = droid_normalization_statistics(source)
    transform = DenormalizeDroidJointActions(stats)
    state = np.arange(8, dtype=np.float32)
    z = np.ones((40, 132), dtype=np.float32)
    z[:, 10:17] = 2.0
    z[0, 9] = 0
    result = transform(dict(action=z, state=state))['action']
    expected = source[DROID_EMBODIMENT]['relative_action']['joint_position'][
        'max']
    np.testing.assert_array_equal(result[:, :7],
                                  (expected + state[:7]).astype('float32'))
    np.testing.assert_array_equal(result[:, 7], [0] + [1] * 39)
    assert result.dtype == np.float32
    assert original == source
    z[:, 17:] = 100
    np.testing.assert_array_equal(
        transform(dict(action=z, state=state))['action'], result)


@pytest.mark.parametrize('damage', ['short', 'reversed', 'nan'])
def test_bad_published_statistics_are_rejected(damage):
    source = published_layout()
    group = source[DROID_EMBODIMENT]['relative_action']['eef_9d']
    if damage == 'short':
        group['max'].pop()
    elif damage == 'reversed':
        group['max'][0][0] = -10.
    else:
        group['max'][0][0] = np.nan
    with pytest.raises(ValueError, match='eef_9d'):
        droid_normalization_statistics(source)


def test_droid_pose_order_and_relative_training_targets():
    cam = np.zeros((180, 320, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32)
    sample = ProcessDroidEvalInputs(['exterior', 'wrist'])(
        dict(
            states=state,
            ee_pos=np.array([1., 2., 3.]),
            ee_quat=np.array([1., 0., 0., 0.]),
            exterior=cam,
            wrist=cam))
    expected = np.r_[[1, 2, 3, 0, 0, -1, -1, 0, 0, 7], np.arange(7)]
    np.testing.assert_array_equal(sample['states'], expected)
    actions = np.tile(sample['states'], (40, 1))
    actions[:, 0] += 1
    actions[:, 9] = .25
    result = PrepareDroidRelativeActions()(
        dict(states=sample['states'], actions=actions))
    np.testing.assert_array_equal(
        result['actions'][0], np.r_[[0, 0, -1, 1, 0, 0, 0, 1, 0, .25],
                                    np.zeros(7)])
    np.testing.assert_array_equal(actions[:, 0], np.full(40, 2.))


def test_left_padding_preserves_view_and_sample_order():
    collate = DictCollator(
        keys=['lang_tokens', 'lang_masks', 'images'],
        left_pad_values={
            'lang_tokens': 151643,
            'lang_masks': 0
        })
    rows = [
        dict(
            lang_tokens=np.array(tokens),
            lang_masks=np.ones(len(tokens), dtype=int),
            images=np.array([slot, slot + 10]))
        for slot, tokens in enumerate([[2, 3], [4, 5, 6]])
    ]
    batch = collate(rows)
    assert batch['lang_tokens'].tolist() == [[151643, 2, 3], [4, 5, 6]]
    assert batch['lang_masks'].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert batch['images'].tolist() == [[0, 10], [1, 11]]
    torch.testing.assert_close(
        collate(rows[:1])['lang_tokens'], torch.tensor([[2, 3]]))


_GROOT_CONFIG = (
    Path(__file__).resolve().parents[2] / 'configs' / 'gr00tn17' /
    'gr00tn17_qwen3vl_2b_robolab_droid_full_finetune.py')


def test_config_uses_local_tokenizer_pad_id():
    cfg = Config.fromfile(str(_GROOT_CONFIG))
    prompt = cfg.eval.dataset.transforms[-1]
    train_prompt = cfg.train_dataloader.dataset.datasets.transforms[-1]
    assert prompt.tokenizer == train_prompt.tokenizer
    tokenizer = PretrainedTokenizer(
        str(_GROOT_CONFIG.parents[2] / prompt.tokenizer.model_path))
    collator = DictCollator(**{
        key: value
        for key, value in cfg.runner.collator.items() if key != 'type'
    })
    assert collator.left_pad_values['lang_tokens'] == tokenizer.pad_token_id


def test_native_checkpoint_statistics_reach_both_transforms(
        tmp_path, monkeypatch):
    import fluxvla.engines as engines
    from fluxvla.datasets.robolab_dataset import RoboLabEvalDataset
    from fluxvla.engines.runners.serving.distributed_server import \
        build_evaluation_report_writer_from_config
    from fluxvla.engines.runners.serving.serving_runner import \
        build_serving_runner_from_config

    cfg = Config.fromfile(str(_GROOT_CONFIG))
    cfg.themis.server.checkpoint_loader = 'model_pretrained'
    cfg.eval.dataset.transforms = cfg.eval.dataset.transforms[:2]
    (tmp_path / 'statistics.json').write_text(json.dumps(published_layout()))
    loads = []

    class Policy(torch.nn.Module):

        def from_pretrained(self):
            self.statistics = json.loads(
                (tmp_path / 'statistics.json').read_text())
            loads.append(True)

    def build_model(options):
        assert options['model_path'] == str(tmp_path)
        assert options['load_metadata'] and options['load_pretrained_weights']
        return Policy()

    monkeypatch.setattr(engines, 'build_vla_from_cfg', build_model)
    runner = build_serving_runner_from_config(
        cfg, ckpt_path=tmp_path, device='cpu')
    writer = build_evaluation_report_writer_from_config(
        cfg, tmp_path, _GROOT_CONFIG)
    assert (writer.task_suite_name, writer.model_family,
            writer.num_trials_per_task) == ('robolab', 'groot_n17', 40)
    assert loads == [True]
    assert isinstance(runner.dataset, RoboLabEvalDataset)
    expected = droid_normalization_statistics(published_layout())
    assert runner.dataset.norm_stats == expected
    assert runner.denormalize_action.norm_stats == expected
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    obs = dict(
        over_shoulder_left_camera=image,
        wrist_cam=image,
        states=np.array([0.25] * 8),
        ee_pos=np.array([0.5, 0., 0.]),
        ee_quat=np.array([1., 0., 0., 0.]),
        task_description='pick')
    batch, _ = runner.dataset(obs)
    # The fixture gives all state dimensions [-1, 1], unlike the inline bounds.
    assert np.asarray(batch['states']).reshape(-1)[0] == pytest.approx(0.5)
    cmd = runner.denormalize_action(
        dict(action=np.ones((40, 132)), state=obs['states']))
    assert cmd['action'][0, 0] == pytest.approx(0.25 + 0.01)


def test_training_rejects_ambiguous_reference_state():
    with pytest.raises(ValueError, match='one 17D reference'):
        PrepareDroidRelativeActions()(
            dict(states=np.zeros((17, 1)), actions=np.zeros((40, 17))))


def test_configured_process_stream_is_consumed_by_actual_runner(monkeypatch):
    from fluxvla.engines.runners.serving.serving_runner import \
        FluxVLAServingRunner
    cfg = Config.fromfile(str(_GROOT_CONFIG))
    seeds = []
    monkeypatch.setattr(FluxVLAServingRunner, '_seed_policy_rngs',
                        lambda self, seed: seeds.append(seed))
    model = torch.nn.Linear(1, 1)
    options = dict(cfg.themis.server.runner)
    options.pop('type')
    runner = FluxVLAServingRunner(
        vla=model,
        dataset=lambda obs: {},
        denormalize_action=lambda action: action,
        device='cpu',
        enable_mixed_precision=False,
        **options)
    assert runner.sampling_mode == 'process_noise_stream_v1'
    assert seeds == [0]


def test_fast_image_processor_preserves_tensor_and_numpy_values():
    from fluxvla.transforms.transform_images import QWen2VLImageTransform

    cfg = Config.fromfile(str(_GROOT_CONFIG))
    options = next(x.copy() for x in cfg.eval.dataset.transforms
                   if x.type == 'QWen2VLImageTransform')
    options.pop('type')
    image = np.arange(2 * 3 * 64 * 64, dtype=np.uint8).reshape(2, 3, 64, 64)
    arrays = QWen2VLImageTransform(**dict(options, to_tensor=False))({
        'images':
        image
    })
    tensors = QWen2VLImageTransform(**dict(options, to_tensor=True))({
        'images':
        image
    })
    for key in ('images', 'image_grid_thw'):
        assert isinstance(arrays[key], np.ndarray)
        assert isinstance(tensors[key], torch.Tensor)
        np.testing.assert_array_equal(arrays[key], tensors[key].numpy())


def test_training_export_reloads_with_one_loader_override(
        tmp_path, isolate_qwen_compat):
    import importlib

    from fluxvla.engines import build_dataset_from_cfg, build_vla_from_cfg
    from fluxvla.engines.runners.base_train_runner import BaseTrainRunner
    from fluxvla.engines.runners.serving.serving_runner import (
        FluxVLAServingRunner, build_serving_runner_from_config)
    from fluxvla.models.vlas.groot_n17_vla import GrootN17VLA

    # The CPU test bootstrap registers only a subset of production modules.
    for module in ('models.backbones.vlms.groot_n17_qwen3_backbone',
                   'models.heads.groot_n17_action_head',
                   'datasets.robolab_dataset',
                   'transforms.qwen_vl_action_inputs',
                   'transforms.transform_prompts',
                   'tokenizers.pretrained_tokenizer'):
        importlib.import_module('fluxvla.' + module)

    cfg = Config.fromfile(str(_GROOT_CONFIG))
    backbone = cfg.inference_model.vlm_backbone
    backbone.update(use_flash_attention=False, select_layer=2)
    text = backbone.model_config.text_config
    text.update(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16)
    text.rope_parameters.mrope_section = [2, 3, 3]
    backbone.model_config.vision_config.update(
        depth=2,
        hidden_size=32,
        num_heads=2,
        intermediate_size=64,
        out_hidden_size=32,
        deepstack_visual_indexes=[])
    arch = copy.deepcopy(GrootN17VLA.DEFAULT_MODEL_CONFIG)
    arch.update(
        hidden_size=32,
        backbone_embedding_dim=32,
        input_embedding_dim=32,
        select_layer=2,
        use_flash_attention=False,
        max_seq_len=64)
    arch['diffusion_model_cfg'].update(
        cross_attention_dim=32,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=4,
        output_dim=32)
    arch['vl_self_attention_cfg'].update(
        num_attention_heads=2, attention_head_dim=16, num_layers=1)
    cfg.inference_model.model_config = arch
    model = build_vla_from_cfg(cfg.inference_model)
    model._ensure_native_runtime()
    rng = torch.Generator().manual_seed(117)
    state = {
        key: (torch.randn(tuple(value.shape), generator=rng) * 0.02).to(
            torch.bfloat16)
        for key, value in model.state_dict().items()
    }
    model.load_state_dict(state, strict=True, assign=True)
    weights = tmp_path / 'checkpoints' / 'step-000001.safetensors'
    weights.parent.mkdir()
    BaseTrainRunner._save_model_safetensors(model.state_dict(), str(weights))

    # Deliberately different from both the inline and the NVIDIA statistics.
    stats = droid_normalization_statistics(published_layout())
    (tmp_path / 'dataset_statistics.json').write_text(json.dumps(stats))
    obs = dict(
        over_shoulder_left_camera=np.full((180, 320, 3), 16, np.uint8),
        wrist_cam=np.full((180, 320, 3), 64, np.uint8),
        task_description='pick',
        states=np.arange(8, dtype=np.float32) / 8,
        ee_pos=np.zeros(3),
        ee_quat=np.array([1., 0., 0., 0.]))
    reference = FluxVLAServingRunner(
        vla=model,
        dataset=build_dataset_from_cfg(
            dict(cfg.eval.dataset, norm_stats=stats)),
        denormalize_action=DenormalizeDroidJointActions(stats),
        device='cpu',
        mixed_precision_dtype=torch.bfloat16,
        sampling_mode='process_noise_stream_v1',
        process_seed=0)
    expected, _ = reference.predict_action(obs, 'robolab_droid', 11)
    cfg.themis.server.norm_stats_path = str(tmp_path /
                                            'dataset_statistics.json')
    restored = build_serving_runner_from_config(
        cfg, ckpt_path=weights, device='cpu')
    assert restored.dataset.norm_stats == stats
    assert restored.denormalize_action.norm_stats == stats
    torch.testing.assert_close(
        restored.vla.state_dict(), model.state_dict(), rtol=0, atol=0)
    actual, _ = restored.predict_action(obs, 'robolab_droid', 999)
    assert actual.shape == (40, 8) and np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('shape', [(40, 1), (40, 8), (40, 18), (1, 40, 132),
                                   (132, ), (1, 132), (39, 132), (41, 132)])
def test_decoder_rejects_raw_wrong_width_or_time_before_selection(shape):
    transform = DenormalizeDroidJointActions(
        droid_normalization_statistics(published_layout()))
    with pytest.raises(ValueError, match='finite 40x17 or 40x132'):
        transform(dict(action=np.zeros(shape), state=np.zeros(8)))


@pytest.mark.parametrize('column', [0, 9, 10, 131])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_decoder_rejects_bad_values_even_in_padding(column, value):
    transform = DenormalizeDroidJointActions(
        droid_normalization_statistics(published_layout()))
    action = np.zeros((40, 132))
    action[0, column] = value
    with pytest.raises(ValueError, match='finite 40x17 or 40x132'):
        transform(dict(action=action, state=np.zeros(8)))


def test_decoder_native_and_padded_widths_select_identical_columns():
    transform = DenormalizeDroidJointActions(
        droid_normalization_statistics(published_layout()))
    action = np.arange(40 * 17).reshape(40, 17) / 1000
    native = transform(dict(action=action, state=np.arange(8)))['action']
    padded = transform(
        dict(action=np.pad(action, ((0, 0), (0, 115))),
             state=np.arange(8)))['action']
    np.testing.assert_array_equal(native, padded)


@pytest.fixture
def isolate_qwen_compat():
    # N1.7's explicit historical runtime mutates HF classes process-wide.
    # Restore those exact methods so another policy's CPU unit retains HF 5.3.
    from transformers import modeling_utils
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen
    targets = [(qwen.Qwen3VLForConditionalGeneration,
                ('forward', 'language_model', 'visual')),
               (qwen.Qwen3VLModel, ('get_rope_index',
                                    'compute_3d_position_ids')),
               (qwen.Qwen3VLTextModel, ('forward', ))]
    saved = [(cls, {key: vars(cls).get(key)
                    for key in keys}) for cls, keys in targets]
    attention = modeling_utils.ALL_ATTENTION_FUNCTIONS
    functions = {
        key: attention[key]
        for key in ('flash_attention_2', 'flash_attention_3')
        if key in attention
    }
    try:
        yield
    finally:
        for cls, fields in saved:
            for key, value in fields.items():
                if value is None:
                    if key in vars(cls):
                        delattr(cls, key)
                else:
                    setattr(cls, key, value)
        for key, value in functions.items():
            attention.register(key, value)


@pytest.mark.themis
def test_gr00t_service_real_client_zmq_keeps_pose_and_40_actions(
        tmp_path, monkeypatch):
    import importlib
    import threading

    import zmq
    from fluxthemis.model_clients.fluxvla_policy import FluxVLAPolicyClient
    from fluxthemis.structures import TaskSpec
    from fluxthemis.transports.zmq_protocol import (decode_frame,
                                                    decode_header,
                                                    encode_frame,
                                                    encode_header)

    import fluxvla.engines as engines
    from fluxvla.engines.runners.serving import serving_runner as serving
    from fluxvla.engines.runners.serving.distributed_server import \
        _encode_prediction_payload
    for module in ('datasets.robolab_dataset',
                   'transforms.qwen_vl_action_inputs',
                   'transforms.transform_prompts',
                   'tokenizers.pretrained_tokenizer'):
        importlib.import_module('fluxvla.' + module)
    stats = droid_normalization_statistics(published_layout())
    cfg = Config.fromfile(str(_GROOT_CONFIG))
    weights = tmp_path / 'weights.safetensors'
    weights.touch()
    statistics = tmp_path / 'dataset_statistics.json'
    statistics.write_text(json.dumps(stats))
    cfg.themis.server.norm_stats_path = str(statistics)
    captured = []

    class FixedPolicy(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def predict_action(self, **batch):
            captured.append(batch)
            assert batch['states'].shape == (1, 132)
            assert batch['lang_tokens'].shape == batch['lang_masks'].shape
            assert np.asarray(
                batch['embodiment_ids']).reshape(-1).tolist() == [24]
            return torch.zeros(40, 132)

    monkeypatch.setattr(engines, 'build_vla_from_cfg',
                        lambda options: FixedPolicy())
    monkeypatch.setattr(serving, 'load_checkpoint',
                        lambda *args, **kwargs: None)
    runner = serving.build_serving_runner_from_config(
        cfg, ckpt_path=weights, device='cpu')
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.RCVTIMEO, 5000)
    port = socket.bind_to_random_port('tcp://127.0.0.1')
    errors, requests = [], []

    def serve():
        try:
            for _ in range(3):
                head, payload = socket.recv_multipart()
                h = decode_header(head)
                data = decode_frame(payload)
                if h['type'] == 'status':
                    body = encode_frame(
                        dict(
                            deployment_id='cpu-gr00t',
                            status='ready',
                            workers_ready=1,
                            workers_expected=1,
                            server_mode='stateless',
                            evaluation_reporting=False))
                    out = encode_header(
                        'status_response', request_id=h['request_id'], ok=True)
                else:
                    requests.append(data)
                    prediction, elapsed = runner.predict_action(
                        data, h['unnorm_key'], h['policy_seed'])
                    body = _encode_prediction_payload(prediction, {})
                    out = encode_header(
                        'predict_response',
                        request_id=h['request_id'],
                        ok=True,
                        inference_time_s=elapsed)
                socket.send_multipart([out, body])
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=serve)
    worker.start()
    client = FluxVLAPolicyClient(
        transport=dict(
            cfg.themis.transport,
            endpoint=f'tcp://127.0.0.1:{port}',
            connect_timeout_s=5,
            request_timeout_s=5))
    try:
        client.setup()
        client.reset(TaskSpec(task_id='demo', description='pick'), 0, 0)
        obs = dict(
            over_shoulder_left_camera=np.full((360, 640, 3), 16, np.uint8),
            wrist_cam=np.full((360, 640, 3), 64, np.uint8),
            task_description='pick',
            states=np.arange(8, dtype=np.float32) / 8,
            ee_pos=np.array([.1, .2, .3]),
            ee_quat=np.array([1., 0., 0., 0.]))
        for _ in range(2):
            try:
                chunk = client.predict_action(obs,
                                              {'task_description': 'pick'})
            except Exception:
                if errors:
                    raise errors[0]
                raise
            assert chunk.actions.shape == (40, 8)
            assert np.isfinite(chunk.actions).all()
        assert len(captured) == 2
        np.testing.assert_array_equal(requests[0]['ee_pos'], obs['ee_pos'])
        np.testing.assert_array_equal(requests[0]['ee_quat'], obs['ee_quat'])
        np.testing.assert_array_equal(requests[0]['states'], obs['states'])
    finally:
        client.close()
        worker.join(6)
        socket.close(linger=0)
        context.term()
    assert not worker.is_alive()
    assert errors == []


@pytest.mark.parametrize('shape', [(40, 1), (40, 18), (40, 133), (132, ),
                                   (2, 40, 132), (1, 41, 132)])
def test_serving_checks_raw_droid_axes_before_canonicalization(shape):
    from fluxvla.engines.runners.serving.serving_runner import \
        FluxVLAServingRunner
    transform = DenormalizeDroidJointActions(
        droid_normalization_statistics(published_layout()))
    runner = FluxVLAServingRunner(
        torch.nn.Linear(1, 1),
        dataset=lambda obs: {},
        denormalize_action=transform,
        device='cpu')
    with pytest.raises(ValueError, match='DROID expects'):
        runner._to_environment_actions(
            np.zeros(shape), request_context={'state': np.zeros(8)})


def test_serving_accepts_only_singleton_batch_for_complete_droid_chunk():
    from fluxvla.engines.runners.serving.serving_runner import \
        FluxVLAServingRunner
    transform = DenormalizeDroidJointActions(
        droid_normalization_statistics(published_layout()))
    runner = FluxVLAServingRunner(
        torch.nn.Linear(1, 1),
        dataset=lambda obs: {},
        denormalize_action=transform,
        device='cpu')
    output = runner._to_environment_actions(
        np.zeros((1, 40, 132)), request_context={'state': np.zeros(8)})
    assert output.shape == (40, 8)


@pytest.mark.parametrize('world', ['3', '6', '12'])
def test_groot_inference_config_import_does_not_validate_training_batch(
        monkeypatch, world):
    monkeypatch.setenv('WORLD_SIZE', world)
    cfg = Config.fromfile(str(_GROOT_CONFIG))
    cfg.merge_from_dict({
        'runner.expected_global_batch_size': None,
        'train_dataloader.per_device_batch_size': 16
    })
    from fluxvla.engines.runners.fsdp_train_runner import FSDPTrainRunner
    assert FSDPTrainRunner._resolve_grad_accumulation_steps(
        cfg.runner.grad_accumulation_steps,
        cfg.train_dataloader.per_device_batch_size, int(world),
        cfg.runner.expected_global_batch_size) == 1


def test_droid_statistics_conversion_accepts_exported_run_without_reconversion(
):
    converted = droid_normalization_statistics(published_layout())
    result = droid_normalization_statistics(converted)
    assert result == converted
    assert result is not converted
    result['robolab_droid']['action']['max'][0][0] += 1
    assert result != converted
    with pytest.raises(ValueError, match='Expected published DROID'):
        droid_normalization_statistics({'other_model': {}})
    converted['robolab_droid']['action']['max'][0][0] = float('nan')
    with pytest.raises(ValueError, match='converted DROID'):
        droid_normalization_statistics(converted)


def test_left_padding_resolves_the_selected_tokenizer_pad_id(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    backend = Tokenizer(
        WordLevel({
            '<unk>': 0,
            'one': 1,
            'two': 2,
            '<pad>': 3
        },
                  unk_token='<unk>'))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token='<unk>', pad_token='<pad>')
    tokenizer.save_pretrained(tmp_path)
    collator = DictCollator(
        keys=['lang_tokens', 'lang_masks'],
        left_pad_values=dict(
            lang_tokens=dict(
                type='PretrainedTokenizer', model_path=str(tmp_path)),
            lang_masks=0))
    rows = [
        dict(
            lang_tokens=np.array(ids), lang_masks=np.ones(len(ids), dtype=int))
        for ids in ([1], [1, 2])
    ]
    assert collator(rows)['lang_tokens'].tolist() == [[3, 1], [1, 2]]
