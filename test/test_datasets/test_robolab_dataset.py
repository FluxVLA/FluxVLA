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
"""CPU tests for the online RoboLab observation adapter."""

import numpy as np
import pytest
import torch

from fluxvla.datasets.robolab_dataset import RoboLabEvalDataset
from fluxvla.transforms import normalize, transform_inputs  # noqa: F401

_CAMERA_KEYS = ('exterior', 'wrist')


@pytest.fixture
def observation():
    return dict(
        exterior=np.zeros((2, 3, 3), dtype=np.uint8),
        wrist=np.full((2, 3, 3), 127, dtype=np.uint8),
        states=np.array([2., 3.], dtype=np.float32),
        task_description='Pick up the cup',
    )


def _build_dataset(norm_stats=None):
    transforms = [
        dict(
            type='ProcessEvalInputs',
            img_keys=_CAMERA_KEYS,
            num_padding_imgs=1)
    ]
    if norm_stats is not None:
        transforms.append(
            dict(
                type='StateFromInputs', stat_key='state',
                norm_type='quantile'))
    transforms.append(
        dict(
            type='PackModelInputs',
            key_mapping=dict(states='states', img_masks='img_masks'),
            dtypes=dict(states='float32', img_masks='bool'),
        ))
    return RoboLabEvalDataset(
        img_keys=_CAMERA_KEYS,
        transforms=transforms,
        norm_stats=norm_stats,
        unnorm_key='droid' if norm_stats else None)


def test_robolab_eval_packs_cpu_batch_and_copies_raw_state(observation):
    dataset = _build_dataset()
    assert dataset.last_raw_state is None
    batch, replay_image = dataset(observation)
    assert replay_image is None
    torch.testing.assert_close(batch['states'], torch.tensor([[2., 3.]]))
    torch.testing.assert_close(batch['img_masks'],
                               torch.tensor([[True, True, False]]))
    assert batch['states'].device.type == 'cpu'
    np.testing.assert_array_equal(dataset.last_raw_state, [2., 3.])

    batch['states'][0, 0] = 99.
    np.testing.assert_array_equal(observation['states'], [2., 3.])
    observation['states'][0] = 100.
    np.testing.assert_array_equal(dataset.last_raw_state, [2., 3.])


@pytest.mark.parametrize(('field', 'value', 'error', 'message'), [
    ('wrist', None, KeyError, 'Missing image key.*wrist'),
    ('exterior', np.zeros((2, 3, 3), dtype=np.float32), TypeError, 'uint8'),
    ('states', np.array([0., np.nan]), ValueError, 'finite real'),
],
                         ids=['missing-camera', 'float-image', 'nan-state'])
def test_robolab_eval_clears_previous_state_on_invalid_input(
        observation, field, value, error, message):
    dataset = _build_dataset()
    dataset(observation)
    assert dataset.last_raw_state is not None
    if value is None:
        del observation[field]
    else:
        observation[field] = value
    with pytest.raises(error, match=message):
        dataset(observation)
    assert dataset.last_raw_state is None


def test_robolab_eval_uses_configured_statistics(observation):
    stats = dict(droid=dict(state=dict(q01=[0., 0.], q99=[4., 4.])))
    dataset = _build_dataset(stats)
    request_stats = dict(state=dict(q01=[100., 100.], q99=[200., 200.]))
    observation['norm_stats'] = request_stats

    batch, _ = dataset(observation)

    torch.testing.assert_close(
        batch['states'], torch.tensor([[0., .5]]), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(dataset.last_raw_state, [2., 3.])
    assert observation['norm_stats'] == request_stats


def test_robolab_eval_clears_previous_state_on_transform_error(observation):
    stats = dict(droid=dict(state=dict(q01=[0., 0.], q99=[4., 4.])))
    dataset = _build_dataset(stats)
    dataset(observation)
    assert dataset.last_raw_state is not None
    observation['states'] = np.array([1., 2., 3.], dtype=np.float32)
    with pytest.raises(ValueError, match='State stats width'):
        dataset(observation)
    assert dataset.last_raw_state is None
