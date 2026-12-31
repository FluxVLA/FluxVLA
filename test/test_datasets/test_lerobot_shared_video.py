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
"""LeRobot v3 episodes that share one MP4 must decode their own frames."""

from types import SimpleNamespace

import av
import numpy as np
import pytest

from fluxvla.datasets.utils.video_decode import make_lerobot_video_context
from fluxvla.transforms.transform_inputs import DecodeLeRobotVideoSequence
from scripts.infer_arm_progress import _decode_raw_frame

FPS = 10
EPISODE_LENGTH = 20
SHARED = 'observation.images.cam_high'
SEPARATE = 'observation.images.cam_wrist'
INFO = dict(
    chunks_size=1000,
    video_path='videos/{video_key}/chunk-{chunk_index:03d}/'
    'file-{file_index:03d}.mp4')


def write_video(root, key, file_index, frames):
    """Encode frames whose gray level is five times the frame number."""
    path = root / f'videos/{key}/chunk-000/file-{file_index:03d}.mp4'
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('mpeg4', rate=FPS)
        stream.width = stream.height = 32
        stream.pix_fmt = 'yuv420p'
        for number in frames:
            image = np.full((32, 32, 3), 5 * number, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


@pytest.fixture
def data_root(tmp_path):
    first = range(EPISODE_LENGTH)
    second = range(EPISODE_LENGTH, 2 * EPISODE_LENGTH)
    write_video(tmp_path, SHARED, 0, [*first, *second])
    write_video(tmp_path, SEPARATE, 0, first)
    write_video(tmp_path, SEPARATE, 1, second)
    return tmp_path


def episode_meta(episode_index):
    return {
        f'videos/{SHARED}/chunk_index': 0,
        f'videos/{SHARED}/file_index': 0,
        f'videos/{SHARED}/from_timestamp':
        episode_index * EPISODE_LENGTH / FPS,
        f'videos/{SEPARATE}/chunk_index': 0,
        f'videos/{SEPARATE}/file_index': episode_index,
        f'videos/{SEPARATE}/from_timestamp': 0.0,
    }


def frame_numbers(images):
    return np.rint(images.mean(axis=(-3, -2, -1)) / 5).astype(int)


@pytest.mark.parametrize('episode_index', [0, 1])
def test_sequence_decodes_frames_of_the_requested_episode(
        data_root, episode_index):
    frame_indices = np.array([0, 5, 10, 19])
    context = make_lerobot_video_context(data_root, INFO,
                                         episode_meta(episode_index),
                                         episode_index, frame_indices / FPS)
    transform = DecodeLeRobotVideoSequence([SHARED, SEPARATE])

    images = transform(dict(lerobot_video=context))['images']

    expected = episode_index * EPISODE_LENGTH + frame_indices
    np.testing.assert_array_equal(
        frame_numbers(images), np.stack([expected, expected], axis=1))


@pytest.mark.parametrize('episode_index', [0, 1])
def test_arm_progress_video_shows_the_requested_episode(
        data_root, episode_index):
    dataset = SimpleNamespace(
        dataset=[dict(episode_index=episode_index, timestamp=0.5)],
        data_root_path=[str(data_root)],
        info=[INFO],
        episodes_meta=[{
            episode_index: episode_meta(episode_index)
        }],
        _get_dataset_index=lambda _: 0)

    image = _decode_raw_frame(dataset, 0, SHARED)

    assert frame_numbers(image) == episode_index * EPISODE_LENGTH + 5
