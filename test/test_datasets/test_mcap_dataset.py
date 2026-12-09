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

import base64
import json

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip('mcap')
pytest.importorskip('mcap_ros2')

from mcap.writer import Writer as McapWriter  # noqa: E402
from mcap_ros2.writer import Writer as Ros2Writer  # noqa: E402

from fluxvla.collators.dict_collator import DictCollator  # noqa: E402
from fluxvla.datasets.dataset_wrapper import \
    DistributedRepeatingDataset  # noqa: E402
from fluxvla.datasets.mcap_dataset import McapDataset  # noqa: E402
from fluxvla.datasets.utils import mcap_index  # noqa: E402
from fluxvla.datasets.utils.mcap_io import format_poses  # noqa: E402

_TIME = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
_JOINT_STATE = """std_msgs/Header header
string[] name
float64[] position
float64[] velocity
float64[] effort""" + _TIME
_COMPRESSED_VIDEO = """builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
_COMPRESSED_IMAGE = """std_msgs/Header header
string format
uint8[] data""" + _TIME

T0 = 1_000_000_000_000
MS = 1_000_000
JOINTS = ['j0', 'j1']


def _png(value: int) -> bytes:
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[..., 0] = value  # red in RGB
    ok, buffer = cv2.imencode('.png', image[..., ::-1])
    assert ok
    return buffer.tobytes()


def _header(t_ns: int, frame_id: str = '') -> dict:
    return dict(
        stamp=dict(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000),
        frame_id=frame_id)


def _write_ros2_episode(path,
                        task='stack the cups',
                        duration_ms=1000,
                        joint_gap_ms=None):
    """10 Hz camera and 50 Hz joints; joint value at t ms is t / 1000."""
    with open(path, 'wb') as f:
        writer = Ros2Writer(f, chunk_size=4096)
        joint = writer.register_msgdef('sensor_msgs/msg/JointState',
                                       _JOINT_STATE)
        image = writer.register_msgdef('sensor_msgs/msg/CompressedImage',
                                       _COMPRESSED_IMAGE)
        if task is not None:
            writer.add_metadata('episode', {'task': task})
        for t_ms in range(0, duration_ms, 20):
            if joint_gap_ms and joint_gap_ms[0] <= t_ms < joint_gap_ms[1]:
                continue
            t = T0 + t_ms * MS
            for topic, scale in (('/arm', 1.0), ('/arm_cmd', 2.0)):
                writer.write_message(
                    topic,
                    joint,
                    dict(
                        header=_header(t),
                        name=JOINTS,
                        position=[scale * t_ms / 1000, -scale * t_ms / 1000],
                        velocity=[0.0, 0.0],
                        effort=[]),
                    log_time=t,
                    publish_time=t)
        for k, t_ms in enumerate(range(5, duration_ms, 100)):
            t = T0 + t_ms * MS
            writer.write_message(
                '/camera_high',
                image,
                dict(header=_header(t), format='png', data=_png(k)),
                log_time=t,
                publish_time=t)
        writer.finish()


def _dataset(path, **kwargs):
    options = dict(
        data_root_path=str(path),
        transforms=[],
        state_features=['/arm'],
        action_features=['/arm_cmd'],
        camera_topics=['/camera_high'],
        action_window_size=4,
        cache_dir=None)
    options.update(kwargs)
    return McapDataset(**options)


def test_camera_clock_hold_alignment_and_sample_layout(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_ros2_episode(path)
    dataset = _dataset(path)

    assert len(dataset) == 10
    sample = dataset.__getitem__(2, {'private': {'tag': 1}})
    # Frame 2 is the camera image at 205 ms; the newest joints are at 200 ms.
    np.testing.assert_allclose(sample['states'], [0.2, -0.2], atol=1e-6)
    np.testing.assert_allclose(
        sample['actions'][:, 0], [0.4, 0.6, 0.8, 1.0], atol=1e-6)
    np.testing.assert_array_equal(sample['action_masks'], np.ones(4))
    assert sample['timestamp'] == pytest.approx(0.2)
    assert sample['timestamp'].dtype == np.float64
    assert sample['task_description'] == 'stack the cups'
    assert sample['stats'] == {'tag': 1}
    assert len(sample['images']) == 1
    image = sample['images'][0]
    assert image.shape == (3, 4, 6) and image.dtype == np.uint8
    assert (image[0] == 2).all() and (image[1:] == 0).all()
    np.testing.assert_array_equal(sample['img_masks'], [True])

    stats = dataset.stats[0]['stats']
    assert set(stats) == {'observation.state', 'action', 'timestamp'}
    assert stats['observation.state']['count'] == [10]
    assert stats['action']['max'] == pytest.approx([1.8, 0.0])


def test_action_window_pads_episode_end(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_ros2_episode(path)
    sample = _dataset(path).__getitem__(8, {'private': {}})

    np.testing.assert_allclose(
        sample['actions'][:, 0], [1.6, 1.8, 1.8, 1.8], atol=1e-6)
    np.testing.assert_array_equal(sample['action_masks'], [1, 1, 0, 0])


def test_fps_grid_marks_stale_frames_invalid(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_ros2_episode(path, joint_gap_ms=(400, 700))
    dataset = _dataset(path, fps=20, max_age_s=0.05)
    episode = dataset.episodes[0]

    # The grid starts at the first camera frame (5 ms); joints stop at 380 ms
    # and resume at 700 ms, so frames more than 50 ms after 380 ms are stale.
    grid_ms = episode['timestamps'] * 1000 + 5
    stale = (grid_ms - 380 > 50) & (grid_ms < 700)
    assert stale.any()
    np.testing.assert_array_equal(episode['valid'], ~stale)
    assert not np.isin(dataset.sample_frames, np.flatnonzero(stale)).any()

    frame = int(np.flatnonzero(stale)[0]) - 2
    masks = dataset.__getitem__(
        int(np.flatnonzero(dataset.sample_frames == frame)[0]),
        {'private': {}})['action_masks']
    np.testing.assert_array_equal(masks, [1, 1, 0, 0])


def test_joint_selection_task_map_and_missing_task(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_ros2_episode(path, task='cups')
    dataset = _dataset(
        path,
        state_features=[dict(topic='/arm', joints=['j1'])],
        task_map={'cups': 'stack the cups'})
    sample = dataset.__getitem__(1, {'private': {}})
    np.testing.assert_allclose(sample['states'], [-0.1], atol=1e-6)
    assert sample['task_description'] == 'stack the cups'

    untasked = tmp_path / 'untasked.mcap'
    _write_ros2_episode(untasked, task=None)
    with pytest.raises(ValueError, match='no task'):
        _dataset(untasked)
    assert _dataset(
        untasked, default_task='fallback').episodes[0]['task'] == 'fallback'


def test_index_cache_is_reused(tmp_path, monkeypatch):
    path = tmp_path / 'episode.mcap'
    _write_ros2_episode(path)
    cache_dir = tmp_path / 'cache'
    first = _dataset(path, cache_dir=str(cache_dir))
    assert len(list(cache_dir.glob('*.npz'))) == 1

    def fail(*args, **kwargs):
        raise AssertionError('index should be loaded from cache')

    monkeypatch.setattr(mcap_index, 'build_episode_index', fail)
    second = _dataset(path, cache_dir=str(cache_dir))
    np.testing.assert_array_equal(second.episodes[0]['states'],
                                  first.episodes[0]['states'])
    assert second.episodes[0]['task'] == 'stack the cups'


def test_truncated_file_raises_or_is_skipped(tmp_path):
    good = tmp_path / 'a.mcap'
    _write_ros2_episode(good)
    bad = tmp_path / 'b.mcap'
    data = good.read_bytes()
    bad.write_bytes(data[:len(data) // 2])

    with pytest.raises(RuntimeError, match='no summary'):
        _dataset(tmp_path)
    dataset = _dataset(tmp_path, skip_invalid_files=True)
    assert [e['path'] for e in dataset.episodes] == [str(good)]


def test_json_channels_and_tf_features(tmp_path):
    path = tmp_path / 'episode.mcap'
    with open(path, 'wb') as f:
        writer = McapWriter(f)
        writer.start()
        schema = writer.register_schema('json', 'jsonschema', b'{}')
        tf = writer.register_channel('/tf', 'json', schema)
        camera = writer.register_channel('/camera', 'json', schema)
        writer.add_metadata('episode', {'task': 'reach'})
        for k in range(5):
            t = T0 + k * 100 * MS
            stamp = dict(sec=t // 1_000_000_000, nsec=t % 1_000_000_000)
            message = dict(transforms=[
                dict(
                    timestamp=stamp,
                    parent_frame_id='base_link',
                    child_frame_id='left_eef',
                    translation=dict(x=k, y=0.0, z=1.0),
                    rotation=dict(x=0.0, y=0.0, z=0.0, w=1.0))
            ])
            writer.add_message(tf, t, json.dumps(message).encode(), t)
            # Foxglove JSON: header-less timestamp and base64 image bytes.
            # The log time adds a growing delay so header stamps are tested.
            image = dict(
                timestamp=dict(sec=stamp['sec'], nsec=stamp['nsec'] + MS),
                format='png',
                data=base64.b64encode(_png(k)).decode())
            log_time = t + (k + 2) * MS
            writer.add_message(camera, log_time,
                               json.dumps(image).encode(), log_time)
        writer.finish()

    eef = dict(topic='/tf', child_frame='left_eef', parent_frame='base_link')
    dataset = _dataset(
        path,
        state_features=[eef],
        action_features=[eef],
        camera_topics=['/camera'],
        time_source='header')
    sample = dataset.__getitem__(3, {'private': {}})
    np.testing.assert_allclose(sample['states'], [3, 0, 1, 0, 0, 0, 1])
    assert sample['timestamp'] == pytest.approx(0.3, abs=1e-6)
    assert (sample['images'][0][0] == 3).all()


def _encode_h264(num_frames, gop):
    """Annex B H.264 packets of solid-gray frames, without B-frames."""
    av = pytest.importorskip('av')
    if 'libx264' not in av.codecs_available:
        pytest.skip('PyAV build without libx264')
    encoder = av.CodecContext.create('libx264', 'w')
    encoder.width, encoder.height, encoder.pix_fmt = 64, 48, 'yuv420p'
    encoder.options = {
        'g':
        str(gop),
        'bf':
        '0',
        'x264-params':
        f'keyint={gop}:min-keyint={gop}:scenecut=0:'
        'repeat-headers=1',
    }
    packets = []
    for k in range(num_frames):
        image = np.full((48, 64, 3), 20 + 12 * k, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
        frame.pts = k
        packets.extend(bytes(p) for p in encoder.encode(frame))
    packets.extend(bytes(p) for p in encoder.encode(None))
    assert len(packets) == num_frames
    return packets


def test_h264_video_frames_decode_from_preceding_keyframe(tmp_path):
    av = pytest.importorskip('av')
    packets = _encode_h264(num_frames=10, gop=4)
    # Drop the first keyframe: frames 1-3 cannot be decoded.
    path = tmp_path / 'episode.mcap'
    with open(path, 'wb') as f:
        writer = Ros2Writer(f, chunk_size=4096)
        joint = writer.register_msgdef('sensor_msgs/msg/JointState',
                                       _JOINT_STATE)
        video = writer.register_msgdef('foxglove_msgs/msg/CompressedVideo',
                                       _COMPRESSED_VIDEO)
        writer.add_metadata('episode', {'task': 'video'})
        for k in range(1, 10):
            t = T0 + k * 100 * MS
            writer.write_message(
                '/arm',
                joint,
                dict(
                    header=_header(t),
                    name=JOINTS,
                    position=[k, -k],
                    velocity=[],
                    effort=[]),
                log_time=t,
                publish_time=t)
            writer.write_message(
                '/camera',
                video,
                dict(
                    timestamp=_header(t + MS)['stamp'],
                    frame_id='camera',
                    data=list(packets[k]),
                    format='h264'),
                log_time=t + MS,
                publish_time=t + MS)
        writer.finish()

    dataset = _dataset(
        path,
        state_features=['/arm'],
        action_features=['/arm'],
        camera_topics=['/camera'])
    episode = dataset.episodes[0]
    assert episode['camera_codecs'] == ['h264']
    np.testing.assert_array_equal(episode['valid'], [False] * 3 + [True] * 6)

    decoder = av.CodecContext.create('h264', 'r')
    reference = []
    for packet in packets + [None]:
        frames = decoder.decode(None if packet is None else av.Packet(packet))
        reference.extend(
            frame.to_ndarray(format='rgb24').transpose(2, 0, 1)
            for frame in frames)
    for index, frame in enumerate(dataset.sample_frames):
        sample = dataset.__getitem__(index, {'private': {}})
        np.testing.assert_allclose(sample['states'], [frame + 1, -frame - 1])
        # Frame f holds message f + 1 (the first message was dropped).
        np.testing.assert_array_equal(sample['images'][0],
                                      reference[frame + 1])


def test_relative_pose_rotation_formats_and_vector_fields(tmp_path):
    path = tmp_path / 'episode.mcap'
    half = float(np.sqrt(0.5))
    with open(path, 'wb') as f:
        writer = McapWriter(f)
        writer.start()
        schema = writer.register_schema('json', 'jsonschema', b'{}')
        tf = writer.register_channel('/tf', 'json', schema)
        imu = writer.register_channel('/imu', 'json', schema)
        camera = writer.register_channel('/camera', 'json', schema)
        writer.add_metadata('episode', {'task': 'reach'})
        for k in range(4):
            t = T0 + k * 100 * MS
            transforms = [
                dict(
                    parent_frame_id='base_link',
                    child_frame_id='camera_high',
                    translation=dict(x=1.0, y=0.0, z=0.0),
                    rotation=dict(x=0.0, y=0.0, z=half, w=half)),
                dict(
                    parent_frame_id='base_link',
                    child_frame_id='left_eef',
                    translation=dict(x=k, y=0.0, z=1.0),
                    rotation=dict(x=0.0, y=0.0, z=0.0, w=1.0)),
            ]
            writer.add_message(
                tf, t,
                json.dumps(dict(transforms=transforms)).encode(), t)
            reading = dict(linear_acceleration=dict(x=k, y=2.0, z=9.8))
            writer.add_message(imu, t, json.dumps(reading).encode(), t)
            image = dict(format='png', data=base64.b64encode(_png(k)).decode())
            writer.add_message(camera, t + MS,
                               json.dumps(image).encode(), t + MS)
        writer.finish()

    eef = dict(topic='/tf', child_frame='left_eef', parent_frame='base_link')
    cam = dict(
        topic='/tf', child_frame='camera_high', parent_frame='base_link')
    states = [
        dict(eef, relative_to=cam, rotation=rotation)
        for rotation in ('quat', 'rot6d', 'quat_rot6d')
    ] + [dict(topic='/imu', field='linear_acceleration')]
    dataset = _dataset(
        path,
        state_features=states,
        action_features=[eef],
        camera_topics=['/camera'])
    state = dataset.__getitem__(3, {'private': {}})['states']

    # The camera is yawed +90 deg at x=1, so the eef at (3, 0, 1) is at
    # (0, -2, 1) in the camera frame with a -90 deg yaw.
    position = [0, -2, 1]
    quat = np.array([0, 0, -half, half])
    rot6d = [0, -1, 0, 1, 0, 0]
    assert len(state) == 7 + 9 + 13 + 3
    np.testing.assert_allclose(state[0:3], position, atol=1e-6)
    np.testing.assert_allclose(state[7:16], position + rot6d, atol=1e-6)
    np.testing.assert_allclose(state[16:19], position, atol=1e-6)
    np.testing.assert_allclose(state[23:29], rot6d, atol=1e-6)
    np.testing.assert_allclose(state[29:], [3, 2, 9.8], atol=1e-6)
    # q and -q are the same rotation.
    for start in (3, 19):
        assert abs(np.dot(state[start:start + 4], quat)) == pytest.approx(1)


def test_quaternions_stay_continuous_across_frames():
    from scipy.spatial.transform import Rotation

    # Sweeping through -90 deg flips scipy's per-frame quaternion sign.
    angles = np.deg2rad(np.linspace(-80, -100, 21))
    matrices = np.tile(np.eye(4), (len(angles), 1, 1))
    matrices[:, :3, :3] = Rotation.from_euler('x', angles).as_matrix()
    quats = format_poses(matrices, 'quat')[:, 3:]
    assert (np.einsum('ij,ij->i', quats[1:], quats[:-1]) > 0).all()
    np.testing.assert_allclose(
        Rotation.from_quat(quats).as_matrix(), matrices[:, :3, :3], atol=1e-9)


def test_tf_chain_with_static_edges(tmp_path):
    from scipy.spatial.transform import Rotation

    def edge(parent, child, xyz, quat):
        return dict(
            parent_frame_id=parent,
            child_frame_id=child,
            translation=dict(zip('xyz', xyz)),
            rotation=dict(zip('xyzw', quat)))

    def matrix(xyz, quat):
        out = np.eye(4)
        out[:3, :3] = Rotation.from_quat(quat).as_matrix()
        out[:3, 3] = xyz
        return out

    mount = ([0.06, -0.03, 0.05], [-0.5, 0.5, -0.5, 0.5])
    eef_quat = [0.0, 0.0, 0.0, -1.0]  # w < 0 must be kept on direct edges
    path = tmp_path / 'episode.mcap'
    with open(path, 'wb') as f:
        writer = McapWriter(f)
        writer.start()
        schema = writer.register_schema('json', 'jsonschema', b'{}')
        tf = writer.register_channel('/tf', 'json', schema)
        static = writer.register_channel('/tf_static', 'json', schema)
        camera = writer.register_channel('/camera', 'json', schema)
        writer.add_metadata('episode', {'task': 'look'})
        writer.add_message(
            static, T0,
            json.dumps(
                dict(transforms=[edge('head_pitch', 'camera_high', *mount)
                                 ])).encode(), T0)
        expected = []
        for k in range(4):
            t = T0 + k * 100 * MS
            yaw = Rotation.from_euler('z', 10 * k, degrees=True).as_quat()
            pitch = Rotation.from_euler('y', 5 * k, degrees=True).as_quat()
            edges = [
                edge('base_link', 'head_yaw', [0, 0, 1.2], yaw),
                edge('head_yaw', 'head_pitch', [0, 0, 0.1], pitch),
                edge('base_link', 'left_eef', [0.5, 0.2 * k, 0.9], eef_quat),
                # Unrelated frames: an object that changes parent, and a
                # late, sparse edge above the common ancestor.
                edge('table' if k < 2 else 'gripper', 'obj', [0, 0, 0],
                     [0, 0, 0, 1]),
            ] + ([edge('odom', 'base_link', [9, 9, 0], [0, 0, 0, 1])]
                 if k == 3 else [])
            writer.add_message(tf, t,
                               json.dumps(dict(transforms=edges)).encode(), t)
            image = dict(format='png', data=base64.b64encode(_png(k)).decode())
            writer.add_message(camera, t + MS,
                               json.dumps(image).encode(), t + MS)
            cam = (
                matrix([0, 0, 1.2], yaw) @ matrix([0, 0, 0.1], pitch)
                @ matrix(*mount))
            rel = np.linalg.inv(cam) @ matrix([0.5, 0.2 * k, 0.9], eef_quat)
            expected.append(
                np.concatenate([rel[:3, 3], rel[:3, 0], rel[:3, 1]]))
        writer.finish()

    head = dict(
        topic='/tf', parent_frame='base_link', child_frame='camera_high')
    eef = dict(topic='/tf', parent_frame='base_link', child_frame='left_eef')
    mount_spec = dict(
        topic='/tf_static',
        parent_frame='head_pitch',
        child_frame='camera_high')
    dataset = _dataset(
        path,
        state_features=[dict(eef, relative_to=head, rotation='rot6d'), eef],
        action_features=[head, mount_spec],
        camera_topics=['/camera'])
    assert dataset.episodes[0]['valid'].all()
    for frame in range(4):
        sample = dataset.__getitem__(frame, {'private': {}})
        np.testing.assert_allclose(
            sample['actions'][0, 7:], mount[0] + mount[1], atol=1e-6)
        state = sample['states']
        np.testing.assert_allclose(state[:9], expected[frame], atol=1e-6)
        np.testing.assert_allclose(
            state[9:], [0.5, 0.2 * frame, 0.9] + eef_quat, atol=1e-6)

    missing = dict(topic='/tf', parent_frame='base_link', child_frame='nope')
    with pytest.raises(ValueError, match="'nope' not found"):
        _dataset(
            path,
            state_features=[missing],
            action_features=[eef],
            camera_topics=['/camera'])


def test_distributed_wrapper_dataloader_with_workers(tmp_path):
    for i in range(2):
        _write_ros2_episode(tmp_path / f'ep{i}.mcap')
    wrapper = DistributedRepeatingDataset(
        datasets=dict(
            type='McapDataset',
            data_root_path=str(tmp_path),
            state_features=['/arm'],
            action_features=['/arm_cmd'],
            camera_topics=['/camera_high'],
            action_window_size=4,
            embodiment_id=7,
            transforms=[dict(type='ResizeImages', height=8, width=8)],
            cache_dir=None),
        statistic_keys=['observation.state', 'action'],
        name_mappings={'observation.state': ['proprio']})
    stats = wrapper.dataset_statistics['private']
    assert set(stats) == {'proprio', 'action'}

    collator = DictCollator(
        keys=[
            'states', 'timestamp', 'actions', 'action_masks', 'images',
            'img_masks', 'embodiment_ids'
        ],
        meta_keys=['task_description', 'info', 'stats'])
    loader = torch.utils.data.DataLoader(
        wrapper, batch_size=3, num_workers=2, collate_fn=collator)
    # The default fd-passing strategy uses sockets, which conftest blocks.
    strategy = torch.multiprocessing.get_sharing_strategy()
    torch.multiprocessing.set_sharing_strategy('file_system')
    try:
        batch = next(iter(loader))
    finally:
        torch.multiprocessing.set_sharing_strategy(strategy)
    assert batch['states'].shape == (3, 2)
    assert batch['actions'].shape == (3, 4, 2)
    assert batch['images'].shape == (3, 3, 8, 8)
    assert batch['embodiment_ids'].tolist() == [7, 7, 7]
