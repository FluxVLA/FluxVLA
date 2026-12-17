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

import av
import cv2
import numpy as np
import pytest
import torch
from mcap.exceptions import McapError
from mcap_ros2.writer import Writer as Ros2Writer
from scipy.spatial.transform import Rotation

from fluxvla.collators.dict_collator import DictCollator
from fluxvla.datasets.dataset_wrapper import DistributedRepeatingDataset
from fluxvla.datasets.mcap_dataset import McapDataset
from fluxvla.datasets.utils import mcap_index
from fluxvla.datasets.utils.mcap_io import format_poses
from fluxvla.transforms.transform_images import ResizeImages  # noqa: F401
from fluxvla.transforms.transform_inputs import ProcessMcapInputs  # noqa: F401

_HEADER = """
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
_QUATERNION = """
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
"""
_MSGDEFS = {
    'sensor_msgs/msg/JointState':
    """std_msgs/Header header
string[] name
float64[] position
float64[] velocity
float64[] effort""" + _HEADER,
    'sensor_msgs/msg/CompressedImage':
    """std_msgs/Header header
string format
uint8[] data""" + _HEADER,
    'foxglove_msgs/msg/CompressedVideo':
    """builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
""",
    'tf2_msgs/msg/TFMessage':
    """geometry_msgs/TransformStamped[] transforms
================================================================================
MSG: geometry_msgs/TransformStamped
std_msgs/Header header
string child_frame_id
Transform transform
================================================================================
MSG: geometry_msgs/Transform
Vector3 translation
Quaternion rotation
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z""" + _QUATERNION + _HEADER,
    'geometry_msgs/msg/PoseStamped':
    """std_msgs/Header header
Pose pose
================================================================================
MSG: geometry_msgs/Pose
Point position
Quaternion orientation
================================================================================
MSG: geometry_msgs/Point
float64 x
float64 y
float64 z""" + _QUATERNION + _HEADER,
    'std_msgs/msg/Float64':
    'float64 data',
}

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


def _joints(t, position):
    return dict(
        header=_header(t),
        name=JOINTS,
        position=position,
        velocity=[0.0] * len(position),
        effort=[])


def _image(t, value):
    return dict(header=_header(t), format='png', data=_png(value))


def _transform(t, parent, child, xyz, quat):
    return dict(
        header=_header(t, parent),
        child_frame_id=child,
        transform=dict(
            translation=dict(zip('xyz', map(float, xyz))),
            rotation=dict(zip('xyzw', map(float, quat)))))


def _write(path, messages, task='stack the cups'):
    """Write ``(topic, schema, message, log_time)`` tuples as ROS 2 CDR."""
    with open(path, 'wb') as f:
        writer = Ros2Writer(f, chunk_size=4096)
        schemas = {}
        if task is not None:
            writer.add_metadata('episode', {'task': task})
        for topic, schema, message, t in sorted(
                messages, key=lambda item: item[3]):
            if schema not in schemas:
                schemas[schema] = writer.register_msgdef(
                    schema, _MSGDEFS[schema])
            writer.write_message(
                topic, schemas[schema], message, log_time=t, publish_time=t)
        writer.finish()


def _write_episode(path, task='stack the cups', joint_gap_ms=None):
    """10 Hz camera and 50 Hz joints; joint value at t ms is t / 1000."""
    messages = []
    for t_ms in range(0, 1000, 20):
        if joint_gap_ms and joint_gap_ms[0] <= t_ms < joint_gap_ms[1]:
            continue
        t = T0 + t_ms * MS
        for topic, scale in (('/arm', 1.0), ('/arm_cmd', 2.0)):
            value = scale * t_ms / 1000
            messages.append((topic, 'sensor_msgs/msg/JointState',
                             _joints(t, [value, -value]), t))
    for k, t_ms in enumerate(range(5, 1000, 100)):
        t = T0 + t_ms * MS
        messages.append(
            ('/camera_high', 'sensor_msgs/msg/CompressedImage', _image(t,
                                                                       k), t))
    _write(path, messages, task)


def _process_inputs(**kwargs):
    return dict(
        type='ProcessMcapInputs',
        mcap_keys=[
            'observation.state', 'timestamp', 'actions', 'action_masks',
            'info', 'stats'
        ],
        name_mappings={'observation.state': ['states']},
        **kwargs)


def _dataset(path, **kwargs):
    options = dict(
        data_root_path=str(path),
        transforms=[_process_inputs()],
        state_features=['/arm'],
        action_features=['/arm_cmd'],
        camera_topics=['/camera_high'],
        action_window_size=4)
    options.update(kwargs)
    return McapDataset(**options)


def _sample(dataset, index, stats=None):
    return dataset.__getitem__(index, {'private': stats or {}})


def test_camera_clock_hold_alignment_and_sample_layout(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path)
    dataset = _dataset(path)

    assert len(dataset) == 10
    raw = _dataset(path, transforms=[])
    assert set(_sample(raw, 2)) == {
        'observation.state', 'actions', 'action_masks', 'timestamp',
        'task_description', 'info', 'stats'
    }
    sample = _sample(dataset, 2, {'tag': 1})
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
    assert 'embodiment_ids' not in sample

    stats = dataset.stats[0]['stats']
    assert set(stats) == {'observation.state', 'action', 'timestamp'}
    assert stats['observation.state']['count'] == [10]
    assert stats['action']['max'] == pytest.approx([1.8, 0.0])


def test_process_inputs_padding_and_embodiment(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path)
    sample = _sample(
        _dataset(
            path,
            transforms=[_process_inputs(embodiment_id=3, num_padding_imgs=2)]),
        0)
    assert len(sample['images']) == 3
    assert not sample['images'][2].any()
    np.testing.assert_array_equal(sample['img_masks'], [True, False, False])
    assert sample['embodiment_ids'] == 3


def test_action_window_pads_episode_end(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path)
    sample = _sample(_dataset(path), 8)

    np.testing.assert_allclose(
        sample['actions'][:, 0], [1.6, 1.8, 1.8, 1.8], atol=1e-6)
    np.testing.assert_array_equal(sample['action_masks'], [1, 1, 0, 0])
    with pytest.raises(AssertionError, match='window_start_idx'):
        _dataset(path, window_start_idx=-1)


def test_terminal_padding_keeps_stale_last_action_masked(tmp_path):
    path = tmp_path / 'episode.mcap'
    # Joints stop at 840 ms, so the last camera frame (905 ms) is stale.
    _write_episode(path, joint_gap_ms=(850, 1000))
    dataset = _dataset(path, max_age_s=0.05, supervise_terminal_padding=True)
    np.testing.assert_array_equal(dataset.episodes[0]['valid'],
                                  [True] * 9 + [False])
    sample = _sample(dataset, 8)
    np.testing.assert_array_equal(sample['action_masks'], [1, 0, 0, 0])


def test_fps_grid_marks_stale_frames_invalid(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path, joint_gap_ms=(400, 700))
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
    masks = _sample(dataset,
                    int(np.flatnonzero(dataset.sample_frames == frame)[0]))
    np.testing.assert_array_equal(masks['action_masks'], [1, 1, 0, 0])


def test_joint_selection_task_map_and_missing_task(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path, task='cups')
    dataset = _dataset(
        path,
        state_features=[dict(topic='/arm', joints=['j1'])],
        task_map={'cups': 'stack the cups'})
    sample = _sample(dataset, 1)
    np.testing.assert_allclose(sample['states'], [-0.1], atol=1e-6)
    assert sample['task_description'] == 'stack the cups'

    untasked = tmp_path / 'untasked.mcap'
    _write_episode(untasked, task=None)
    with pytest.raises(ValueError, match='no task'):
        _dataset(untasked)
    assert _dataset(
        untasked, default_task='fallback').episodes[0]['task'] == 'fallback'


def test_index_cache_is_reused(tmp_path, monkeypatch):
    path = tmp_path / 'episode.mcap'
    _write_episode(path)
    cache_dir = tmp_path / 'cache'
    assert _dataset(path).episodes  # caching is off by default
    assert not cache_dir.exists()
    first = _dataset(path, cache_dir=str(cache_dir))
    assert len(list(cache_dir.glob('*.npz'))) == 1

    def fail(*args, **kwargs):
        raise AssertionError('index should be loaded from cache')

    monkeypatch.setattr(mcap_index, 'build_episode_index', fail)
    second = _dataset(path, cache_dir=str(cache_dir))
    np.testing.assert_array_equal(second.episodes[0]['states'],
                                  first.episodes[0]['states'])
    assert second.episodes[0]['task'] == 'stack the cups'


def test_truncated_file_raises(tmp_path):
    good = tmp_path / 'a.mcap'
    _write_episode(good)
    data = good.read_bytes()
    (tmp_path / 'b.mcap').write_bytes(data[:len(data) // 2])

    with pytest.raises(McapError):
        _dataset(tmp_path)


def test_feature_spec_validation(tmp_path):
    path = tmp_path / 'episode.mcap'
    _write_episode(path)
    with pytest.raises(KeyError, match='/missing'):
        _dataset(path, state_features=['/missing'])
    with pytest.raises(ValueError, match='pose'):
        _dataset(path, state_features=[dict(topic='/arm', rotation='rot6d')])
    with pytest.raises(ValueError, match='Duplicate'):
        _dataset(
            path,
            state_features=[
                '/arm', dict(topic='/arm', joints=['j0'], name='/arm')
            ])


def _encode_h264(num_frames, gop):
    """Annex B H.264 packets of solid-gray frames, without B-frames."""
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
    packets = _encode_h264(num_frames=10, gop=4)
    # Drop the first keyframe: frames 1-3 cannot be decoded.
    messages = []
    for k in range(1, 10):
        t = T0 + k * 100 * MS
        messages.append(
            ('/arm', 'sensor_msgs/msg/JointState', _joints(t, [k, -k]), t))
        messages.append(('/camera', 'foxglove_msgs/msg/CompressedVideo',
                         dict(
                             timestamp=_header(t + MS)['stamp'],
                             frame_id='camera',
                             data=packets[k],
                             format='h264'), t + MS))
    path = tmp_path / 'episode.mcap'
    _write(path, messages)

    dataset = _dataset(
        path, action_features=['/arm'], camera_topics=['/camera'])
    episode = dataset.episodes[0]
    assert episode['camera_formats'] == ['h264']
    np.testing.assert_array_equal(episode['valid'], [False] * 3 + [True] * 6)

    decoder = av.CodecContext.create('h264', 'r')
    reference = []
    for packet in packets + [None]:
        frames = decoder.decode(None if packet is None else av.Packet(packet))
        reference.extend(
            frame.to_ndarray(format='rgb24').transpose(2, 0, 1)
            for frame in frames)
    for index, frame in enumerate(dataset.sample_frames):
        sample = _sample(dataset, index)
        np.testing.assert_allclose(sample['states'], [frame + 1, -frame - 1])
        # Frame f holds message f + 1 (the first message was dropped).
        np.testing.assert_array_equal(sample['images'][0],
                                      reference[frame + 1])


def test_relative_pose_rotation_formats_and_scalar_fields(tmp_path):
    half = float(np.sqrt(0.5))
    messages = []
    for k in range(4):
        t = T0 + k * 100 * MS
        messages += [
            ('/tf', 'tf2_msgs/msg/TFMessage',
             dict(transforms=[
                 _transform(t, 'base_link', 'camera_high', [1, 0, 0],
                            [0, 0, half, half])
             ]), t),
            ('/left_eef_cmd', 'geometry_msgs/msg/PoseStamped',
             dict(
                 header=_header(t, 'base_link'),
                 pose=dict(
                     position=dict(x=float(k), y=0.0, z=1.0),
                     orientation=dict(x=0.0, y=0.0, z=0.0, w=1.0))), t),
            ('/gripper', 'std_msgs/msg/Float64', dict(data=0.1 * k), t),
            ('/camera', 'sensor_msgs/msg/CompressedImage', _image(t + MS,
                                                                  k), t + MS),
        ]
    path = tmp_path / 'episode.mcap'
    _write(path, messages, task='reach')

    cam = dict(
        topic='/tf', child_frame='camera_high', parent_frame='base_link')
    states = [
        dict(topic='/left_eef_cmd', relative_to=cam, rotation=rotation)
        for rotation in ('quat', 'rot6d', 'quat_rot6d')
    ] + [dict(topic='/gripper', field='data')]
    dataset = _dataset(
        path,
        state_features=states,
        action_features=['/left_eef_cmd'],
        camera_topics=['/camera'])
    sample = _sample(dataset, 3)
    state = sample['states']

    # The camera is yawed +90 deg at x=1, so the eef at (3, 0, 1) is at
    # (0, -2, 1) in the camera frame with a -90 deg yaw.
    position = [0, -2, 1]
    quat = np.array([0, 0, -half, half])
    rot6d = [0, -1, 0, 1, 0, 0]
    assert len(state) == 7 + 9 + 13 + 1
    np.testing.assert_allclose(state[0:3], position, atol=1e-6)
    np.testing.assert_allclose(state[7:16], position + rot6d, atol=1e-6)
    np.testing.assert_allclose(state[16:19], position, atol=1e-6)
    np.testing.assert_allclose(state[23:29], rot6d, atol=1e-6)
    np.testing.assert_allclose(state[29:], [0.3], atol=1e-6)
    # q and -q are the same rotation.
    for start in (3, 19):
        assert abs(np.dot(state[start:start + 4], quat)) == pytest.approx(1)
    np.testing.assert_allclose(sample['actions'][0], [3, 0, 1, 0, 0, 0, 1])


def test_quaternions_stay_continuous_across_frames():
    # Sweeping through -90 deg flips scipy's per-frame quaternion sign.
    angles = np.deg2rad(np.linspace(-80, -100, 21))
    matrices = np.tile(np.eye(4), (len(angles), 1, 1))
    matrices[:, :3, :3] = Rotation.from_euler('x', angles).as_matrix()
    quats = format_poses(matrices, 'quat')[:, 3:]
    assert (np.einsum('ij,ij->i', quats[1:], quats[:-1]) > 0).all()
    np.testing.assert_allclose(
        Rotation.from_quat(quats).as_matrix(), matrices[:, :3, :3], atol=1e-9)


def _matrix(xyz, quat):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quat).as_matrix()
    out[:3, 3] = xyz
    return out


def test_tf_chain_with_static_edges(tmp_path):
    mount = ([0.06, -0.03, 0.05], [-0.5, 0.5, -0.5, 0.5])
    eef_quat = [0.0, 0.0, 0.0, -1.0]
    messages = [
        ('/tf_static', 'tf2_msgs/msg/TFMessage',
         dict(
             transforms=[_transform(T0, 'head_pitch', 'camera_high', *mount)]),
         T0)
    ]
    expected = []
    for k in range(4):
        t = T0 + k * 100 * MS
        yaw = Rotation.from_euler('z', 10 * k, degrees=True).as_quat()
        pitch = Rotation.from_euler('y', 5 * k, degrees=True).as_quat()
        edges = [
            _transform(t, 'base_link', 'head_yaw', [0, 0, 1.2], yaw),
            _transform(t, 'head_yaw', 'head_pitch', [0, 0, 0.1], pitch),
            _transform(t, 'base_link', 'left_eef', [0.5, 0.2 * k, 0.9],
                       eef_quat),
            # Unrelated frames: an object that changes parent, and a late,
            # sparse edge above the common ancestor.
            _transform(t, 'table' if k < 2 else 'gripper', 'obj', [0, 0, 0],
                       [0, 0, 0, 1]),
        ]
        if k == 3:
            edges.append(
                _transform(t, 'odom', 'base_link', [9, 9, 0], [0, 0, 0, 1]))
        messages += [
            ('/tf', 'tf2_msgs/msg/TFMessage', dict(transforms=edges), t),
            ('/camera', 'sensor_msgs/msg/CompressedImage', _image(t + MS,
                                                                  k), t + MS),
        ]
        cam = (
            _matrix([0, 0, 1.2], yaw) @ _matrix([0, 0, 0.1], pitch)
            @ _matrix(*mount))
        rel = np.linalg.inv(cam) @ _matrix([0.5, 0.2 * k, 0.9], eef_quat)
        expected.append(np.concatenate([rel[:3, 3], rel[:3, 0], rel[:3, 1]]))
    path = tmp_path / 'episode.mcap'
    _write(path, messages, task='look')

    head = dict(
        topic='/tf', parent_frame='base_link', child_frame='camera_high')
    eef = dict(topic='/tf', parent_frame='base_link', child_frame='left_eef')
    mount_spec = dict(
        topic='/tf_static',
        parent_frame='head_pitch',
        child_frame='camera_high')
    options = dict(
        state_features=[dict(eef, relative_to=head, rotation='rot6d'), eef],
        action_features=[head, mount_spec],
        camera_topics=['/camera'])
    dataset = _dataset(path, static_tf_topics=['/tf_static'], **options)
    assert dataset.episodes[0]['valid'].all()
    for frame in range(4):
        sample = _sample(dataset, frame)
        np.testing.assert_allclose(
            sample['actions'][0, 7:10], mount[0], atol=1e-6)
        assert abs(np.dot(sample['actions'][0, 10:],
                          mount[1])) == pytest.approx(1)
        state = sample['states']
        np.testing.assert_allclose(state[:9], expected[frame], atol=1e-6)
        np.testing.assert_allclose(
            state[9:12], [0.5, 0.2 * frame, 0.9], atol=1e-6)
        # Same rotation as the recorded quaternion, in SciPy's sign.
        assert abs(np.dot(state[12:], eef_quat)) == pytest.approx(1)

    # Without the latched topic, camera_high is not connected to base_link.
    with pytest.raises(ValueError, match='camera_high'):
        _dataset(
            path,
            state_features=options['state_features'],
            action_features=[eef],
            camera_topics=['/camera'])
    missing = dict(topic='/tf', parent_frame='base_link', child_frame='nope')
    with pytest.raises(ValueError, match="'nope' not found"):
        _dataset(
            path,
            static_tf_topics=['/tf_static'],
            state_features=[missing],
            action_features=[eef],
            camera_topics=['/camera'])
    with pytest.raises(ValueError, match='parent_frame'):
        _dataset(
            path,
            state_features=[dict(topic='/tf', child_frame='head_yaw')],
            action_features=[eef],
            camera_topics=['/camera'])


def test_distributed_wrapper_dataloader_with_workers(tmp_path):
    for i in range(2):
        _write_episode(tmp_path / f'ep{i}.mcap')
    wrapper = DistributedRepeatingDataset(
        datasets=dict(
            type='McapDataset',
            data_root_path=str(tmp_path),
            state_features=['/arm'],
            action_features=['/arm_cmd'],
            camera_topics=['/camera_high'],
            action_window_size=4,
            transforms=[
                _process_inputs(embodiment_id=7),
                dict(type='ResizeImages', height=8, width=8)
            ]),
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
