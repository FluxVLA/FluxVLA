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
"""Helpers for reading ROS 2 (CDR) MCAP recordings."""

from typing import Any, Dict, Iterator, List, Sequence, Tuple

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

__all__ = [
    'open_reader', 'read_topics', 'read_metadata', 'extract_feature',
    'iter_transforms', 'pose_matrices', 'format_poses', 'is_keyframe',
    'read_camera_frames'
]


def open_reader(stream):
    """Return an indexed MCAP reader that decodes ROS 2 messages."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    return make_reader(stream, decoder_factories=[DecoderFactory()])


def read_topics(reader, path: str) -> Dict[str, str]:
    """Map each topic to its schema name.

    Truncated files raise :class:`mcap.exceptions.McapError` from
    ``get_summary``; complete files without a summary section are rejected
    because random access needs the index.
    """
    summary = reader.get_summary()
    if summary is None:
        raise ValueError(f'{path} has no MCAP summary section; random access '
                         'requires an indexed recording.')
    return {
        channel.topic: summary.schemas[channel.schema_id].name
        for channel in summary.channels.values()
    }


def read_metadata(reader) -> Dict[str, Dict[str, str]]:
    """Return all metadata records as ``{name: {key: value}}``."""
    metadata = {}
    for record in reader.iter_metadata():
        metadata.setdefault(record.name, {}).update(record.metadata)
    return metadata


def _pose_vector(position, orientation) -> np.ndarray:
    return np.array([
        position.x, position.y, position.z, orientation.x, orientation.y,
        orientation.z, orientation.w
    ],
                    dtype=np.float64)


def _joint_values(decoded: Any, spec: Dict[str, Any]) -> np.ndarray:
    field = spec.get('field', 'position')
    values = list(getattr(decoded, field))
    if len(values) != len(decoded.name):
        raise ValueError(f'JointState field {field!r} on {spec["topic"]!r} '
                         f'has {len(values)} values for {len(decoded.name)} '
                         'joints.')
    if 'joints' not in spec:
        return np.asarray(values, dtype=np.float64)
    index = {name: i for i, name in enumerate(decoded.name)}
    missing = [name for name in spec['joints'] if name not in index]
    if missing:
        raise KeyError(f'Joints {missing} not found on {spec["topic"]!r}; '
                       f'available joints are {list(decoded.name)}.')
    return np.asarray([values[index[name]] for name in spec['joints']],
                      dtype=np.float64)


def extract_feature(decoded: Any, schema: str, spec: Dict[str,
                                                          Any]) -> np.ndarray:
    """Extract a flat float vector from a decoded ROS 2 message.

    ``sensor_msgs/msg/JointState`` returns the ``field`` (default
    ``position``) of all joints or of ``joints`` in that order.
    ``geometry_msgs/msg/PoseStamped`` returns ``[x, y, z, qx, qy, qz, qw]``.
    Any other schema requires ``field``, a dotted path to a numeric value.
    """
    if schema == 'sensor_msgs/msg/JointState':
        return _joint_values(decoded, spec)
    if schema == 'geometry_msgs/msg/PoseStamped':
        return _pose_vector(decoded.pose.position, decoded.pose.orientation)
    if 'field' not in spec:
        raise ValueError(f'Feature on {spec["topic"]!r} ({schema}) needs a '
                         '`field`.')
    value = decoded
    for part in spec['field'].split('.'):
        value = getattr(value, part)
    return np.asarray(value, dtype=np.float64).reshape(-1)


def iter_transforms(decoded: Any) -> Iterator[Tuple[str, str, np.ndarray]]:
    """Yield ``(parent, child, [x, y, z, qx, qy, qz, qw])`` per transform."""
    for transform in decoded.transforms:
        yield (transform.header.frame_id, transform.child_frame_id,
               _pose_vector(transform.transform.translation,
                            transform.transform.rotation))


def pose_matrices(poses: np.ndarray) -> np.ndarray:
    """Convert (N, 7) ``[x, y, z, qx, qy, qz, qw]`` poses to (N, 4, 4)."""
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = Rotation.from_quat(poses[:, 3:7]).as_matrix()
    matrices[:, :3, 3] = poses[:, :3]
    return matrices


def format_poses(matrices: np.ndarray, rotation: str) -> np.ndarray:
    """Flatten time-ordered (N, 4, 4) poses into position plus rotation.

    ``quat`` gives ``[x, y, z, qx, qy, qz, qw]``, ``rot6d`` gives
    ``[x, y, z, R[:, 0], R[:, 1]]`` and ``quat_rot6d`` both (13 values).
    Quaternions take SciPy's sign on the first frame and are kept
    sign-continuous afterwards, so ``q`` never jumps to ``-q``.
    """
    if rotation not in ('quat', 'rot6d', 'quat_rot6d'):
        raise ValueError("rotation must be 'quat', 'rot6d' or 'quat_rot6d', "
                         f'got {rotation!r}.')
    rotations = matrices[:, :3, :3]
    parts = [matrices[:, :3, 3]]
    if rotation != 'rot6d':
        quats = Rotation.from_matrix(rotations).as_quat()
        flips = np.einsum('ij,ij->i', quats[1:], quats[:-1]) < 0
        quats[1:] *= np.cumprod(np.where(flips, -1.0, 1.0))[:, None]
        parts.append(quats)
    if rotation != 'quat':
        parts.extend([rotations[:, :, 0], rotations[:, :, 1]])
    return np.concatenate(parts, axis=1)


def is_keyframe(data: bytes) -> bool:
    """Whether an Annex B H.264 access unit contains an IDR slice."""
    start = data.find(b'\x00\x00\x01')
    while 0 <= start < len(data) - 3:
        if data[start + 3] & 0x1F == 5:
            return True
        start = data.find(b'\x00\x00\x01', start + 3)
    return False


def _decode_h264(packets: Sequence[bytes]) -> np.ndarray:
    """Decode a keyframe-led run of access units; return the last frame."""
    context = av.CodecContext.create('h264', 'r')
    frames = [
        frame for packet in packets
        for frame in context.decode(av.Packet(packet))
    ]
    frames.extend(context.decode(None))
    if not frames:
        raise ValueError('Failed to decode H.264 frame.')
    return frames[-1].to_ndarray(format='rgb24').transpose(2, 0, 1)


def _decode_still(data: bytes, image_format: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Failed to decode {image_format!r} image.')
    return image[..., ::-1].transpose(2, 0, 1)


def read_camera_frames(path: str, topics: Sequence[str],
                       formats: Sequence[str], log_times: Sequence[int],
                       key_log_times: Sequence[int]) -> List[np.ndarray]:
    """Read one ``(3, H, W)`` RGB ``uint8`` frame per camera topic.

    Still images (JPEG/PNG) are decoded from the message logged at
    ``log_time``. H.264 frames are decoded from the keyframe logged at
    ``key_log_time`` up to ``log_time``. The file is closed on return.
    """
    images = []
    with open(path, 'rb') as stream:
        reader = open_reader(stream)
        for topic, image_format, log_time, key_log_time in zip(
                topics, formats, log_times, key_log_times):
            packets = [
                decoded.data
                for _, _, _, decoded in reader.iter_decoded_messages(
                    topics=[topic],
                    starting_at=int(key_log_time),
                    ending_at=int(log_time))
            ]
            if not packets:
                raise KeyError(f'No {topic!r} message at {log_time} in '
                               f'{path}.')
            if image_format == 'h264':
                image = _decode_h264(packets)
            else:
                image = _decode_still(packets[-1], image_format)
            images.append(np.ascontiguousarray(image))
    return images
