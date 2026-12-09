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
"""Low-level MCAP reading helpers.

Message payloads are decoded according to each channel's
``message_encoding`` (ROS 2 CDR, Protobuf or JSON), so the same code reads
recordings made by ``ros2 bag record`` and by framework-agnostic writers.
Field extraction is duck-typed: ROS 2, Protobuf and JSON variants of the
common schemas (``JointState``, ``PoseStamped``, ``TFMessage``,
``CompressedImage``, ``Image``) expose the same field names.
"""

import base64
import inspect
import json
import os
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    'McapFile', 'extract_feature', 'decode_image', 'decode_video',
    'feature_name', 'format_poses', 'is_keyframe', 'iter_transforms',
    'pose_matrices', 'raw_feature_key', 'read_metadata', 'video_codec'
]


def _require_mcap():
    try:
        from mcap.reader import make_reader
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            'Reading MCAP files requires the `mcap` package. Install it with '
            '`pip install mcap mcap-ros2-support`.') from exc
    return make_reader


def _to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(
            **{key: _to_namespace(item)
               for key, item in value.items()})
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


class _JsonDecoderFactory:
    """Decode ``json`` channels into attribute-accessible objects."""

    def decoder_for(self, message_encoding: str, schema) -> Optional[Any]:
        if message_encoding != 'json':
            return None
        return lambda data: _to_namespace(json.loads(data))


def _decoder_factories() -> List[Any]:
    factories: List[Any] = [_JsonDecoderFactory()]
    try:
        from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory
        factories.append(Ros2DecoderFactory())
    except ImportError:
        pass
    try:
        from mcap_protobuf.decoder import \
            DecoderFactory as ProtobufDecoderFactory
        factories.append(ProtobufDecoderFactory())
    except ImportError:
        pass
    return factories


def _supports_kwarg(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False


class McapFile:
    """An indexed MCAP file with lazy per-channel decoders.

    The underlying file handle is opened on first use and reopened after a
    ``fork`` so a single instance can be shared with DataLoader workers.

    Args:
        path (str): Path to the ``.mcap`` file.
    """

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self._pid = None
        self._file = None
        self._reader = None
        self._factories = None
        self._decoders: Dict[int, Any] = {}

    def _ensure_open(self) -> None:
        if self._reader is not None and self._pid == os.getpid():
            return
        make_reader = _require_mcap()
        self._file = open(self.path, 'rb')
        self._reader = make_reader(self._file)
        self._pid = os.getpid()
        self._decoders = {}
        if self._factories is None:
            self._factories = _decoder_factories()

    def close(self) -> None:
        if self._file is not None and self._pid == os.getpid():
            self._file.close()
        self._file = None
        self._reader = None
        self._pid = None

    def __getstate__(self):
        return {'path': self.path}

    def __setstate__(self, state):
        self.__init__(state['path'])

    @property
    def reader(self):
        self._ensure_open()
        return self._reader

    def summary(self):
        """Return the file summary, raising if the index is missing."""
        try:
            summary = self.reader.get_summary()
        except Exception:  # noqa: BLE001 - mcap raises several record errors
            summary = None
        if summary is None or summary.statistics is None:
            raise RuntimeError(
                f'MCAP file {self.path} has no summary section. It is '
                'probably truncated or still being written; random access '
                'requires a complete, indexed file.')
        return summary

    def topics(self) -> Dict[str, Tuple[str, str]]:
        """Map each topic to ``(schema name, message encoding)``."""
        summary = self.summary()
        topics = {}
        for channel in summary.channels.values():
            schema = summary.schemas.get(channel.schema_id)
            topics[channel.topic] = (schema.name if schema else '',
                                     channel.message_encoding)
        return topics

    def decode(self, schema, channel, message) -> Any:
        decoder = self._decoders.get(channel.id)
        if decoder is None:
            for factory in self._factories:
                decoder = factory.decoder_for(channel.message_encoding, schema)
                if decoder is not None:
                    break
            if decoder is None:
                raise ValueError(
                    f'No decoder for topic {channel.topic!r} with encoding '
                    f'{channel.message_encoding!r} and schema '
                    f'{getattr(schema, "name", None)!r}. Install '
                    '`mcap-ros2-support` (ROS 2) or `mcap-protobuf-support` '
                    '(Protobuf).')
            self._decoders[channel.id] = decoder
        return decoder(message.data)

    def iter_raw(self,
                 topics: Sequence[str],
                 start_ns: Optional[int] = None,
                 end_ns: Optional[int] = None) -> Iterator[Tuple]:
        """Yield ``(schema, channel, message)`` in log-time order.

        ``start_ns`` is inclusive and ``end_ns`` exclusive.
        """
        reader = self.reader
        kwargs = dict(topics=list(topics), log_time_order=True)
        iter_messages = reader.iter_messages
        # mcap>=1.6 renamed the time bounds and deprecated the old names.
        if _supports_kwarg(iter_messages, 'starting_at'):
            if start_ns is not None:
                kwargs['starting_at'] = int(start_ns)
            if end_ns is not None:
                kwargs['ending_before'] = int(end_ns)
        else:
            if start_ns is not None:
                kwargs['start_time'] = int(start_ns)
            if end_ns is not None:
                kwargs['end_time'] = int(end_ns)
        yield from iter_messages(**kwargs)

    def read_at(self, topic_times: Dict[str, int]) -> Dict[str, Any]:
        """Decode the messages logged on ``topic`` exactly at ``time``."""
        if not topic_times:
            return {}
        start = min(topic_times.values())
        end = max(topic_times.values()) + 1
        found = {}
        for schema, channel, message in self.iter_raw(
                list(topic_times), start, end):
            topic = channel.topic
            if topic in found or message.log_time != topic_times[topic]:
                continue
            found[topic] = self.decode(schema, channel, message)
            if len(found) == len(topic_times):
                break
        missing = set(topic_times) - set(found)
        if missing:
            raise KeyError(f'Messages not found in {self.path}: ' +
                           ', '.join(f'{topic}@{topic_times[topic]}'
                                     for topic in sorted(missing)))
        return found

    def read_range(self, topic: str, start_ns: int, end_ns: int) -> List[Any]:
        """Decode all messages of ``topic`` logged in ``[start, end]``."""
        return [
            self.decode(schema, channel, message) for schema, channel, message
            in self.iter_raw([topic], start_ns, end_ns + 1)
        ]


def read_metadata(mcap_file: McapFile) -> Dict[str, Dict[str, str]]:
    """Return all metadata records as ``{name: {key: value}}``."""
    metadata = {}
    for record in mcap_file.reader.iter_metadata():
        metadata.setdefault(record.name, {}).update(dict(record.metadata))
    return metadata


def _stamp_ns(stamp) -> int:
    seconds = getattr(stamp, 'sec', None)
    if seconds is None:
        seconds = getattr(stamp, 'seconds', 0)
    # ROS 2 uses ``nanosec``, Foxglove JSON ``nsec`` and Protobuf ``nanos``.
    for name in ('nanosec', 'nsec', 'nanos'):
        nanoseconds = getattr(stamp, name, None)
        if nanoseconds is not None:
            break
    return int(seconds) * 1_000_000_000 + int(nanoseconds or 0)


def message_time_ns(decoded: Any) -> Optional[int]:
    """Return the header/timestamp stamp of a decoded message if present."""
    header = getattr(decoded, 'header', None)
    if header is not None and hasattr(header, 'stamp'):
        return _stamp_ns(header.stamp)
    if hasattr(decoded, 'timestamp'):
        return _stamp_ns(decoded.timestamp)
    return None


def _pose_vector(position, orientation) -> np.ndarray:
    return np.array([
        position.x, position.y, position.z, orientation.x, orientation.y,
        orientation.z, orientation.w
    ],
                    dtype=np.float64)


def _select_joints(decoded: Any, field: str,
                   joints: Optional[Sequence[str]]) -> np.ndarray:
    names = getattr(decoded, 'name', None)
    if names is None:
        # foxglove.JointStates: a list of per-joint records.
        records = list(decoded.joints)
        names = [record.name for record in records]
        values = [getattr(record, field) for record in records]
    else:
        values = list(getattr(decoded, field))
    if joints is None:
        if len(values) != len(names):
            raise ValueError(
                f'JointState field {field!r} has {len(values)} values for '
                f'{len(names)} joints.')
        return np.asarray(values, dtype=np.float64)
    index = {name: i for i, name in enumerate(names)}
    try:
        return np.asarray([values[index[name]] for name in joints],
                          dtype=np.float64)
    except KeyError as exc:
        raise KeyError(f'Joint {exc.args[0]!r} not found in message joints '
                       f'{list(names)}.') from None
    except IndexError:
        raise ValueError(f'JointState field {field!r} is empty or shorter '
                         'than the joint names.') from None


def iter_transforms(decoded: Any) -> Iterator[Tuple[str, str, np.ndarray]]:
    """Yield ``(parent, child, [x, y, z, qx, qy, qz, qw])`` per transform.

    Handles ROS ``tf2_msgs/TFMessage`` and ``foxglove.FrameTransforms``.
    """
    for transform in decoded.transforms:
        header = getattr(transform, 'header', None)
        parent = (
            header.frame_id if header is not None else getattr(
                transform, 'parent_frame_id'))
        inner = getattr(transform, 'transform', transform)
        yield (str(parent), str(getattr(transform, 'child_frame_id')),
               _pose_vector(inner.translation, inner.rotation))


def _tf_vector(decoded: Any, child_frame: str,
               parent_frame: Optional[str]) -> Optional[np.ndarray]:
    for parent, child, vector in iter_transforms(decoded):
        if child == child_frame and parent_frame in (None, parent):
            return vector
    return None


def _get_path(decoded: Any, path: str) -> Any:
    value = decoded
    for part in path.split('.'):
        value = getattr(value, part)
    return value


def feature_name(spec: Dict[str, Any]) -> str:
    """Return a stable, unique name for a low-dimensional feature spec."""
    if spec.get('name'):
        return str(spec['name'])
    parts = [spec['topic']]
    if spec.get('child_frame'):
        parts.append(spec['child_frame'])
    if spec.get('field'):
        parts.append(spec['field'])
    if spec.get('relative_to'):
        parts.append(f'in({feature_name(spec["relative_to"])})')
    if spec.get('rotation'):
        parts.append(spec['rotation'])
    return ':'.join(parts)


def raw_feature_key(spec: Dict[str, Any]) -> str:
    """Key of the raw message stream a spec reads, ignoring post-processing."""
    raw = {
        key: spec[key]
        for key in ('topic', 'field', 'joints', 'child_frame', 'parent_frame')
        if spec.get(key) is not None
    }
    return json.dumps(raw, sort_keys=True)


POSE_ROTATIONS = ('quat', 'rot6d', 'quat_rot6d')


def pose_matrices(poses: np.ndarray) -> np.ndarray:
    """Convert (N, 7) ``[x, y, z, qx, qy, qz, qw]`` poses to (N, 4, 4)."""
    from scipy.spatial.transform import Rotation
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = Rotation.from_quat(poses[:, 3:7]).as_matrix()
    matrices[:, :3, 3] = poses[:, :3]
    return matrices


def format_poses(matrices: np.ndarray, rotation: str) -> np.ndarray:
    """Flatten ``(N, 4, 4)`` poses as position plus a rotation encoding.

    ``quat`` gives ``[x, y, z, qx, qy, qz, qw]``; ``rot6d`` gives the first
    two rotation-matrix columns ``[x, y, z, R[:, 0], R[:, 1]]``;
    ``quat_rot6d`` concatenates both rotation encodings (13 values).

    ``matrices`` must be in time order: quaternion signs are made continuous
    so that consecutive frames never jump between ``q`` and ``-q``.
    """
    from scipy.spatial.transform import Rotation
    if rotation not in POSE_ROTATIONS:
        raise ValueError(f'rotation must be one of {POSE_ROTATIONS}, '
                         f'got {rotation!r}.')
    rotations = matrices[:, :3, :3]
    parts = [matrices[:, :3, 3]]
    if rotation in ('quat', 'quat_rot6d'):
        quats = Rotation.from_matrix(rotations).as_quat()
        if len(quats) > 1:
            flips = np.einsum('ij,ij->i', quats[1:], quats[:-1]) < 0
            signs = np.cumprod(np.where(flips, -1.0, 1.0))
            quats[1:] *= signs[:, None]
        parts.append(quats)
    if rotation in ('rot6d', 'quat_rot6d'):
        parts.extend([rotations[:, :, 0], rotations[:, :, 1]])
    return np.concatenate(parts, axis=1)


def extract_feature(decoded: Any, spec: Dict) -> Optional[np.ndarray]:
    """Extract a flat float vector from a decoded message.

    Supported ``spec`` keys:

    * ``topic`` (required): the MCAP topic.
    * ``field``: for joint states, the per-joint field (``position``,
      ``velocity`` or ``effort``; default ``position``). For other messages,
      a dotted attribute path such as ``pose`` or ``data``.
    * ``joints``: joint names to select, in output order.
    * ``child_frame`` / ``parent_frame``: select one transform from a TF
      message, returned as ``[x, y, z, qx, qy, qz, qw]``.

    ``relative_to`` and ``rotation`` are applied after alignment by
    :func:`fluxvla.datasets.utils.mcap_index.build_episode_index`.

    Returns:
        The feature vector, or ``None`` if a TF message does not contain the
        requested transform.
    """
    if spec.get('child_frame') is not None:
        return _tf_vector(decoded, spec['child_frame'],
                          spec.get('parent_frame'))
    if hasattr(decoded, 'name') or hasattr(decoded, 'joints'):
        return _select_joints(decoded,
                              spec.get('field') or 'position',
                              spec.get('joints'))
    field = spec.get('field')
    if field is None:
        if hasattr(decoded, 'pose'):
            field = 'pose'
        else:
            raise ValueError(
                f'Feature on topic {spec["topic"]!r} needs a `field` because '
                f'message type {type(decoded).__name__} is not a joint '
                'state, pose or TF message.')
    value = _get_path(decoded, field)
    if hasattr(value, 'pose') and not hasattr(value, 'position'):
        value = value.pose
    if hasattr(value, 'position') and hasattr(value, 'orientation'):
        return _pose_vector(value.position, value.orientation)
    if all(hasattr(value, axis) for axis in ('x', 'y', 'z')):
        # Vector3 / Point / Quaternion style messages.
        axes = ('x', 'y', 'z', 'w') if hasattr(value, 'w') else ('x', 'y', 'z')
        return np.array([getattr(value, axis) for axis in axes],
                        dtype=np.float64)
    return np.atleast_1d(np.asarray(value, dtype=np.float64)).reshape(-1)


_VIDEO_CODECS = {'h264': 'h264', 'h265': 'hevc', 'hevc': 'hevc'}


def _message_bytes(decoded: Any) -> bytes:
    data = decoded.data
    if isinstance(data, str):
        # JSON has no binary type; Foxglove JSON schemas use base64.
        return base64.b64decode(data)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    return data


def video_codec(decoded: Any) -> Optional[str]:
    """Return the FFmpeg decoder name for a video frame message, if any."""
    image_format = str(getattr(decoded, 'format', '')).lower()
    if image_format in _VIDEO_CODECS:
        return _VIDEO_CODECS[image_format]
    if image_format in ('vp9', 'av1'):
        raise ValueError(f'Video format {image_format!r} is not supported; '
                         'use H.264 or H.265.')
    return None


def _nal_unit_types(data: bytes, codec: str) -> Iterator[int]:
    start = 0
    while True:
        start = data.find(b'\x00\x00\x01', start)
        if start < 0 or start + 3 >= len(data):
            return
        header = data[start + 3]
        yield header & 0x1F if codec == 'h264' else (header >> 1) & 0x3F
        start += 3


def is_keyframe(decoded: Any, codec: str) -> bool:
    """Whether an Annex B video frame starts a decodable sequence.

    H.264 IDR slices (type 5) and H.265 IRAP pictures (types 16-23) can be
    decoded without earlier frames, provided parameter sets are included.
    """
    data = bytes(_message_bytes(decoded))
    for nal_type in _nal_unit_types(data, codec):
        if codec == 'h264' and nal_type == 5:
            return True
        if codec == 'hevc' and 16 <= nal_type <= 23:
            return True
    return False


def decode_video(messages: Sequence[Any], codec: str) -> np.ndarray:
    """Decode a keyframe-led run of video messages; return the last frame.

    Args:
        messages (Sequence): Decoded video messages in decode order, starting
            at a keyframe and ending at the requested frame.
        codec (str): FFmpeg decoder name (``h264`` or ``hevc``).

    Returns:
        np.ndarray: The last frame as a ``(3, H, W)`` RGB ``uint8`` array.
    """
    import av
    context = av.CodecContext.create(codec, 'r')
    frame = None
    for message in messages:
        for decoded_frame in context.decode(
                av.Packet(bytes(_message_bytes(message)))):
            frame = decoded_frame
    for decoded_frame in context.decode(None):
        frame = decoded_frame
    if frame is None:
        raise ValueError(f'Failed to decode {codec} video frame.')
    image = frame.to_ndarray(format='rgb24')
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def decode_image(decoded: Any) -> np.ndarray:
    """Decode an image message into a ``(3, H, W)`` RGB ``uint8`` array."""
    data = _message_bytes(decoded)
    encoding = getattr(decoded, 'encoding', None)
    if encoding is not None and hasattr(decoded, 'height'):
        height, width = int(decoded.height), int(decoded.width)
        array = np.frombuffer(data, dtype=np.uint8)
        step = int(getattr(decoded, 'step', 0) or 0)
        if encoding in ('rgb8', 'bgr8'):
            row = step if step else width * 3
            image = array.reshape(height, row)[:, :width * 3].reshape(
                height, width, 3)
            if encoding == 'bgr8':
                image = image[..., ::-1]
        elif encoding in ('mono8', '8UC1'):
            row = step if step else width
            gray = array.reshape(height, row)[:, :width]
            image = np.repeat(gray[..., None], 3, axis=2)
        else:
            raise ValueError(f'Unsupported raw image encoding {encoding!r}.')
    else:
        image_format = str(getattr(decoded, 'format', '')).lower()
        if any(
                codec in image_format
                for codec in ('h264', 'h265', 'hevc', 'vp9', 'av1')):
            raise ValueError(
                f'Image format {image_format!r} is a video stream; decode it '
                'with `decode_video`.')
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Failed to decode compressed image '
                             f'(format={image_format!r}).')
        image = image[..., ::-1]
    return np.ascontiguousarray(image.transpose(2, 0, 1))
