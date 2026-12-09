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
"""Frame-aligned indexes for MCAP episodes.

An index is built with one pass over a file. Every low-dimensional stream and
camera is aligned to a common clock with a causal zero-order hold: each frame
uses the newest sample logged at or before the frame time, provided that the
sample is not older than a configured maximum age. Images are not decoded;
only the log time of the selected camera message is stored so it can be read
on demand; H.264/H.265 video frames are decoded from the preceding keyframe.
"""

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .mcap_io import (McapFile, extract_feature, feature_name, format_poses,
                      is_keyframe, iter_transforms, message_time_ns,
                      pose_matrices, raw_feature_key, read_metadata,
                      video_codec)

__all__ = ['build_episode_index', 'load_or_build_episode_index', 'hold_align']

INDEX_VERSION = 3
STATIC_TF_TOPIC = '/tf_static'
_NS = 1_000_000_000


def hold_align(sample_times: np.ndarray, frame_times: np.ndarray,
               max_age_ns: Optional[int]):
    """Return the zero-order-hold sample index and validity for each frame.

    Args:
        sample_times (np.ndarray): Sorted sample times in nanoseconds.
        frame_times (np.ndarray): Frame times in nanoseconds.
        max_age_ns (int, optional): Maximum allowed ``frame - sample`` time.

    Returns:
        tuple[np.ndarray, np.ndarray]: Clipped sample indices and a boolean
        mask that is False where no sample is recent enough.
    """
    index = np.searchsorted(sample_times, frame_times, side='right') - 1
    valid = index >= 0
    index = np.clip(index, 0, max(len(sample_times) - 1, 0))
    if len(sample_times) == 0:
        return index, np.zeros(len(frame_times), dtype=bool)
    if max_age_ns is not None:
        valid &= (frame_times - sample_times[index]) <= max_age_ns
    return index, valid


def _sorted_stream(times: List[int], values: Optional[List[np.ndarray]]):
    order = np.argsort(np.asarray(times, dtype=np.int64), kind='stable')
    sorted_times = np.asarray(times, dtype=np.int64)[order]
    if values is None:
        return sorted_times, order
    return sorted_times, np.stack([values[i] for i in order])


def _raw_specs(features: Sequence[Dict[str, Any]]) -> Dict[str, Dict]:
    """Collect the raw message streams needed by features and references."""
    raw = {}
    for spec in features:
        reference = spec.get('relative_to')
        if reference is not None and (reference.get('relative_to')
                                      or reference.get('rotation')):
            raise ValueError('`relative_to` must reference a raw pose spec, '
                             f'got {reference}.')
        for part in (spec, reference):
            if part is not None:
                raw.setdefault(raw_feature_key(part), part)
    return raw


def _derive_feature(spec: Dict[str, Any], aligned: Dict[str, np.ndarray],
                    valid: Dict[str, np.ndarray]):
    """Apply ``relative_to`` and ``rotation`` to an aligned raw stream."""
    key = raw_feature_key(spec)
    values, ok = aligned[key], valid[key]
    reference = spec.get('relative_to')
    rotation = spec.get('rotation')
    if reference is None and rotation is None:
        return values, ok
    for name, part in (('feature', spec), ('relative_to', reference)):
        if part is not None and aligned[raw_feature_key(part)].shape[1] != 7:
            raise ValueError(f'`relative_to`/`rotation` need 7-D poses; the '
                             f'{name} stream of {feature_name(spec)!r} is '
                             f'{aligned[raw_feature_key(part)].shape[1]}-D.')
    matrices = pose_matrices(values)
    if reference is not None:
        ref_key = raw_feature_key(reference)
        matrices = np.linalg.inv(pose_matrices(aligned[ref_key])) @ matrices
        ok = ok & valid[ref_key]
    return format_poses(matrices, rotation or 'quat'), ok


class _TfTree:
    """Frame-aligned TF lookups built from per-edge transform streams.

    Dynamic edges come from the TF topics of the requested features and are
    zero-order-hold aligned; edges published on ``/tf_static`` are constant.
    Only edges on requested paths are validated, aligned and converted, so
    unrelated frames (for example objects that change parent) are ignored.
    """

    def __init__(self, dynamic: Dict, static: Dict, path: str) -> None:
        self.path = path
        self.dynamic = dynamic  # (parent, child) -> (times, values)
        self.static = static  # (parent, child) -> value
        self.parents: Dict[str, set] = {}
        for parent, child in list(dynamic) + list(static):
            self.parents.setdefault(child, set()).add(parent)
        self.frames = set(self.parents).union(*self.parents.values())
        self.aligned: Dict = {}

    def _parent(self, frame: str) -> Optional[str]:
        parents = self.parents.get(frame)
        if not parents:
            return None
        if len(parents) > 1:
            raise ValueError(f'TF frame {frame!r} has several parents '
                             f'{sorted(parents)} in {self.path}.')
        return next(iter(parents))

    def _chain(self, frame: str) -> List[str]:
        if frame not in self.frames:
            raise ValueError(f'TF frame {frame!r} not found in {self.path}; '
                             f'known frames: {sorted(self.frames)}.')
        chain = [frame]
        while (parent := self._parent(chain[-1])) is not None:
            if parent in chain:
                raise ValueError(f'TF tree in {self.path} has a cycle at '
                                 f'{parent!r}.')
            chain.append(parent)
        return chain

    def edges_between(self, parent: Optional[str], child: str):
        """Edges from ``child`` and from ``parent`` up to their common
        ancestor, each list ordered from the frame upwards."""
        if parent is None:
            parent = self._parent(child)
            if parent is None:
                raise ValueError(f'TF frame {child!r} has no parent in '
                                 f'{self.path}.')
        child_chain, parent_chain = self._chain(child), self._chain(parent)
        ancestors = set(parent_chain)
        common = next((f for f in child_chain if f in ancestors), None)
        if common is None:
            raise ValueError(f'TF frames {parent!r} and {child!r} are not '
                             f'connected in {self.path}.')
        return tuple([(self._parent(frame), frame)
                      for frame in chain[:chain.index(common)]]
                     for chain in (child_chain, parent_chain))

    def time_span(self, edges: Sequence):
        dynamic = [self.dynamic[e][0] for e in edges if e in self.dynamic]
        return [t[0] for t in dynamic], [t[-1] for t in dynamic]

    def align(self, frame_times: np.ndarray, max_age_ns: Optional[int],
              edges: Sequence) -> None:
        for edge in edges:
            if edge in self.aligned:
                continue
            if edge in self.dynamic:
                times, values = self.dynamic[edge]
                index, ok = hold_align(times, frame_times, max_age_ns)
                values = values[index]
            else:
                values = np.repeat(
                    self.static[edge][None], len(frame_times), axis=0)
                ok = np.ones(len(frame_times), dtype=bool)
            self.aligned[edge] = (pose_matrices(values), values, ok)

    def _compose(self, edges: Sequence, count: int):
        matrices = np.tile(np.eye(4), (count, 1, 1))
        ok = np.ones(count, dtype=bool)
        for edge in edges:
            edge_matrices, _, edge_ok = self.aligned[edge]
            matrices = edge_matrices @ matrices
            ok &= edge_ok
        return matrices, ok

    def lookup(self, parent: Optional[str], child: str, count: int):
        """Return ``[x, y, z, qx, qy, qz, qw]`` of ``child`` in ``parent``."""
        child_edges, parent_edges = self.edges_between(parent, child)
        if not parent_edges and len(child_edges) == 1:
            # Direct edge: keep the recorded quaternion unchanged.
            _, values, ok = self.aligned[child_edges[0]]
            return values, ok
        child_m, child_ok = self._compose(child_edges, count)
        parent_m, parent_ok = self._compose(parent_edges, count)
        matrices = np.linalg.inv(parent_m) @ child_m
        return format_poses(matrices, 'quat'), child_ok & parent_ok


def build_episode_index(mcap_file: McapFile,
                        features: Sequence[Dict[str, Any]],
                        camera_topics: Sequence[str],
                        clock_topic: Optional[str] = None,
                        fps: Optional[float] = None,
                        max_age_s: float = 0.1,
                        camera_max_age_s: float = 0.1,
                        time_source: str = 'log_time') -> Dict[str, Any]:
    """Scan one MCAP file and align its streams to a common clock.

    Args:
        mcap_file (McapFile): File to index.
        features (Sequence[dict]): Low-dimensional feature specs, see
            :func:`fluxvla.datasets.utils.mcap_io.extract_feature`. A spec
            may also set ``relative_to`` (a pose spec; the feature is
            expressed in that frame, ``inv(T_ref) @ T``) and ``rotation``
            (``'quat'``, ``'rot6d'`` or ``'quat_rot6d'``). TF specs
            (``child_frame``/``parent_frame``) are resolved through the TF
            tree, composing ``/tf`` edges and constant ``/tf_static`` edges.
        camera_topics (Sequence[str]): Image or H.264/H.265 video topics.
        clock_topic (str, optional): Frames are the messages of this topic.
            Ignored when ``fps`` is set.
        fps (float, optional): Use a uniform grid at this rate instead of a
            topic clock. The grid spans the interval in which every stream
            has data.
        max_age_s (float): Maximum sample age for low-dimensional streams.
        camera_max_age_s (float): Maximum sample age for camera streams.
        time_source (str): ``'log_time'`` or ``'header'`` (message stamp).

    Returns:
        dict: ``frame_times`` (N,), ``valid`` (N,), ``features``
        ``{name: (N, D)}``, ``image_log_times`` (N, C) of the selected
        camera messages, ``image_key_log_times`` (N, C) of the keyframe that
        starts decoding (equal to ``image_log_times`` for still images),
        ``camera_codecs``, ``camera_topics``, ``feature_dims`` and
        ``metadata``.
    """
    if time_source not in ('log_time', 'header'):
        raise ValueError("time_source must be 'log_time' or 'header'.")
    if fps is None and clock_topic is None:
        raise ValueError('Either `fps` or `clock_topic` must be provided.')

    raw_specs = _raw_specs(features)
    available = mcap_file.topics()
    tf_keys = {
        key
        for key, spec in raw_specs.items()
        if spec.get('child_frame') is not None
    }
    tf_topics = {raw_specs[key]['topic'] for key in tf_keys}
    static_topic = (
        STATIC_TF_TOPIC if tf_keys and STATIC_TF_TOPIC in available else None)
    feature_topics = {spec['topic'] for spec in raw_specs.values()}
    stream_topics = set(camera_topics)
    if fps is None:
        stream_topics.add(clock_topic)
    required = feature_topics | stream_topics | ({static_topic}
                                                 if static_topic else set())
    missing = sorted(required - set(available))
    if missing:
        raise KeyError(f'{mcap_file.path} is missing topics {missing}; '
                       f'available topics are {sorted(available)}.')

    names = [feature_name(spec) for spec in features]
    if len(set(names)) != len(names):
        raise ValueError(f'Duplicate feature names: {names}.')
    keys_by_topic: Dict[str, List[str]] = {}
    for key, spec in raw_specs.items():
        if key not in tf_keys:
            keys_by_topic.setdefault(spec['topic'], []).append(key)
    tf_edges: Dict = {}
    static_edges: Dict = {}

    raw_times: Dict[str, List[int]] = {key: [] for key in raw_specs}
    raw_values: Dict[str, List[np.ndarray]] = {key: [] for key in raw_specs}
    stream_times: Dict[str, List[int]] = {t: [] for t in stream_topics}
    stream_log_times: Dict[str, List[int]] = {t: [] for t in stream_topics}
    camera_codecs: Dict[str, Optional[str]] = {}
    camera_keyframes: Dict[str, List[bool]] = {t: [] for t in camera_topics}

    for schema, channel, message in mcap_file.iter_raw(sorted(required)):
        topic = channel.topic
        decoded = None
        is_camera = topic in camera_keyframes
        if (topic in keys_by_topic or topic in tf_topics
                or topic == static_topic or time_source == 'header'
                or (is_camera and camera_codecs.get(topic, '') is not None)):
            decoded = mcap_file.decode(schema, channel, message)
        if is_camera and topic not in camera_codecs:
            camera_codecs[topic] = video_codec(decoded)
        stamp = message.log_time
        if time_source == 'header':
            header_stamp = message_time_ns(decoded)
            if header_stamp is not None:
                stamp = header_stamp
        if topic in stream_times:
            stream_times[topic].append(stamp)
            stream_log_times[topic].append(message.log_time)
        if is_camera and camera_codecs[topic] is not None:
            camera_keyframes[topic].append(
                is_keyframe(decoded, camera_codecs[topic]))
        if topic == static_topic:
            for parent, child, value in iter_transforms(decoded):
                static_edges[(parent, child)] = value
        elif topic in tf_topics:
            for parent, child, value in iter_transforms(decoded):
                times, values = tf_edges.setdefault((parent, child), ([], []))
                times.append(stamp)
                values.append(value)
        for key in keys_by_topic.get(topic, ()):
            value = extract_feature(decoded, raw_specs[key])
            if value is None:
                continue
            raw_times[key].append(stamp)
            raw_values[key].append(value)

    tree = _TfTree(
        {
            edge: _sorted_stream(times, values)
            for edge, (times, values) in tf_edges.items()
        }, static_edges, mcap_file.path)
    tf_edges_needed = []
    for key in tf_keys:
        spec = raw_specs[key]
        for edges in tree.edges_between(
                spec.get('parent_frame'), spec['child_frame']):
            tf_edges_needed += [e for e in edges if e not in tf_edges_needed]
    tf_span_firsts, tf_span_lasts = tree.time_span(tf_edges_needed)

    sorted_raw = {}
    for key, spec in raw_specs.items():
        if key in tf_keys:
            continue
        if not raw_times[key]:
            raise ValueError(f'Feature {feature_name(spec)!r} has no samples '
                             f'in {mcap_file.path}.')
        dims = {len(value) for value in raw_values[key]}
        if len(dims) != 1:
            raise ValueError(f'Feature {feature_name(spec)!r} changes '
                             f'dimension within {mcap_file.path}: '
                             f'{sorted(dims)}.')
        sorted_raw[key] = _sorted_stream(raw_times[key], raw_values[key])
    sorted_streams = {}
    for topic in stream_topics:
        if not stream_times[topic]:
            raise ValueError(f'Topic {topic!r} has no messages in '
                             f'{mcap_file.path}.')
        times, order = _sorted_stream(stream_times[topic], None)
        sorted_streams[topic] = (times, order)

    if fps is not None:
        firsts = [times[0] for times, _ in sorted_raw.values()]
        firsts += [times[0] for times, _ in sorted_streams.values()]
        firsts += tf_span_firsts
        lasts = [times[-1] for times, _ in sorted_raw.values()]
        lasts += [times[-1] for times, _ in sorted_streams.values()]
        lasts += tf_span_lasts
        start, stop = int(max(firsts)), int(min(lasts))
        count = int(np.floor((stop - start) * fps / _NS)) + 1 \
            if stop >= start else 0
        frame_times = start + np.round(np.arange(count) *
                                       (_NS / fps)).astype(np.int64)
    else:
        frame_times = sorted_streams[clock_topic][0].copy()

    max_age_ns = None if max_age_s is None else int(max_age_s * _NS)
    camera_max_age_ns = (None if camera_max_age_s is None else int(
        camera_max_age_s * _NS))
    raw_aligned, raw_valid = {}, {}
    for key, (times, values) in sorted_raw.items():
        index, ok = hold_align(times, frame_times, max_age_ns)
        raw_aligned[key], raw_valid[key] = values[index], ok
    if tf_keys:
        tree.align(frame_times, max_age_ns, tf_edges_needed)
        for key in tf_keys:
            spec = raw_specs[key]
            raw_aligned[key], raw_valid[key] = tree.lookup(
                spec.get('parent_frame'), spec['child_frame'],
                len(frame_times))
    valid = np.ones(len(frame_times), dtype=bool)
    aligned = {}
    for name, spec in zip(names, features):
        aligned[name], ok = _derive_feature(spec, raw_aligned, raw_valid)
        valid &= ok

    shape = (len(frame_times), len(camera_topics))
    image_log_times = np.zeros(shape, dtype=np.int64)
    image_key_log_times = np.zeros(shape, dtype=np.int64)
    for c, topic in enumerate(camera_topics):
        times, order = sorted_streams[topic]
        log_times = np.asarray(stream_log_times[topic], dtype=np.int64)
        index, ok = hold_align(times, frame_times, camera_max_age_ns)
        position = order[index]  # position in log (decode) order
        image_log_times[:, c] = log_times[position]
        if camera_codecs[topic] is None:
            image_key_log_times[:, c] = image_log_times[:, c]
        else:
            keyframes = np.asarray(camera_keyframes[topic], dtype=bool)
            last_key = np.maximum.accumulate(
                np.where(keyframes, np.arange(len(keyframes)), -1))
            key_position = last_key[position]
            ok = ok & (key_position >= 0)
            image_key_log_times[:, c] = log_times[np.maximum(key_position, 0)]
        valid &= ok

    return dict(
        frame_times=frame_times,
        valid=valid,
        features=aligned,
        feature_dims={name: int(aligned[name].shape[1])
                      for name in names},
        image_log_times=image_log_times,
        image_key_log_times=image_key_log_times,
        camera_codecs=[camera_codecs[topic] for topic in camera_topics],
        camera_topics=list(camera_topics),
        metadata=read_metadata(mcap_file),
    )


def _cache_key(path: str, options: Dict[str, Any]) -> str:
    stat = os.stat(path)
    payload = json.dumps(
        dict(
            version=INDEX_VERSION,
            path=os.path.abspath(path),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            options=options),
        sort_keys=True,
        default=str)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()


def _save_index(path: str, index: Dict[str, Any]) -> None:
    names = list(index['features'])
    arrays = {
        'frame_times': index['frame_times'],
        'valid': index['valid'],
        'image_log_times': index['image_log_times'],
        'image_key_log_times': index['image_key_log_times'],
    }
    for i, name in enumerate(names):
        arrays[f'feature_{i}'] = index['features'][name]
    header = dict(
        feature_names=names,
        feature_dims=index['feature_dims'],
        camera_topics=index['camera_topics'],
        camera_codecs=index['camera_codecs'],
        metadata=index['metadata'])
    arrays['header'] = np.array(json.dumps(header))
    tmp_path = f'{path}.{os.getpid()}.tmp.npz'
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _load_index(path: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data['header']))
        features = {
            name: data[f'feature_{i}']
            for i, name in enumerate(header['feature_names'])
        }
        return dict(
            frame_times=data['frame_times'],
            valid=data['valid'],
            features=features,
            feature_dims=header['feature_dims'],
            image_log_times=data['image_log_times'],
            image_key_log_times=data['image_key_log_times'],
            camera_codecs=header['camera_codecs'],
            camera_topics=header['camera_topics'],
            metadata=header['metadata'])


def load_or_build_episode_index(path: str,
                                cache_dir: Optional[str] = None,
                                **options) -> Dict[str, Any]:
    """Load a cached episode index or build and cache it.

    The cache key covers the file path, size, modification time, the index
    options and :data:`INDEX_VERSION`, so edited files or changed options
    rebuild automatically.

    Args:
        path (str): MCAP file path.
        cache_dir (str, optional): Cache directory. ``None`` disables caching.
        **options: Forwarded to :func:`build_episode_index`.
    """
    cache_path = None
    if cache_dir is not None:
        cache_path = os.path.join(cache_dir,
                                  _cache_key(path, options) + '.npz')
        if os.path.exists(cache_path):
            try:
                return _load_index(cache_path)
            except (OSError, ValueError, KeyError):
                pass
    mcap_file = McapFile(path)
    try:
        index = build_episode_index(mcap_file, **options)
    finally:
        mcap_file.close()
    if cache_path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        _save_index(cache_path, index)
    return index
