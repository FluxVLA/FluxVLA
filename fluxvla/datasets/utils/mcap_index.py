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
"""Frame-aligned indexes for ROS 2 MCAP episodes.

An index is built with one pass over a file. Every stream is aligned to a
common clock with a causal zero-order hold: each frame uses the newest
message logged at or before the frame time, provided it is not older than a
maximum age. Images are not decoded; the log times of the selected camera
message (and, for H.264, of its preceding keyframe) are stored instead.
"""

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .mcap_io import (extract_feature, format_poses, is_keyframe,
                      iter_transforms, open_reader, pose_matrices,
                      read_metadata, read_topics)

__all__ = [
    'feature_name', 'hold_align', 'build_episode_index',
    'load_or_build_episode_index'
]

Edge = Tuple[str, str]


def feature_name(spec: Dict[str, Any]) -> str:
    """Return a stable, unique name for a feature spec."""
    if 'name' in spec:
        return spec['name']
    parts = [spec['topic']]
    for key in ('child_frame', 'field'):
        if key in spec:
            parts.append(spec[key])
    if 'relative_to' in spec:
        parts.append(f'in({feature_name(spec["relative_to"])})')
    if 'rotation' in spec:
        parts.append(spec['rotation'])
    return ':'.join(parts)


def _source_key(spec: Dict[str, Any]) -> str:
    """Key of the raw stream a spec reads, ignoring pose post-processing."""
    return json.dumps(
        {
            key: spec[key]
            for key in ('topic', 'field', 'joints', 'child_frame',
                        'parent_frame') if key in spec
        },
        sort_keys=True)


def hold_align(sample_times: np.ndarray, frame_times: np.ndarray,
               max_age_ns: int) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold sample index and validity for each frame time."""
    index = np.searchsorted(sample_times, frame_times, side='right') - 1
    held = np.maximum(index, 0)
    valid = (index >= 0) & (frame_times - sample_times[held] <= max_age_ns)
    return held, valid


def _sources(features: Sequence[Dict[str, Any]], schemas: Dict[str, str],
             path: str) -> Dict[str, Dict[str, Any]]:
    """Validate feature specs and collect the raw streams they read."""
    names = [feature_name(spec) for spec in features]
    if len(set(names)) != len(names):
        raise ValueError(f'Duplicate feature names: {names}.')
    sources = {}
    for spec in features:
        reference = spec.get('relative_to')
        for part in (spec, reference):
            if part is None:
                continue
            if part['topic'] not in schemas:
                raise KeyError(f'{path} has no topic {part["topic"]!r}; '
                               f'available topics are {sorted(schemas)}.')
            if 'child_frame' in part and (
                    'parent_frame' not in part
                    or schemas[part['topic']] != 'tf2_msgs/msg/TFMessage'):
                raise ValueError('TF features need `parent_frame` and a '
                                 f'tf2_msgs/msg/TFMessage topic: {part}.')
            sources[_source_key(part)] = part
        if reference is not None or 'rotation' in spec:
            for part in filter(None, (spec, reference)):
                if not _is_pose(part, schemas):
                    raise ValueError('`relative_to` and `rotation` need pose '
                                     f'features (TF or PoseStamped): {part}.')
            if reference is not None and ('relative_to' in reference
                                          or 'rotation' in reference):
                raise ValueError('`relative_to` must be a raw pose spec, got '
                                 f'{reference}.')
    return sources


def _is_pose(spec: Dict[str, Any], schemas: Dict[str, str]) -> bool:
    return ('child_frame' in spec
            or schemas[spec['topic']] == 'geometry_msgs/msg/PoseStamped')


def _scan(reader, schemas: Dict[str, str], sources: Dict[str, Dict],
          stream_topics: Set[str], camera_topics: Sequence[str],
          static_tf_topics: Sequence[str], path: str) -> Dict[str, Any]:
    """Read every needed message once, in log-time order."""
    tf_topics = {s['topic'] for s in sources.values() if 'child_frame' in s}
    static_topics = set(static_tf_topics) if tf_topics else set()
    message_keys: Dict[str, List[str]] = {}
    for key, spec in sources.items():
        if 'child_frame' not in spec:
            message_keys.setdefault(spec['topic'], []).append(key)
    topics = set(message_keys) | tf_topics | static_topics | stream_topics
    missing = sorted(topics - set(schemas))
    if missing:
        raise KeyError(f'{path} is missing topics {missing}; available '
                       f'topics are {sorted(schemas)}.')

    messages = {
        key: ([], [])
        for keys in message_keys.values() for key in keys
    }
    edges: Dict[Edge, Tuple[List[int], List[np.ndarray]]] = {}
    static_edges: Dict[Edge, np.ndarray] = {}
    streams = {
        topic: dict(times=[], formats=set(), keyframes=[])
        for topic in stream_topics
    }
    for schema, channel, message, decoded in reader.iter_decoded_messages(
            topics=sorted(topics)):
        topic, log_time = channel.topic, message.log_time
        if topic in static_topics:
            for parent, child, pose in iter_transforms(decoded):
                static_edges[(parent, child)] = pose
        elif topic in tf_topics:
            for parent, child, pose in iter_transforms(decoded):
                times, poses = edges.setdefault((parent, child), ([], []))
                times.append(log_time)
                poses.append(pose)
        for key in message_keys.get(topic, ()):
            times, values = messages[key]
            times.append(log_time)
            values.append(extract_feature(decoded, schema.name, sources[key]))
        if topic in streams:
            streams[topic]['times'].append(log_time)
            if topic in camera_topics:
                streams[topic]['formats'].add(decoded.format)
                streams[topic]['keyframes'].append(
                    decoded.format == 'h264' and is_keyframe(decoded.data))

    for key, (times, values) in messages.items():
        if not times:
            raise ValueError(f'{path} has no messages for feature '
                             f'{sources[key]}.')
        if len({len(value) for value in values}) != 1:
            raise ValueError(f'Feature {sources[key]} changes dimension '
                             f'within {path}.')
        messages[key] = (np.asarray(times), np.stack(values))
    for topic, stream in streams.items():
        if not stream['times']:
            raise ValueError(f'{path} has no messages on {topic!r}.')
        if topic in camera_topics and len(stream['formats']) != 1:
            raise ValueError(f'{topic!r} mixes image formats '
                             f'{sorted(stream["formats"])} in {path}.')
        stream['times'] = np.asarray(stream['times'])
    edges = {
        edge: (np.asarray(times), np.stack(poses))
        for edge, (times, poses) in edges.items()
    }
    return dict(
        messages=messages,
        edges=edges,
        static_edges=static_edges,
        streams=streams)


def _tf_chain(parents: Dict[str, Set[str]], frames: Set[str], frame: str,
              path: str) -> List[str]:
    """Frames from ``frame`` up to its root."""
    if frame not in frames:
        raise ValueError(f'TF frame {frame!r} not found in {path}; known '
                         f'frames: {sorted(frames)}.')
    chain = [frame]
    while parents.get(chain[-1]):
        candidates = parents[chain[-1]]
        if len(candidates) > 1:
            raise ValueError(f'TF frame {chain[-1]!r} has several parents '
                             f'{sorted(candidates)} in {path}.')
        parent = next(iter(candidates))
        if parent in chain:
            raise ValueError(f'TF tree in {path} has a cycle at {parent!r}.')
        chain.append(parent)
    return chain


def _tf_paths(edges: Sequence[Edge], parent: str, child: str,
              path: str) -> Tuple[List[Edge], List[Edge]]:
    """Edges from ``child`` and from ``parent`` up to their common
    ancestor, each ordered from the frame upwards."""
    parents: Dict[str, Set[str]] = {}
    for edge_parent, edge_child in edges:
        parents.setdefault(edge_child, set()).add(edge_parent)
    frames = set(parents).union(*parents.values())
    child_chain = _tf_chain(parents, frames, child, path)
    parent_chain = _tf_chain(parents, frames, parent, path)
    common = next((frame for frame in child_chain if frame in parent_chain),
                  None)
    if common is None:
        raise ValueError(f'TF frames {parent!r} and {child!r} are not '
                         f'connected in {path}.')

    def edges_up(chain: List[str]) -> List[Edge]:
        return [(chain[i + 1], chain[i]) for i in range(chain.index(common))]

    return edges_up(child_chain), edges_up(parent_chain)


def _compose_edges(chain: Sequence[Edge], edges: Dict, static_edges: Dict,
                   frame_times: np.ndarray, max_age_ns: int):
    """Compose aligned edge transforms; return (N, 4, 4) and validity."""
    matrices = np.tile(np.eye(4), (len(frame_times), 1, 1))
    valid = np.ones(len(frame_times), dtype=bool)
    for edge in chain:
        if edge in static_edges:
            edge_matrices = pose_matrices(static_edges[edge][None])
        else:
            times, poses = edges[edge]
            held, ok = hold_align(times, frame_times, max_age_ns)
            edge_matrices = pose_matrices(poses[held])
            valid &= ok
        matrices = edge_matrices @ matrices
    return matrices, valid


def _tf_paths_for_sources(sources: Dict[str, Dict], edges: Dict,
                          static_edges: Dict, path: str) -> Dict[str, Tuple]:
    """Per TF source, the child and parent edge chains it composes."""
    all_edges = list(edges) + list(static_edges)
    return {
        key: _tf_paths(all_edges, spec['parent_frame'], spec['child_frame'],
                       path)
        for key, spec in sources.items() if 'child_frame' in spec
    }


def _frame_times(fps: Optional[float], clock_times: Optional[np.ndarray],
                 spans: List[Tuple[int, int]]) -> np.ndarray:
    """Frame clock: a topic's message times or a uniform ``fps`` grid
    over the interval in which every stream has data."""
    if fps is None:
        return clock_times
    start = max(first for first, _ in spans)
    stop = min(last for _, last in spans)
    if stop < start:
        return np.zeros(0, dtype=np.int64)
    count = int(np.floor((stop - start) * fps / 1e9)) + 1
    return start + np.round(np.arange(count) * 1e9 / fps).astype(np.int64)


def _align_features(features: Sequence[Dict], sources: Dict[str, Dict],
                    schemas: Dict[str, str], scan: Dict, tf_paths: Dict,
                    frame_times: np.ndarray, max_age_ns: int):
    """Align raw sources, then apply ``relative_to`` and ``rotation``."""
    aligned = {}
    for key, spec in sources.items():
        if key in tf_paths:
            child_chain, parent_chain = tf_paths[key]
            child, child_ok = _compose_edges(child_chain, scan['edges'],
                                             scan['static_edges'], frame_times,
                                             max_age_ns)
            parent, parent_ok = _compose_edges(parent_chain, scan['edges'],
                                               scan['static_edges'],
                                               frame_times, max_age_ns)
            aligned[key] = (np.linalg.inv(parent) @ child,
                            child_ok & parent_ok)
            continue
        times, values = scan['messages'][key]
        held, ok = hold_align(times, frame_times, max_age_ns)
        values = values[held]
        if _is_pose(spec, schemas):
            values = pose_matrices(values)
        aligned[key] = (values, ok)

    result, valid = {}, np.ones(len(frame_times), dtype=bool)
    for spec in features:
        values, ok = aligned[_source_key(spec)]
        if values.ndim == 3:
            if 'relative_to' in spec:
                reference, ref_ok = aligned[_source_key(spec['relative_to'])]
                values = np.linalg.inv(reference) @ values
                ok = ok & ref_ok
            values = format_poses(values, spec.get('rotation', 'quat'))
        result[feature_name(spec)] = values
        valid &= ok
    return result, valid


def _align_cameras(streams: Dict, camera_topics: Sequence[str],
                   frame_times: np.ndarray, max_age_ns: int):
    """Selected camera message (and its H.264 keyframe) for every frame."""
    shape = (len(frame_times), len(camera_topics))
    log_times = np.zeros(shape, dtype=np.int64)
    key_log_times = np.zeros(shape, dtype=np.int64)
    formats = []
    valid = np.ones(len(frame_times), dtype=bool)
    for c, topic in enumerate(camera_topics):
        stream = streams[topic]
        times = stream['times']
        held, ok = hold_align(times, frame_times, max_age_ns)
        image_format = next(iter(stream['formats']))
        log_times[:, c] = times[held]
        if image_format == 'h264':
            keyframes = np.asarray(stream['keyframes'])
            last_key = np.maximum.accumulate(
                np.where(keyframes, np.arange(len(keyframes)), -1))[held]
            ok &= last_key >= 0
            key_log_times[:, c] = times[np.maximum(last_key, 0)]
        else:
            key_log_times[:, c] = log_times[:, c]
        formats.append(image_format)
        valid &= ok
    return log_times, key_log_times, formats, valid


def build_episode_index(
    path: str,
    features: Sequence[Dict[str, Any]],
    camera_topics: Sequence[str],
    clock_topic: Optional[str] = None,
    fps: Optional[float] = None,
    max_age_s: float = 0.1,
    camera_max_age_s: float = 0.1,
    static_tf_topics: Sequence[str] = ()
) -> Dict[str, Any]:
    """Scan one MCAP file and align its streams to a common clock.

    Args:
        path (str): MCAP file.
        features (Sequence[dict]): Feature specs. A spec reads ``topic``
            (JointState, PoseStamped or a numeric ``field``), or a TF pose
            with ``child_frame``/``parent_frame``. Pose specs may set
            ``relative_to`` (a pose spec; ``inv(T_ref) @ T``) and
            ``rotation`` (``'quat'``, ``'rot6d'`` or ``'quat_rot6d'``).
        camera_topics (Sequence[str]): JPEG/PNG or H.264 image topics.
        clock_topic (str, optional): Frames are this topic's messages.
            Ignored when ``fps`` is set.
        fps (float, optional): Use a uniform grid at this rate.
        max_age_s (float): Maximum age of held state/action/TF samples.
        camera_max_age_s (float): Maximum age of held camera frames.
        static_tf_topics (Sequence[str]): Latched TF topics such as
            ``/tf_static`` whose edges are constant (no age check).

    Returns:
        dict: ``frame_times`` (N,), ``valid`` (N,), ``features``
        ``{name: (N, D)}``, ``image_log_times`` and ``image_key_log_times``
        (N, C), ``camera_formats`` and ``metadata``.
    """
    if fps is None and clock_topic is None:
        raise ValueError('Either `fps` or `clock_topic` must be provided.')
    stream_topics = set(camera_topics) | ({clock_topic}
                                          if fps is None else set())
    with open(path, 'rb') as stream:
        reader = open_reader(stream)
        schemas = read_topics(reader, path)
        sources = _sources(features, schemas, path)
        scan = _scan(reader, schemas, sources, stream_topics, camera_topics,
                     static_tf_topics, path)
        metadata = read_metadata(reader)

    tf_paths = _tf_paths_for_sources(sources, scan['edges'],
                                     scan['static_edges'], path)
    needed_edges = dict.fromkeys(edge for chains in tf_paths.values()
                                 for chain in chains for edge in chain)
    spans = [(times[0], times[-1]) for times, _ in scan['messages'].values()]
    spans += [(s['times'][0], s['times'][-1])
              for s in scan['streams'].values()]
    spans += [(scan['edges'][edge][0][0], scan['edges'][edge][0][-1])
              for edge in needed_edges if edge not in scan['static_edges']]
    frame_times = _frame_times(
        fps, None if fps else scan['streams'][clock_topic]['times'], spans)
    if len(frame_times) == 0:
        raise ValueError(f'{path}: the streams do not overlap in time.')

    features_aligned, valid = _align_features(features, sources, schemas, scan,
                                              tf_paths, frame_times,
                                              int(max_age_s * 1e9))
    log_times, key_log_times, formats, camera_valid = _align_cameras(
        scan['streams'], camera_topics, frame_times,
        int(camera_max_age_s * 1e9))
    return dict(
        frame_times=frame_times,
        valid=valid & camera_valid,
        features=features_aligned,
        image_log_times=log_times,
        image_key_log_times=key_log_times,
        camera_formats=formats,
        metadata=metadata)


def _cache_key(path: str, options: Dict[str, Any]) -> str:
    stat = os.stat(path)
    payload = json.dumps(
        dict(
            version=4,
            path=os.path.abspath(path),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            options=options),
        sort_keys=True)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()


def _save_index(path: str, index: Dict[str, Any]) -> None:
    names = list(index['features'])
    arrays = {
        f'feature_{i}': index['features'][n]
        for i, n in enumerate(names)
    }
    header = dict(
        feature_names=names,
        camera_formats=index['camera_formats'],
        metadata=index['metadata'])
    tmp_path = f'{path}.{os.getpid()}.tmp.npz'
    np.savez(
        tmp_path,
        frame_times=index['frame_times'],
        valid=index['valid'],
        image_log_times=index['image_log_times'],
        image_key_log_times=index['image_key_log_times'],
        header=np.array(json.dumps(header)),
        **arrays)
    os.replace(tmp_path, path)


def _load_index(path: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data['header']))
        return dict(
            frame_times=data['frame_times'],
            valid=data['valid'],
            features={
                name: data[f'feature_{i}']
                for i, name in enumerate(header['feature_names'])
            },
            image_log_times=data['image_log_times'],
            image_key_log_times=data['image_key_log_times'],
            camera_formats=header['camera_formats'],
            metadata=header['metadata'])


def load_or_build_episode_index(path: str, cache_dir: Optional[str],
                                **options) -> Dict[str, Any]:
    """Load a cached episode index, or build it and cache it.

    The cache key covers the file path, size and modification time and the
    index options. ``cache_dir=None`` disables caching.
    """
    if cache_dir is None:
        return build_episode_index(path, **options)
    cache_path = os.path.join(cache_dir, _cache_key(path, options) + '.npz')
    if os.path.exists(cache_path):
        return _load_index(cache_path)
    index = build_episode_index(path, **options)
    os.makedirs(cache_dir, exist_ok=True)
    _save_index(cache_path, index)
    return index
