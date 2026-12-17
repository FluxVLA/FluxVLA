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
"""Train directly from raw ROS 2 MCAP robot recordings."""

import glob
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from torch.utils.data import Dataset

from fluxvla.engines import DATASETS, build_transform_from_cfg
from .utils.mcap_index import feature_name, load_or_build_episode_index
from .utils.transformed_statistics import array_statistics


def _normalize_spec(spec: Union[str, Dict]) -> Dict:
    spec = dict(topic=spec) if isinstance(spec, str) else dict(spec)
    if 'joints' in spec:
        spec['joints'] = list(spec['joints'])
    if 'relative_to' in spec:
        spec['relative_to'] = _normalize_spec(spec['relative_to'])
    return spec


def _episode_statistics(values: np.ndarray) -> Dict[str, Any]:
    stats = array_statistics(values)
    # LeRobot episodes_stats.jsonl stores the count as a one-element list.
    stats['count'] = [stats['count']]
    return stats


@DATASETS.register_module()
class McapDataset(Dataset):
    """Frame-sampled VLA dataset that reads ROS 2 MCAP recordings directly.

    Each ``.mcap`` file is one episode. Every file is scanned once (and the
    result optionally cached) to align state, action and camera streams to a
    common clock with a causal zero-order hold. Like :class:`ParquetDataset`,
    a sample holds the raw fields ``observation.state``, ``actions``,
    ``action_masks``, ``timestamp``, ``task_description``, ``info`` and
    ``stats``; :class:`ProcessMcapInputs` then reads the camera frames
    referenced in ``info`` and builds the model inputs.

    Per-episode statistics are published in ``self.stats`` under
    ``observation.state``, ``action`` and ``timestamp`` for
    :class:`DistributedRepeatingDataset`.

    Args:
        data_root_path (str | list[str]): MCAP files or directories searched
            recursively for ``*.mcap``.
        transforms (list[dict]): Transform configs applied to each sample.
        state_features (list[dict | str]): State feature specs, concatenated
            in order. A spec is a topic name or a dict with ``topic`` and
            optional ``field``, ``joints``, ``child_frame``/``parent_frame``
            (TF), ``relative_to``, ``rotation`` and ``name``.
        action_features (list[dict | str]): Action feature specs.
        camera_topics (list[str]): JPEG/PNG or H.264 image topics, in model
            input order.
        clock_topic (str, optional): Topic whose messages define frames.
            Defaults to the first camera when ``fps`` is not set.
        fps (float, optional): Sample frames on a uniform grid instead.
        max_age_s (float): Maximum age of a held state/action/TF sample.
        camera_max_age_s (float): Maximum age of a held camera frame.
        static_tf_topics (list[str]): Latched TF topics (e.g.
            ``/tf_static``) whose transforms are constant.
        action_window_size (int): Number of actions per sample.
        window_start_idx (int): Offset of the first action from the frame.
        supervise_terminal_padding (bool): Keep padded actions after the
            episode end valid in ``action_masks``.
        statistic_name (str): Key used to select statistics at sample time.
        task_metadata (tuple[str, str]): MCAP metadata record and key that
            hold the task instruction.
        default_task (str, optional): Instruction for files without one.
        task_map (dict, optional): Maps recorded task ids to instructions.
        cache_dir (str, optional): Index cache directory. ``None`` (default)
            disables caching.
    """

    def __init__(self,
                 data_root_path: Union[str, List[str]],
                 transforms: List[Dict],
                 state_features: Sequence[Union[str, Dict]],
                 action_features: Sequence[Union[str, Dict]],
                 camera_topics: Sequence[str],
                 clock_topic: Optional[str] = None,
                 fps: Optional[float] = None,
                 max_age_s: float = 0.1,
                 camera_max_age_s: float = 0.1,
                 static_tf_topics: Sequence[str] = (),
                 action_window_size: int = 32,
                 window_start_idx: int = 0,
                 supervise_terminal_padding: bool = False,
                 statistic_name: str = 'private',
                 task_metadata: Sequence[str] = ('episode', 'task'),
                 default_task: Optional[str] = None,
                 task_map: Optional[Dict[str, str]] = None,
                 cache_dir: Optional[str] = None) -> None:
        super().__init__()
        assert window_start_idx >= 0, (
            f'window_start_idx must be >= 0, got {window_start_idx}.')
        state_specs = [_normalize_spec(spec) for spec in state_features]
        action_specs = [_normalize_spec(spec) for spec in action_features]
        self.state_names = [feature_name(spec) for spec in state_specs]
        self.action_names = [feature_name(spec) for spec in action_specs]
        self.camera_topics = list(camera_topics)
        self.action_window_size = action_window_size
        self.window_start_idx = window_start_idx
        self.supervise_terminal_padding = supervise_terminal_padding
        self.statistic_name = statistic_name
        self.task_metadata = tuple(task_metadata)
        self.default_task = default_task
        self.task_map = task_map or {}
        index_options = dict(
            # A spec shared by state and action is indexed once.
            features=list({
                json.dumps(spec, sort_keys=True): spec
                for spec in state_specs + action_specs
            }.values()),
            camera_topics=self.camera_topics,
            clock_topic=clock_topic or (None if fps else camera_topics[0]),
            fps=fps,
            max_age_s=max_age_s,
            camera_max_age_s=camera_max_age_s,
            static_tf_topics=list(static_tf_topics))

        self.episodes: List[Dict[str, Any]] = []
        self.stats: List[Dict[str, Any]] = []
        for path in self._discover_files(data_root_path):
            index = load_or_build_episode_index(path, cache_dir,
                                                **index_options)
            episode = self._prepare_episode(path, index)
            episode['episode_index'] = len(self.episodes)
            valid = episode['valid']
            self.stats.append(
                dict(
                    episode_index=episode['episode_index'],
                    stats={
                        'observation.state':
                        _episode_statistics(episode['states'][valid]),
                        'action':
                        _episode_statistics(episode['actions'][valid]),
                        'timestamp':
                        _episode_statistics(episode['timestamps'][valid,
                                                                  None]),
                    }))
            self.episodes.append(episode)

        self.sample_episodes = np.concatenate([
            np.full(np.count_nonzero(e['starts']), e['episode_index'])
            for e in self.episodes
        ])
        self.sample_frames = np.concatenate(
            [np.flatnonzero(e['starts']) for e in self.episodes])
        self.transforms = [build_transform_from_cfg(t) for t in transforms]

    @staticmethod
    def _discover_files(data_root_path: Union[str, List[str]]) -> List[str]:
        roots = ([data_root_path]
                 if isinstance(data_root_path, str) else data_root_path)
        files = []
        for root in roots:
            if os.path.isdir(root):
                files.extend(
                    sorted(
                        glob.glob(
                            os.path.join(root, '**', '*.mcap'),
                            recursive=True)))
            elif os.path.isfile(root):
                files.append(root)
            else:
                raise FileNotFoundError(f'MCAP path not found: {root}')
        if not files:
            raise FileNotFoundError(
                f'No MCAP files found under {data_root_path!r}.')
        return files

    def _task_for(self, path: str, metadata: Dict[str, Dict[str, str]]) -> str:
        record, key = self.task_metadata
        task = metadata.get(record, {}).get(key, self.default_task)
        if task is None:
            raise ValueError(
                f'{path} has no task in metadata {record!r}/{key!r}; set '
                '`default_task` or record the task instruction.')
        return self.task_map.get(task, task)

    def _prepare_episode(self, path: str, index: Dict[str,
                                                      Any]) -> Dict[str, Any]:
        valid = np.asarray(index['valid'], dtype=bool)
        if not valid.any():
            raise ValueError(f'{path}: no frame has every stream within the '
                             'allowed age.')
        features = index['features']
        frame_times = np.asarray(index['frame_times'])
        first_action = np.arange(len(valid)) + self.window_start_idx
        in_episode = first_action < len(valid)
        starts = valid & in_episode
        starts[in_episode] &= valid[first_action[in_episode]]
        return dict(
            path=path,
            states=np.concatenate([features[n] for n in self.state_names],
                                  axis=1).astype(np.float32),
            actions=np.concatenate([features[n] for n in self.action_names],
                                   axis=1).astype(np.float32),
            valid=valid,
            starts=starts,
            # float64 seconds, like the timestamps ParquetDataset reads.
            timestamps=(frame_times - frame_times[np.argmax(valid)]) / 1e9,
            image_log_times=index['image_log_times'],
            image_key_log_times=index['image_key_log_times'],
            camera_formats=index['camera_formats'],
            task=self._task_for(path, index['metadata']),
        )

    def _action_window(self, episode: Dict[str, Any], frame: int):
        valid = episode['valid']
        indices = frame + self.window_start_idx + np.arange(
            self.action_window_size)
        inside = indices < len(valid)
        clipped = np.minimum(indices, len(valid) - 1)
        # Padding repeats the last action, so it is only valid if that is.
        masks = valid[clipped] & (inside | self.supervise_terminal_padding)
        return episode['actions'][clipped], masks.astype(np.float32)

    def __getitem__(self, index: int, dataset_statistics: Dict[str, Any]):
        index = int(index) % len(self.sample_frames)
        episode = self.episodes[self.sample_episodes[index]]
        frame = int(self.sample_frames[index])
        actions, action_masks = self._action_window(episode, frame)
        data = {
            'observation.state':
            episode['states'][frame].copy(),
            'actions':
            actions,
            'action_masks':
            action_masks,
            'timestamp':
            np.asarray(episode['timestamps'][frame]),
            'task_description':
            episode['task'],
            'info':
            dict(
                path=episode['path'],
                episode_index=episode['episode_index'],
                frame_index=frame,
                camera_topics=self.camera_topics,
                camera_formats=episode['camera_formats'],
                image_log_times=episode['image_log_times'][frame].tolist(),
                image_key_log_times=episode['image_key_log_times']
                [frame].tolist()),
            'stats':
            dataset_statistics[self.statistic_name],
        }
        for transform in self.transforms:
            data = transform(data)
        return data

    def __len__(self) -> int:
        return len(self.sample_frames)
