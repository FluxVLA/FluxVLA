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
"""Train directly from raw MCAP robot recordings."""

import glob
import os
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from torch.utils.data import Dataset

from fluxvla.engines import (DATASETS, build_transform_from_cfg,
                             initialize_overwatch)
from .utils.mcap_index import load_or_build_episode_index
from .utils.mcap_io import McapFile, decode_image, decode_video, feature_name

overwatch = initialize_overwatch(__name__)

_DEFAULT_CACHE_DIR = os.path.join('~', '.cache', 'fluxvla', 'mcap_index')


def _feature_stats(values: np.ndarray) -> Dict[str, List]:
    values = np.asarray(values, dtype=np.float64)
    return dict(
        min=values.min(axis=0).tolist(),
        max=values.max(axis=0).tolist(),
        mean=values.mean(axis=0).tolist(),
        std=values.std(axis=0).tolist(),
        q01=np.quantile(values, 0.01, axis=0).tolist(),
        q99=np.quantile(values, 0.99, axis=0).tolist(),
        count=[int(values.shape[0])],
    )


def _normalize_spec(spec: Union[str, Dict]) -> Dict:
    spec = dict(topic=spec) if isinstance(spec, str) else dict(spec)
    if 'topic' not in spec:
        raise ValueError(f'Feature spec {spec} is missing `topic`.')
    if spec.get('joints') is not None:
        spec['joints'] = list(spec['joints'])
    if spec.get('relative_to') is not None:
        spec['relative_to'] = _normalize_spec(spec['relative_to'])
    return spec


def _normalize_specs(specs: Sequence[Union[str, Dict]]) -> List[Dict]:
    return [_normalize_spec(spec) for spec in specs]


@DATASETS.register_module()
class McapDataset(Dataset):
    """Frame-sampled VLA dataset that reads MCAP recordings directly.

    Each ``.mcap`` file is one episode. On construction, every file is
    scanned once (and the result cached) to align state, action and camera
    streams to a common clock with a causal zero-order hold. Samples are then
    produced like :class:`ParquetDataset` after ``ProcessParquetInputs``:
    ``states``, an ``actions`` window with ``action_masks``, a list of
    ``(3, H, W)`` uint8 ``images`` with ``img_masks``, ``timestamp``,
    ``task_description``, ``info`` and ``stats``. Prompt, image and
    normalization transforms can therefore be reused unchanged.

    The dataset is meant to be wrapped by :class:`DistributedRepeatingDataset`
    and publishes per-episode statistics in ``self.stats`` under
    ``state_stat_key``, ``action_stat_key`` and ``timestamp``.

    Args:
        data_root_path (str | list[str]): MCAP files or directories searched
            recursively for ``*.mcap``.
        transforms (list[dict]): Transform configs applied to each sample.
        state_features (list[dict | str]): State feature specs, concatenated
            in order. A spec is a topic name or a dict with ``topic`` and
            optional ``field``, ``joints``, ``child_frame``, ``parent_frame``
            and ``name`` (see :func:`extract_feature`). Pose specs may add
            ``relative_to`` (a reference pose spec, e.g. a camera frame) and
            ``rotation`` (``'quat'``, ``'rot6d'`` or ``'quat_rot6d'``).
        action_features (list[dict | str]): Action feature specs.
        camera_topics (list[str]): Image or H.264/H.265 video topics, in
            model input order.
        clock_topic (str, optional): Topic whose messages define frames.
            Defaults to the first camera when ``fps`` is not set.
        fps (float, optional): Sample frames on a uniform grid instead.
        max_age_s (float): Maximum age of a held state/action sample.
        camera_max_age_s (float): Maximum age of a held camera frame.
        time_source (str): ``'log_time'`` or ``'header'``.
        action_window_size (int): Number of actions per sample.
        window_start_idx (int): Offset of the first action from the frame.
        supervise_terminal_padding (bool): Keep padded actions after the
            episode end valid in ``action_masks``.
        statistic_name (str): Key used to select statistics at sample time.
        state_stat_key (str): Statistics key published for states.
        action_stat_key (str): Statistics key published for actions.
        task_metadata (tuple[str, str]): MCAP metadata record and key that
            hold the task instruction.
        default_task (str, optional): Instruction for files without one.
        task_map (dict, optional): Maps recorded task ids to instructions.
        embodiment_id (int, optional): Adds ``embodiment_ids`` to samples.
        num_padding_imgs (int): Extra zero images with False masks.
        cache_dir (str, optional): Index cache directory; ``None`` disables
            caching.
        skip_invalid_files (bool): Warn and skip files that cannot be
            indexed instead of raising.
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
                 time_source: str = 'log_time',
                 action_window_size: int = 32,
                 window_start_idx: int = 0,
                 supervise_terminal_padding: bool = False,
                 statistic_name: str = 'private',
                 state_stat_key: str = 'observation.state',
                 action_stat_key: str = 'action',
                 task_metadata: Sequence[str] = ('episode', 'task'),
                 default_task: Optional[str] = None,
                 task_map: Optional[Dict[str, str]] = None,
                 embodiment_id: Optional[int] = None,
                 num_padding_imgs: int = 0,
                 cache_dir: Optional[str] = _DEFAULT_CACHE_DIR,
                 skip_invalid_files: bool = False) -> None:
        super().__init__()
        if action_window_size <= 0:
            raise ValueError('action_window_size must be positive.')
        if window_start_idx < 0:
            raise ValueError('window_start_idx must be non-negative.')
        if not camera_topics:
            raise ValueError('camera_topics must not be empty.')
        if fps is None and clock_topic is None:
            clock_topic = camera_topics[0]

        self.state_features = _normalize_specs(state_features)
        self.action_features = _normalize_specs(action_features)
        self.state_names = [feature_name(s) for s in self.state_features]
        self.action_names = [feature_name(s) for s in self.action_features]
        self.camera_topics = list(camera_topics)
        self.action_window_size = action_window_size
        self.window_start_idx = window_start_idx
        self.supervise_terminal_padding = supervise_terminal_padding
        self.statistic_name = statistic_name
        self.state_stat_key = state_stat_key
        self.action_stat_key = action_stat_key
        self.task_metadata = tuple(task_metadata)
        self.default_task = default_task
        self.task_map = dict(task_map or {})
        self.embodiment_id = embodiment_id
        self.num_padding_imgs = num_padding_imgs

        unique_features = {}
        for spec in self.state_features + self.action_features:
            name = feature_name(spec)
            if name in unique_features and unique_features[name] != spec:
                raise ValueError(
                    f'Feature name {name!r} is used by different specs.')
            unique_features[name] = spec
        index_options = dict(
            features=list(unique_features.values()),
            camera_topics=self.camera_topics,
            clock_topic=clock_topic,
            fps=fps,
            max_age_s=max_age_s,
            camera_max_age_s=camera_max_age_s,
            time_source=time_source)
        if cache_dir is not None:
            cache_dir = os.path.expanduser(cache_dir)

        self.files: List[McapFile] = []
        self.episodes: List[Dict[str, Any]] = []
        self.stats: List[Dict[str, Any]] = []
        for path in self._discover_files(data_root_path):
            try:
                index = load_or_build_episode_index(
                    path, cache_dir=cache_dir, **index_options)
                episode = self._prepare_episode(path, index)
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError,
                    ValueError) as exc:
                if not skip_invalid_files:
                    raise
                overwatch.warning(f'Skipping MCAP file {path}: {exc}')
                continue
            if episode is None:
                overwatch.warning(f'Skipping MCAP file {path}: no frame has '
                                  'every stream within the allowed age.')
                continue
            episode_index = len(self.episodes)
            episode['episode_index'] = episode_index
            self.episodes.append(episode)
            self.files.append(McapFile(path))
            self.stats.append(
                dict(
                    episode_index=episode_index,
                    stats={
                        self.state_stat_key:
                        _feature_stats(episode['states'][episode['valid']]),
                        self.action_stat_key:
                        _feature_stats(episode['actions'][episode['valid']]),
                        'timestamp':
                        _feature_stats(episode['timestamps'][episode['valid'],
                                                             None]),
                    }))
        if not self.episodes:
            raise ValueError(
                f'No usable MCAP episodes found under {data_root_path!r}.')

        sample_episodes, sample_frames = [], []
        for episode in self.episodes:
            frames = np.flatnonzero(episode['starts'])
            sample_episodes.append(
                np.full(len(frames), episode['episode_index'], dtype=np.int64))
            sample_frames.append(frames.astype(np.int64))
        self.sample_episodes = np.concatenate(sample_episodes)
        self.sample_frames = np.concatenate(sample_frames)
        if len(self.sample_frames) == 0:
            raise ValueError('No valid sample start frames in MCAP episodes.')

        self.transforms = [build_transform_from_cfg(t) for t in transforms]

    @staticmethod
    def _discover_files(data_root_path: Union[str, List[str]]) -> List[str]:
        roots = ([data_root_path]
                 if isinstance(data_root_path, str) else data_root_path)
        files = []
        for root in roots:
            root = os.path.expanduser(root)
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
        return files

    def _task_for(self, path: str, metadata: Dict[str, Dict[str, str]]) -> str:
        record, key = self.task_metadata
        task = metadata.get(record, {}).get(key)
        if task is None:
            task = self.default_task
        if task is None:
            raise ValueError(
                f'{path} has no task in metadata {record!r}/{key!r}; set '
                '`default_task` or record the task instruction.')
        return self.task_map.get(task, task)

    def _prepare_episode(self, path: str,
                         index: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        valid = np.asarray(index['valid'], dtype=bool)
        if not valid.any():
            return None
        features = index['features']
        states = np.concatenate([features[n] for n in self.state_names],
                                axis=1).astype(np.float32)
        actions = np.concatenate([features[n] for n in self.action_names],
                                 axis=1).astype(np.float32)
        frame_times = np.asarray(index['frame_times'], dtype=np.int64)
        first_valid = int(np.flatnonzero(valid)[0])
        # float64 matches the timestamps ParquetDataset reads from Parquet.
        timestamps = (frame_times - frame_times[first_valid]) / 1e9
        first_action = np.arange(len(valid)) + self.window_start_idx
        in_episode = first_action < len(valid)
        starts = valid & in_episode
        starts[in_episode] &= valid[first_action[in_episode]]
        return dict(
            path=path,
            states=states,
            actions=actions,
            valid=valid,
            starts=starts,
            timestamps=timestamps,
            image_log_times=np.asarray(index['image_log_times']),
            image_key_log_times=np.asarray(index['image_key_log_times']),
            camera_codecs=list(index['camera_codecs']),
            task=self._task_for(path, index['metadata']),
            metadata=index['metadata'],
        )

    def _action_window(self, episode: Dict[str, Any], frame: int):
        actions = episode['actions']
        valid = episode['valid']
        length = len(valid)
        indices = frame + self.window_start_idx + np.arange(
            self.action_window_size)
        inside = indices < length
        clipped = np.minimum(indices, length - 1)
        window = actions[clipped].copy()
        masks = np.where(inside, valid[clipped],
                         self.supervise_terminal_padding).astype(np.float32)
        return window, masks

    def _read_images(self, episode: Dict[str, Any], mcap_file: McapFile,
                     frame: int) -> List[np.ndarray]:
        log_times = episode['image_log_times'][frame]
        key_log_times = episode['image_key_log_times'][frame]
        codecs = episode['camera_codecs']
        still = {
            topic: int(log_times[c])
            for c, topic in enumerate(self.camera_topics) if codecs[c] is None
        }
        decoded = mcap_file.read_at(still)
        images = []
        for c, topic in enumerate(self.camera_topics):
            if codecs[c] is None:
                images.append(decode_image(decoded[topic]))
            else:
                # Decode from the preceding keyframe up to the target frame.
                messages = mcap_file.read_range(topic, int(key_log_times[c]),
                                                int(log_times[c]))
                images.append(decode_video(messages, codecs[c]))
        return images

    def __getitem__(self, index: int, dataset_statistics: Dict[str, Any]):
        index = int(index) % len(self.sample_frames)
        episode = self.episodes[self.sample_episodes[index]]
        mcap_file = self.files[self.sample_episodes[index]]
        frame = int(self.sample_frames[index])

        images = self._read_images(episode, mcap_file, frame)
        img_masks = [True] * len(images)
        if self.num_padding_imgs > 0:
            padding = np.zeros_like(images[0])
            images.extend([padding] * self.num_padding_imgs)
            img_masks.extend([False] * self.num_padding_imgs)

        actions, action_masks = self._action_window(episode, frame)
        data = dict(
            states=episode['states'][frame].copy(),
            timestamp=np.asarray(episode['timestamps'][frame]),
            actions=actions,
            action_masks=action_masks,
            images=images,
            img_masks=np.asarray(img_masks),
            task_description=episode['task'],
            info=dict(
                path=episode['path'],
                episode_index=episode['episode_index'],
                frame_index=frame,
                state_names=self.state_names,
                action_names=self.action_names,
                camera_topics=self.camera_topics),
            stats=dataset_statistics[self.statistic_name],
        )
        if self.embodiment_id is not None:
            data['embodiment_ids'] = np.array(self.embodiment_id)
        for transform in self.transforms:
            data = transform(data)
        return data

    def __len__(self) -> int:
        return len(self.sample_frames)
