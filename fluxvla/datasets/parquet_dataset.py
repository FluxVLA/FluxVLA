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
import json
import os
import shlex
from bisect import bisect_right
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from datasets.features import List as HFList
from torch.utils.data import Dataset

from datasets import concatenate_datasets, load_dataset
from fluxvla.engines import DATASETS, build_transform_from_cfg
from .utils.subtask_annotations import build_subtask_index


def _batched_cuda_tensor(value: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value).cuda()
    if tensor.dim() == 0:
        return tensor.view(1)
    return tensor.unsqueeze(0)


def _add_tensor_fields(batch: Dict[str, Any], data: Dict[str, Any],
                       keys: List[str]) -> None:
    for key in keys:
        if key in batch or key not in data or data[key] is None:
            continue
        batch[key] = _batched_cuda_tensor(data[key])


@DATASETS.register_module()
class ParquetDataset(Dataset):
    VERSION_FILE = 'meta/fluxvla_dataset_version.json'
    HF_REPO_ID = 'limxdynamics/FluxVLAData'
    HF_REVISION = 'main'

    def __init__(self,
                 data_root_path: Union[str, List[str]],
                 transforms: List[Dict],
                 action_window_size: int = 9,
                 action_key: str = 'observation.state',
                 use_delta: bool = False,
                 statistic_name: str = 'private',
                 window_start_idx: int = 1,
                 frame_window_size: int = 1,
                 frame_sample_stride: int = 1,
                 image_frame_offset: int = 0,
                 require_full_window: bool = False,
                 train_episode_fraction: float = 1.0,
                 repeat_to_full_length: bool = False,
                 expose_index: bool = False,
                 supervise_terminal_padding: bool = False,
                 action_dtype: Optional[str] = 'float32',
                 expected_dataset_version: Optional[str] = None,
                 instruction_source: str = 'task',
                 subtask_prefix: str = 'dense',
                 cache_dir: Optional[str] = None,
                 task_filter_policy: str = 'resample',
                 seed_workers_by_dp_rank: bool = False) -> None:
        """Initialize the Parquet dataset.

        Args:
            data_root_path (Union[str, List[str]]): Path(s) to the root
                directory(ies). The metadata will be loaded from
                `data_root_path/meta` and data from `data_root_path/data`.
                If a list is provided, multiple datasets will be loaded and
                concatenated.
            transforms (List[Dict]): List of transformation configurations.
            batch_transform (Union[dict, ConfigDict, Config]):
                Configuration for the batch transformation.
            episodes (list[int]): List of episode indices to include
                in the dataset.
            local_files_only (bool): Whether to use local files only.
            action_horizon (int): The number of time steps for the
                action sequence.
            video_backend (str, optional): Backend for
                video processing.
                Defaults to None.
            action_key (str): Key for the action data.
            use_delta (bool): Whether to use delta actions.
                Defaults to False.
            statistic_name (str): Name for the statistics collection.
                Defaults to 'private'.
            window_start_idx (int): Start index for the action window.
                Defaults to 1.
            frame_window_size (int): Number of video frames to expose via
                ``frame_timestamps``. Defaults to 1 (single current frame).
            frame_sample_stride (int): Stride (in dataset rows) between the
                sampled video frames. Defaults to 1 (consecutive frames).
                Increase this when the sampled frames should span a longer
                temporal window:
                ``(frame_window_size - 1) * frame_sample_stride`` rows.
            image_frame_offset (int): Row offset for the first decoded frame.
                Defaults to 0 to use the current observation frame.
            train_episode_fraction (float): Fraction of episodes to sample
                from each data root, preserving original episode order.
                Defaults to 1.0.
            require_full_window (bool): If True, reject starts whose action or
                video window would cross an episode/dataset boundary. This
                avoids padded tail windows.
            repeat_to_full_length (bool): If True, repeat the selected
                episode subset so `__len__` remains the full dataset length.
                This keeps epoch length based on full statistics while
                sampling only the selected train episode fraction.
            expose_index (bool): Whether to add the concatenated dataset index
                to each raw sample before transforms. This is useful for
                offline sample-weight transforms such as SARM RA-BC.
                Defaults to False.
            supervise_terminal_padding (bool): Whether repeated final actions
                used to pad a window past the episode boundary remain valid in
                the loss mask. OpenPI/LeRobot supervises these repeated hold
                actions. Defaults to False for backward compatibility.
            action_dtype (str, optional): NumPy dtype applied while assembling
                action windows. Set to None to preserve the source values'
                inferred dtype until downstream normalization. Defaults to
                ``'float32'`` for backward compatibility.
            expected_dataset_version (str, optional): Expected FluxVLA dataset
                content version. If omitted, no version check is performed so
                existing local datasets remain usable.
            task_filter_policy (str): ``resample`` keeps the existing task
                filtering. ``preserve`` retains row identity and action timing
                even for task strings named empty/static; used by opt-in
                official-data adapters, not other model defaults.
            seed_workers_by_dp_rank (bool): Seed DataLoader workers and the
                loader generator from the logical data-parallel rank so a
                dataset keeps one sample trajectory across Native and MCore.
                Defaults to False (the runner's default worker seeding).
            instruction_source (str): ``'task'`` preserves whole-task training.
                ``'subtask'`` conditions on the CURRENT annotated segment and
                clips action/video windows at its exclusive end. Padding has
                zero action loss mask, including episode tails. Requires
                window_start_idx=0 and current-frame images.
            subtask_prefix (str): Episode annotation prefix, e.g. ``'dense'``
                reads dense_subtask_names/start_frames/end_frames. Subtask
                annotations must cover every episode without gaps/overlaps.
            cache_dir (str, optional): Hugging Face cache for the frame data.
                Set this to a writable disk with sufficient space. None uses
                HF_DATASETS_CACHE or the Hugging Face default cache directory.
        """
        super().__init__()
        if instruction_source not in ('task', 'subtask'):
            raise ValueError('instruction_source must be task or subtask')
        if instruction_source == 'subtask':
            if window_start_idx != 0:
                raise ValueError(
                    'Subtask training requires window_start_idx=0')
            if supervise_terminal_padding:
                raise ValueError('Subtask training requires '
                                 'supervise_terminal_padding=False')
            if image_frame_offset != 0 or require_full_window:
                raise ValueError('Subtask training requires current-frame '
                                 'images and padded windows: '
                                 'image_frame_offset=0, '
                                 'require_full_window=False')
            if frame_window_size < 1 or frame_sample_stride < 1:
                raise ValueError('Subtask frame windows and strides must '
                                 'be positive')
        if action_window_size <= 0:
            raise ValueError('action_window_size must be positive')
        if not 0 < train_episode_fraction <= 1:
            raise ValueError('train_episode_fraction must be in (0, 1].')
        if image_frame_offset < 0:
            raise ValueError('image_frame_offset must be non-negative.')
        self.action_window_size = action_window_size
        if task_filter_policy not in ('resample', 'preserve'):
            raise ValueError('task_filter_policy must be resample or preserve')
        # Opt-in official-data parity: task text must not silently change
        # row identity. Existing model configs retain their resampling policy.
        self.task_filter_policy = task_filter_policy
        # Opt-in data-parallel worker seeding used by parity-checked adapters.
        self.seed_workers_by_dp_rank = bool(seed_workers_by_dp_rank)
        self.instruction_source = instruction_source
        self.subtask_prefix = subtask_prefix
        self.action_dtype = (None if action_dtype is None else
                             np.dtype(action_dtype))
        if isinstance(data_root_path, str):
            data_root_path = [data_root_path]
        self.data_root_path = data_root_path
        self.cache_dir = cache_dir

        meta_root = [os.path.join(path, 'meta') for path in data_root_path]
        data_root = [os.path.join(path, 'data') for path in data_root_path]

        # Merge multiple meta_root
        all_stats = []
        all_tasks = []
        all_episodes = []
        episodes_by_dataset = []
        info_list = []

        for dataset_root, root in zip(data_root_path, meta_root):
            info_list.append(self._load_info(Path(root)))
            if expected_dataset_version is not None:
                self._verify_dataset_version(
                    dataset_root=dataset_root,
                    expected_dataset_version=expected_dataset_version)

            stats, tasks, episodes = self._load_metadata(Path(root))
            all_stats.extend(stats)
            all_tasks.append(tasks)
            all_episodes.extend(episodes)
            episodes_by_dataset.append(episodes)

        self.info = info_list
        self.stats = all_stats
        self.tasks = all_tasks
        self.episodes = all_episodes
        self.episodes_by_dataset = episodes_by_dataset
        self.subtasks_by_dataset = ([
            build_subtask_index(records, subtask_prefix)
            for records in episodes_by_dataset
        ] if instruction_source == 'subtask' else None)
        # Summarize all data_root
        datasets = []
        dataset_sizes = []  # Record the size of each dataset
        for root in data_root:
            hf_dataset = load_dataset(
                'parquet',
                data_dir=root,
                split='train',
                cache_dir=self.cache_dir)
            hf_dataset = self._relax_fixed_length_list_features(hf_dataset)
            dataset_sizes.append(len(hf_dataset))
            datasets.append(hf_dataset)
        hf_dataset = concatenate_datasets(datasets)
        # Compute cumulative sizes for fast index lookup
        self.dataset_cumulative_sizes = np.cumsum([0] + dataset_sizes)
        self.dataset = hf_dataset
        self.full_length = len(self.dataset)
        self.sample_indices = self._build_sample_indices(
            train_episode_fraction)
        self.effective_length = (
            self.full_length
            if repeat_to_full_length else len(self.sample_indices))
        self.transforms = list()
        self.action_key = action_key
        self.use_delta = use_delta
        self.statistic_name = statistic_name
        self.window_start_idx = window_start_idx
        self.frame_window_size = frame_window_size
        self.frame_sample_stride = frame_sample_stride
        self.image_frame_offset = image_frame_offset
        self.require_full_window = require_full_window
        self.expose_index = expose_index
        self.supervise_terminal_padding = supervise_terminal_padding
        for transform in transforms:
            self.transforms.append(build_transform_from_cfg(transform))
        # Transforms that need neighbour rows or reader metadata can opt in
        # by defining ``bind_dataset(dataset)``.
        for transform in self.transforms:
            bind_dataset = getattr(transform, 'bind_dataset', None)
            if bind_dataset is not None:
                bind_dataset(self)

    @staticmethod
    def _load_info(meta_root: Path) -> Dict:
        path = meta_root / 'info.json'
        assert path.exists(), f'Metadata file not found at {path}'
        with open(path, 'rb') as handle:
            return json.load(handle)

    @staticmethod
    def _load_metadata(meta_root: Path):
        """Load legacy metadata; subclasses adapt only the storage layout."""

        def records(filename, label):
            path = meta_root / filename
            assert path.exists(), f'{label} file not found at {path}'
            with open(path, 'r', encoding='utf-8') as handle:
                return [json.loads(line) for line in handle]

        return (records('episodes_stats.jsonl',
                        'Statistics'), records('tasks.jsonl', 'Tasks'),
                records('episodes.jsonl', 'Episodes'))

    @staticmethod
    def _read_dataset_version(path: str) -> Optional[str]:
        with open(path, 'r', encoding='utf-8') as f:
            raw_version = f.read().strip()
        if not raw_version:
            return None

        try:
            version_data = json.loads(raw_version)
        except json.JSONDecodeError:
            return raw_version

        if isinstance(version_data, dict):
            version = version_data.get('fluxvla_dataset_version',
                                       version_data.get('version'))
            return str(version) if version is not None else None
        if isinstance(version_data, str):
            return version_data
        return str(version_data)

    @staticmethod
    def _relax_fixed_length_list_features(dataset):
        """Make fixed/variable list schemas concatenate-compatible."""
        features = dataset.features.copy()
        changed = False
        for key, feature in list(features.items()):
            if (isinstance(feature, HFList)
                    and getattr(feature, 'length', None) is not None):
                features[key] = HFList(feature.feature)
                changed = True
        if not changed:
            return dataset
        return dataset.cast(features)

    @classmethod
    def _dataset_refresh_command(cls, dataset_root: str) -> str:
        normalized_root = dataset_root.rstrip(os.sep)
        local_dir = os.path.dirname(normalized_root) or '.'
        remote_dir = os.path.basename(normalized_root)
        remote_pattern = f'{remote_dir}/*'
        return (f'rm -rf {shlex.quote(dataset_root)}\n'
                f'huggingface-cli download {shlex.quote(cls.HF_REPO_ID)} \\\n'
                '  --repo-type dataset \\\n'
                '  --revision {} \\\n'.format(shlex.quote(cls.HF_REVISION)) +
                '  --include {} \\\n'.format(shlex.quote(remote_pattern)) +
                '  --local-dir {}'.format(shlex.quote(local_dir)))

    def _verify_dataset_version(self, dataset_root: str,
                                expected_dataset_version: str) -> None:
        version_path = os.path.join(dataset_root, self.VERSION_FILE)
        refresh_command = self._dataset_refresh_command(dataset_root)

        if not os.path.exists(version_path):
            raise RuntimeError(
                f'Dataset version file not found at {version_path}. '
                f'Expected FluxVLA dataset version '
                f'{expected_dataset_version}.\n\n'
                'Please refresh the dataset with:\n\n' + refresh_command)

        dataset_version = self._read_dataset_version(version_path)
        if dataset_version != expected_dataset_version:
            found_version = dataset_version or 'missing'
            raise RuntimeError(f'Dataset version mismatch for {dataset_root}. '
                               f'Expected FluxVLA dataset version '
                               f'{expected_dataset_version}, but found '
                               f'{found_version} in {version_path}.\n\n'
                               'Please refresh the dataset with:\n\n' +
                               refresh_command)

    def _build_sample_indices(self, episode_fraction: float) -> np.ndarray:
        if episode_fraction == 1.0:
            return np.arange(self.full_length, dtype=np.int64)

        episode_indices = list(self.dataset['episode_index'])
        sample_indices = []
        for start, end in zip(self.dataset_cumulative_sizes[:-1],
                              self.dataset_cumulative_sizes[1:]):
            start, end = int(start), int(end)
            local_episode_indices = episode_indices[start:end]
            ordered_episodes = list(dict.fromkeys(local_episode_indices))
            keep_count = int(len(ordered_episodes) * episode_fraction)
            keep_count = max(1, min(keep_count, len(ordered_episodes)))
            keep_episodes = set(ordered_episodes[:keep_count])
            sample_indices.extend(
                start + offset
                for offset, episode in enumerate(local_episode_indices)
                if episode in keep_episodes)

        if not sample_indices:
            raise ValueError('No samples left after applying episode split.')
        return np.asarray(sample_indices, dtype=np.int64)

    def _resolve_index(self, index: int) -> int:
        sample_index = index % len(self.sample_indices)
        return int(self.sample_indices[sample_index])

    def _rand_another(self):
        """Randomly select another index from the dataset."""
        return int(self.sample_indices[np.random.randint(
            0, len(self.sample_indices))])

    def _get_dataset_index(self, index: int) -> int:
        """Get which dataset in data_root list the index belongs to.

        Args:
            index (int): The index in the concatenated dataset.

        Returns:
            int: The index of the dataset in data_root list (0-based).
        """
        if self.dataset_cumulative_sizes is None:
            return 0
        # Use binary search to find the index of the dataset in data_root list
        dataset_idx = np.searchsorted(
            self.dataset_cumulative_sizes, index, side='right') - 1
        return dataset_idx

    def _get_task_name(self, dataset_idx: int, index: int) -> str:
        return self._resolve_task_description(dataset_idx,
                                              self._window_rows()[index])

    def _resolve_task_description(self, dataset_idx: int, data: Dict) -> str:
        task_idx = data['task_index']
        if task_idx < 0 or task_idx >= len(self.tasks[dataset_idx]):
            return 'empty'
        return self.tasks[dataset_idx][task_idx].get('task', 'empty')

    def _window_rows(self):
        """Read numeric windows without decoding every row's embedded
        images."""
        if not hasattr(self, '_window_dataset'):
            columns = [
                key for key in ('episode_index', 'task_index', 'task',
                                'timestamp', self.action_key)
                if key in self.dataset.column_names
            ]
            self._window_dataset = self.dataset.select_columns(
                list(dict.fromkeys(columns)))
        return self._window_dataset

    def get_episode_metadata(self, dataset_idx: int,
                             episode_index: int) -> Dict:
        """Resolve episode metadata independently of v2/v3 storage layout."""
        if not hasattr(self, '_episode_metadata'):
            self._episode_metadata = [{
                int(record['episode_index']): record
                for record in records if 'episode_index' in record
            } for records in self.episodes_by_dataset]
        return self._episode_metadata[dataset_idx].get(int(episode_index), {})

    def _invalid_start_index(self, index: int, dataset_idx: int,
                             data: Dict[str, Any]) -> bool:
        preserve_tasks = (
            getattr(self, 'task_filter_policy', 'resample') == 'preserve')
        if (not preserve_tasks and self._get_task_name(dataset_idx, index)
                in ('empty', 'static')):
            return True

        if self.require_full_window:
            image_window_size = (
                self.image_frame_offset +
                (self.frame_window_size - 1) * self.frame_sample_stride + 1)
            window_size = max(image_window_size,
                              self.window_start_idx + self.action_window_size)
            if not self._same_episode_and_dataset(index + window_size - 1,
                                                  dataset_idx, data):
                return True

        if self.image_frame_offset > 0:
            image_index = index + self.image_frame_offset
            if not self._same_episode_and_dataset(image_index, dataset_idx,
                                                  data):
                return True

        first_action_index = index + self.window_start_idx
        if first_action_index == index:
            return False
        if not self._same_episode_and_dataset(first_action_index, dataset_idx,
                                              data):
            return True
        return (not preserve_tasks and self._get_task_name(
            dataset_idx, first_action_index) in ('empty', 'static'))

    def _same_episode_and_dataset(self, index: int, dataset_idx: int,
                                  data: Dict[str, Any]) -> bool:
        return (index < len(self.dataset) and data['episode_index']
                == self._window_rows()[index]['episode_index']
                and self._get_dataset_index(index) == dataset_idx)

    def _stack_actions(self, actions) -> np.ndarray:
        """Assemble an action window using the configured source dtype."""
        return np.array(actions, dtype=self.action_dtype)

    def __getitem__(self, index, dataset_statistics=None):
        if getattr(self, 'instruction_source', 'task') == 'subtask':
            return self._getitem_subtask(index, dataset_statistics)
        index = self._resolve_index(index)
        data = self.dataset[index]
        # Determine which dataset the data belongs to
        dataset_idx = self._get_dataset_index(index)
        while self._invalid_start_index(index, dataset_idx, data):
            index = self._rand_another()
            data = self.dataset[index]
            # Recalculate dataset_idx
            dataset_idx = self._get_dataset_index(index)
        actions = list()
        action_masks = list()
        window_rows = self._window_rows()
        preserve_tasks = (
            getattr(self, 'task_filter_policy', 'resample') == 'preserve')
        window_idx = self.window_start_idx
        while len(actions) < self.action_window_size:
            action_index = index + window_idx
            valid_window_index = self._same_episode_and_dataset(
                action_index, dataset_idx, data)
            action_task = (
                self._get_task_name(dataset_idx, action_index)
                if valid_window_index else None)
            keep_task = (
                preserve_tasks or action_task not in ('empty', 'static'))
            if valid_window_index and keep_task:
                if self.use_delta:
                    actions.append(
                        (np.array(window_rows[action_index][self.action_key]) -
                         np.array(window_rows[action_index -
                                              1][self.action_key])).tolist())
                else:
                    actions.append(window_rows[action_index][self.action_key])
                action_masks.append(1)
            elif not preserve_tasks and action_task == 'empty':
                for _ in range(self.action_window_size - len(actions)):
                    actions.append(actions[-1])
                    action_masks.append(0)
                break
            elif not preserve_tasks and action_task == 'static':
                window_idx += 1
                continue
            else:
                if len(actions) > 0:
                    actions.append(actions[-1])
                else:
                    actions.append(data[self.action_key])
                action_masks.append(
                    1 if self.supervise_terminal_padding else 0)
            window_idx += 1
        # Collect offset-aware frame timestamps for video models.
        if self.image_frame_offset > 0 or self.frame_window_size > 1:
            first_image_index = index + self.image_frame_offset
            last_timestamp = self.dataset[first_image_index]['timestamp']
            frame_timestamps = [last_timestamp]
            frame_masks = [1]
            for fi in range(1, self.frame_window_size):
                future_idx = (
                    index + self.image_frame_offset +
                    fi * self.frame_sample_stride)
                if (future_idx < len(self.dataset)
                        and self.dataset[future_idx]['episode_index']
                        == data['episode_index'] and
                        self._get_dataset_index(future_idx) == dataset_idx):
                    last_timestamp = self.dataset[future_idx]['timestamp']
                    frame_timestamps.append(last_timestamp)
                    frame_masks.append(1)
                else:
                    frame_timestamps.append(last_timestamp)
                    frame_masks.append(0)
            data['frame_timestamps'] = frame_timestamps
            if self.frame_window_size > 1:
                data['frame_masks'] = np.array(frame_masks, dtype=np.float32)

        return self._transform_sample(
            data, index, dataset_idx, actions, action_masks,
            self._resolve_task_description(dataset_idx, data),
            dataset_statistics)

    def _getitem_subtask(self, index, dataset_statistics=None):
        """Sample a current segment, independent of metadata file format."""
        index = self._resolve_index(index)
        data = self.dataset[index]
        dataset_idx = self._get_dataset_index(index)
        episode = int(data['episode_index'])
        segments = self.subtasks_by_dataset[dataset_idx].get(episode)
        if segments is None:
            raise ValueError(
                f'Missing subtask annotations for episode '
                f'{episode} in {self.data_root_path[dataset_idx]}')
        frame = int(data['frame_index'])
        segment_index = bisect_right([segment.end for segment in segments],
                                     frame)
        if frame < 0 or segment_index >= len(segments):
            raise ValueError(f'Frame {frame} outside annotated episode '
                             f'{episode}')
        segment = segments[segment_index]
        remaining = segment.end - frame
        valid_length = min(self.action_window_size, remaining)
        offsets = np.arange(self.frame_window_size) * self.frame_sample_stride
        frame_masks = offsets < remaining
        offsets = np.minimum(offsets, remaining - 1)
        read_length = max(valid_length, int(offsets[-1]) + 1)
        rows = self.dataset[index:index + read_length]
        # Validate action AND image rows. Equal episode IDs in different
        # roots must not join, nor may missing/reordered frames shift labels.
        if (index + read_length >
                self.dataset_cumulative_sizes[dataset_idx + 1]
                or rows['episode_index'] != [episode] * read_length
                or rows['frame_index'] != list(
                    range(frame, frame + read_length))):
            raise ValueError(f'Non-contiguous subtask action rows for episode '
                             f'{episode}, frame {frame}')
        actions = self._stack_actions(rows[self.action_key][:valid_length])
        if self.use_delta:
            previous = data
            if frame > 0:
                previous = self.dataset[index - 1]
                if (index <= self.dataset_cumulative_sizes[dataset_idx]
                        or previous['episode_index'] != episode
                        or previous['frame_index'] != frame - 1):
                    raise ValueError('Non-contiguous subtask previous action '
                                     f'for episode {episode}, frame {frame}')
            # Never read a previous episode/root for frame zero.
            actions = actions - np.concatenate([
                self._stack_actions([previous[self.action_key]]), actions[:-1]
            ])
        actions = np.concatenate([
            actions,
            np.repeat(
                actions[-1:], self.action_window_size - valid_length, axis=0)
        ])
        action_masks = np.zeros(self.action_window_size, dtype=np.float32)
        action_masks[:valid_length] = 1
        if self.frame_window_size > 1:
            data['frame_timestamps'] = [
                rows['timestamp'][int(offset)] for offset in offsets
            ]
            data['frame_masks'] = frame_masks.astype(np.float32)
        data.update(
            full_task_description=self._resolve_task_description(
                dataset_idx, data),
            subtask=segment.name,
            subtask_index=segment_index,
            subtask_start_frame=segment.start,
            subtask_end_frame=segment.end)
        return self._transform_sample(data, index, dataset_idx, actions,
                                      action_masks, segment.name,
                                      dataset_statistics)

    def _transform_sample(self,
                          data,
                          index,
                          dataset_idx,
                          actions,
                          action_masks,
                          task_description,
                          dataset_statistics=None):
        """Finalize both instruction modes before prompt/token transforms."""
        data['info'] = self.info[dataset_idx]
        data['stats'] = ({} if dataset_statistics is None else
                         dataset_statistics[self.statistic_name])
        data['actions'] = self._stack_actions(actions)
        data['action_masks'] = np.array(action_masks, dtype=np.float32)
        if self.expose_index:
            data['index'] = np.array(index, dtype=np.int64)
        data['task_description'] = task_description
        data['data_root'] = self.data_root_path[dataset_idx]
        for transform in self.transforms:
            data = transform(data)

        return data

    def __len__(self):
        return self.effective_length

        # Additional initialization can be added here if needed.


@DATASETS.register_module()
class LiberoParquetEvalDataset:
    """Evaluation dataset pipeline for Libero using Parquet-style transforms.

    This composes Libero eval processing via a list of transforms similar to
    `ParquetDataset`.

    Args:
        norm_stats (str | Dict): Normalization stats dict or path to JSON.
        task_suite_name (str): Name of Libero task suite (for stats keying).
        tokenizer (Dict): Tokenizer config for `build_tokenizer_from_cfg`.
        transforms (List[Dict]): List of transform configs applied in order.
        num_padding_imgs (int): Number of zero image slots appended per step.
        img_buffer_len (int): Number of recent image frames kept for eval.
    """

    def __init__(self,
                 norm_stats: Any,
                 task_suite_name: str,
                 transforms: List[Dict],
                 norm_stats_key: str,
                 num_padding_imgs: int = 0,
                 img_buffer_len: int = 1,
                 extra_tensor_keys: Optional[List[str]] = None) -> None:

        # Build image/token transforms (parquet-style sequential list)
        self.transforms = [build_transform_from_cfg(t) for t in transforms]
        self.task_suite_name = task_suite_name
        self.norm_stats_key = norm_stats_key
        self.num_padding_imgs = num_padding_imgs
        assert img_buffer_len >= 1, 'img_buffer_len must be >= 1'
        self.img_buffer_len = img_buffer_len
        self.extra_tensor_keys = extra_tensor_keys or []
        self.img_buffer = None
        self.img_mask_buffer = None
        self.img_buffer_updates = 0
        if isinstance(norm_stats, str):
            with open(norm_stats, 'r', encoding='utf-8') as f:
                self.norm_stats = json.load(f)
        else:
            self.norm_stats = norm_stats

    def _reset_img_buffer(self) -> None:
        self.img_buffer = None
        self.img_mask_buffer = None
        self.img_buffer_updates = 0

    def _split_image_frames(self, pixel_values: torch.Tensor) -> List:
        if pixel_values.ndim == 4:
            if pixel_values.shape[0] == 3:
                return [
                    pixel_values[:, i:i + 1].detach().clone()
                    for i in range(pixel_values.shape[1])
                ]
            return [pixel_values.detach().clone()]
        if pixel_values.ndim == 3:
            return [pixel_values.detach().clone()]
        raise ValueError(f'Unsupported image shape: {pixel_values.shape}')

    def _update_img_buffer(self, pixel_values: torch.Tensor,
                           img_masks: List[bool]):
        if self.img_buffer is None:
            self.img_buffer = deque(maxlen=self.img_buffer_len)
            self.img_mask_buffer = deque(maxlen=self.img_buffer_len)

        frames = self._split_image_frames(pixel_values)
        for frame in frames:
            self.img_buffer.append(frame)
            self.img_mask_buffer.append(list(img_masks))

        buffered_frames = list(self.img_buffer)
        buffered_masks = list(self.img_mask_buffer)
        # Match DreamZero causal eval behavior: the first request in a new
        # episode uses a single frame to warm the cache. Later requests pad
        # short histories by repeating the earliest available frame.
        is_first_buffer_update = self.img_buffer_updates == 0
        self.img_buffer_updates += 1
        if (not is_first_buffer_update
                and len(buffered_frames) < self.img_buffer_len):
            pad_len = self.img_buffer_len - len(buffered_frames)
            buffered_frames = [buffered_frames[0]] * pad_len + buffered_frames
            buffered_masks = [buffered_masks[0]] * pad_len + buffered_masks

        if buffered_frames[0].ndim == 4 and buffered_frames[0].shape[0] == 3:
            pixel_values = torch.cat(buffered_frames, dim=1)
        else:
            pixel_values = torch.cat(buffered_frames, dim=0)

        img_masks = [
            mask for frame_masks in buffered_masks for mask in frame_masks
        ]
        return pixel_values, img_masks

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        # Compose transforms chain (parquet-style) starting from raw inputs
        data: Dict[str, Any] = dict(inputs)
        is_new_episode = bool(data.get('is_new_episode', False))
        if is_new_episode:
            self._reset_img_buffer()
        if self.norm_stats is not None:
            norm_stats = self.norm_stats[self.norm_stats_key]
        else:
            norm_stats = None
        data['norm_stats'] = norm_stats
        for t in self.transforms:
            data = t(data)
        replay_img = data.get('replay_img', None)

        assert 'lang_tokens' in data and 'lang_masks' in data, \
            'Prompt transform must provide lang_tokens and lang_masks'
        tokens = torch.tensor(data['lang_tokens'])
        token_mask = data['lang_masks'].tolist() if hasattr(
            data['lang_masks'], 'tolist') else list(data['lang_masks'])

        # Proprio
        img_masks = data.get('img_masks', None)
        pixel_values = data['pixel_values']
        if img_masks is None:
            # Fallback: all True masks based on pixel_values shape
            num_imgs = pixel_values.shape[0] // 3
            img_masks = [True] * num_imgs
        else:
            img_masks = list(img_masks)
        # Add padding images with zero values and False masks
        if self.num_padding_imgs > 0:
            padding_img = pixel_values.new_zeros(3, pixel_values.shape[-2],
                                                 pixel_values.shape[-1])
            padding_imgs = padding_img.repeat(self.num_padding_imgs, 1, 1)
            pixel_values = torch.cat([pixel_values, padding_imgs], dim=0)
            img_masks.extend([False] * self.num_padding_imgs)
        if self.img_buffer_len > 1:
            pixel_values, img_masks = self._update_img_buffer(
                pixel_values, img_masks)
        batch: Dict[str, Any] = dict(
            images=pixel_values.cuda().unsqueeze(0),
            img_masks=torch.tensor([img_masks]).cuda(),
            lang_tokens=tokens.unsqueeze(0).cuda(),
            lang_masks=torch.tensor(token_mask).unsqueeze(0).cuda(),
        )

        if 'states' in data:
            batch['states'] = torch.from_numpy(
                data['states']).bfloat16().cuda().unsqueeze(0)
        if 'embodiment_ids' in data:
            batch['embodiment_ids'] = torch.from_numpy(
                data['embodiment_ids']).int().cuda().unsqueeze(0)
        _add_tensor_fields(batch, data, self.extra_tensor_keys)

        if data.get('image_grid_thw', None) is not None:
            batch['image_grid_thw'] = data['image_grid_thw'].unsqueeze(0)

        batch['reset_history'] = is_new_episode

        return batch, replay_img


@DATASETS.register_module()
class PrivateInferenceDataset:
    """Dataset for evaluating Libero with a VLA processor.
    This dataset processes images and prompts for evaluation purposes.
    It resizes images, applies center cropping if specified, and builds
    prompts for the VLA model.

    Args:
        norm_stats (str or Dict): Normalization statistics, which can be a
            JSON string or a dictionary containing 'mean', 'std', 'q01',
            and 'q99' for each feature.
            If a string, it should be a JSON representation of the
            normalization statistics.
        task_suite_name (str): Name of the task suite for evaluation.
        img_keys (List[str]): List of keys to extract images from the input.
            Defaults to ['agentview_image']. Note that the first key
            is used as replay image.
        processor (ConfigDict): Configuration for the VLA processor.
        center_crop (bool): Whether to apply center cropping to images.
            Defaults to False.
        resize_size (int): Size to resize images to. Defaults to 224.
        max_length (int): Maximum length of the input tokens.
            Defaults to 180.
        use_quantiles (bool): Whether to use quantiles for normalization.
            Defaults to True.
        statistic_name (str): Key of ``norm_stats`` holding the statistics
            the model was trained with (the training ``statistic_name``).
            Defaults to 'private'.
        inject_model_path (bool): Whether to add model_path to transform
            configs that do not define it. Disable this for pipelines whose
            transforms use explicit component paths. Defaults to True.
    """

    def __init__(self,
                 norm_stats: str,
                 transforms: List[Dict],
                 model_path: str,
                 img_keys: List[str] = ['agentview_image'],
                 center_crop: bool = False,
                 resize_size: int = 224,
                 max_len: int = 180,
                 use_quantiles=True,
                 embodiment_id: int = None,
                 extra_tensor_keys: Optional[List[str]] = None,
                 statistic_name: str = 'private',
                 inject_model_path: bool = True) -> None:
        from fluxvla.engines import build_transform_from_cfg
        self.statistic_name = str(statistic_name)
        self.transforms = list()
        for transform in transforms:
            transform = dict(transform)
            if inject_model_path:
                transform.setdefault('model_path', model_path)
            self.transforms.append(build_transform_from_cfg(transform))
        if isinstance(norm_stats, str):
            with open(norm_stats, 'r', encoding='utf-8') as f:
                self.norm_stats = json.load(f)
        else:
            self.norm_stats = norm_stats
        self.img_keys = img_keys
        self.center_crop = center_crop
        self.resize_size = resize_size
        self.max_len = max_len
        self.use_quantiles = use_quantiles
        self.embodiment_id = embodiment_id
        self.extra_tensor_keys = extra_tensor_keys or []
        self.last_raw_state: Optional[np.ndarray] = None

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process the observation for evaluation."""
        self.last_raw_state = np.asarray(data['qpos'], dtype=np.float32).copy()
        imgs = list()
        for img_key in self.img_keys:
            if img_key not in data:
                raise KeyError(
                    'Image key {!r} not found in inputs!'.format(img_key))
            imgs.append(data[img_key].transpose(2, 0, 1))  # HWC to CHW
        inputs = dict(
            images=imgs,
            task_description=data.get('task_description',
                                      'No task description provided'),
            stats=self.norm_stats[self.statistic_name],
            states=data['qpos'])
        if self.embodiment_id is not None:
            inputs['embodiment_ids'] = np.array(
                self.embodiment_id, dtype=np.int32)
        for transform in self.transforms:
            inputs = transform(inputs)

        batch = dict(
            images=_batched_cuda_tensor(inputs['images']),
            img_masks=torch.tensor([[True for _ in range(len(self.img_keys))]
                                    ]).cuda(),  # noqa: E501
            lang_tokens=_batched_cuda_tensor(inputs['lang_tokens']),
            lang_masks=_batched_cuda_tensor(inputs['lang_masks']),
            states=_batched_cuda_tensor(inputs['states']).float())
        if 'embodiment_ids' in inputs:
            batch['embodiment_ids'] = _batched_cuda_tensor(
                inputs['embodiment_ids']).int()
        _add_tensor_fields(batch, inputs, self.extra_tensor_keys)
        if inputs.get('image_grid_thw', None) is not None:
            batch['image_grid_thw'] = _batched_cuda_tensor(
                inputs['image_grid_thw'])
        return batch

    def _normalize(self, normalized_states: np.ndarray, stats: Dict):
        assert 'min' in stats and stats['min'] is not None
        assert 'max' in stats and stats['max'] is not None
        state_high = np.array(stats['max'])
        state_low = np.array(stats['min'])
        mask = np.array(stats['mask'])
        states = np.where(
            mask,
            np.clip(
                2 * (normalized_states - state_low) /
                (state_high - state_low + 1e-8) - 1, -1, 1), normalized_states)
        return states

    def _normalize_quantile(self, normalized_states: np.ndarray, stats: Dict):
        assert 'q01' in stats and stats['q01'] is not None
        assert 'q99' in stats and stats['q99'] is not None  # noqa: E501
        state_high = np.array(stats['q99'])
        state_low = np.array(stats['q01'])
        if 'mask' in stats:
            mask = np.array(stats['mask'])
        else:
            mask = np.ones_like(state_high, dtype=bool)
        states = np.where(
            mask,
            np.clip(
                2 * (normalized_states - state_low) /
                (state_high - state_low + 1e-8) - 1, -1, 1), normalized_states)
        return states
