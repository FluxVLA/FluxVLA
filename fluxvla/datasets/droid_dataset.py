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
"""Read frozen DROID sample windows for training robot policies."""
import hashlib
import json
import os
import random
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from fluxvla.datasets.parquet_dataset import ParquetDataset
from fluxvla.engines import DATASETS, build_transform_from_cfg

_EPISODE_CORE_COLUMNS = ('episode_index', 'dataset_from_index',
                         'dataset_to_index', 'data/chunk_index',
                         'data/file_index')


def _load_episode_columns(paths: Sequence[Path]) -> Dict[str, np.ndarray]:
    """Read verified episode metadata, skipping per-episode stats.

    Returns one array per column, ordered by ``episode_index``.
    """
    names = pq.read_schema(paths[0]).names
    missing = [name for name in _EPISODE_CORE_COLUMNS if name not in names]
    if missing:
        raise KeyError(f'Episodes metadata lacks columns: {missing}')
    columns = [
        name for name in names
        if name in _EPISODE_CORE_COLUMNS or name == 'length' or (
            name.startswith('videos/') and name.rsplit('/', 1)[-1] in
            ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp'))
    ]
    parts = {name: [] for name in columns}
    for path in paths:
        table = pq.read_table(path, columns=columns)
        for name in columns:
            parts[name].append(table.column(name).to_numpy())
    result = {name: np.concatenate(values) for name, values in parts.items()}
    order = np.argsort(result['episode_index'], kind='stable')
    result = {name: values[order] for name, values in result.items()}
    if np.any(np.diff(result['episode_index']) <= 0):
        raise ValueError('Duplicate episode_index in episodes metadata')
    return result


EXTERIOR = ('observation.images.exterior_1_left',
            'observation.images.exterior_2_left')
WRIST = 'observation.images.wrist_left'
LANGUAGE = ('language_instruction', 'language_instruction_2',
            'language_instruction_3')
STATE = ('observation.state.joint_position',
         'observation.state.gripper_position')
ACTION = ('action.joint_position', 'action.gripper_position')
COLUMNS = ('index', 'episode_index', 'frame_index', 'timestamp', 'task_index',
           *STATE, *ACTION, *LANGUAGE)


def checked_bytes(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return data


class _DroidRows:
    """Two-row-group cache per worker, opened lazily from source shards."""

    columns = COLUMNS

    def __init__(self, root, episodes, info):
        self.groups = []
        layout = info['data_path']
        files = sorted(
            set(
                zip(episodes['data/chunk_index'],
                    episodes['data/file_index'])))
        for chunk, file_index in files:
            path = root / layout.format(
                chunk_index=chunk, file_index=file_index)
            with pq.ParquetFile(path) as parquet:
                missing = set(self.columns) - set(parquet.schema_arrow.names)
                if missing:
                    raise ValueError(
                        f'DROID shard lacks columns: {sorted(missing)}')
                index_column = parquet.schema.names.index('index')
                for group in range(parquet.num_row_groups):
                    metadata = parquet.metadata.row_group(group)
                    index = metadata.column(index_column).statistics
                    if (not index or not index.has_min_max
                            or index.max - index.min + 1 != metadata.num_rows):
                        raise ValueError(f'Invalid index bounds: {path}')
                    self.groups.append((index.min, index.max + 1, path, group))
        self.groups.sort()
        self.ends = [group[1] for group in self.groups]
        if (not self.groups or self.groups[0][0] != 0
                or self.ends[-1] != info['total_frames']
                or any(left[1] != right[0]
                       for left, right in zip(self.groups, self.groups[1:]))):
            raise ValueError('Droid row groups are not contiguous')
        self.pid = None
        self.cache = OrderedDict()

    def read(self, start, stop):
        if self.pid != os.getpid():
            self.cache = OrderedDict()
            self.pid = os.getpid()
        values = []
        while start < stop:
            index = bisect_right(self.ends, start)
            first, end, path, group = self.groups[index]
            table = self.cache.pop(index, None)
            if table is None:
                with pq.ParquetFile(path) as parquet:
                    table = parquet.read_row_group(
                        group, columns=self.columns, use_threads=False)
                if table.nbytes > 128 * 1024**2 or len(table) != end - first:
                    raise ValueError(
                        f'Unexpected Droid row group size: {path}')
                if len(self.cache) >= 2:
                    self.cache.popitem(last=False)
            self.cache[index] = table
            limit = min(end, stop)
            values.extend(
                table.slice(start - first, limit - start).to_pylist())
            start = limit
        return values

    def __getitem__(self, index):
        row, = self.read(index, index + 1)
        if row['index'] != index or abs(row['timestamp'] -
                                        row['frame_index'] / 15) > 2e-4:
            raise ValueError(f'Invalid Droid frame/time at global row {index}')
        if any(not isinstance(row[key], str) for key in LANGUAGE):
            raise ValueError(
                f'Expected three instruction strings at row {index}')
        return {**row, 'observation.state': _pack(row, STATE)}


def _pack(row, fields):
    joints, gripper = (row[key] for key in fields)
    value = np.asarray([*joints, gripper], dtype=np.float32)
    if value.shape != (
            8, ) or not np.isfinite(value).all() or not 0 <= value[7] <= 1:
        raise ValueError(f"Invalid native DROID vector at row {row['index']}")
    return value


@DATASETS.register_module()
class DroidParquetDataset(ParquetDataset):
    """Read DROID action windows from frozen sample starts.

    Unlike ParquetDatasetV3, this dataset uses manifest-defined sample
    indices, reads Parquet row groups on demand, and assembles actions
    from multiple columns. It also supplies episode-level video metadata
    for shared LeRobot v3 videos.

    Reuse ParquetDataset's sample transformation and action stacking
    without its default loading and resampling logic.
    """

    rows_class = _DroidRows
    pack_action = staticmethod(lambda row: _pack(row, ACTION))

    def __init__(self,
                 manifest_path,
                 manifest_sha256,
                 split,
                 transforms,
                 statistic_name='robolab_droid',
                 selection_seed=42,
                 data_root=None,
                 action_window_size=32,
                 require_full_window=False):
        if not isinstance(require_full_window, bool):
            raise TypeError('require_full_window must be a boolean')
        # Initialize only the dataset base. The manifest supplies the rows
        # and fixed start indices instead of ParquetDataset's default loader.
        Dataset.__init__(self)
        if (isinstance(action_window_size, bool)
                or not isinstance(action_window_size, (int, np.integer))):
            raise TypeError('action_window_size must be a positive integer')
        if action_window_size <= 0:
            raise ValueError('action_window_size must be a positive integer')
        action_window_size = int(action_window_size)
        if split not in ('train', 'val'):
            raise ValueError(f'Invalid frozen split: {split}')
        if not manifest_path or not manifest_sha256:
            raise ValueError('Set the Droid training manifest and its SHA-256')
        manifest_path = Path(manifest_path).resolve(strict=True)
        manifest = json.loads(checked_bytes(manifest_path, manifest_sha256))
        if (manifest['horizon'], manifest['window_start_idx'],
                manifest['terminal_repeat_and_supervise']) != (
                    action_window_size, 0, not require_full_window):
            raise ValueError(
                f'Expected a supervised H{action_window_size} manifest')
        # Legacy keys refer to the original root, even after it is moved.
        original_root = Path(
            os.path.abspath(manifest_path.parent /
                            Path(manifest['data_root']).expanduser()))
        root = (original_root if data_root is None else
                Path(data_root).expanduser()).resolve(strict=True)
        input_hashes = manifest['inputs_sha256']
        relative_keys = 'meta/info.json' in input_hashes
        legacy_root = original_root
        if (not relative_keys
                and str(original_root / 'meta/info.json') not in input_hashes):
            legacy_root = original_root.resolve()

        def check_input(path, required=True):
            relative = path.relative_to(root)
            key = (
                relative.as_posix() if relative_keys else str(legacy_root /
                                                              relative))
            if key in input_hashes:
                return checked_bytes(path, input_hashes[key])
            if required:
                raise ValueError(
                    f'Missing SHA-256 in DROID manifest for {relative}')
            return None

        info = json.loads(check_input(root / 'meta/info.json'))
        if info['codebase_version'] != 'v3.0' or info['fps'] != 15:
            raise ValueError('Expected 15 Hz v3.0 DROID metadata')
        meta = root / 'meta'
        episode_paths = sorted((meta / 'episodes').rglob('*.parquet'))
        if not episode_paths:
            raise FileNotFoundError(
                f'v3 episodes metadata not found under {meta}')
        for path in episode_paths:
            check_input(path)
        episode_columns = _load_episode_columns(episode_paths)

        tasks_path = meta / 'tasks.parquet'
        if not tasks_path.exists():
            tasks_path = meta / 'tasks.jsonl'
            if not tasks_path.exists():
                raise FileNotFoundError(
                    f'Tasks metadata not found under {meta}')
        check_input(tasks_path, required=relative_keys)

        start_key = f'starts/{split}.npy'
        starts_path = manifest_path.parent / start_key
        checked_bytes(starts_path, manifest['outputs_sha256'][start_key])
        starts = np.load(starts_path, mmap_mode='r', allow_pickle=False)
        if starts.dtype != np.uint32 or starts.shape != (
                manifest['counts'][split]['starts'], ):
            raise ValueError('Invalid Droid frozen starts vector')
        self.info = [info]
        self.stats = []
        self.data_root_path = [str(root)]
        self.transforms = [
            build_transform_from_cfg(transform) for transform in transforms
        ]
        self.rows = self.rows_class(root, episode_columns, info)
        self.sample_indices = starts
        self.sample_indices_sha256 = manifest['outputs_sha256'][start_key]
        self.effective_length = len(starts)
        self.action_window_size = action_window_size
        self.statistic_name = statistic_name
        self.action_dtype = np.float32
        self.expose_index = False
        self.window_start_idx = 0
        self.require_full_window = require_full_window
        self.supervise_terminal_padding = not require_full_window
        self.selection_seed = int(selection_seed)
        self._sample_epoch = 0
        self._episode_columns = episode_columns

    def set_sample_epoch(self, epoch: int) -> None:
        """Set the epoch used by episode-level video/task choices."""
        self._sample_epoch = int(epoch)

    def _episode_row(self, episode_index: int) -> int:
        episode_ids = self._episode_columns['episode_index']
        row = int(np.searchsorted(episode_ids, episode_index))
        if row >= len(episode_ids) or episode_ids[row] != episode_index:
            raise KeyError(f'Unknown episode {episode_index}')
        return row

    def _episode_meta(self, row: int) -> Dict[str, Any]:
        return {
            name: values[row].item()
            for name, values in self._episode_columns.items()
        }

    def _episode_choices(self, episode_index: int, data: Dict) -> Dict:
        digest = hashlib.sha256(f'{self.selection_seed}\0'
                                f'{self._sample_epoch}\0'
                                f'{episode_index}'.encode()).digest()
        choice = int.from_bytes(digest[:8], 'big')
        camera = EXTERIOR[choice % len(EXTERIOR)]
        instruction = LANGUAGE[(choice // len(EXTERIOR)) % len(LANGUAGE)]
        return dict(
            lerobot_video_keys=[camera, WRIST],
            task_description=data[instruction],
            task_key=instruction)

    def __getitem__(self, index: int, dataset_statistics) -> Dict:
        if not 0 <= index < self.effective_length:
            raise IndexError(index)
        if (dataset_statistics is None
                or self.statistic_name not in dataset_statistics):
            raise ValueError(
                'Set dataset_statistics in the outer dataset configuration '
                f'with the inline statistics for {self.statistic_name!r}')
        global_index = int(self.sample_indices[index])
        data = self.rows[global_index]
        if int(data['index']) != global_index:
            raise ValueError('Sample row does not match its global index')
        episode_index = int(data['episode_index'])
        row = self._episode_row(episode_index)
        end = int(self._episode_columns['dataset_to_index'][row])
        first = global_index + self.window_start_idx
        stop = min(first + self.action_window_size, end)
        if first >= stop:
            raise ValueError('Sample start has no action in its episode')
        if (self.require_full_window
                and stop - first != self.action_window_size):
            raise ValueError(
                'DROID requires a complete action window in one episode')
        rows = self.rows.read(first, stop)
        if [item['index'] for item in rows] != list(range(first, stop)):
            raise ValueError('Non-contiguous DROID action window')
        if any(item['episode_index'] != episode_index for item in rows):
            raise ValueError('Action window crosses an episode boundary')
        actions = [self.pack_action(item) for item in rows]
        valid = len(actions)
        padding = self.action_window_size - valid
        actions.extend([actions[-1]] * padding)
        pad_mask = 1 if self.supervise_terminal_padding else 0
        data.update(self._episode_choices(episode_index, data))
        data['lerobot_episode_meta'] = self._episode_meta(row)
        return self._transform_sample(data, global_index, 0, actions,
                                      [1] * valid + [pad_mask] * padding,
                                      data['task_description'],
                                      dataset_statistics)


DROID_EEF_FRAME = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
POSE_STATE = ('observation.state.cartesian_position',
              'observation.state.gripper_position',
              'observation.state.joint_position')
POSE_ACTION = ('action.cartesian_position', 'action.gripper_position',
               'action.joint_position')


def pack_droid_pose(row, fields):
    pose, gripper, joint = (np.asarray(row[key]) for key in fields)
    if (pose.shape != (6, ) or joint.shape != (7, )
            or gripper.shape not in ((), (1, )) or any(
                value.dtype.kind not in 'fiu' or not np.isfinite(value).all()
                for value in (pose, gripper, joint))):
        raise ValueError(
            'Expected finite DROID pose, gripper and seven joints')
    if not 0 <= float(gripper.reshape(-1)[0]) <= 1:
        raise ValueError('DROID gripper must be in [0, 1]')
    rotation = Rotation.from_euler('xyz',
                                   pose[3:]).as_matrix() @ DROID_EEF_FRAME
    return np.concatenate((pose[:3], rotation[:2].reshape(6),
                           gripper.reshape(1), joint)).astype(np.float32)


class _DroidPoseRows(_DroidRows):
    columns = tuple(dict.fromkeys((*COLUMNS, *POSE_STATE, *POSE_ACTION)))

    def __getitem__(self, index):
        row, = self.read(index, index + 1)
        if row['index'] != index or abs(row['timestamp'] -
                                        row['frame_index'] / 15) > 2e-4:
            raise ValueError(f'Invalid DROID frame/time at global row {index}')
        return dict(row,
                    **{'observation.state': pack_droid_pose(row, POSE_STATE)})


@DATASETS.register_module()
class DroidPoseParquetDataset(DroidParquetDataset):
    """Fixed-camera DROID pose windows, with no terminal padding."""
    rows_class = _DroidPoseRows
    pack_action = staticmethod(lambda row: pack_droid_pose(row, POSE_ACTION))

    def __init__(self, **kwargs):
        super().__init__(
            **kwargs, action_window_size=40, require_full_window=True)
        self.manifest_sha256 = kwargs['manifest_sha256']
        starts = self.sample_indices
        if len(starts) and np.any(starts[1:] <= starts[:-1]):
            raise ValueError('DROID H40 starts must be strictly increasing')
        meta = self._episode_columns
        first, end = meta['dataset_from_index'], meta['dataset_to_index']
        if np.any(first[1:] < end[:-1]):
            raise ValueError(
                'DROID episode ranges must be ordered and disjoint')
        # Check every selected start, without materializing action windows.
        stop = np.maximum(first, end - 39)
        count = (np.searchsorted(starts, stop) -
                 np.searchsorted(starts, first)).sum()
        if count != len(starts):
            raise ValueError('DROID index contains incomplete H40 windows')

    def _episode_choices(self, episode_index, data):
        if any(not isinstance(data[key], str) for key in LANGUAGE):
            raise ValueError('Expected three instruction strings')
        variants = list(
            dict.fromkeys(data[key].strip() for key in LANGUAGE
                          if data[key].strip()))
        return dict(
            lerobot_video_keys=[EXTERIOR[0], WRIST],
            task_description=random.choice(variants) if variants else '',
            task_key='language_instruction')
