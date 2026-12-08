"""Shared LingBot Parquet input and raw-sample to model-input transforms.

Reading and sampling stay in the Parquet dataset/loader. These transforms do
not import the reference LingBot package or a LeRobot runtime reader.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torchvision.transforms.functional import pil_to_tensor
from torchvision.transforms.v2 import Resize

from fluxvla.datasets.utils.video_decode import (build_lerobot_video_path,
                                                 decode_video_frames)
from fluxvla.engines import TRANSFORMS

ROBOTWIN_CAMERA_KEYS = (
    'observation.images.cam_high',
    'observation.images.cam_left_wrist',
    'observation.images.cam_right_wrist',
)
_ARM_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
_EFFECTOR_INDICES = (6, 13)
_MAX_SEED = 2**63 - 1
_INDEX_MULTIPLIER = 1_000_003


def _as_uint8(image: torch.Tensor) -> torch.Tensor:
    image = torch.as_tensor(image)
    if image.is_floating_point():
        if image.numel() and float(image.max()) <= 2.0:
            image = image.mul(255).round()
        image = image.clamp(0, 255).to(torch.uint8)
    return image


def _bounds_99(value: torch.Tensor, stats: Mapping[str, Any]) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float32)
    low = torch.as_tensor(stats['q01'], dtype=torch.float32)
    high = torch.as_tensor(stats['q99'], dtype=torch.float32)
    if low.shape[-1] != value.shape[-1] or high.shape[-1] != value.shape[-1]:
        raise ValueError('LingBot normalization dimension mismatch: '
                         f'value={tuple(value.shape)}, '
                         f'q01={tuple(low.shape)}, q99={tuple(high.shape)}')
    return (value - low) / (high - low + 1.0e-6) * 2.0 - 1.0


def _load_norm_stats(path: str | Path) -> Mapping[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f'LingBot normalization statistics not found: {path}')
    payload = json.loads(path.read_text(encoding='utf-8'))
    stats = payload.get('norm_stats', payload)
    required = {
        'observation.state.arm.position',
        'observation.state.effector.position',
        'action.arm.position',
        'action.effector.position',
    }
    missing = sorted(required.difference(stats))
    if missing:
        raise ValueError(
            f'LingBot normalization statistics are missing keys: {missing}')
    return stats


def _sample_flow_by_index(
    sample_indices: torch.Tensor,
    action_shape: tuple[int, ...],
    *,
    seed: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate legacy LingBot flow targets independently for each sample.

    ``action_shape`` is ``(batch, horizon, width)``. CPU generators are used
    intentionally so the result is independent of CUDA RNG implementation and
    distributed rank. The beta sampler matches the official legacy formula.
    """
    if len(action_shape) != 3:
        raise ValueError(f'action_shape must be [B, H, D], got {action_shape}')
    indices = torch.as_tensor(sample_indices, dtype=torch.long).reshape(-1)
    if indices.numel() != action_shape[0]:
        raise ValueError(
            f'sample_indices length {indices.numel()} does not match '
            f'batch {action_shape[0]}')
    noises = []
    times = []
    for index in indices.tolist():
        generator = torch.Generator(device='cpu')
        generator.manual_seed(
            (int(seed) + int(index) * _INDEX_MULTIPLIER) % _MAX_SEED)
        noises.append(
            torch.randn(
                action_shape[1:], generator=generator, dtype=torch.float32))
        gamma1 = torch.rand((), generator=generator,
                            dtype=torch.float32).pow(1.0 / 1.5)
        gamma2 = torch.rand((), generator=generator,
                            dtype=torch.float32).pow(1.0 / 1.0)
        times.append((gamma1 / (gamma1 + gamma2)) * 0.999 + 0.001)
    noise = torch.stack(noises).to(device=device, dtype=dtype)
    time = torch.stack(times).to(device=device, dtype=dtype)
    return noise, time


@TRANSFORMS.register_module()
class LingBotParquetInputs:
    """Turn a ``ParquetDataset`` row into a LingBot raw sample.

    The base dataset supplies the action window, row identity and timestamps;
    this transform adds the LingBot raw keys and camera stacks. Video features
    are decoded online. Embedded RGB image features are materialized only for
    the requested current/future rows. The future frame uses the stored
    timestamp of the row clamped at the episode end, so the optional frame
    window's ``frame_masks`` only flag whether that tail row is padded.

    Transforms that need neighbour rows or reader metadata opt into the
    ``bind_dataset`` hook. It receives the owning ``ParquetDataset`` so the
    future frame can be clamped and image-backed future rows can be read
    without a second dataset wrapper.
    """

    def __init__(
        self,
        *,
        video_backend: str = 'torchcodec',
        resize_dtype: str = 'float32',
        action_horizon: int = 50,
        image_size: int = 256,
        use_future_images: bool = True,
    ) -> None:
        if video_backend not in ('pyav', 'torchcodec', 'video_reader'):
            raise ValueError(
                f'Unsupported explicit video backend: {video_backend!r}')
        if resize_dtype not in ('uint8', 'float32'):
            raise ValueError('resize_dtype must be uint8 or float32')
        if action_horizon < 1 or image_size < 1:
            raise ValueError('action_horizon and image_size must be positive')
        self.video_backend = video_backend
        self.resize_dtype = resize_dtype
        self.action_horizon = int(action_horizon)
        self.image_size = int(image_size)
        self.use_future_images = bool(use_future_images)
        self.resize = Resize((self.image_size, self.image_size))
        self.reader = None
        self._timing = None

    def bind_dataset(self, dataset) -> None:
        """Receive the owning reader for neighbour rows and metadata."""
        self.reader = dataset
        self._timing = None

    def _episode_timing(self):
        """Cache per-row timestamps and episode ends for clamp semantics."""
        if self.reader is None:
            raise RuntimeError(
                'LingBotParquetInputs needs bind_dataset(reader) before use')
        if self._timing is None:
            # LeRobot rounds delta timestamps to row offsets, clamps indices at
            # episode boundaries, then reads the stored timestamps. Do not
            # replace this with current_ts + offset: irregular timestamps can
            # differ.
            episode_ends = {}
            previous = None
            timing = self.reader.dataset.select_columns(
                ['episode_index', 'timestamp']).to_dict()
            for index, episode in enumerate(timing['episode_index']):
                episode = int(episode)
                if episode != previous and episode in episode_ends:
                    raise ValueError('Episode rows must be contiguous: '
                                     f'episode={episode}')
                previous = episode
                episode_ends[episode] = index
            timestamps = torch.tensor(timing['timestamp'], dtype=torch.float32)
            self._timing = (timestamps, episode_ends)
        return self._timing

    def _future_row(self, data) -> tuple[int, float]:
        timestamps, episode_ends = self._episode_timing()
        index = int(data['index'])
        episode = int(data['episode_index'])
        if episode not in episode_ends:
            raise ValueError(f'Unknown LingBot episode: {episode}')
        future_index = min(index + self.action_horizon - 1,
                           episode_ends[episode])
        return future_index, float(timestamps[future_index])

    @staticmethod
    def _camera_storage(info: Mapping[str, Any]) -> dict[str, str]:
        features = info.get('features', {})
        return {
            key: str(features.get(key, {}).get('dtype', 'video'))
            for key in ROBOTWIN_CAMERA_KEYS
        }

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        info = data['info']
        version = str(info.get('codebase_version', ''))
        if not version.startswith(('v2.', 'v3.')):
            raise ValueError(
                f'Unsupported LeRobot codebase_version: {version!r}')
        index = int(data['index'])
        episode = int(data['episode_index'])
        raw = dict(data)
        raw['action'] = data['actions']
        raw['action_is_pad'] = ~torch.as_tensor(
            data['action_masks'], dtype=torch.bool)
        raw['task'] = data['task_description']
        reader = self.reader
        if reader is None:
            raise RuntimeError(
                'LingBotParquetInputs needs bind_dataset(reader) before use')
        episode_meta = reader.get_episode_metadata(
            reader._get_dataset_index(index), episode)
        camera_storage = self._camera_storage(info)
        for camera, storage in camera_storage.items():
            if storage not in ('video', 'image'):
                raise ValueError(
                    f'Unsupported camera storage: {camera}={storage!r}')
        # Match the float32 stored-timestamp table used for the future row so
        # a clamped episode tail dedupes to a single decode query.
        timestamps = [
            float(torch.as_tensor(data['timestamp'], dtype=torch.float32))
        ]
        future = None
        if self.use_future_images:
            future_index, future_timestamp = self._future_row(data)
            timestamps.append(future_timestamp)
            if 'image' in camera_storage.values():
                future = data if future_index == index else (
                    reader.dataset[future_index])
        unique = sorted(set(timestamps))
        for camera in ROBOTWIN_CAMERA_KEYS:
            if camera_storage[camera] == 'image':
                # HF Image features decode embedded bytes lazily into PIL;
                # only the requested current/future rows are materialized.
                current = pil_to_tensor(data[camera].convert('RGB'))
                frames = [current]
                if future is not None:
                    frames.append(
                        current if future is data else pil_to_tensor(
                            future[camera].convert('RGB')))
            else:
                offset_key = f'videos/{camera}/from_timestamp'
                if version.startswith(
                        'v3.') and offset_key not in episode_meta:
                    raise ValueError('Missing episode video offset: '
                                     f'{offset_key}, episode={episode}')
                path = build_lerobot_video_path(data['data_root'], info,
                                                episode_meta, episode, camera)
                offset = float(episode_meta.get(offset_key, 0.0))
                decoded = decode_video_frames(
                    path, [ts + offset for ts in unique],
                    1e-4,
                    backend=self.video_backend)
                frames = [decoded[unique.index(ts)] for ts in timestamps]
            frames = torch.stack(frames)
            if self.resize_dtype == 'float32':
                frames = frames.float().div(255)
            raw[camera] = self.resize(frames)
        return raw


@TRANSFORMS.register_module()
class LingBotSampleTransform:
    """Convert a raw sample (including its ``index``) into model tensors.

    Camera tensors must already have the desired spatial resize. Keeping this
    before uint8 conversion preserves the official resize/rounding boundary.
    Optional index-keyed flow is a parity contract, not general augmentation.
    """

    def __init__(
        self,
        norm_stats_path: str,
        tokenizer_path: str,
        *,
        action_horizon: int = 50,
        tokenizer_max_length: int = 72,
        return_teacher_images: bool = False,
        model_dtype: torch.dtype = torch.bfloat16,
        processor=None,
        flow_rng_seed: int | None = None,
    ) -> None:
        if action_horizon <= 0:
            raise ValueError('LingBot action horizon must be positive')
        self.action_horizon = int(action_horizon)
        self.tokenizer_max_length = int(tokenizer_max_length)
        self.return_teacher_images = bool(return_teacher_images)
        if isinstance(model_dtype, str):
            model_dtype = getattr(torch, model_dtype, None)
        if model_dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(
                f'Unsupported LingBot model input dtype: {model_dtype}')
        self.model_dtype = model_dtype
        self.flow_rng_seed = None if flow_rng_seed is None else int(
            flow_rng_seed)
        self.norm_stats = _load_norm_stats(norm_stats_path)
        if processor is None:
            if not tokenizer_path or not Path(
                    tokenizer_path).expanduser().is_dir():
                raise FileNotFoundError(
                    'LingBot tokenizer directory not found: '
                    f'{tokenizer_path!r}')
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                str(Path(tokenizer_path).expanduser()),
                padding_side='right',
                trust_remote_code=True,
                local_files_only=True,
            )
        self.processor = processor

    @staticmethod
    def _split_robot_features(
            value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.shape[-1] != 14:
            raise ValueError(
                f'RoboTwin state/action must be 14D, got {tuple(value.shape)}')
        return value[..., list(_ARM_INDICES)], value[...,
                                                     list(_EFFECTOR_INDICES)]

    def _pack_robot(self, raw: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        raw_state = torch.as_tensor(
            raw['observation.state'], dtype=torch.float32)
        raw_actions = torch.as_tensor(raw['action'], dtype=torch.float32)
        if (raw_actions.ndim != 2
                or raw_actions.shape[0] != self.action_horizon):
            raise ValueError('LingBot action chunk mismatch: '
                             f'expected [{self.action_horizon}, 14], '
                             f'got {tuple(raw_actions.shape)}')
        state_arm, state_effector = self._split_robot_features(raw_state)
        action_arm, action_effector = self._split_robot_features(raw_actions)
        state_arm = _bounds_99(
            state_arm, self.norm_stats['observation.state.arm.position'])
        state_effector = _bounds_99(
            state_effector,
            self.norm_stats['observation.state.effector.position'])
        action_arm = _bounds_99(action_arm,
                                self.norm_stats['action.arm.position'])
        action_effector = _bounds_99(
            action_effector, self.norm_stats['action.effector.position'])

        state = torch.zeros(55, dtype=torch.float32)
        actions = torch.zeros((self.action_horizon, 55), dtype=torch.float32)
        state[:12] = state_arm
        state[28:30] = state_effector
        actions[:, :12] = action_arm
        actions[:, 28:30] = action_effector
        state_joint_mask = torch.zeros(55, dtype=torch.bool)
        action_joint_mask = torch.zeros(55, dtype=torch.bool)
        state_joint_mask[:12] = True
        state_joint_mask[28:30] = True
        action_joint_mask[:12] = True
        action_joint_mask[28:30] = True
        joint_mask = action_joint_mask.unsqueeze(0).expand(
            self.action_horizon, -1).clone()
        action_is_pad = torch.as_tensor(
            raw.get('action_is_pad', torch.zeros(self.action_horizon)),
            dtype=torch.bool,
        )
        return {
            'state': state,
            'actions': actions,
            'state_joint_mask': state_joint_mask,
            'action_joint_mask': action_joint_mask,
            'joint_mask': joint_mask,
            'action_is_pad': action_is_pad,
        }

    def _process_images(self, raw: Mapping[str,
                                           Any]) -> dict[str, torch.Tensor]:
        current_images = []
        future_images = []
        for camera in ROBOTWIN_CAMERA_KEYS:
            frames = torch.as_tensor(raw[camera])
            if frames.ndim == 3:
                current = frames
                future = frames
            elif frames.ndim == 4:
                current = frames[0]
                future = frames[-1]
            else:
                raise ValueError(f'Unexpected LingBot camera tensor {camera}: '
                                 f'{tuple(frames.shape)}')
            current_images.append(_as_uint8(current))
            future_images.append(_as_uint8(future))

        patches = []
        grids = []
        for image in current_images:
            processed = self.processor.image_processor(image)
            pixel_values = torch.as_tensor(processed['pixel_values'])
            grid = torch.as_tensor(
                processed['image_grid_thw'], dtype=torch.long).reshape(-1, 3)
            if grid.shape[0] != 1 or pixel_values.shape[0] != int(grid.prod()):
                raise ValueError('LingBot Qwen3-VL image patch/grid mismatch: '
                                 f'patches={tuple(pixel_values.shape)}, '
                                 f'grid={grid.tolist()}')
            patches.append(pixel_values)
            grids.append(grid[0])
        if len({tuple(value.shape) for value in patches}) != 1:
            raise ValueError(
                'LingBot cameras must produce equal Qwen3-VL patch shapes')
        result = {
            'images': torch.stack(patches),
            'image_grid_thw': torch.stack(grids),
            'img_masks': torch.ones(len(patches), dtype=torch.bool),
        }
        if self.return_teacher_images:
            result['pil_images'] = torch.stack(current_images)
            result['future_pil_images'] = torch.stack(future_images)
        return result

    def _tokenize(self, task: str) -> dict[str, torch.Tensor]:
        tokenizer = self.processor.tokenizer
        prompt = tokenizer.apply_chat_template(
            [{
                'role': 'user',
                'content': str(task)
            }],
            tokenize=False,
            add_generation_prompt=False,
        )
        tokenized = tokenizer(
            [prompt],
            padding='max_length',
            padding_side='right',
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_tensors='pt',
        )
        return {
            'lang_tokens': tokenized['input_ids'][0].long(),
            'lang_masks': tokenized['attention_mask'][0].bool(),
        }

    def __call__(self, raw: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        sample = self._pack_robot(raw)
        sample.update(self._process_images(raw))
        sample.update(self._tokenize(raw['task']))
        for key in ('state', 'actions', 'images'):
            sample[key] = sample[key].to(dtype=self.model_dtype)
        sample['sample_index'] = torch.as_tensor(
            raw['index'], dtype=torch.long)
        if self.flow_rng_seed is not None:
            noise, time = _sample_flow_by_index(
                sample['sample_index'].reshape(1),
                (1, *sample['actions'].shape),
                seed=self.flow_rng_seed,
                dtype=sample['actions'].dtype,
            )
            sample['noise'] = noise[0]
            sample['time'] = time[0]
        return sample


__all__ = [
    'LingBotParquetInputs', 'LingBotSampleTransform', 'ROBOTWIN_CAMERA_KEYS'
]
