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

import os
import random
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import av
import numpy as np
import torch
from PIL import Image

from fluxvla.datasets.utils.mcap_io import read_camera_frames
from fluxvla.datasets.utils.video_decode import (build_lerobot_video_path,
                                                 decode_video_frames)
from fluxvla.engines import TRANSFORMS
from fluxvla.engines.utils.eval_utils import crop_and_resize
from .transform_images import (_resize_hwc_lanczos3_numpy,
                               _resize_hwc_lanczos3_tensorflow)
from .utils import pad_to_dim, parse_image


@TRANSFORMS.register_module()
class ProcessLiberoInputs():
    """Process inputs for Libero dataset.
    This transform processes the inputs from the Libero
    dataset to match the expected format for the model.
    It pads the state and action dimensions to the specified
    action dimension and parses the images from the input data.
    The processed inputs are returned in a dictionary format
    that includes the state, images, image masks, and
    actions (if available). The prompt is also included
    if it exists in the input data.

    Args:
        action_dim (int): The dimension to which the state and
            actions will be padded.
        model_type (str): The type of model being used, which
            may affect how images are masked.
    """

    def __init__(self, action_dim: int, model_type: str):
        self.action_dim = action_dim
        self.model_type = model_type

    def __call__(self, data):
        state = pad_to_dim(data['state'], self.action_dim)
        # TODO: Change to opencv
        base_image = parse_image(data['image'])
        wrist_image = parse_image(data['wrist_image'])

        # Create inputs dict. Do not change the keys
        # in the dict below.
        inputs = {
            'states': state,
            'images': [base_image, wrist_image],
            'img_masks': torch.tensor(([True, True]))
        }
        if 'actions' in data:
            # We are padding to the model action dim.
            # For pi0-FAST, this is a no-op (since action_dim = 7).
            actions = pad_to_dim(data['actions'], self.action_dim)
            inputs['actions'] = actions

        # Pass the prompt (aka language instruction)
        # to the model.
        # Keep this for your own dataset (but modify
        # the key if the instruction is not
        # stored in "prompt"; the output dict always
        # needs to have the key "prompt").
        if 'prompt' in data:
            inputs['prompt'] = data['prompt']

        return inputs


@TRANSFORMS.register_module()
class ProcessParquetInputs():
    """Process inputs for Parquet dataset.
    This transform processes the inputs from the Parquet
    dataset to match the expected format for the model.
    It pads the state and action dimensions to the specified
    action dimension and parses the images from the input data.
    The processed inputs are returned in a dictionary format
    that includes the state, images, image masks, and
    actions (if available). The prompt is also included
    if it exists in the input data.

    Args:
        parquet_keys (List[str]): List of keys to extract
            from the parquet data.
        video_keys (List[str]): List of keys corresponding
            to video data.
        data_root (str): Root directory for the video files.
        name_mappings (Dict, optional): Optional dictionary
            to map original keys to new keys.
            Defaults to None.
        video_backend (str, optional): Video decoding backend. One of
            ``'torchcodec'``, ``'pyav'`` or ``'video_reader'``. When ``None``
            (default), the ``'pyav'`` torchvision path is used. Explicitly
            selecting ``'torchcodec'`` is strict and raises instead of falling
            back. The TorchCodec path decodes by frame index
            (``round(ts * average_fps)``).

    Samples that carry ``lerobot_episode_meta`` (LeRobot v3 location columns)
    resolve chunk/file videos and add the episode's ``from_timestamp``;
    ``lerobot_video_keys`` overrides ``video_keys`` for that sample.
    """

    def __init__(self,
                 parquet_keys: List[str],
                 video_keys: List[str],
                 name_mappings: Dict = None,
                 embodiment_id: int = None,
                 embodiment_dim: int = None,
                 num_padding_imgs: int = 0,
                 dataset_name: str = None,
                 video_backend: str = None):
        self.parquet_keys = parquet_keys
        self.video_keys = video_keys
        self.name_mappings = name_mappings
        self.embodiment_id = embodiment_id
        self.embodiment_dim = embodiment_dim
        self.num_padding_imgs = num_padding_imgs
        self.dataset_name = dataset_name
        self.video_backend = video_backend

    def __call__(self, data):
        assert 'info' in data, "Input data must contain 'info' key"
        info = data['info']
        inputs = dict()
        # Check if the video path is provided in the info
        assert 'video_path' in info, "Input data must contain 'video_path' key"
        video_root_path = info['video_path']
        for key in self.parquet_keys:
            try:
                value = data[key]
            except KeyError as exc:
                raise KeyError(f'Missing input data key: {key}') from exc
            mapped_names = None
            if self.name_mappings is not None:
                mapped_names = self.name_mappings.get(key)
            if mapped_names is not None:
                if isinstance(mapped_names, str):
                    if isinstance(value, list) or isinstance(value, float):
                        inputs[mapped_names] = np.array(value)
                    else:
                        inputs[mapped_names] = value
                else:
                    for mapped_key in mapped_names:
                        if isinstance(value, list) or isinstance(value, float):
                            inputs[mapped_key] = np.array(value)
                        else:
                            inputs[mapped_key] = value
            else:
                if isinstance(value, list) or isinstance(value, float):
                    inputs[key] = np.array(value)
                else:
                    inputs[key] = value
        images = list()
        img_masks = list()
        timestamps = data.get('frame_timestamps', [data['timestamp']])
        # LeRobot v3 episodes share chunk/file videos; datasets that attach
        # their episode location also choose the decoded keys per sample.
        episode_meta = data.get('lerobot_episode_meta')
        video_keys = data.get('lerobot_video_keys', self.video_keys)
        for video_key in video_keys:
            decode_offset = 0.0
            if episode_meta is not None:
                video_path = build_lerobot_video_path(data['data_root'],
                                                      data['info'],
                                                      episode_meta,
                                                      data['episode_index'],
                                                      video_key)
                offset_key = f'videos/{video_key}/from_timestamp'
                if offset_key not in episode_meta:
                    raise KeyError(f'Missing episode video offset: '
                                   f'{offset_key}')
                decode_offset = float(episode_meta[offset_key])
            else:
                episode_chunk = data['episode_index'] // data['info'][
                    'chunks_size']  # noqa: E501
                video_path = os.path.join(
                    data['data_root'],
                    video_root_path.format(
                        episode_chunk=episode_chunk,
                        video_key=video_key,
                        episode_index=data['episode_index']))
            assert os.path.exists(
                video_path), f'Video file not found: {video_path}'
            # Load all requested timestamps at once (supports temporal window)
            unique_ts = sorted(set(timestamps))
            query_ts = (
                unique_ts if episode_meta is None else
                [ts + decode_offset for ts in unique_ts])
            frames_tensor = decode_video_frames(
                video_path, query_ts, 0.1, backend=self.video_backend)
            ts_to_frame = {
                ts: frames_tensor[i]
                for i, ts in enumerate(unique_ts)
            }
            for ts in timestamps:
                nearest = min(unique_ts, key=lambda x: abs(x - ts))
                images.append(ts_to_frame[nearest].numpy())
            for _ in timestamps:
                img_masks.append(True)
        # Add padding images with zero values and False masks
        if self.num_padding_imgs > 0 and len(images) > 0:
            padding_img = np.zeros_like(images[0])
            for _ in range(self.num_padding_imgs):
                images.append(padding_img)
                img_masks.append(False)
        inputs['images'] = images
        inputs['img_masks'] = np.array(img_masks)
        inputs['task_description'] = data.get('task_description', '')
        if self.dataset_name is not None:
            inputs['dataset_name'] = self.dataset_name
        if self.embodiment_id is not None:
            inputs['embodiment_ids'] = np.array(self.embodiment_id)
        if 'frame_masks' in data:
            inputs['frame_masks'] = data['frame_masks']
        if 'sample_weight' in data:
            inputs['sample_weight'] = np.asarray(
                data['sample_weight'], dtype=np.float32)

        return inputs

    def read_video_frame(self, video_path: str, frame_idx: int):
        container = av.open(video_path)
        for i, frame in enumerate(container.decode(video=0)):
            if i == frame_idx:
                return frame.to_ndarray(format='rgb24')


@TRANSFORMS.register_module()
class ProcessMcapInputs:
    """Build model inputs from :class:`McapDataset` samples.

    The MCAP counterpart of :class:`ProcessParquetInputs`: copies
    ``mcap_keys`` (optionally renamed through ``name_mappings``), reads one
    frame per camera from the recording referenced in ``info`` and adds
    ``images``, ``img_masks``, ``task_description`` and, if configured,
    ``embodiment_ids``.

    Args:
        mcap_keys (List[str]): Sample keys to copy into the inputs.
        name_mappings (Dict, optional): Maps a key to one or more new names.
        embodiment_id (int, optional): Embodiment id added to the inputs.
        num_padding_imgs (int): Extra zero images with False masks.
    """

    def __init__(self,
                 mcap_keys: List[str],
                 name_mappings: Optional[Dict] = None,
                 embodiment_id: Optional[int] = None,
                 num_padding_imgs: int = 0):
        self.mcap_keys = mcap_keys
        self.name_mappings = name_mappings or {}
        self.embodiment_id = embodiment_id
        self.num_padding_imgs = num_padding_imgs

    def __call__(self, data):
        inputs = dict()
        for key in self.mcap_keys:
            names = self.name_mappings.get(key, key)
            for name in [names] if isinstance(names, str) else names:
                inputs[name] = data[key]
        info = data['info']
        images = read_camera_frames(info['path'], info['camera_topics'],
                                    info['camera_formats'],
                                    info['image_log_times'],
                                    info['image_key_log_times'])
        img_masks = [True] * len(images)
        if self.num_padding_imgs > 0:
            images += [np.zeros_like(images[0])] * self.num_padding_imgs
            img_masks += [False] * self.num_padding_imgs
        inputs['images'] = images
        inputs['img_masks'] = np.array(img_masks)
        inputs['task_description'] = data['task_description']
        if self.embodiment_id is not None:
            inputs['embodiment_ids'] = np.array(self.embodiment_id)
        return inputs


@TRANSFORMS.register_module()
class PrepareStateActionTargets:
    """Shape normalized state/action arrays for continuous action heads.

    Normalization is deliberately handled by
    :class:`NormalizeStatesAndActions`.  This transform only adds the state
    history axis, pads the action horizon, expands the action-validity mask
    over valid action dimensions, and optionally applies sample-level state
    dropout.
    """

    def __init__(
        self,
        state_key: str = 'states',
        action_key: str = 'actions',
        action_mask_key: str = 'action_masks',
        state_history_length: int = 1,
        action_horizon: int = 40,
        valid_action_dim: Optional[int] = None,
        state_dropout_prob: float = 0.0,
        dtype: str = 'float32',
    ) -> None:
        if state_history_length <= 0:
            raise ValueError('state_history_length must be positive.')
        if action_horizon <= 0:
            raise ValueError('action_horizon must be positive.')
        if valid_action_dim is not None and valid_action_dim <= 0:
            raise ValueError('valid_action_dim must be positive when set.')
        if not 0.0 <= state_dropout_prob <= 1.0:
            raise ValueError('state_dropout_prob must be in [0, 1].')
        self.state_key = state_key
        self.action_key = action_key
        self.action_mask_key = action_mask_key
        self.state_history_length = state_history_length
        self.action_horizon = action_horizon
        self.valid_action_dim = valid_action_dim
        self.state_dropout_prob = state_dropout_prob
        self.dtype = np.dtype(dtype)

    def _prepare_states(self, value: Any) -> np.ndarray:
        states = np.asarray(value, dtype=self.dtype)
        if states.ndim == 1:
            states = states[None, :]
        if states.ndim != 2:
            raise ValueError(
                f'{self.state_key} must be 1D or 2D, got {states.shape}.')
        if states.shape[0] > self.state_history_length:
            states = states[-self.state_history_length:]
        elif states.shape[0] < self.state_history_length:
            pad = np.zeros(
                (self.state_history_length - states.shape[0], states.shape[1]),
                dtype=self.dtype)
            states = np.concatenate([pad, states], axis=0)
        if (self.state_dropout_prob > 0
                and random.random() < self.state_dropout_prob):
            states = np.zeros_like(states)
        return states

    def _prepare_actions_and_masks(
        self,
        actions_value: Any,
        mask_value: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        actions = np.asarray(actions_value, dtype=self.dtype)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2:
            raise ValueError(
                f'{self.action_key} must be 1D or 2D, got {actions.shape}.')
        if actions.shape[0] > self.action_horizon:
            raise ValueError(
                f'{self.action_key} horizon {actions.shape[0]} exceeds '
                f'target horizon {self.action_horizon}.')

        valid_dim = self.valid_action_dim or actions.shape[-1]
        if valid_dim > actions.shape[-1]:
            raise ValueError(
                f'valid_action_dim={valid_dim} exceeds padded action '
                f'dimension {actions.shape[-1]}.')
        horizon = actions.shape[0]
        padded_actions = np.zeros((self.action_horizon, actions.shape[-1]),
                                  dtype=self.dtype)
        padded_actions[:horizon] = actions

        source_mask = np.asarray(mask_value, dtype=self.dtype)
        if source_mask.ndim == 1:
            source_mask = source_mask[:, None]
        if source_mask.ndim != 2:
            raise ValueError(f'{self.action_mask_key} must be 1D or 2D, got '
                             f'{source_mask.shape}.')
        if source_mask.shape[0] < horizon:
            raise ValueError(
                f'{self.action_mask_key} horizon {source_mask.shape[0]} is '
                f'shorter than action horizon {horizon}.')

        padded_mask = np.zeros_like(padded_actions)
        if source_mask.shape[1] == 1:
            padded_mask[:horizon, :valid_dim] = source_mask[:horizon]
        else:
            copy_dim = min(valid_dim, source_mask.shape[1])
            padded_mask[:horizon, :copy_dim] = source_mask[:horizon, :copy_dim]
        return padded_actions, padded_mask

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        outputs = dict(sample)
        outputs[self.state_key] = self._prepare_states(sample[self.state_key])
        if self.action_key in sample and sample[self.action_key] is not None:
            if self.action_mask_key not in sample:
                raise KeyError(
                    f'Missing action mask key: {self.action_mask_key!r}')
            actions, masks = self._prepare_actions_and_masks(
                sample[self.action_key], sample[self.action_mask_key])
            outputs[self.action_key] = actions
            outputs[self.action_mask_key] = masks
        return outputs


@TRANSFORMS.register_module()
class ProcessOBSInputs():
    """Process inputs for OBS dataset.
    This transform processes the inputs from the OBS dataset
    to match the expected format for the model.
    It pads the state and action dimensions to the specified
    action dimension and parses the images from the input data.
    The processed inputs are returned in a dictionary format
    that includes the state, images, image masks, and
    actions (if available). The prompt is also included
    if it exists in the input data.

    Args:
        action_dim (int): The dimension to which the state and
            actions will be padded.
        model_type (str): The type of model being used, which
            may affect how images are masked.
    """

    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def __call__(self, inputs):
        inputs['states'] = torch.from_numpy(
            pad_to_dim(inputs['states'], self.action_dim))

        return inputs


@TRANSFORMS.register_module()
class ProcessEvalInputs:
    """Load benchmark eval images into the parquet-style transform chain.

    Generic entry point for an online observation dict whose images are
    top-level ``uint8 [H, W, 3]`` arrays (e.g. RoboDojo's three cameras).

    Args:
        img_keys (List[str]): Image keys to fetch from the inputs.
        embodiment_id (int | None): Optional embodiment id written to
            ``embodiment_ids``.
        num_padding_imgs (int): Number of black images to append with False
            masks. Their size matches the first real image. Defaults to 0.
    """

    def __init__(self,
                 img_keys: List[str] = None,
                 embodiment_id: int = None,
                 num_padding_imgs: int = 0) -> None:
        if img_keys is None:
            raise ValueError('ProcessEvalInputs requires img_keys')
        if isinstance(num_padding_imgs,
                      bool) or not isinstance(num_padding_imgs, int):
            raise TypeError('num_padding_imgs must be a nonnegative integer')
        if num_padding_imgs < 0:
            raise ValueError('num_padding_imgs must be nonnegative')
        self.img_keys = list(img_keys)
        self.embodiment_id = embodiment_id
        self.num_padding_imgs = num_padding_imgs

    def __call__(self, inputs: Dict) -> Dict:
        images = []
        img_masks = []
        for img_key in self.img_keys:
            if img_key not in inputs:
                raise KeyError(f'Missing image key: {img_key!r}')
            img = np.asarray(inputs[img_key])
            if img.ndim != 3 or img.dtype != np.uint8:
                raise TypeError(
                    f'Image {img_key!r} must be uint8 [H, W, 3], got '
                    f'{img.dtype} {img.shape}')
            image = Image.fromarray(img).convert('RGB')
            images.append(image)
            img_masks.append(True)
        if self.num_padding_imgs:
            if not images:
                raise ValueError('Padding requires at least one real image')
            for _ in range(self.num_padding_imgs):
                images.append(Image.new('RGB', images[0].size, (0, 0, 0)))
                img_masks.append(False)
        inputs['pixel_values'] = images
        inputs['img_masks'] = img_masks
        if self.embodiment_id is not None:
            inputs['embodiment_ids'] = np.array(
                self.embodiment_id, dtype=np.int32)
        return inputs


@TRANSFORMS.register_module()
class PackModelInputs:
    """Select named inputs and pack CPU tensors without model-specific fields.

    Args:
        key_mapping (Mapping[str, str]): Output key to input key mapping.
        dtypes (Mapping[str, str | torch.dtype]): Explicit dtype for every
            output key, e.g. 'float32', 'int64', or torch.bool.
        add_batch_dim (bool): Add a leading singleton batch axis. Defaults
            to True. Input tensors must already reside on the CPU.
    """

    def __init__(self, key_mapping, dtypes, add_batch_dim: bool = True):
        if not isinstance(key_mapping, Mapping) or not key_mapping:
            raise ValueError('key_mapping must be a nonempty mapping')
        if any(not isinstance(key, str) or not key
               for pair in key_mapping.items() for key in pair):
            raise ValueError('key_mapping keys and values must be nonempty '
                             'strings')
        if not isinstance(dtypes, Mapping) or set(dtypes) != set(key_mapping):
            raise ValueError('dtypes must specify exactly the output keys')
        if not isinstance(add_batch_dim, bool):
            raise TypeError('add_batch_dim must be a bool')
        self.key_mapping = dict(key_mapping)
        self.dtypes = {}
        for key, dtype in dtypes.items():
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype, None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f'Invalid dtype for output {key!r}')
            self.dtypes[key] = dtype
        self.add_batch_dim = add_batch_dim

    def __call__(self, inputs: Dict) -> Dict:
        packed = {}
        for output_key, input_key in self.key_mapping.items():
            if input_key not in inputs:
                raise KeyError(f'Missing model input: {input_key!r}')
            value = inputs[input_key]
            if isinstance(value, torch.Tensor):
                if value.device.type != 'cpu':
                    raise ValueError(f'Input {input_key!r} must be on the CPU')
            else:
                value = np.asarray(value)
                if value.dtype.kind not in 'biufc':
                    raise TypeError(f'Input {input_key!r} must be numeric')
            tensor = torch.as_tensor(
                value, dtype=self.dtypes[output_key], device='cpu')
            packed[output_key] = tensor.unsqueeze(
                0) if self.add_batch_dim else tensor
        return packed


# === Libero-specific Image Loader Transform ===
@TRANSFORMS.register_module()
class ProcessLiberoEvalInputs:
    """ Process Libero eval inputs.
    This transform loads LIBERO observation images, rotates them, converts
    them to PIL images, and leaves model-specific resizing to later image
    transforms. If enabled, center crop is applied with the OpenVLA-compatible
    crop-and-resize path.

    Args:
        img_keys (List[str]): Image keys to fetch from inputs.
            Default to ['agentview_image'].
        center_crop (bool): If True, center crop to 0.9 area and resize back
            to 224x224 before later model-specific processing.
        use_pil (bool): If True, use PIL to load the images.
            Default to True.
        resize_size (int | tuple | None): If set, lanczos-resize the rotated
            raw image before center crop.
        resize_backend (str): Resize implementation, either ``numpy`` or
            ``tensorflow``.
        jpeg_roundtrip (bool): If True, encode/decode JPEG before resizing.
            This is opt-in because the default eval path for existing
            checkpoints was trained and validated without JPEG round-trip.
    """

    def __init__(self,
                 img_keys: List[str] = ['agentview_image'],
                 center_crop: bool = False,
                 use_pil: bool = True,
                 resize_size: int = None,
                 resize_backend: str = 'numpy',
                 jpeg_roundtrip: bool = False,
                 embodiment_id: int = None,
                 num_padding_imgs: int = 0,
                 rotate_180_keys: Optional[List[str]] = None) -> None:
        self.img_keys = img_keys
        self.center_crop = center_crop
        self.use_pil = use_pil
        self.resize_size = resize_size
        if resize_backend not in {'numpy', 'tensorflow'}:
            raise ValueError(
                "resize_backend must be either 'numpy' or 'tensorflow'")
        if jpeg_roundtrip and resize_backend != 'tensorflow':
            raise ValueError(
                "jpeg_roundtrip=True requires resize_backend='tensorflow'")
        self.resize_backend = resize_backend
        self.jpeg_roundtrip = jpeg_roundtrip
        self.embodiment_id = embodiment_id
        self.num_padding_imgs = int(num_padding_imgs)
        if self.num_padding_imgs < 0:
            raise ValueError('num_padding_imgs must be non-negative')
        self.rotate_180_keys = (None if rotate_180_keys is None else
                                set(rotate_180_keys))

    def _should_rotate_180(self, img_key: str) -> bool:
        return (self.rotate_180_keys is None
                or img_key in self.rotate_180_keys)

    def __call__(self, inputs: Dict) -> Dict:
        # Load raw images
        imgs = list()
        replay_img = None
        for img_key in self.img_keys:
            if img_key not in inputs:
                raise KeyError(f'Missing image key: {img_key!r}')
            img = np.asarray(inputs[img_key])
            if self._should_rotate_180(img_key):
                img = img[::-1, ::-1].copy()
            else:
                img = img.copy()
            if self.resize_size is not None:
                if isinstance(self.resize_size, int):
                    height, width = self.resize_size, self.resize_size
                else:
                    height, width = self.resize_size
                if self.resize_backend == 'tensorflow':
                    img = _resize_hwc_lanczos3_tensorflow(
                        img, height, width, jpeg_roundtrip=self.jpeg_roundtrip)
                else:
                    img = _resize_hwc_lanczos3_numpy(img, height, width)
            if replay_img is None:
                replay_img = img.copy()
            imgs.append(img)
        images = list()
        img_masks = list()
        if self.use_pil:
            for img in imgs:
                image = Image.fromarray(img)
                image = image.convert('RGB')

                if self.center_crop:
                    image = Image.fromarray(
                        crop_and_resize(np.array(image), 0.9, 1))
                    image = image.convert('RGB')

                images.append(image)
                img_masks.append(True)
            if self.num_padding_imgs > 0 and images:
                padding = Image.fromarray(np.zeros_like(img)).convert('RGB')
                images.extend(
                    [padding.copy() for _ in range(self.num_padding_imgs)])
                img_masks.extend([False] * self.num_padding_imgs)
        else:
            images = imgs
            img_masks = [True] * len(imgs)
            if self.num_padding_imgs > 0 and images:
                padding = np.zeros_like(np.asarray(images[0]))
                images.extend(
                    [padding.copy() for _ in range(self.num_padding_imgs)])
                img_masks.extend([False] * self.num_padding_imgs)
        inputs['pixel_values'] = images
        inputs['img_masks'] = img_masks
        inputs['replay_img'] = replay_img
        if self.embodiment_id is not None:
            inputs['embodiment_ids'] = np.array(
                self.embodiment_id, dtype=np.int32)
        return inputs


@TRANSFORMS.register_module()
class PadKeyToDim():
    """
    Pad the tensor of the specified keys in the input to an integer
        multiple of its current length, and fill the target dimension
        by copying the original tensor.

    Args:
        keys (List[str]): List of keys in the input dictionary
            to be padded.
        dim (int): The target dimension should be an integer
            multiple of the current length.
    """

    def __init__(self, keys: List[str], dim: int):
        self.keys = keys
        self.dim = dim

    def __call__(self, inputs):
        for key in self.keys:
            if key in inputs:
                tensor = inputs[key]
                orig_shape = tensor.shape
                orig_len = orig_shape[-1]
                target_len = ((orig_len + self.dim - 1) // self.dim) * self.dim
                if target_len == orig_len:
                    inputs[key] = tensor
                    continue
                # Pad by copying the entire original tensor to reach the
                # target length
                repeat_times = (target_len + orig_len - 1) // orig_len
                repeat_target = [1] * len(orig_shape)
                repeat_target[-1] = repeat_times
                tensor_padded = np.tile(tensor, repeat_target)
                inputs[key] = tensor_padded
        return inputs


@TRANSFORMS.register_module()
class DecodeLeRobotVideoSequence():
    """Decode multi-frame LeRobot episode videos into ``images``.

    Expects ``lerobot_video`` metadata emitted by :class:`SARMDataset` /
    :class:`ARMDataset` and writes ``images`` as ``[T, N, C, H, W]`` numpy.
    LeRobot v3 may store several episodes in one MP4, so each camera's
    ``from_timestamp`` is added to the episode-relative timestamps.
    """

    def __init__(self,
                 video_keys: List[str],
                 tolerance_s: float = 0.1,
                 backend: str = 'pyav') -> None:
        self.video_keys = video_keys
        self.tolerance_s = tolerance_s
        self.backend = backend

    def __call__(self, inputs: Dict) -> Dict:
        ctx = inputs.pop('lerobot_video')
        data_root_path = ctx['data_root_path']
        info = ctx['info']
        episode_meta = ctx['episode_meta']
        episode_index = int(ctx['episode_index'])
        timestamps = ctx['timestamps']

        images_per_camera = []
        for video_key in self.video_keys:
            video_path = build_lerobot_video_path(
                data_root_path,
                info,
                episode_meta,
                episode_index,
                video_key,
            )
            offset = float(
                episode_meta.get(f'videos/{video_key}/from_timestamp', 0.0))
            frames = decode_video_frames(
                video_path,
                [timestamp + offset for timestamp in timestamps],
                tolerance_s=self.tolerance_s,
                backend=self.backend,
            )
            images_per_camera.append(frames.numpy())
        inputs['images'] = np.stack(images_per_camera, axis=1)
        return inputs


@TRANSFORMS.register_module()
class ProcessDroidEvalInputs:
    """Map raw RoboLab observations to DROID modality order."""

    def __init__(self, img_keys):
        self.img_keys = tuple(img_keys)
        if len(self.img_keys) != 2 or len(set(self.img_keys)) != 2:
            raise ValueError(
                'DROID requires distinct exterior and wrist cameras')

    def __call__(self, sample):
        import cv2
        from scipy.spatial.transform import Rotation

        def vector(key, size):
            v = np.asarray(sample[key])
            if v.shape != (
                    size,
            ) or v.dtype.kind not in 'fiu' or not np.isfinite(v).all():
                raise ValueError(
                    f'DROID {key} must be a finite vector of length {size}')
            return v

        joints_and_gripper = vector('states', 8)
        xyz = vector('ee_pos', 3)
        quat = vector('ee_quat', 4)
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        correction = [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]
        rot6d = (rotation @ correction)[:2].reshape(6)
        return dict(
            sample,
            states=np.concatenate(
                [xyz, rot6d, joints_and_gripper[7:],
                 joints_and_gripper[:7]]).astype(np.float32),
            embodiment_ids=np.asarray(24, dtype=np.int64),
            images=[
                cv2.resize(
                    sample[key], (320, 180), interpolation=cv2.INTER_AREA)
                for key in self.img_keys
            ])
