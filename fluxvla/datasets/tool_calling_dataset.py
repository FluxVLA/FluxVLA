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
"""Provider-neutral observation adapters for hosted tool-calling VLAs."""

from typing import Any, Dict, List

import numpy as np
from PIL import Image

from fluxvla.engines import DATASETS


@DATASETS.register_module()
class ToolCallingLiberoDataset:
    """Prepare raw LIBERO observations for a hosted VLA.

    Images and proprioception remain on CPU. The selected robot policy adapter
    owns image encoding and returns native LIBERO control actions.
    """

    def __init__(self,
                 norm_stats: Any = None,
                 task_suite_name: str = None,
                 norm_stats_key: str = None,
                 img_keys: List[str] = None,
                 resize_size: int = 256) -> None:
        del norm_stats, task_suite_name, norm_stats_key
        self.img_keys = img_keys or [
            'agentview_image', 'robot0_eye_in_hand_image'
        ]
        self.resize_size = resize_size

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)[::-1, ::-1].copy()
        if self.resize_size is not None:
            if isinstance(self.resize_size, int):
                size = (self.resize_size, self.resize_size)
            else:
                height, width = self.resize_size
                size = (width, height)
            image = np.asarray(
                Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
        return image

    def __call__(self, inputs: Dict[str, Any]):
        images = []
        for image_key in self.img_keys:
            if image_key not in inputs:
                raise KeyError(f'Missing image key: {image_key!r}')
            images.append(self._prepare_image(inputs[image_key]))

        batch = {
            'images': images,
            'image_names': list(self.img_keys),
            'task_description': inputs['task_description'],
            'eef_position': np.asarray(inputs['robot0_eef_pos']).copy(),
            'eef_quaternion': np.asarray(inputs['robot0_eef_quat']).copy(),
            'gripper_position':
            np.asarray(inputs['robot0_gripper_qpos']).copy(),
            'joint_position': np.asarray(inputs['robot0_joint_pos']).copy(),
            'reset_history': bool(inputs.get('is_new_episode', False)),
        }
        return batch, images[0]


@DATASETS.register_module()
class ToolCallingOliDataset:
    """Prepare named OLI observations for a hosted keypoint policy."""

    _KEYPOINT_NAMES = ('head', 'left_foot', 'right_foot', 'left_wrist',
                       'right_wrist')

    def __init__(self, image_names: List[str] = None) -> None:
        self.image_names = image_names or ['head', 'left_wrist', 'right_wrist']

    def __call__(self, inputs: Dict[str, Any]):
        return {
            'images': [inputs[name] for name in self.image_names],
            'image_names': list(self.image_names),
            'task_description': inputs['task_description'],
            'poses': {
                name: np.asarray(inputs[f'{name}_pose']).copy()
                for name in self._KEYPOINT_NAMES
            },
            'base_pose': np.asarray(inputs['base_pose']).copy(),
            'hands': np.asarray(inputs['hands']).copy(),
        }


@DATASETS.register_module()
class ToolCallingRobocasaDataset:
    """Prepare native RoboCasa observations for a hosted VLA."""

    _STATE_KEYS = (
        'state.left_arm',
        'state.left_hand',
        'state.right_arm',
        'state.right_hand',
        'state.waist',
    )

    def __init__(self,
                 norm_stats: Any = None,
                 unnorm_key: str = None,
                 img_keys: List[str] = None,
                 resize_size: int = 512) -> None:
        del norm_stats, unnorm_key
        self.img_keys = img_keys or [
            'video.ego_view_bg_crop_pad_res256_freq20'
        ]
        self.resize_size = resize_size
        self.last_raw_state = None
        self.last_debug = {}

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image).copy()
        if self.resize_size is not None:
            if isinstance(self.resize_size, int):
                size = (self.resize_size, self.resize_size)
            else:
                height, width = self.resize_size
                size = (width, height)
            image = np.asarray(
                Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
        return image

    def __call__(self, inputs: Dict[str, Any]):
        images = []
        for image_key in self.img_keys:
            if image_key not in inputs:
                raise KeyError(f'Missing image key: {image_key!r}')
            images.append(self._prepare_image(inputs[image_key]))

        states = {}
        for state_key in self._STATE_KEYS:
            if state_key not in inputs:
                raise KeyError(f'Missing state key: {state_key!r}')
            states[state_key.removeprefix('state.')] = np.asarray(
                inputs[state_key], dtype=np.float32).copy()

        self.last_raw_state = np.concatenate([
            states['left_arm'], states['left_hand'], states['right_arm'],
            states['right_hand'], states['waist']
        ])
        task_description = str(inputs.get('task_description', ''))
        self.last_debug = {'task_description': task_description}
        batch = {
            'images': images,
            'image_names': list(self.img_keys),
            'task_description': task_description,
            **states,
            'reset_history': bool(inputs.get('is_new_episode', False)),
        }
        return batch, images[0]


@DATASETS.register_module()
class PearLiberoDataset:
    """Prepare native 512x512 LIBERO observations for MIT PEAR."""

    def __init__(self,
                 norm_stats: Any = None,
                 task_suite_name: str = None,
                 norm_stats_key: str = None,
                 img_keys: List[str] = None,
                 camera_names: List[str] = None,
                 resize_size: Any = 512) -> None:
        del norm_stats, task_suite_name, norm_stats_key
        self.img_keys = img_keys or [
            'agentview_image', 'robot0_eye_in_hand_image'
        ]
        self.camera_names = camera_names or ['agentview', 'wrist']
        if len(self.img_keys) != len(self.camera_names):
            raise ValueError(
                'PearLiberoDataset img_keys and camera_names must have '
                'matching lengths.')
        self.resize_size = resize_size

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)[::-1, ::-1].copy()
        if self.resize_size is not None:
            if isinstance(self.resize_size, int):
                target_h = target_w = int(self.resize_size)
            else:
                target_h, target_w = (int(self.resize_size[0]),
                                      int(self.resize_size[1]))
            if image.shape[:2] != (target_h, target_w):
                image = np.asarray(
                    Image.fromarray(image).resize((target_w, target_h),
                                                  Image.Resampling.LANCZOS))
        return image

    def __call__(self, inputs: Dict[str, Any]):
        images = []
        for image_key in self.img_keys:
            if image_key not in inputs:
                raise KeyError(f'Missing LIBERO image key: {image_key!r}')
            images.append(self._prepare_image(inputs[image_key]))

        batch = {
            'images': images,
            'image_names': list(self.camera_names),
            'task_description': str(inputs['task_description']),
            'eef_pos': np.asarray(inputs['robot0_eef_pos']).copy(),
            'eef_quat': np.asarray(inputs['robot0_eef_quat']).copy(),
            'gripper_qpos': np.asarray(inputs['robot0_gripper_qpos']).copy(),
            'reset_history': bool(inputs.get('is_new_episode', False)),
        }
        if 'robot0_joint_pos' in inputs:
            batch['joint_pos'] = np.asarray(inputs['robot0_joint_pos']).copy()
        if inputs.get('episode_id') is not None:
            batch['episode_id'] = str(inputs['episode_id'])
        return batch, images[0]


@DATASETS.register_module()
class PearRobodojoDataset:
    """Prepare native 640x480 RoboDojo ARX X5 observations for MIT PEAR.

    Accepts both FluxThemis flat RoboDojo dictionaries (``cam_high``,
    ``cam_left_wrist``, ``cam_right_wrist``, ``left_ee_pose``,
    ``right_ee_pose``, ``left_gripper_qpos``, ``right_gripper_qpos``) and
    nested raw RoboDojo observation dictionaries (``vision``, ``state``,
    ``instruction``).
    """

    def __init__(self,
                 norm_stats: Any = None,
                 unnorm_key: str = None,
                 img_keys: List[str] = None,
                 camera_names: List[str] = None,
                 resize_size: Any = (480, 640),
                 urdf_path: str = None) -> None:
        del norm_stats, unnorm_key
        self.img_keys = img_keys or [
            'cam_high', 'cam_left_wrist', 'cam_right_wrist'
        ]
        self.camera_names = camera_names or [
            'head', 'left_wrist', 'right_wrist'
        ]
        if len(self.img_keys) != len(self.camera_names):
            raise ValueError(
                'PearRobodojoDataset img_keys and camera_names must have '
                'matching lengths.')
        self.resize_size = resize_size
        self.urdf_path = urdf_path
        self._left_kin = None
        self._right_kin = None
        if urdf_path:
            from fluxvla.transforms.kinematics import URDFKinematics
            self._left_kin = URDFKinematics(
                urdf_path=urdf_path,
                arm_joint_names=[f'fl_joint{i}' for i in range(1, 7)],
                ee_link_name='fl_link6',
            )
            self._right_kin = URDFKinematics(
                urdf_path=urdf_path,
                arm_joint_names=[f'fr_joint{i}' for i in range(1, 7)],
                ee_link_name='fr_link6',
            )
        self.last_raw_state = None
        self.last_debug = {}

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image).copy()
        if self.resize_size is not None:
            if isinstance(self.resize_size, int):
                target_h = target_w = int(self.resize_size)
            else:
                target_h, target_w = (int(self.resize_size[0]),
                                      int(self.resize_size[1]))
            if image.shape[:2] != (target_h, target_w):
                image = np.asarray(
                    Image.fromarray(image).resize((target_w, target_h),
                                                  Image.Resampling.LANCZOS))
        return image

    def _extract_images(self, inputs: Dict[str, Any]) -> List[np.ndarray]:
        vision = inputs.get('vision')
        images = []
        for idx, img_key in enumerate(self.img_keys):
            cam_name = self.camera_names[idx]
            if img_key in inputs:
                raw = inputs[img_key]
            elif isinstance(vision, dict) and cam_name in vision:
                raw = vision[cam_name]
            elif cam_name in inputs:
                raw = inputs[cam_name]
            else:
                raise KeyError(f'Missing RoboDojo camera image {img_key!r} '
                               f'(or {cam_name!r}).')
            images.append(self._prepare_image(raw))
        return images

    def _fk_pose(self, kin: Any, q_arm: np.ndarray) -> np.ndarray:
        from fluxvla.models.vlas.pear_controllers import matrix_to_quat_wxyz
        mat = kin.forward_kinematics(np.asarray(q_arm, dtype=np.float64))
        pos = np.asarray(mat[:3, 3], dtype=np.float64)
        quat = matrix_to_quat_wxyz(mat[:3, :3])
        return np.concatenate([pos, quat]).astype(np.float32)

    def __call__(self, inputs: Dict[str, Any]):
        images = self._extract_images(inputs)
        task_description = str(
            inputs.get('task_description',
                       inputs.get('task', inputs.get('instruction', ''))))
        batch = {
            'images': images,
            'image_names': list(self.camera_names),
            'task_description': task_description,
            'reset_history': bool(inputs.get('is_new_episode', False)),
        }
        if inputs.get('episode_id') is not None:
            batch['episode_id'] = str(inputs['episode_id'])
        self.last_debug = {'task_description': task_description}
        if 'pear_state' in inputs:
            self.last_raw_state = None
            batch['pear_state'] = np.asarray(inputs['pear_state'])
            return batch, images[0]

        state_block = inputs.get('state')

        states = inputs.get('states')
        if states is not None:
            states_arr = np.asarray(states, dtype=np.float32).reshape(14)
        elif isinstance(state_block, dict):
            left_arm = np.asarray(
                state_block['left_arm']['joint_pos'], dtype=np.float32)[:6]
            right_arm = np.asarray(
                state_block['right_arm']['joint_pos'], dtype=np.float32)[:6]
            left_fingers = np.asarray(
                state_block['left_gripper']['joint_pos'], dtype=np.float32)
            right_fingers = np.asarray(
                state_block['right_gripper']['joint_pos'], dtype=np.float32)
            left_g01 = float(np.clip(left_fingers[0] / 0.044, 0.0, 1.0))
            right_g01 = float(np.clip(right_fingers[0] / 0.044, 0.0, 1.0))
            states_arr = np.concatenate(
                [left_arm, [left_g01], right_arm,
                 [right_g01]]).astype(np.float32)
        else:
            states_arr = None

        if 'left_ee_pose' in inputs and 'right_ee_pose' in inputs:
            left_ee = np.asarray(
                inputs['left_ee_pose'], dtype=np.float32).reshape(7)
            right_ee = np.asarray(
                inputs['right_ee_pose'], dtype=np.float32).reshape(7)
        elif isinstance(state_block, dict):
            left_ee = np.asarray(
                state_block['left_arm']['ee_pose'],
                dtype=np.float32).reshape(7)
            right_ee = np.asarray(
                state_block['right_arm']['ee_pose'],
                dtype=np.float32).reshape(7)
        elif (states_arr is not None and self._left_kin is not None
              and self._right_kin is not None):
            left_ee = self._fk_pose(self._left_kin, states_arr[:6])
            right_ee = self._fk_pose(self._right_kin, states_arr[7:13])
        else:
            raise KeyError(
                'PearRobodojoDataset requires left_ee_pose/right_ee_pose '
                '(or nested state.*.ee_pose, or urdf_path with 14D states).')

        if 'left_gripper_qpos' in inputs and 'right_gripper_qpos' in inputs:
            left_grip = np.asarray(
                inputs['left_gripper_qpos'], dtype=np.float32).reshape(-1)[:1]
            right_grip = np.asarray(
                inputs['right_gripper_qpos'], dtype=np.float32).reshape(-1)[:1]
        elif isinstance(state_block, dict):
            lf = np.asarray(
                state_block['left_gripper']['joint_pos'], dtype=np.float32)
            rf = np.asarray(
                state_block['right_gripper']['joint_pos'], dtype=np.float32)
            left_grip = np.array([np.clip(np.sum(lf[:2]) / 0.088, 0.0, 1.0)],
                                 dtype=np.float32)
            right_grip = np.array([np.clip(np.sum(rf[:2]) / 0.088, 0.0, 1.0)],
                                  dtype=np.float32)
        elif states_arr is not None:
            left_grip = states_arr[6:7].copy()
            right_grip = states_arr[13:14].copy()
        else:
            raise KeyError(
                'PearRobodojoDataset requires left_gripper_qpos and '
                'right_gripper_qpos.')

        if states_arr is not None:
            self.last_raw_state = states_arr.copy()

        batch.update(
            left_ee_pose=left_ee.copy(),
            right_ee_pose=right_ee.copy(),
            left_gripper_qpos=left_grip.copy(),
            right_gripper_qpos=right_grip.copy())
        if states_arr is not None:
            batch['states'] = states_arr.copy()
        return batch, images[0]
