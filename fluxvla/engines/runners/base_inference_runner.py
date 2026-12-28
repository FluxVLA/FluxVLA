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

import copy
import io
import json
import math
import os
import select
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from fluxvla.engines.utils.torch_utils import set_seed_everywhere
from ..utils import build_operator_from_cfg, initialize_overwatch
from ..utils.name_map import str_to_dtype
from .policy_runner import POLICY_UNSET, PolicyModelAdapter, PolicyRunnerMixin

overwatch = initialize_overwatch(__name__)


class BaseInferenceRunner(PolicyRunnerMixin):
    """Base class for robot inference runners.

    Provides model setup, observation handling, task management, and a
    template inference loop with four overridable phases:

        _preprocess  → observe + build model inputs
        _predict_action  → model inference (normalized actions)
        _postprocess_actions → denormalize to robot command space
        _execute_actions → send commands to the robot (abstract)

    When ``remote_inference`` is provided, the runner delegates model
    inference to a remote ZMQ GPU server instead of loading the model
    locally.  Subclasses (URInferenceRunner, AlohaInferenceRunner) work
    identically in both local and remote modes.

    Without ``ckpt_path``, configured local components are built without
    injecting checkpoint statistics or loading weights. This supports API
    policies and other models that initialize themselves from configuration.

    Args:
        cfg (Dict): Configuration dictionary for the VLA model.
        seed (str): Random seed for reproducibility.
        ckpt_path (str): Path to model checkpoint file.
        dataset (Dict): Dataset configuration dictionary.
        denormalize_action (Dict): Action denormalization configuration.
        task_suite_name (str): Name of task suite.
        state_dim (int): Dimension of robot state vector.
        action_chunk (int): Number of actions to predict at once.
        execute_horizon (int): Optional policy dispatch horizon.
        publish_rate (int): ROS publishing rate in Hz.
        max_publish_step (int): Maximum steps per episode.
        use_eval_collector (bool): Whether to use evaluation data collector.
        use_robot_base (bool): Whether to use mobile base.
        disable_puppet_arm (bool): Whether to disable puppet arm.
        camera_names (List[str]): Names of camera feeds.
        operator (Dict): ROS operator configuration.
        task_descriptions (Dict): Task descriptions mapping.
        task_pose_sequences (Dict): Task pose sequences mapping.
        mixed_precision_dtype (str): Data type for mixed precision.
        enable_mixed_precision (bool): Whether to enable mixed precision.
        keep_params_fp32 (bool): Keep parameters and inputs in FP32 while
            autocast controls compute precision.
        remote_inference (Dict): Remote inference config.  When provided,
            model loading is skipped and inference is delegated to a ZMQ
            server.  Keys: ``server_host``, ``server_port``, ``timeout_s``,
            ``serializer``, ``compress``, ``enable_profiling``.
        policy (Dict): Optional policy override. If omitted, inherits from
            cfg.inference then cfg.policy. Explicit None disables it. Uses
            the legacy path when neither policy nor adapter is set.
        observation_adapter (Dict): Optional observation enrichment. Receives
            the raw snapshot and ROS operator; returns data, not an operator.
        policy_max_observation_age_s (float): Maximum elapsed time between
            capture and command publication. Expired predictions are discarded.
        policy_poll_interval_s (float): Delay before collecting fresh evidence
            when a policy returns waiting/rejected. Only used in policy mode.
        policy_execution_timeout_s (float): Action dispatch timeout.
        policy_stop_timeout_s (float): Maximum time to join a cancelled actor.
    """

    _PAUSE_COMMAND = 'p'
    # Opt in only when _execute_actions returns an actual publication count.
    policy_execution_ack = False
    policy_custom_loop = False

    def __init__(self,
                 cfg: Dict = None,
                 seed: str = 7,
                 ckpt_path: str = None,
                 dataset: Dict = None,
                 denormalize_action: Dict = None,
                 task_suite_name: str = 'private',
                 state_dim: int = 7,
                 action_chunk: int = 32,
                 publish_rate: int = 30,
                 max_publish_step: int = 10000,
                 use_eval_collector: bool = False,
                 use_robot_base: bool = False,
                 disable_puppet_arm: bool = False,
                 camera_names: Optional[List[str]] = None,
                 operator: Dict = None,
                 task_descriptions: Dict = None,
                 task_pose_sequences: Dict = None,
                 mixed_precision_dtype: str = 'float32',
                 enable_mixed_precision: bool = True,
                 keep_params_fp32: bool = False,
                 remote_inference: Dict = None,
                 policy: Optional[Dict] = POLICY_UNSET,
                 observation_adapter: Optional[Dict] = POLICY_UNSET,
                 policy_max_observation_age_s: float = 10.0,
                 policy_poll_interval_s: float = 0.1,
                 policy_execution_timeout_s: float = 120.0,
                 policy_stop_timeout_s: float = 5.0,
                 execute_horizon: Optional[int] = None,
                 **kwargs):
        from fluxvla.engines import (build_dataset_from_cfg,
                                     build_transform_from_cfg,
                                     build_vla_from_cfg)

        self.configure_policy(
            policy, observation_adapter, cfg=cfg, section='inference')
        self.ckpt_path = ckpt_path
        self._use_remote = remote_inference is not None
        self.execute_horizon = getattr(self, 'execute_horizon',
                                       execute_horizon)
        self.use_robot_base = use_robot_base
        self.policy_max_observation_age_s = policy_max_observation_age_s
        self.policy_poll_interval_s = policy_poll_interval_s
        self.policy_execution_timeout_s = policy_execution_timeout_s
        self.policy_stop_timeout_s = policy_stop_timeout_s
        self._policy_stop_event = threading.Event()
        self._policy_actor = None
        if self.policy_requested:
            self._validate_policy_execution()
            if not self._use_remote and ckpt_path is None:
                raise ValueError(
                    'Local policy inference requires a checkpoint')

        self.dataset = None
        self.denormalize_action = None
        self.vla = None

        if self._use_remote:
            self._init_zmq_client(remote_inference)
        else:
            model_cfg = (
                cfg.get('inference_model') if isinstance(cfg, Mapping) else
                getattr(cfg, 'inference_model', None))
            if ckpt_path is not None:
                missing = [
                    name
                    for name, value in (('dataset',
                                         dataset), ('denormalize_action',
                                                    denormalize_action),
                                        ('cfg.inference_model', model_cfg))
                    if value is None
                ]
                if missing:
                    raise ValueError('Checkpoint inference requires ' +
                                     ', '.join(missing))
                checkpoint_path = Path(ckpt_path)
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        f'Checkpoint file not found at {ckpt_path}')
                data_stat_path = os.path.join(
                    checkpoint_path.resolve().parent.parent,
                    'dataset_statistics.json')
                if not Path(data_stat_path).is_file():
                    raise FileNotFoundError(
                        'Dataset statistics file not found at '
                        f'{data_stat_path}')
                # Checkpoint metadata belongs to this runner, not a shared
                # caller config that may later build a checkpoint-free model.
                denormalize_action = denormalize_action.copy()
                dataset = dataset.copy()
                denormalize_action['norm_stats'] = data_stat_path
                dataset['norm_stats'] = data_stat_path
                dataset['model_path'] = os.path.dirname(
                    os.path.dirname(ckpt_path))

            if denormalize_action is not None:
                self.denormalize_action = build_transform_from_cfg(
                    denormalize_action)
            if dataset is not None:
                self.dataset = build_dataset_from_cfg(dataset)
            if model_cfg is not None:
                self.vla = build_vla_from_cfg(model_cfg)

            if ckpt_path is not None:
                ckpt_path = os.fspath(ckpt_path)
                if ckpt_path.endswith('.safetensors'):
                    state_dict = load_file(ckpt_path, device='cpu')
                else:
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    if isinstance(checkpoint, dict) and 'model' in checkpoint:
                        state_dict = checkpoint['model']
                    else:
                        state_dict = checkpoint
                self.vla.load_state_dict(state_dict, strict=True)

        # Store configuration parameters
        self.seed = seed
        self.state_dim = state_dim
        self.action_chunk = action_chunk
        self.publish_rate = publish_rate
        self.max_publish_step = max_publish_step
        self.use_eval_collector = use_eval_collector
        self.use_robot_base = use_robot_base
        self.disable_puppet_arm = disable_puppet_arm
        self.camera_names = camera_names or []
        self.task_suite_name = task_suite_name

        # Initialize ROS operator and observation window
        self.ros_operator = build_operator_from_cfg(operator)
        self.observation_window = None

        # Initialize task configurations
        self.task_descriptions = task_descriptions or {}
        self.task_pose_sequences = task_pose_sequences or {}

        # Mixed precision settings
        self.mixed_precision_dtype = str_to_dtype(mixed_precision_dtype)
        self.enable_mixed_precision = enable_mixed_precision
        self.keep_params_fp32 = bool(keep_params_fp32)

        # Action context: SimpleNamespace shared between _predict_action,
        # _postprocess_actions, and _execute_actions within one iteration.
        # Becomes _prev_ctx in the next iteration for cross-chunk continuity.
        self._prev_ctx = None
        self._action_ctx = SimpleNamespace()
        self._rtc_action_scale = None

        self._policy_new_segment = True
        self.setup_policy(
            vla=PolicyModelAdapter(self._policy_predict,
                                   self._reset_policy_model_history),
            input_processor=self._policy_inputs,
            output_processor=self._policy_actions,
            unnorm_key=self.task_suite_name,
            mixed_precision_dtype=self.mixed_precision_dtype,
            enable_mixed_precision=(self.enable_mixed_precision
                                    and not self._use_remote))

    def _validate_policy_execution(self):
        # Check before constructing operators or sending any robot command.
        if ((type(self)._run_episode is not BaseInferenceRunner._run_episode
             and not self.policy_custom_loop) or self.use_robot_base):
            raise ValueError(
                'Policy inference requires the shared acknowledged '
                'loop; custom/mobile-base execution is unsupported')
        if not self.policy_execution_ack:
            raise ValueError('This executor must implement publication-count '
                             'acknowledgments before enabling a policy')
        rtc = getattr(self, 'rtc_config', None) or {}
        if self._use_remote and rtc.get('enabled', False):
            raise ValueError('Policy RTC requires local inference; the remote '
                             'transport does not carry normalized prefixes')
        horizon = getattr(self, 'execute_horizon', None)
        if horizon is not None and (type(horizon) is not int or horizon < 1):
            raise ValueError('Policy execute_horizon must be positive')
        if (not math.isfinite(self.policy_max_observation_age_s)
                or self.policy_max_observation_age_s <= 0
                or not math.isfinite(self.policy_poll_interval_s)
                or self.policy_poll_interval_s < 0):
            raise ValueError('Invalid policy observation timing limits')
        if any(not math.isfinite(value) or value <= 0
               for value in (self.policy_execution_timeout_s,
                             self.policy_stop_timeout_s)):
            raise ValueError('Policy execution timeouts must be positive')

    def _policy_is_shutdown(self):
        import rospy

        return rospy.is_shutdown()

    def _policy_publish_rate(self):
        import rospy

        return rospy.Rate(self.publish_rate)

    def _policy_execution_cancelled(self):
        return (self._policy_stop_event.is_set() or self._policy_is_shutdown())

    def _policy_trajectory_options(self):
        return ({
            'stop_event': self._policy_stop_event
        } if getattr(self, 'policy', None) is not None else {})

    def _inference_context(self):
        rtc = getattr(self, 'rtc_config', None) or {}
        use_vjp = (
            rtc.get('enabled', False)
            and rtc.get('method', 'prefix') == 'guidance'
            and rtc.get('use_vjp', False))
        return torch.no_grad() if use_vjp else torch.inference_mode()

    def _remaining_rtc_actions(self, previous, timestamp, dt):
        """Use actual dispatch indices in policy mode, never elapsed time."""
        from ..utils.trajectory_utils import resample_remaining

        raw = previous.raw_actions
        if raw.ndim == 3:
            raw = raw[0]
        if self.policy is not None:
            return raw[previous.executed_steps:]
        offset = (timestamp - previous.action_timestamp) / dt
        return resample_remaining(raw, offset)

    def _rebase_prefix(self, remaining, previous_state, current_state):
        """Preserve absolute targets when relative actions change anchor."""
        denormalizer = self.denormalize_action
        mask = getattr(denormalizer, 'delta_action_mask', None)
        if mask is None or not np.any(mask):
            return remaining
        if getattr(denormalizer, 'clip_normalized_action', False):
            raise ValueError('RTC delta rebasing requires unclipped action '
                             'denormalization')

        if self._rtc_action_scale is None:
            probes = np.stack((np.zeros(remaining.shape[-1], dtype=np.float32),
                               np.ones(remaining.shape[-1], dtype=np.float32)))
            decoded = denormalizer(
                dict(action=probes[None], state=np.zeros_like(previous_state)))
            scale = decoded[1] - decoded[0]
            if not np.all(np.isfinite(scale[mask])) or np.any(
                    scale[mask] == 0):
                raise ValueError('RTC delta-action scales must be finite and '
                                 'nonzero')
            self._rtc_action_scale = scale

        shift = np.asarray(previous_state) - np.asarray(current_state)
        permutation = getattr(denormalizer, 'state_permutation', None)
        if permutation is not None:
            shift = shift[permutation]
        indices = np.flatnonzero(mask)
        rebased = remaining.copy()
        rebased[:, indices] += shift[indices] / self._rtc_action_scale[indices]
        return rebased

    def _stop_policy_execution(self):
        self._policy_stop_event.set()
        stop = getattr(self.ros_operator, 'stop_trajectory', None)
        if not callable(stop):
            raise ValueError('Policy inference requires stop_trajectory')
        stop()
        # A stop request is not evidence that a background sender has exited.
        # Join every sender before capturing another snapshot/resetting a
        # prefix.
        threads = (self._policy_actor,
                   getattr(self.ros_operator, '_traj_thread', None))
        for thread in threads:
            if thread is None or thread is threading.current_thread():
                continue
            thread.join(self.policy_stop_timeout_s)
            if thread.is_alive():
                raise TimeoutError('Robot actor did not stop; refusing '
                                   'to replan or publish another chunk')

    def _execute_policy_actions(self, actions, rate):
        """Dispatch on one acknowledged actor, with a planning barrier.

        Robot hooks run their synchronous send path on this actor. This also
        supports async/RTC runners without untracked operator queues. No
        planner snapshot overlaps action publication. RTC retains only the
        unexecuted prediction suffix of the SAME active subtask.
        """
        result = {}
        self._policy_stop_event = threading.Event()

        def execute():
            try:
                result['published'] = self._execute_actions(actions, rate)
            except BaseException as exc:
                result['error'] = exc

        actor = threading.Thread(
            target=execute, daemon=True, name='fluxvla-policy-actor')
        self._policy_actor = actor
        actor.start()
        deadline = time.monotonic() + self.policy_execution_timeout_s
        try:
            while actor.is_alive():
                actor.join(0.01)
                if self._policy_is_shutdown() or self._poll_keyboard_pause():
                    self._stop_policy_execution()
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('Policy action dispatch timed out')
            if 'error' in result:
                raise result['error']
            return result['published']
        finally:
            if actor.is_alive():
                self._stop_policy_execution()
            if not actor.is_alive():
                self._policy_actor = None

    def _reset_policy_model_history(self):
        self._stop_policy_execution()
        self.reset_inference_history()
        self._policy_new_segment = True
        reset = getattr(self.vla, 'reset_inference_history', None)
        if callable(reset):
            reset()

    def _policy_inputs(self, observation):
        self._action_ctx.instruction = observation['task_description']
        observation = dict(observation)
        observation['is_new_episode'] = (
            observation.get('is_new_episode', False)
            or self._policy_new_segment)
        self._policy_new_segment = False
        return self._preprocess_observation(observation['task_description'],
                                            observation)

    def _policy_predict(self, **inputs):
        # Remote responses are already native actions. Some robot overrides
        # directly access self.vla, so use the shared transport explicitly.
        if self._use_remote:
            self._action_ctx.inference_start = time.time()
            return self._predict_action_remote(inputs)
        return self._predict_action(inputs)

    def _policy_actions(self, raw_actions, *, raw_state=None):
        # Preserve each robot's delta/gripper processing. The legacy remote
        # postprocessor skips denormalization, avoiding a second conversion.
        actions = self._postprocess_actions(raw_actions)
        horizon = getattr(self, 'execute_horizon', None)
        if horizon is not None:
            actions = actions[:horizon]
        if (not isinstance(actions, np.ndarray) or actions.ndim != 2
                or not actions.size or not np.isfinite(actions).all()):
            raise ValueError(
                'Policy must produce finite native [T, A] actions')
        return actions, []

    def _infer_and_execute_policy(self, observation_id, rate, remaining_steps):
        self._validate_policy_execution()
        self._stop_policy_execution()
        self._action_ctx = SimpleNamespace()
        observation = self.update_observation_window()
        captured_at = time.monotonic()
        observation = copy.deepcopy(observation)
        output = self.step_policy(
            observation, observation_id, environment=self.ros_operator)
        overwatch.info('Policy: ' +
                       json.dumps(output.event(), ensure_ascii=False))
        if output.status != 'ready':
            self._stop_policy_execution()
            return output, 0
        try:
            if time.monotonic(
            ) - captured_at > self.policy_max_observation_age_s:
                raise TimeoutError(
                    'Observation expired during policy inference')
            if self._policy_is_shutdown() or self._poll_keyboard_pause():
                raise InterruptedError('Stopped before action publication')
        except Exception:
            self.acknowledge_policy(0)
            self._stop_policy_execution()
            raise
        actions = output.actions[:remaining_steps]
        try:
            published = self._execute_policy_actions(
                actions, rate) if len(actions) else 0
        except BaseException:
            self.acknowledge_policy(0)
            self._stop_policy_execution()
            raise
        # None is not evidence that a trajectory was executed in full.
        if type(published) is not int or not 0 <= published <= len(actions):
            self._stop_policy_execution()
            raise ValueError(
                'Executor must report the number of published steps')
        self.acknowledge_policy(published)
        self._action_ctx.executed_steps = published
        self._prev_ctx = self._action_ctx
        return output, published

    def _run_policy_episode(self, default_instruction, *, instructions=None):
        rate = self._policy_publish_rate()
        self._validate_policy_execution()
        self._stop_policy_execution()
        if instructions is None:
            instructions = self._get_user_task_instruction(default_instruction)
        self.reset_inference_history()
        self._policy_new_segment = True
        goal = None
        observation_id = published_steps = 0
        try:
            # Preserve the operator-selected chunk count. A repeated goal
            # keeps the same subtask; a changed goal starts a new session.
            for instruction in instructions:
                if self._policy_is_shutdown() or (
                        self.max_publish_step
                        and published_steps >= self.max_publish_step):
                    break
                if goal != instruction:
                    self.reset_policy(instruction)
                    goal = instruction
                    observation_id = 0
                output, sent = self._infer_and_execute_policy(
                    observation_id, rate,
                    (self.max_publish_step -
                     published_steps if self.max_publish_step else None))
                observation_id += 1
                published_steps += sent
                if output.status not in {'ready', 'waiting', 'rejected'}:
                    break
                if ((output.status == 'ready'
                     and self._policy_stop_event.is_set())
                        or self._poll_keyboard_pause()):
                    break
                if output.status != 'ready':
                    # Obtain a new snapshot on the next iteration, not a
                    # second reading of the frozen pre-planning observation.
                    time.sleep(self.policy_poll_interval_s)
        except (InterruptedError, KeyboardInterrupt):
            overwatch.info(
                'Policy episode cancelled before further publication')
        finally:
            self._stop_policy_execution()
            self.reset_inference_history()

    def _init_zmq_client(self, cfg: Dict):
        """Initialize ZMQ client for remote inference.

        Args:
            cfg (Dict): Remote inference config with keys server_host,
                server_port, timeout_s, serializer, compress,
                enable_profiling.
        """
        import zmq

        host = cfg.get('server_host', 'localhost')
        port = cfg.get('server_port', 5555)
        timeout_s = cfg.get('timeout_s', 30.0)
        serializer = cfg.get('serializer', 'msgpack')
        assert serializer in ('msgpack', 'protobuf'), \
            f"serializer must be 'msgpack' or 'protobuf', got '{serializer}'"

        self._serializer = serializer
        self._compress = cfg.get('compress', True)
        self._server_address = f'tcp://{host}:{port}'
        self._enable_profiling = cfg.get('enable_profiling', True)

        self._zmq_context = zmq.Context()
        self._zmq_socket = self._zmq_context.socket(zmq.REQ)
        self._zmq_socket.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self._zmq_socket.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
        self._zmq_socket.connect(self._server_address)
        self._zmq_lock = threading.Lock()

        self._call_count = 0
        self._t_serialize = 0.0
        self._t_zmq = 0.0
        self._t_deserialize = 0.0
        self._t_total = 0.0
        self._t_server_infer = 0.0
        self._t_network = 0.0
        self._payload_bytes = 0
        self._resp_bytes = 0
        self.last_profile = {}

    def ping(self) -> bool:
        """Health-check the remote ZMQ server."""
        if not self._use_remote:
            return False
        import msgpack
        import zmq
        try:
            request = msgpack.packb({'endpoint': 'ping'})
            with self._zmq_lock:
                self._zmq_socket.send(request)
                raw = self._zmq_socket.recv()
            resp = msgpack.unpackb(raw, raw=False)
            return resp.get('status') == 'ok'
        except zmq.error.ZMQError:
            return False

    def _apply_jpeg_compression(self, img: np.ndarray) -> np.ndarray:
        """Apply JPEG compression and decompression to image.

        This transformation aligns the inference images with training data
        by applying the same JPEG compression artifacts that may have been
        present during dataset collection.

        Args:
            img (np.ndarray): Input BGR image array.

        Returns:
            np.ndarray: JPEG-processed BGR image array.
        """
        encoded_img = cv2.imencode('.jpg', img)[1].tobytes()
        decoded_img = cv2.imdecode(
            np.frombuffer(encoded_img, np.uint8), cv2.IMREAD_COLOR)
        return decoded_img

    def _get_task_description(self, task_id: str) -> str:
        """Get task description for given task ID.

        Args:
            task_id (str): Task identifier string.

        Returns:
            str: Human-readable task description.
        """
        return self.task_descriptions.get(
            task_id, 'place it in the brown paper bag with right arm')

    def execute_task_pose(self, task_id: str):
        """Execute pose sequence for a specific task.

        Base implementation does nothing.  Subclasses should override to
        implement robot-specific pose execution.

        Args:
            task_id (str): Task identifier string.
        """
        if task_id in self.task_pose_sequences:
            overwatch.info(f'Executing pose sequence for task {task_id}')

    def run_setup(self):
        """Set up the inference environment.

        In local mode, configures the model for evaluation, moves it to
        GPU, and sets random seeds.  In remote mode, pings the ZMQ
        server to verify connectivity.
        """
        if not self._use_remote and self.vla is None:
            raise ValueError(
                'Local inference requires cfg.inference_model before '
                'run_setup; use remote_inference for a remote policy.')
        if self.policy_requested:
            self._validate_policy_execution()
            if not callable(
                    getattr(self.ros_operator, 'stop_trajectory', None)):
                raise ValueError('Policy inference requires stop_trajectory')
        set_seed_everywhere(self.seed)
        if self._use_remote:
            if not self.ping():
                raise ConnectionError(
                    f'Cannot reach VLA server at {self._server_address}')
            overwatch.info(f'Remote server OK at {self._server_address}. '
                           f'Seed set to {self.seed}')
        else:
            self.vla.eval()
            if self.enable_mixed_precision and not self.keep_params_fp32:
                self.vla.to(device='cuda', dtype=self.mixed_precision_dtype)
            else:
                if self.vla.__class__.__name__ in (
                        'PI05FlowMatchingInference',
                        'PI05FlowMatchingRTCInference'):
                    pass
                else:
                    self.vla.cuda()
            overwatch.info(
                f'Model loaded (dtype={self.mixed_precision_dtype}). '
                f'Seed set to {self.seed}')

    def run(self,
            initial_instruction:
            str = 'place it in the brown paper bag with right arm'):
        """Run the main inference loop.

        Executes continuous robotic manipulation tasks based on vision-language
        instructions. The loop handles task selection, action prediction,
        and robot control with proper error handling and user interaction.

        Args:
            initial_instruction (str, optional): Default task instruction.
                Defaults to 'place it in the brown paper bag with right arm'.

        Note:
            This method runs indefinitely until ROS shutdown is requested.
            It provides interactive task selection and automatic robot
            control based on VLA model predictions.
        """
        import rospy

        overwatch.info('Starting inference runner')

        # Main inference loop
        with self._inference_context():
            while not rospy.is_shutdown():
                self._run_episode(initial_instruction)

    def _run_episode(self, default_instruction: str):
        """Run configured policy, or retain the original four-phase loop."""
        import rospy

        if self.policy is not None:
            return self._run_policy_episode(default_instruction)

        t = 0
        rate = rospy.Rate(self.publish_rate)

        while t < self.max_publish_step and not rospy.is_shutdown():
            instructions = self._get_user_task_instruction(default_instruction)
            self._prev_ctx = None
            for instruction in instructions:
                self._action_ctx = SimpleNamespace()
                self._action_ctx.instruction = instruction
                inputs = self._preprocess(instruction)

                with torch.autocast(
                        'cuda',
                        dtype=self.mixed_precision_dtype,
                        enabled=(self.enable_mixed_precision
                                 and not self._use_remote)):
                    raw_action = self._predict_action(inputs)
                actions = self._postprocess_actions(raw_action)
                self._execute_actions(actions, rate)

                if self._poll_keyboard_pause():
                    self.reset_inference_history()
                    overwatch.info('Paused after the current action chunk; '
                                   'waiting for the next instruction.')
                    return

                self._prev_ctx = self._action_ctx
                t += (
                    getattr(self, 'execute_horizon', None)
                    or self.action_chunk)
                overwatch.info(f'Published Step {t}')

    def _preprocess(self, instruction: str) -> dict:
        """Observe environment and build model inputs.

        In local mode, runs the dataset transform pipeline.  In remote
        mode, returns raw observation for server-side preprocessing.

        Args:
            instruction (str): Task description for this chunk.

        Returns:
            dict: Model-ready inputs (local) or raw obs (remote).
        """
        obs = self.update_observation_window()
        return self._preprocess_observation(instruction, obs)

    def _preprocess_observation(self, instruction: str, observation: dict):
        """Preprocess the same snapshot used by a high-level planner.

        Keep observation capture separate so hierarchical inference cannot
        silently re-observe after committing a decision for an older scene.
        The instruction is already validated and rendered by the caller.
        """
        obs = dict(observation)
        if obs.get('qpos') is not None:
            self._action_ctx.state = np.asarray(obs['qpos']).copy()
        obs['task_description'] = instruction
        if self._use_remote:
            obs['unnorm_key'] = self.task_suite_name
            return obs
        return self.dataset(obs)

    def _predict_action(self, inputs: dict):
        """Run model inference to produce actions.

        Dispatches to local model or remote ZMQ server depending on
        ``self._use_remote``.

        Args:
            inputs (dict): Model inputs from _preprocess.

        Returns:
            torch.Tensor: Action tensor.
        """
        if self._use_remote:
            return self._predict_action_remote(inputs)
        return self.vla.predict_action(**inputs)

    def _predict_action_remote(self, inputs: dict):
        """Send observation to remote server and receive action tensor.

        Handles serialization, ZMQ round-trip, deserialization, and
        latency profiling.

        Args:
            inputs (dict): Raw observation dict with unnorm_key.

        Returns:
            torch.Tensor: Action tensor from remote server.
        """
        from .serving.serializers import (FORMAT_PROTOBUF,
                                          decode_predict_response,
                                          encode_predict_request)

        t_total_start = time.perf_counter()
        unnorm_key = inputs.pop('unnorm_key', '')

        t0 = time.perf_counter()
        obs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                obs[k] = v.cpu().numpy()
            else:
                obs[k] = v
        request = encode_predict_request(
            obs,
            str(unnorm_key),
            fmt=self._serializer,
            compress=self._compress)
        payload_size = len(request)
        t_serialize = time.perf_counter() - t0

        t1 = time.perf_counter()
        with self._zmq_lock:
            self._zmq_socket.send(request)
            raw_response = self._zmq_socket.recv()
        fmt_tag = FORMAT_PROTOBUF if self._serializer == 'protobuf' else 0
        response = decode_predict_response(raw_response, fmt=fmt_tag)
        t_zmq = time.perf_counter() - t1

        if isinstance(response, dict) and 'error' in response:
            raise RuntimeError(f"ZMQ server error: {response['error']}")

        t2 = time.perf_counter()
        action_buf = io.BytesIO(response['action_data'])
        arr = np.load(action_buf, allow_pickle=False)
        actions = torch.from_numpy(arr.copy())
        t_deserialize = time.perf_counter() - t2

        t_total = time.perf_counter() - t_total_start
        server_infer = response.get('infer_time', 0.0)
        resp_size = len(raw_response)
        t_network = t_zmq - server_infer

        self.last_profile = {
            'serialize_ms': t_serialize * 1000,
            'zmq_roundtrip_ms': t_zmq * 1000,
            'server_infer_ms': server_infer * 1000,
            'network_ms': t_network * 1000,
            'deserialize_ms': t_deserialize * 1000,
            'total_ms': t_total * 1000,
            'payload_kb': payload_size / 1024,
            'response_kb': resp_size / 1024,
        }

        if self._enable_profiling:
            self._call_count += 1
            self._t_serialize += t_serialize
            self._t_zmq += t_zmq
            self._t_deserialize += t_deserialize
            self._t_total += t_total
            self._t_server_infer += server_infer
            self._t_network += t_network
            self._payload_bytes += payload_size
            self._resp_bytes += resp_size

            if self._call_count % 50 == 0:
                n = self._call_count
                overwatch.info(
                    f'[RemoteInference] calls={n}  '
                    f'avg_total={self._t_total/n*1000:.1f}ms  '
                    f'avg_serialize={self._t_serialize/n*1000:.1f}ms  '
                    f'avg_zmq={self._t_zmq/n*1000:.1f}ms  '
                    f'avg_server={self._t_server_infer/n*1000:.1f}ms  '
                    f'avg_network={self._t_network/n*1000:.1f}ms  '
                    f'avg_deser={self._t_deserialize/n*1000:.1f}ms  '
                    f'avg_payload={self._payload_bytes/n/1024:.0f}KB  '
                    f'avg_resp={self._resp_bytes/n/1024:.0f}KB')

        return actions

    def _postprocess_actions(self, raw_action):
        """Denormalize raw actions into robot command space.

        In remote mode the server already denormalized, so this just
        converts to numpy and truncates.

        Args:
            raw_action (torch.Tensor): Action tensor from _predict_action.

        Returns:
            np.ndarray: Denormalized actions, truncated to action_chunk.
        """
        action_numpy = raw_action.float().cpu().numpy()
        if self._use_remote:
            return action_numpy[:self.action_chunk]
        denormalized = self.denormalize_action(
            dict(
                action=action_numpy,
                state=getattr(self._action_ctx, 'state', None)))
        return denormalized[:self.action_chunk]

    def reset_inference_history(self) -> None:
        """Discard temporal state after an out-of-band robot reset.

        Evaluation resets move the robot independently of the policy.  The
        previous action context and observation window therefore no longer
        describe the current robot state and must not be used for the next
        inference chunk.
        """
        self._prev_ctx = None
        self._action_ctx = SimpleNamespace()
        self.observation_window = None

    def _poll_keyboard_pause(self) -> bool:
        """Return True when the terminal requests a pause after this chunk.

        A terminal is line-buffered, so type ``p`` and press Enter while a
        chunk is running. The command is consumed after that chunk completes;
        no asynchronous input thread is required.
        """
        if not sys.stdin.isatty():
            return False
        try:
            readable, _, _ = select.select([sys.stdin], [], [], 0)
        except (OSError, ValueError):
            return False
        if not readable:
            return False

        command = sys.stdin.readline().strip().lower()
        return command == self._PAUSE_COMMAND

    def _get_user_task_instruction(self, default_instruction: str) -> str:
        """Get task instruction from user input.

        Args:
            default_instruction (str): Default instruction if no valid input.

        Returns:
            str: Task instruction string.
        """
        task_id = input('Enter task ID (or press Enter for default): ').strip()
        if task_id == '0':
            # Reset to preparation pose
            self._move_to_prepare_pose()
            task_id = input('Enter task ID after reset: ').strip()

        if task_id in self.task_pose_sequences:
            self.execute_task_pose(task_id)
            input('Enter task ID (or press Enter for default): ').strip()

        num_times = int(input('Number of times to repeat the task: '))
        task_description = self._get_task_description(task_id)
        return [task_description] * num_times

    def get_observation_statistics(self) -> Dict:
        """Get statistics about current observation data.

        Returns:
            Dict: Statistics including queue lengths and timing information
        """
        if self.observation_window is None:
            return {'status': 'not_initialized'}

        return {
            'window_length': len(self.observation_window),
            'window_maxlen': self.observation_window.maxlen,
            'has_current_obs': len(self.observation_window) > 0,
            'camera_names': self.camera_names,
            'state_dim': self.state_dim,
            'action_chunk': self.action_chunk,
        }

    def cleanup(self):
        """Clean up resources and shutdown gracefully.

        Releases ZMQ resources in remote mode, clears observation window
        and action context.
        """
        overwatch.info('Cleaning up BaseInferenceRunner')
        if self.policy is not None:
            self._stop_policy_execution()
        self.release_policy()
        if self._use_remote:
            import zmq
            if hasattr(self, '_zmq_socket') and not self._zmq_socket.closed:
                self._zmq_socket.setsockopt(zmq.LINGER, 0)
                self._zmq_socket.close()
            if hasattr(self, '_zmq_context'):
                self._zmq_context.term()
        self._prev_ctx = None
        self._action_ctx = SimpleNamespace()
        if self.observation_window is not None:
            self.observation_window.clear()

        overwatch.info('BaseInferenceRunner cleanup completed')

    # Abstract methods that subclasses must implement
    def get_ros_observation(self):
        """Get synchronized observation data from ROS topics.

        This method should be implemented by subclasses to handle
        robot-specific observation collection.

        Returns:
            Tuple: Robot-specific observation data.
        """
        raise NotImplementedError(
            'Subclasses must implement get_ros_observation method')

    def update_observation_window(self) -> Dict:
        """Update the observation window with latest sensor data.

        This method should be implemented by subclasses to handle
        robot-specific observation window management.

        Returns:
            Dict: Latest observation data.
        """
        raise NotImplementedError(
            'Subclasses must implement update_observation_window method')

    def _execute_actions(self, actions: np.ndarray, rate):
        """Execute a sequence of robot actions.

        This method should be implemented by subclasses to handle
        robot-specific action execution.

        Args:
            actions (np.ndarray): Array of denormalized robot actions
            rate: ROS rate limiter for action timing

        Policy-enabled executors must return an integer count of published
        command steps (including partial/zero execution), not physical task
        completion. Async submission alone cannot acknowledge execution.
        """
        raise NotImplementedError(
            'Subclasses must implement _execute_actions method')
