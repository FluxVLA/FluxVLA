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

import os as _os

# ROS client runtime; full mode retains model and training registration.
if _os.environ.get('FLUXVLA_RUNTIME') == 'remote-franka':
    from .franka_inference_runner import FrankaInferenceRunner
else:
    from ..utils.heterogeneous_runtime import \
        is_heterogeneous_torch_distributed_error
    from .aloha_inference_runner import \
        AlohaInferenceRunner  # noqa: F401, F403
    from .aloha_rtc_inference_runner import \
        AlohaRTCInferenceRunner  # noqa: F401, F403
    from .base_eval_runner import BaseEvalRunner  # noqa: F401, F403
    from .base_train_runner import BaseTrainRunner  # noqa: F401, F403
    from .ddp_train_runner import DDPTrainRunner  # noqa: F401, F403
    from .fluxbisim_aloha_inference_runner import \
        AlohaInferenceRunnerSim  # noqa: F401, F403
    from .fluxbisim_base_inference_runner import \
        BaseInferenceRunnerSim  # noqa: F401, F403
    from .franka_inference_runner import \
        FrankaInferenceRunner  # noqa: F401, F403
    from .serving.serving_runner import \
        FluxVLAServingRunner  # noqa: F401, F403
    from .textvqa_eval_runner import TextVQAEvalRunner  # noqa: F401, F403

    try:
        from .fsdp_train_runner import FSDPTrainRunner  # noqa: F401, F403
    except ImportError as exc:
        if not is_heterogeneous_torch_distributed_error(exc):
            raise

    try:
        from .rlinf_train_runner import RLinfTrainRunner  # noqa: F401, F403
    except ImportError as exc:
        if exc.name != 'rlinf':
            raise

    from .oli_inference_runner import OliInferenceRunner  # noqa: F401, F403
    from .oli_rtc_inference_runner import \
        OliRTCInferenceRunner  # noqa: F401, F403
    from .rebot_dual_inference_runner import \
        RebotDualInferenceRunner  # noqa: F401, F403
    from .rebot_dual_rtc_inference_runner import \
        RebotDualRTCInferenceRunner  # noqa: F401, F403
    from .tron2_inference_runner import \
        Tron2InferenceRunner  # noqa: F401, F403
    from .tron2_rtc_inference_runner import \
        Tron2RTCInferenceRunner  # noqa: F401, F403
    from .ur_inference_runner import URInferenceRunner  # noqa: F401, F403
    from .ur_rtc_inference_runner import \
        URRTCInferenceRunner  # noqa: F401, F403

    from .robotwin_eval_runner import (  # noqa: F401, F403  # isort: skip
        RobotwinEvalRunner)

    try:
        from .libero_eval_runner import LiberoEvalRunner  # noqa: F401, F403
    except ModuleNotFoundError as exc:
        if exc.name not in {'libero', 'robosuite', 'bddl'}:
            raise

    try:
        from .robocasa_eval_runner import \
            RobocasaEvalRunner  # noqa: F401, F403
    except ModuleNotFoundError as exc:
        if exc.name not in {'gymnasium', 'mujoco', 'robocasa', 'robosuite'}:
            raise
