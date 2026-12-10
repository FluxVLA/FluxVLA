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

# Explicit ROS client runtime; training/model registration remains in full mode.
if _os.environ.get("FLUXVLA_RUNTIME") == "remote-franka":
    from .base_operator import BaseOperator
    from .franka_operator import FrankaOperator
    from .franka_dual_operator import FrankaDualOperator
else:
    from .aloha_operator import AlohaOperator  # noqa: F401, F403
    from .base_operator import BaseOperator  # noqa: F401, F403
    from .fluxbisim_aloha_operator import AlohaOperatorSim  # noqa: F401, F403
    from .franka_dual_operator import FrankaDualOperator  # noqa: F401, F403
    from .franka_operator import FrankaOperator  # noqa: F401, F403
    from .oli_operator import OliOperator  # noqa: F401, F403
    from .rebot_dual_operator import RebotDualOperator  # noqa: F401, F403
    from .tron2_operator import Tron2Operator  # noqa: F401, F403
    from .ur_operator import UROperator  # noqa: F401, F403
