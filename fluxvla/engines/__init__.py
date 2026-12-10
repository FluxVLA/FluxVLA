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

from .utils import *  # noqa: F401, F403
from .utils.heterogeneous_runtime import import_heterogeneous_runtime_symbols

import os as _os

# Explicit ROS client runtime; training/model registration remains in full mode.
if _os.environ.get("FLUXVLA_RUNTIME") == "remote-franka":
    from .operators import *  # noqa: F401, F403
    from .runners import *  # noqa: F401, F403
else:
    import_heterogeneous_runtime_symbols(__name__, globals(), {
        'metrics': None,
        'operators': None,
        'processors': None,
        'runners': None,
    })
