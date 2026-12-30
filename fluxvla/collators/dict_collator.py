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

from collections.abc import Mapping

import numpy as np
import torch

from fluxvla.engines import COLLATORS


@COLLATORS.register_module()
class DictCollator:

    def __init__(self, keys=None, meta_keys=None, left_pad_values=None):
        """
        Args:
            keys (List[str]): Keys that should be stacked
                (e.g., ndarray, tensor).
            meta_keys (List[str]): Keys that should be left
                as list (e.g., strings, info).
        """
        self.keys = keys or []
        self.meta_keys = meta_keys or []
        self.left_pad_values = dict(left_pad_values or {})
        for key, value in self.left_pad_values.items():
            if isinstance(value, Mapping):
                from fluxvla.engines import build_tokenizer_from_cfg
                tokenizer = build_tokenizer_from_cfg(dict(value))
                if tokenizer.pad_token_id is None:
                    raise ValueError(f'Tokenizer for {key} has no pad token')
                self.left_pad_values[key] = int(tokenizer.pad_token_id)
        if not self.left_pad_values.keys() <= set(self.keys):
            raise ValueError('Left-padded fields must be stackable keys')

    def __call__(self, batch):
        """
        Collate function to be passed to DataLoader.
        Args:
            batch (List[Dict]): A list of sample dictionaries
        Returns:
            Dict[str, Any]: A batched dictionary
        """
        collated = {}
        keys = batch[0].keys()

        for key in keys:
            values = [sample[key] for sample in batch]
            first_val = values[0]

            # stack keys
            if key in self.left_pad_values:
                vectors = [torch.as_tensor(value) for value in values]
                if any(vector.ndim != 1 for vector in vectors):
                    raise ValueError(
                        f'{key} must contain one sequence per sample')
                width = max(vector.numel() for vector in vectors)
                collated[key] = torch.stack([
                    torch.nn.functional.pad(
                        vector, (width - vector.numel(), 0),
                        value=self.left_pad_values[key]) for vector in vectors
                ])
            elif key in self.keys:
                if isinstance(first_val, np.ndarray):
                    collated[key] = torch.from_numpy(np.stack(values))
                elif isinstance(first_val, torch.Tensor):
                    collated[key] = torch.stack(values)
                else:
                    raise TypeError(
                        f"Key '{key}' marked as stackable, but got unsupported type {type(first_val)}"  # noqa: E501
                    )

            # meta keys: keep as list
            elif key in self.meta_keys:
                collated[key] = values

            # fallback
            else:
                raise KeyError(
                    f"Key '{key}' is not in keys or meta_keys. Please specify its behavior."  # noqa: E501
                )

        return collated
