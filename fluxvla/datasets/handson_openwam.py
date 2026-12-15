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
"""OpenWAM camera-frame physical EEF58 and normalized Alpha80 I/O."""
import html
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from PIL import Image

from fluxvla.engines import DATASETS, TRANSFORMS

# Left and right wrist position, two rotation columns, then 20 finger joints.
_ACTIVE = np.zeros(80, dtype=bool)
_ACTIVE[np.r_[0:9, 10:30, 34:43, 44:64]] = True
_SCALED = np.r_[0:3, 9:29, 29:32, 38:58]


def _bounds(path, field):
    stats = json.loads(Path(path).read_bytes())
    entry = stats.get('norm_stats', stats)[field]
    bounds = np.asarray([entry['min'], entry['max']], dtype=np.float32)
    if bounds.shape != (2, 58) or not np.isfinite(bounds).all():
        raise ValueError(f'Expected 58 finite {field} min/max values')
    low, high = bounds[:, _SCALED]
    return low, np.maximum(high - low, np.float32(1e-6))


@DATASETS.register_module()
class HandsOnOpenWAMInputs:
    """Prepare the three RGB views, prompt, and physical camera EEF58 state.

    Args:
        norm_stats: Evaluation normalization JSON distributed with the model.
        tokenizer_path: Released UMT5 SentencePiece vocabulary.
    """

    def __init__(self, norm_stats, tokenizer_path):
        self.low, self.span = _bounds(norm_stats, 'state')
        self.tokenizer = spm.SentencePieceProcessor(
            model_file=str(Path(tokenizer_path).expanduser()))

    def __call__(self, observation):
        """Return one mosaic and a batch of one normalized Alpha80 state."""
        state = np.asarray(observation['state'])
        if state.shape != (
                58,
        ) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('Expected finite float32 camera EEF58 state')
        physical = state.copy()
        physical[_SCALED] = np.clip(
            2 * (state[_SCALED] - self.low) / self.span - 1, -1, 1)
        alpha = np.zeros((1, 80), np.float32)
        alpha[0, _ACTIVE] = physical
        mosaic = Image.new('RGB', (320, 384))
        for key, (left, top, width, height) in (
            ('front', (0, 0, 320, 256)),
            ('wrist_left', (0, 256, 160, 128)),
            ('wrist_right', (160, 256, 160, 128)),
        ):
            frame = np.asarray(observation[key])
            if frame.ndim != 3 or frame.shape[
                    -1] != 3 or frame.dtype != np.uint8:
                raise ValueError(f'Expected HWC uint8 RGB for {key}')
            source = Image.fromarray(frame)
            scale = min(width / source.width, height / source.height)
            shape = tuple(max(1, round(n * scale)) for n in source.size)
            tile = source.resize(shape, Image.Resampling.BILINEAR)
            mosaic.paste(tile, (left + (width - tile.width) // 2, top +
                                (height - tile.height) // 2))
        image = torch.from_numpy(np.array(mosaic)).permute(2, 0, 1).float()
        prompt = ' '.join(
            html.unescape(html.unescape(
                observation['task_description'])).split())
        ids = self.tokenizer.encode(prompt)[:511] + [self.tokenizer.eos_id()]
        tokens = torch.full((1, 512),
                            self.tokenizer.pad_id(),
                            dtype=torch.long)
        tokens[0, :len(ids)] = torch.tensor(ids)
        mask = torch.arange(512)[None] < len(ids)
        return dict(
            image=image.div_(255).mul_(2).sub_(1).unsqueeze(0),
            lang_tokens=tokens,
            lang_masks=mask,
            proprio=torch.from_numpy(alpha),
            active_mask=torch.from_numpy(_ACTIVE.copy()))


@TRANSFORMS.register_module()
class DenormalizeHandsOnOpenWAM:
    """Restore physical camera EEF58 in a normalized Alpha80 action chunk.

    Args:
        norm_stats: Original evaluation normalization JSON. Positions and
            fingers use action bounds. The two rotation columns stay unscaled.
    """

    def __init__(self, norm_stats):
        self.low, self.span = _bounds(norm_stats, 'actions')

    def __call__(self, sample):
        """Return the left-first physical EEF58 chunk for FluxThemis."""
        actions = np.asarray(sample['action'], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[-1] != 80 or not np.isfinite(
                actions).all():
            raise ValueError('Expected a finite [T, 80] OpenWAM action chunk')
        result = actions[:, _ACTIVE].copy()
        result[:,
               _SCALED] = (result[:, _SCALED] + 1) * 0.5 * self.span + self.low
        return result
