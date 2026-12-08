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
"""One CPU policy update with PEAR's Stage 1 simulator and patched verl."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from mmengine import Config
from omegaconf import OmegaConf
from pear.agent_loop.dataset import EpisodeDataset
from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.libero.env import LiberoEnv
from PIL import ImageStat
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import (compute_grpo_outcome_advantage,
                                         compute_policy_loss_bypass_mode)
from verl.trainer.ppo.score_centering import score_centering_correction
from verl.workers.config import ActorConfig, PolicyLossConfig

from fluxvla.engines.runners.pear_rl_train_runner import should_dapo_keep_group

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'configs/pear/rl/stage1_libero.py'
DEMO = ROOT / 'configs/pear/rl/debug/libero_object_8_trial_0.json'


def policy_input(observation):
    """Two cameras' mean RGB and the seven normalized Panda quantities."""
    values = [
        v / 255 for im in observation['images']
        for v in ImageStat.Stat(im).mean
    ]
    arm = observation['state']['arm']
    values.extend(arm[k] / 100 for k in ('x', 'y', 'z'))
    values.extend(arm[k] / math.pi for k in ('roll', 'pitch', 'yaw'))
    values.append(observation['state']['gripper']['width'] / 8)
    return torch.tensor(values, dtype=torch.float32)


def rollout(env_args, demo_actions, actor, generator, run_dir, index):
    episode = Episode(env_args)
    env = LiberoEnv(**env_args)
    observation = env.rollout([], None)
    grip_turn = next(i for i, a in enumerate(demo_actions)
                     if a['gripper']['width'] < 0)
    decision = None
    print(f"Episode {index}: {observation['instruction']}", flush=True)

    while not episode.done:
        turn = episode.num_chunks
        if turn < len(demo_actions):
            action = demo_actions[turn]
        else:
            # After a missed grasp, traverse above the table until LIBERO's own
            # horizon.
            arm = observation['state']['arm']
            action = {
                'arm':
                dict(
                    x=0,
                    y=-30 if arm['y'] > 0 else 30,
                    z=max(0, 25 - arm['z']),
                    roll=0,
                    pitch=0,
                    yaw=0),
                'gripper': {
                    'width': 0
                },
            }

        if turn == grip_turn:
            features = policy_input(observation)
            for camera, image in zip(env.CAMERAS, observation['images']):
                image.save(run_dir / f'episode-{index}-{camera}.png')
            with torch.no_grad():
                sampler_head = actor(features).log_softmax(dim=-1)
                choice = torch.multinomial(
                    sampler_head.exp(), 1, generator=generator).item()
            decision = features, choice, sampler_head
            width = abs(action['gripper']['width'])
            action = {**action, 'gripper': {'width': (-width, width)[choice]}}

        JsonBlockProtocol.check_action(action, env.SCHEMA)
        observation = env.rollout(episode.actions, action)
        episode.update(observation)
        print(
            f'  turn {turn + 1}: {len(episode.actions)} native steps, '
            f"{observation['outcome']}, reward {episode.chunk_rewards[-1]:g}",
            flush=True)

    if decision is None:
        raise RuntimeError('LIBERO ended before the sampled gripper action.')
    return (*decision, episode, observation['outcome'])


def train_group(actor, trajectories):
    features, choices, sampler_heads, episodes, outcomes = zip(*trajectories)
    rewards = [float(episode.success) for episode in episodes]
    summary = dict(
        choices=list(choices),
        rewards=rewards,
        outcomes=list(outcomes),
        native_steps=[len(e.actions) for e in episodes],
        chunk_rewards=[e.chunk_rewards for e in episodes])
    summary['kept_by_dapo'] = should_dapo_keep_group(rewards)
    if not summary['kept_by_dapo']:
        return summary

    # Each episode has exactly one sampled decision. Scripted moves have no
    # policy loss.
    tokens = torch.tensor(choices).unsqueeze(1)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    advantages, _ = compute_grpo_outcome_advantage(
        torch.tensor(rewards).unsqueeze(1),
        mask,
        index=np.zeros(len(rewards), dtype=int))
    features = torch.stack(features)
    trainer_head = actor(features).log_softmax(dim=-1)
    sampler_head = torch.stack(sampler_heads)
    correction, _, _ = score_centering_correction(trainer_head, sampler_head,
                                                  torch.ones_like)
    config = ActorConfig(
        strategy='fsdp2',
        rollout_n=len(episodes),
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(
            loss_mode='bypass_mode',
            rollout_correction=RolloutCorrectionConfig.bypass_pg_sc()),
        loss_agg_mode='token-mean')
    config.global_batch_info.update(
        dp_size=1,
        batch_num_tokens=None,
        global_batch_size=None,
        loss_scale_factor=None)
    loss, _ = compute_policy_loss_bypass_mode(
        sampler_head.gather(1, tokens),
        trainer_head.gather(1, tokens),
        advantages,
        mask,
        'token-mean',
        config,
        sc_correction=correction.unsqueeze(1))
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.01, weight_decay=0)
    before = actor.weight.detach().clone()
    loss.backward()
    grad_norm = actor.weight.grad.norm().item()
    optimizer.step()
    with torch.no_grad():
        summary.update(
            advantages=advantages.flatten().tolist(),
            loss=loss.item(),
            weight_grad_norm=grad_norm,
            weight_delta_max=(actor.weight - before).abs().max().item(),
            p_close_before=sampler_head[0, 0].exp().item(),
            p_close_after=actor(features[0]).softmax(-1)[0].item())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--seed',
        type=int,
        default=1,
        help='Seed for the two on-policy draws.')
    parser.add_argument(
        '--output-dir', type=Path, default=ROOT / 'work_dirs/pear_local/runs')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='grpo-', dir=args.output_dir))
    recipe = Config.fromfile(str(RECIPE))
    demo = json.loads(DEMO.read_text())
    files = [
        str(Path(os.environ['PEAR_ROOT']) / name)
        for name in recipe.data.train_episodes
    ]
    dataset = EpisodeDataset(
        files, tokenizer=None, config=OmegaConf.create({}))
    row = next(
        row for row in dataset
        if json.loads(row['extra_info']['env']) == demo['env'])
    env_args = json.loads(row['extra_info']['env'])
    print(
        f"Stage 1 row {row['index']} of {len(dataset)}, outputs in {run_dir}",
        flush=True)
    actor = torch.nn.Linear(13, 2)
    torch.nn.init.zeros_(actor.weight)
    torch.nn.init.zeros_(actor.bias)
    generator = torch.Generator().manual_seed(args.seed)
    trajectories = [
        rollout(env_args, demo['actions'], actor, generator, run_dir, i)
        for i in range(2)
    ]
    summary = train_group(actor, trajectories)
    summary.update(env=env_args, dataset_index=row['index'], seed=args.seed)
    report = json.dumps(summary, indent=2)
    (run_dir / 'summary.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
