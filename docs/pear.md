# FluxVLA × MIT PEAR

FluxVLA natively integrates MIT Han Lab's
[PEAR](https://github.com/mit-han-lab/pear) (*Post-training Engine for Agentic
Robotics: Training Reasoning Models in Simulation to Natively Use Real Robots*,
`Qwen3.8-27B-PEAR` / `Qwen3.8-27B-PEAR-Fast` /
`Qwen3.8-27B-PEAR-LIBERO_only`) across both **multi-turn reasoning inference &
evaluation** (LIBERO and RoboDojo) and **4-stage Agentic RL post-training**.

## 1. Architecture Overview

PEAR generates one JSON action per decision from the instruction, camera images,
robot state and earlier turns. The controller can take several simulator steps
to execute that action. The evaluated policy is the hosted PEAR checkpoint.

| Evaluation entry point                                           | Who drives the episodes                                               | Task source                              |
| ---------------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------- |
| `scripts/eval_pear_robodojo.py`                                  | FluxVLA calls the PEAR policy and steps RoboDojo / Isaac Sim directly | PEAR's `pickup_align_all.json` manifest  |
| `scripts/eval.py` with a PEAR LIBERO config                      | FluxVLA's `LiberoEvalRunner`                                          | Selected LIBERO suite and initial states |
| `scripts/distributed_zmq_server.py` with the PEAR serving config | FluxThemis schedules PEAR episodes and calls FluxVLA over ZMQ         | PEAR's `pickup_align_all.json` manifest  |

The upstream PEAR evaluation program is `pear.eval.embodied`. Its published
Ray recipe and the standalone FluxVLA driver are documented in section 3.2.

Key components in FluxVLA:

- **Protocol (`fluxvla/models/vlas/pear_protocol.py`)**: Exact PEAR
  `JsonBlockProtocol` prompts (`render_pear_system_prompt`,
  `DEFAULT_PEAR_LIBERO_ENV_PROMPT`, `DEFAULT_PEAR_ROBODOJO_ENV_PROMPT`), LIBERO
  `left` ↔ `right` instruction word-swap (`swap_libero_left_right`, matching
  the 180° rotated `agentview` camera), `-0.0`-safe state rounding
  (`round_pear_state`), `<think>` / `reasoning` + fenced JSON delta-by-part
  action parsing (`parse_pear_response`), and `PearEpisodeSession` with
  optional vLLM multimodal `uuid` caching (`use_image_uuid_cache=True`) and
  automatic prefix-cache eviction resend recovery.
- **Controllers (`fluxvla/models/vlas/pear_controllers.py`)**:
  - `PearLiberoMotionController`: Converts relative part deltas
    `{"arm": {"x", "y", "z", "roll", "pitch", "yaw"}, "gripper": {"width"}}`
    (lengths in cm, angles in radians) into closed-loop 20 Hz operational-space
    PD + `opspace_matrices` mass-decoupled 7-DoF actions (`action_horizon=1`
    stepped frame-by-frame via `LiberoEvalRunner` until target reached,
    stalled, or timed out).
  - `PearRobodojoMotionController`: Converts bimanual ARX-X5 relative TCP
    deltas `{"left_arm": ..., "right_arm": ..., "left_gripper": {"width"}, "right_gripper": {"width"}}` in robot centimeters (`ORIGIN_CM = [-45, 0, 76.5]`, `WORLD_TO_ROBOT = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]`, `0.155 m`
    wrist-link-to-TCP offset) into SLERP-interpolated `[T, 16]` wrist-link EE
    chunks (`16 <= T <= 100`, including 15 settling hold steps and latching
    `1.0` open / `0.0` close gripper commands).
- **Model & Datasets (`PearVLA`, `PearLiberoDataset`, `PearRobodojoDataset`)**:
  Registered in `VLAS` (`requires_checkpoint = False`, `stateful_episode = True`) and `DATASETS`.
- **Stateful Serving (`FluxVLAServingRunner`, `FluxVLAInferenceServer`)**:
  Supports checkpoint-free hosted models (`checkpoint_required = False`),
  `preserve_episode_history = True` (`episode_id` + 1-based `sequence`
  tracking), and non-blocking per-`episode_id` worker affinity
  (`sticky_episodes = True`).
- **Agentic RL (`PearRLTrainRunner` + `configs/pear/rl/`)**: Validates and
  launches PEAR's 4-stage critic-free GRPO / `grpo_length_penalty` + DAPO +
  bypass-mode REINFORCE + score-centering curriculum on Ray + FSDP2 + async vLLM.

## 2. Serving PEAR Checkpoints with vLLM

Released HuggingFace checkpoints:

| Model                                      | Target Benchmarks   | Recommended Token Budget |
| ------------------------------------------ | ------------------- | -----------------------: |
| `mit-han-lab/Qwen3.8-27B-PEAR`             | LIBERO + RoboDojo   |                   65,536 |
| `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only` | LIBERO (all suites) |                   65,536 |
| `mit-han-lab/Qwen3.8-27B-PEAR-Fast`\*      | LIBERO + RoboDojo   |                    8,192 |

\* Upstream note (`mit-han-lab/pear` #29): `Qwen3.8-27B-PEAR-Fast` is
temporarily withdrawn on HuggingFace while being retrained; use
`mit-han-lab/Qwen3.8-27B-PEAR` or `mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only`
for immediate evaluation.

Start a high-throughput vLLM OpenAI-compatible server with **MTP speculative
decoding (`SPECULATIVE_TOKENS=3`, `use_local_argmax_reduction=True`)** and
**FluxVLA's portable custom fused kernels** (`PearVLLMWorkerExtension`: FP32
`cos_sin` rotary cache, fused Triton FP32 QK-RMSNorm + 3-D interleaved M-RoPE +
gate split, fused Triton FP32 `attn * sigmoid(gate)` output gate, fused Triton
single-store FP32 SwiGLU `silu_and_mul`, and vLLM V2 GPU model runner with
`FULL_AND_PIECEWISE` CUDA graphs):

```bash
python scripts/pear_vllm_serve.py \
  --model mit-han-lab/Qwen3.8-27B-PEAR \
  --served-model-name qwen3_8_27b \
  --tensor-parallel-size 2 \
  --speculative-tokens 3 \
  --port 8000
```

`scripts/pear_vllm_serve.py` automatically fetches only the ~849 MB frozen
`mtp.*` byte range from `Qwen/Qwen3.8-27B`'s `model-00018-of-00018.safetensors`
via HTTP `Range:` requests, builds a reusable standalone MTP draft checkpoint
(`--mtp-draft-dir`), and shares `embed_tokens` and `lm_head` with the target
model in GPU memory. Works across Ampere (`A800`/`A100`), Hopper (`H100`/`H800`),
and Blackwell (`RTX PRO 5000/6000`, `RTX 5090`, `B200`/`GB300`) at any
`tensor_parallel_size`.

The LIBERO PEAR configs default to a 65,536-token response budget per episode.
The PEAR pickup/alignment driver defaults to 256,000. Each completion uses the
remaining response budget and available model context. `PEAR_MAX_OUTPUT_TOKENS`
sets an optional per-turn limit in the FluxVLA configs. For the standalone
driver, use `--response-budget` and `--max-output-tokens`.

Export the endpoint before running FluxVLA evaluation or serving (pass a
comma-separated list of `/v1` URLs to shard `torchrun` evaluation ranks across
multiple vLLM replicas):

```bash
export PEAR_BASE_URL="http://127.0.0.1:8000/v1"
# Multi-replica example:
# export PEAR_BASE_URL="http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"
export PEAR_API_KEY="EMPTY"
```

## 3. Evaluating the PEAR policy

### 3.1 LIBERO Suites (Direct Closed-Loop Runner)

Available configs under `configs/pear/`:

- `configs/pear/qwen3_8_27b_pear_libero_spatial_inference.py` (`max_steps=220`)
- `configs/pear/qwen3_8_27b_pear_libero_object_inference.py` (`max_steps=280`)
- `configs/pear/qwen3_8_27b_pear_libero_goal_inference.py` (`max_steps=300`)
- `configs/pear/qwen3_8_27b_pear_libero_10_inference.py` (`max_steps=520`)
- `configs/pear/qwen3_8_27b_pear_fast_libero_10_inference.py` (`Qwen3.8-27B-PEAR-Fast`)

Run a hosted PEAR checkpoint on the chosen suite.

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python scripts/eval.py \
  --config configs/pear/qwen3_8_27b_pear_libero_10_inference.py
```

When invoked via `LiberoEvalRunner`, `PearLiberoPolicy` receives the live
MuJoCo environment via `build_eval_predict_action_kwargs` (`_libero_env`),
executes PEAR's closed-loop 20 Hz inertia-decoupled OSC motion controller on
every step, and automatically writes into `<run_dir>`:

- `summary.txt` & `<suite>/summary_metrics.json`: per-task and overall LIBERO
  success rates;
- `rollouts/<date>/*.mp4`: side-by-side `agentview` + `wrist` execution videos;
- `success_videos/*.mp4`: dedicated links to all `success=True` videos;
- `cot_traces/episodes/*.{json,md}` & `cot_traces/summary.json`: full
  turn-by-turn `<think>` Chain-of-Thought reasoning, robot state JSON, action
  deltas, and 20 Hz controller outcomes;
- `pear_eval_viewer.html`: self-contained interactive browser gallery pairing
  LIBERO success rates, embedded execution videos (with one-click Success-Only
  filtering), and expandable CoT traces.

### 3.2 PEAR pickup and alignment episodes

PEAR's released manifest enumerates 163 `general_pickup` and 165 `align_blocks`
episodes by task, layout set, layout ID and seed. To run the FluxVLA driver,
start a PEAR vLLM endpoint, set `PEAR_ROOT` to the upstream PEAR checkout and
`ROBODOJO_ROOT` to the simulator checkout. Run the following in RoboDojo's
Isaac Sim Python environment. [Upstream manifest](https://github.com/mit-han-lab/pear/blob/88675f7f3bea834d474fe33d41bb294b1798a1bc/pear/envs/robodojo/configs/pickup_align_all.json)

```bash
python scripts/eval_pear_robodojo.py --mode supervisor \
  --repo-root "$ROBODOJO_ROOT" \
  --episodes-json "$PEAR_ROOT/pear/envs/robodojo/configs/pickup_align_all.json" \
  --base-url "$PEAR_BASE_URL" --output-dir work_dirs/pear_pickup_align
```

The driver sends camera observations to the PEAR policy, executes its actions
in the environment, and writes episode outcomes and `robodojo_summary.json`.
`overall_episode_success_rate` divides successes by completed episodes. Check
`completed_episodes` against `expected_episodes` before reporting a full run.
Use a separate output directory for each model and manifest.

For evaluation on PEAR's own Ray rollout and simulator workers, the upstream
recipe runs `python -m pear.eval.embodied`. The FluxVLA RL launcher also
selects that module with `--mode eval`. Its episode list, sample count and
checkpoint step must match the intended evaluation. [Upstream evaluation recipe](https://github.com/mit-han-lab/pear/blob/88675f7f3bea834d474fe33d41bb294b1798a1bc/examples/eval/eval_robodojo.sh)

### 3.3 Paired PEAR evaluation with FluxThemis

On the model host, point `PEAR_BASE_URL` at the running checkpoint and start
the FluxVLA ZMQ service. The frontend listens on port 15555.

```bash
torchrun --standalone --nproc-per-node=2 scripts/distributed_zmq_server.py \
  --config configs/pear/qwen3_8_27b_pear_robodojo_inference.py \
  --request-timeout-s 1500
```

On the simulator host, in the paired FluxThemis checkout with its Isaac
environment and PEAR source available, run one layout, then the complete suite.

```bash
bash scripts/run_evaluation.sh --config configs/pear/remote.yaml --smoke
bash scripts/run_evaluation.sh --config configs/pear/remote.yaml --full
```

FluxThemis reads the released pickup/alignment manifest, sends the instruction,
three ordered, losslessly encoded RGB views and the measured PEAR state. FluxVLA keeps one chat
history per episode and returns one action in PEAR schema order. The official
PEAR controller executes the action and the simulator supplies the next state
and terminal reward. A model stop ends the episode without executing an
extra action. On the model host, `summary.json` records the expected and
completed episode counts, successes and success rates overall and per task.
The full manifest has 328 episodes. [FluxThemis setup and protocol](https://github.com/FluxVLA/FluxThemis/blob/main/docs/pear.md)

## 4. Agentic RL Post-Training (4-Stage Curriculum)

FluxVLA provides MMEngine stage configs in `configs/pear/rl/` and the
`PearRLTrainRunner` launcher (`scripts/pear_rl_train.py`) wrapping upstream
`mit-han-lab/pear` (`pear.trainer.main` on Ray + `verl` FSDP2 + standalone async
vLLM replicas):

| Stage | Config                                      | Episodes / Budget                               | Estimator             |
| ----- | ------------------------------------------- | ----------------------------------------------- | --------------------- |
| 1     | `configs/pear/rl/stage1_libero.py`          | LIBERO G/S/O (`160k` tokens, `64` sessions/rep) | `grpo`                |
| 2     | `configs/pear/rl/stage2_libero.py`          | All 4 LIBERO suites (`256k` tokens)             | `grpo`                |
| 3     | `configs/pear/rl/stage3_libero_robodojo.py` | LIBERO all + `6x` RoboDojo `pickup_align_all`   | `grpo`                |
| 4     | `configs/pear/rl/length_penalty_fast.py`    | Stage 3 mix + length shaping (`coeff = 0.5`)    | `grpo_length_penalty` |

### 4.1 Dry-Run Inspection & Launch

Inspect derived cluster/token sizing (`limit_images`, `replica_n`,
`max_num_seqs`, `tok_per_gpu`) and exact Hydra overrides without starting Ray:

```bash
python scripts/pear_rl_train.py \
  --config configs/pear/rl/stage3_libero_robodojo.py \
  --pear-root /path/to/pear \
  --dry-run
```

Launch a training stage on an active Ray cluster (`trainer`, `rollout`, and
simulator nodes):

```bash
export PEAR_ROOT=/path/to/pear
python scripts/pear_rl_train.py \
  --config configs/pear/rl/stage1_libero.py \
  --work-dir work_dirs/pear_rl_stage1 \
  --cfg-options model.path=/path/to/Qwen3.8-27B hardware.gpu_arch=h100
```

### 4.2 Exporting Checkpoints Between Stages or for vLLM

Between Stages 1 → 2 and 2 → 3 (or before serving with `vllm serve`), merge
FSDP2 actor shards into a HuggingFace directory while preserving `visual` and
`A_log` in `float32`:

```bash
python scripts/pear_rl_export.py \
  work_dirs/pear_rl_stage2/ckpt/global_step_200 \
  work_dirs/pear_rl_stage2_exported_hf \
  --pear-root /path/to/pear
```

### 4.3 Stepping through a Stage 1 update on CPU

Set `PEAR_ROOT` to the PEAR checkout. In a Python environment with FluxVLA,
PEAR's LIBERO dependencies and its patched verl, run the example below. In
VS Code, launch the same script with that interpreter, repository root as the
working directory and `justMyCode: false` to step into PEAR and verl.

```bash
python scripts/debug_pear_rl.py
```

| Breakpoint                                                          | Inspect                                                                                  |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `main`, then `rollout`                                              | The Stage 1 dataset row, instruction, two RGB views and measured robot state             |
| The action sample in `rollout` and `JsonBlockProtocol.check_action` | 13 policy inputs, probabilities for opening and closing the gripper, and the JSON action |
| `MotionController.move` and `Episode.update`                        | Each 7D native action, reward and termination reason                                     |
| `train_group` and `compute_grpo_outcome_advantage`                  | DAPO group filtering, advantages and token masks                                         |
| `compute_policy_loss_bypass_mode`, `backward` and `optimizer.step`  | Score centering, policy gradient and the parameter update                                |

The example selects Stage 1 row 1400 of 1,500, `libero_object/task_8/trial_0`.
A 28-parameter linear policy samples the gripper decision from the two cameras'
mean RGB and seven state values. It replays the other movements from the
recorded PEAR actions. Each trajectory has one sampled decision contributing to the policy loss.
With seed 1 the recorded CPU run succeeded in 127 steps and timed out in 280
steps. Rewards were 1 and 0, advantages were about +0.7071 and −0.7071, and the
closing probability rose from 0.5000 to 0.5353. Each run records its own
`summary.json` and grasp images under `work_dirs/pear_local/runs/`.
[Debug script](../scripts/debug_pear_rl.py) · [Action fixture](../configs/pear/rl/debug/libero_object_8_trial_0.json)

The local reference run used Python 3.10, PyTorch 2.8, PEAR `88675f7f`,
LIBERO `8f1084e3`, robosuite 1.4.0, MuJoCo 3.2.3, Mesa and PEAR's patched
verl. The production 27B launcher uses Ray, separate trainer and rollout GPU
resources, FSDP2 and vLLM. Use `--dry-run` in section 4.1 to inspect its plan.

### 4.4 Conditioning Qwen3.8 on HandsOn calibration (design)

The proposed HandsOn SFT exporter and online PEAR adapter share a message
format for named images, measured state and calibration text. Each embodiment
supplies its own action schema. Record `rig_id`, `calibration_revision` and
`action_schema_id` in the episode manifest. Resolve the profile at
`configs/pear/calibration/<rig_id>/<calibration_revision>.json` and check its
identity. New camera installations get new revisions. Samples from different
rigs can then share a batch.

| Scope    | Calibration inputs                                                                                                                             | Qwen3.8 message                                                                                                                                      |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rig      | Native dimensions and intrinsics K, distortion model and D, optical axes, units, parent frame and rigid mounting transform for each named view | Serialize the geometry for the actual input images in the episode's system/environment text                                                          |
| Episode  | Measured overrides for mounting changes or randomization, with source and precision                                                            | Override matching values and retain provenance. Mark nominal mounts as `nominal`. Mark missing profiles `unknown` and omit unknown numbers           |
| Decision | Synchronized images, measured palm state and current wrist-camera poses                                                                        | Put `T_world_from_camera` and state in `PearUserTurn.text` and bind each image with `PearTurnFrame.camera_name`. Update intrinsics for dynamic crops |

The HandsOn PhysX ROKAE AR5 / Wuji1 nominal profile uses the upstream
`K_effective`. The 854×480 front camera has focal lengths 463.39 and 463.00 px
and five Brown distortion coefficients. The rectified 848×480 wrist cameras
have focal lengths 272.14 px (left) and 267.01 px (right). The paper profile
uses 269.56 px on both wrists. Select profiles by the complete recorded
`profile_sha256`. The `969cf90e` prefix identifies the paper variant and
`b39d906b` the nominal one. The upstream paper selector uses the former for
the default `t05_fill_cup` and `t15_open_drawers` variants and for
`t06_fit_device_cover/stabilize_body`. For offline episodes without a receipt,
label the selected geometry as a nominal approximation. Other rigs need their
own camera definitions.
[Nominal profile](../configs/pear/calibration/handson_physx_rokae_ar5_wuji1/nominal-v1.json) · [Paper profile](../configs/pear/calibration/handson_physx_rokae_ar5_wuji1/paper-969cf90e.json) · [Upstream selector](https://github.com/TsinghuaC3I/HandsOn/blob/cdf5ba2df823626af4144d1cd1ad21957cde7881/handson/handson/evaluation/camera_contracts.py#L34-L46)

The profiles use OpenCV optical axes (right, down, forward), metres and column
vectors. `T_parent_from_camera` maps camera points into the parent frame. The
source OpenGL camera poses were right-multiplied by `diag(1,-1,-1,1)`. The
front camera is fixed in the simulator world. Each wrist camera is mounted
to its native palm. At each decision compose
`T_world_from_camera(t) = T_world_from_palm_native(t) @ T_palm_native_from_camera`.
Invert this transform for world-point projection. For base-frame actions,
also apply the rig's world-to-base transform. PhysX EEF52 orders hands right
then left with positions and rotation vectors in world coordinates. The E2
EEF58 conversion orders them left then right, in front-camera coordinates with
converted palm axes. Recover the native palm poses before composing the wrist
extrinsics. The action adapter handles finger order, absolute or delta actions
and conversion between calibration metres and PEAR centimetres.

The vision encoder receives RGB. Feed numerical calibration through the text
channel. For each image store the pixel transform `A` including crop, padding
and processor resize in order. Use `K_input = A @ K_native` with pixel-centre
scaling `u' = sx * (u + 0.5) - 0.5` and its vertical counterpart. After
undistortion use the new K and D. The example below uses known profiles and
fixed transforms, with `pixel_maps[name] = ((width, height), A)`. Share the
serialization rule across SFT, environment steps and replay.
[PEAR message interface](../fluxvla/models/vlas/pear_protocol.py)

```python
import json
from pathlib import Path

import numpy as np
from fluxvla.models.vlas.pear_protocol import render_pear_system_prompt


def load_profile(episode, root=Path("configs/pear/calibration")):
    rig_id, revision = episode["rig_id"], episode["calibration_revision"]
    profile = json.loads((root / rig_id / (revision + ".json")).read_text())
    if (profile["rig_id"], profile["revision"]) != (rig_id, revision):
        raise ValueError("Calibration identity does not match the episode")
    recorded = episode.get("profile_sha256")
    if recorded is not None and recorded != profile["source"]["profile_sha256"]:
        raise ValueError("Calibration differs from the recorded profile")
    return profile


def calibrated_prompt(instruction, environment, profile, pixel_maps):
    block = {key: profile[key] for key in ("rig_id", "revision", "camera_axes", "translation_unit")}
    block["views"] = {}
    for name, view in profile["views"].items():
        image_wh, affine = pixel_maps[name]
        K = np.asarray(affine) @ view["K_native_px"]
        block["views"][name] = {
            "image_wh": list(image_wh), "K_px": K.round(4).tolist(),
            "distortion_model": view["distortion_model"], "D": view["D"],
            "parent_frame": view["parent_frame"],
            "extrinsics_quality": view.get("extrinsics_quality", profile["extrinsics_quality"]),
            "T_parent_from_camera": np.round(view["T_parent_from_camera"], 6).tolist(),
        }
    geometry = json.dumps(block, separators=(",", ":"), allow_nan=False)
    return render_pear_system_prompt(instruction, environment + "\nCamera calibration\n" + geometry)


profile = load_profile({"rig_id": "handson_physx_rokae_ar5_wuji1", "calibration_revision": "nominal-v1"})
```

Put the measured state and current wrist transforms before the named
`front`, `wrist_left` and `wrist_right` RGB views in each user turn. All
observations share a timestamp. The rig adapter executes the next JSON action.

For SFT, supervise the recorded actions. For future replay experiments, keep
the profile digest, episode overrides, image transforms, measured states,
view order, action schema, raw prompts and responses. Record the behaviour
policy version and token log probabilities when importance ratios are needed.
A proposed group with one historical success and seven fresh rollouts matches
environment, task, initial state, camera configuration and action protocol.
Each trajectory uses its own wrist poses. A historical RoboDojo reward belongs
to its original RoboDojo conditions. Added calibration creates a new scoring
prompt. Use the original prompt to recover behaviour probabilities.
[PEAR environment loop](https://github.com/mit-han-lab/pear/blob/88675f7f3bea834d474fe33d41bb294b1798a1bc/pear/agent_loop/agent_loop.py#L98-L115)

Check three-view reprojection using synchronized measured palms and the
preprocessing transforms. Compare visible and withheld numerical calibration
on held-out pickup and alignment layouts using matched initial weights,
layouts and simulation budgets. Add held-out rigs when more become available.

A processor check on PhysX episode 0, frames 0 and 36, produced one 864×480
front image and two 832×480 wrist images, totaling 1,185 visual tokens per
decision. The derived wrist cameras moved 23.35 cm (left) and 3.93 cm (right)
between frames. The front camera stayed fixed. Changing profiles updated the
wrist focal lengths in the text tokens, and a conflicting recorded digest
raised an error. Integration into the SFT exporter and online adapter and a
closed-loop 27B comparison are pending.
[Demo revision](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets/tree/7e19e2675464ebff9742923b20267e5af5ad645e) · [Processor revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0)

## 5. Offline CPU Verification

Run the offline unit and contract tests (no GPU, vLLM server, or simulator
required):

```bash
CUDA_VISIBLE_DEVICES= python -m pytest --cpu-model-tests -q \
  test/test_models/test_pear_vla.py \
  test/test_runners/test_pear_serving_and_rl.py
```
