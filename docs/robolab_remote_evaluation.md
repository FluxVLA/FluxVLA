# DROID policies on RoboLab

The [DROID configuration](../configs/pi05/pi05_paligemma_robolab_droid_full_finetune.py)
is shared by training and the distributed ZMQ model service. The policy
predicts 32 actions with 10 denoising steps. Each action has seven joint
targets and an absolute gripper command.

These three training recipes read 15 Hz DROID v3.0 shards with 320 x 180
source videos. The reader uses `observation.state.joint_position`,
`observation.images.exterior_1_left` (or exterior 2 for PI),
`observation.images.wrist_left`, and the three `language_instruction*`
columns. Instructions are read independently from frame columns; task-table
text is not split into instruction variants.

PI0 and PI0.5 use their separately measured DROID H10/H32 statistics, shared
by training, state normalization, and action decoding. GR00T uses the verified
base DROID bounds. Always pair weights with their training statistics.

For PI, repeat and supervise the last action only at the actual trajectory
end; for GR00T, require 40 real actions within one trajectory. A selected
start may extend beyond a non-idle selection interval. Prepare indices from
the verified DROID selection, without applying another tail trim. Record the
dataset repository/revision, selected success episodes, split population,
index hashes and metadata hashes in the manifest. PI0 merges the original
validation starts; PI0.5 retains its explicit train/validation split; GR00T
uses all verified full-H40 success starts. These choices are separate from
storage format and must not be silently inferred from a directory name.

PI images are letterboxed directly from 320 x 180 to 224 x 224 with centered
black padding. The third image slot is disabled. Training keeps the existing
OpenPI augmentation; serving does not augment. GR00T uses its paired-view
resize/crop/augmentation pipeline.

## Train

Set these paths to the PI0.5 base, its tokenizer, and the prepared DROID H32 assets:

```bash
export FLUXVLA_PI05_BASE=/path/to/pi05_base/model.safetensors
export FLUXVLA_PI05_TOKENIZER=/path/to/pi05_base/tokenizer.model
export FLUXVLA_PI05_DROID_MANIFEST=/path/to/droid-h32/manifest.json
export FLUXVLA_PI05_DROID_MANIFEST_SHA256='replace-with-trusted-sha256'
```

Place the train and validation start indices under `starts/` next to the
manifest. Use the DROID metadata and videos referenced by that manifest.
A relative `data_root` is resolved next to the manifest. If the same dataset
is mounted elsewhere, set `FLUXVLA_PI05_DROID_ROOT` to its new path.
New manifests use `inputs_sha256` keys relative to the data root and record
hashes for `meta/info.json`, every episode table, and the selected task table.
The H32 recipe uses training-split quantiles and supervises windows that repeat
the last action at a trajectory boundary.

The H32 reference has 86,221 updates per epoch, with a three-epoch
(258,663-update) learning-rate curve. Training stops at the second-epoch
checkpoint (`max_steps=172,442`) without compressing that learning-rate curve.

The reference global batch is 256 samples per optimizer update: 16 ranks
× 16 samples per rank × 1 gradient accumulation step. The reference uses
one data worker per rank. When starting from the base weights, you can
change the topology and keep the global batch at 256. For example, with
eight ranks:

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/pi05/pi05_paligemma_robolab_droid_full_finetune.py \
  --work-dir work_dirs/pi05_robolab_droid_h32 \
  --cfg-options runner.grad_accumulation_steps=2
```

The 256-sample check protects the reference number of updates per epoch
and the checkpoint milestones. For a separate run with a different global
batch, explicitly set `runner.expected_global_batch_size=None` through
`--cfg-options` and review the total updates, learning-rate schedule and
checkpoint milestones for that batch.

To resume from a full checkpoint, keep the saved dataset and loader
settings, including the rank count, per-rank batch size, number of data
workers, and accumulation steps. The data position is tied to how those
settings divide the sample stream. Append:

```bash
--resume-from work_dirs/pi05_robolab_droid_h32/checkpoints/latest-checkpoint.json
```

Use the exported EMA safetensors for evaluation.

## Serve and evaluate

Set `FLUXVLA_PI05_TOKENIZER` to the matching tokenizer. Use an EMA trained
with the statistics embedded in this configuration. The service can start
without the DROID training manifest.

```bash
python scripts/distributed_zmq_server.py \
  --config configs/pi05/pi05_paligemma_robolab_droid_full_finetune.py \
  --ckpt-path /path/to/ema.safetensors \
  --cfg-options themis.server.evaluation_reporting.result_output_dir="$PWD/work_dirs/robolab_eval"
```

For a single-worker evaluation, use the
[FluxThemis RoboLab launcher](https://github.com/FluxVLA/FluxThemis/blob/324383f398c65d26c6d782984dfac961ad5d38df/docs/robolab.md#2-configuration-and-execution)
with `configs/robolab/droid.py` and the endpoint of that model service.
The base simulator configuration consumes the whole returned chunk
(32 actions). The FluxVLA evaluation reporter writes the run summary and
event log. The simulator keeps the native per-episode artifacts.

## PI0 DROID H10

The [PI0 DROID configuration](../configs/pi0/pi0_paligemma_robolab_droid_full_finetune.py)
uses the native PI0 model with continuous state and at most 48 text tokens.
It predicts 10 actions with 10 denoising steps. The simulator executes at
most 10 actions before requesting another observation. Its seven joint
commands are relative to the current request state during training; serving
restores absolute targets and maps the gripper to `action > 0.5`.

Training selects one exterior camera and the wrist camera per trajectory and
epoch, disables the third image slot, and letterboxes directly to 224 pixels.
Augmentation applies only to training. H10 mean/std statistics are embedded
once and shared by training, online state processing, and action decoding.
The inverse uses the same `std + 1e-6` denominator as normalization.

Prepare the H10 assets with the same manifest structure described above:
`horizon=10`, `window_start_idx=0`, and
`terminal_repeat_and_supervise=true`. Keep the mapped start intervals as
half-open `[s,e)` ranges, merge the original training and validation starts,
and sort them without duplicates. Do not shorten mapped intervals again.
Actions remain inside the full trajectory; repeat its last command only
when reaching its actual end, and supervise those repeated positions.

Place the merged uint32 index at `starts/train.npy`. Record its SHA-256 in
`outputs_sha256`, the exact population in `counts.train.starts`, and relative
hashes for the metadata and selected task table in `inputs_sha256`. Retain the
source mapping and statistics receipts alongside the prepared assets. Verify
the metadata at the destination mount before binding a relocated data root.
This recipe consumes the original validation trajectories as training data
and does not configure a held-out validation loader.

```bash
export FLUXVLA_PI0_BASE=/path/to/pi0_base/model.safetensors
export FLUXVLA_PI0_TOKENIZER=/path/to/paligemma_tokenizer.model
export FLUXVLA_PI0_DROID_ROOT=/path/to/droid
export FLUXVLA_PI0_DROID_MANIFEST=/path/to/droid-h10/manifest.json
export FLUXVLA_PI0_DROID_MANIFEST_SHA256='replace-with-trusted-sha256'

torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/pi0/pi0_paligemma_robolab_droid_full_finetune.py \
  --work-dir work_dirs/pi0_robolab_droid_h10 \
  --cfg-options runner.grad_accumulation_steps=2
```

The example above uses one node with eight GPUs and two accumulation steps.
For two nodes with eight GPUs each, run the following on both nodes with
the same master address and port, and set NODE_RANK to 0 or 1 respectively:

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" scripts/train.py \
  --config configs/pi0/pi0_paligemma_robolab_droid_full_finetune.py \
  --work-dir work_dirs/pi0_robolab_droid_h10
```

The reference uses global batch 256, seed 42, a 75k-update training limit,
and a 1k-update warmup to `2.5e-5`, the original 100k-update cosine schedule toward `2.5e-6`,
and EMA decay 0.99. Training stops at 75k without compressing that learning-rate
curve, so it retains the recipe used to produce the reference 75k checkpoint.
Review topology, resources and run authorization separately. Resume requires the full training
state; use the corresponding EMA and tokenizer for serving. Existing
checkpoints without per-rank RNG state do not guarantee exact replay.

Set the tokenizer to the asset matching the selected EMA. Streaming EMA files
do not contain a tokenizer; this service requires it independently.

```bash
export FLUXVLA_PI0_TOKENIZER=/path/to/paligemma_tokenizer.model

python scripts/distributed_zmq_server.py \
  --config configs/pi0/pi0_paligemma_robolab_droid_full_finetune.py \
  --ckpt-path /path/to/ema.safetensors
```

Serving does not access the training data, manifest or initial base weights.
The decoder accepts native eight-dimensional or padded 32-dimensional actions;
other widths and nonfinite values are rejected before normalization.
Use the existing Themis DROID configuration and explicitly override
`themis.evaluation.execute_horizon=10`. The service uses the configured
`process_noise_stream_v1` mode with process seed 0; retain the simulator's
native reset, success and termination rules. An engineering smoke check is
one complete native episode with reports and executed-action verification,
which can finish successfully or normally reach its time limit. It does not
estimate benchmark success rate.

## GR00T N1.7 DROID

The [DROID configuration](../configs/gr00tn17/gr00tn17_qwen3vl_2b_robolab_droid_full_finetune.py)
uses native GR00T N1.7 for DROID training and serving. It predicts 40
actions with four denoising steps. Themis executes at most eight actions
before requesting a new chunk.

### Prepare and train

Use verified DROID success starts and the full H40 start index. Only
the start is filtered: the next 40 targets may cross a filtered segment,
but must stay inside the original trajectory. Trajectory tails are not
repeated. This differs from the PI recipes above. The existing
fluxvla/datasets/droid_dataset.py provides DroidPoseParquetDataset.
Use a prepared frozen-index manifest: horizon=40, window_start_idx=0,
terminal_repeat_and_supervise=false, data_root, inputs_sha256 for info/tasks/
episode metadata, outputs_sha256 for starts/train.npy, and counts.train.starts.
The manifest must bind the exact index and metadata consumed by the reader;
preparing experiment-specific assets is separate from the model code.

```bash
export FLUXVLA_GROOT_DROID_MANIFEST=/path/to/prepared-droid-h40/manifest.json
export FLUXVLA_GROOT_DROID_MANIFEST_SHA256='sha256-of-the-manifest'
export FLUXVLA_GROOT_BASE=/path/to/GR00T-N1.7-3B
export FLUXVLA_GROOT_TOKENIZER=/path/to/qwen3_tokenizer
```

The configuration fixes exterior camera 1 and wrist camera at the current
15 Hz frame. It samples one nonempty, deduplicated instruction variant;
all-empty variants yield an empty instruction. Cartesian pose uses
extrinsic xyz angles, the DROID frame correction and six-value rotation.
The 17 valid target dimensions are padded to 132; padding is not supervised.
State dropout applies separately in training preprocessing and the head.
End-effector z, gripper, and the second and fourth joints receive twice the
loss weight; reduction divides by the number of valid elements.

The reference uses full fine-tuning, BF16, fused AdamW, learning rate 3e-5,
weight decay 1e-5, seed 24 and global batch 2048. The learning-rate curve holds
for 80k updates and decays over the remaining 20k of 100k; training stops at
70k updates (`max_steps=70,000`) without compressing that curve, and there is
no weight EMA.
The runner resolves grad_accumulation_steps=auto from the effective
per-device batch and initialized world size, after CLI overrides. Importing
the config for inference never validates the training batch. Training rejects
a layout that cannot produce 2048 samples; for an explicit small debug run,
set runner.expected_global_batch_size=None. Numeric accumulation overrides
remain supported. Launch through scripts/train.py after reviewing topology.
Gradient checkpointing is enabled. The reference keeps the existing
shard-grad-op and keep_params_fp32=False computation policy; this flag alone
does not establish the dtype of optimizer master parameters. Save every 5000
steps, with max_keep_ckpts=None: all full checkpoints and raw weights remain,
and automatic checkpoint cleanup is disabled for this configuration. The runner exports raw weights and dataset_statistics.json.
Resume uses a full checkpoint with matching data manifest, index and loader layout.

### Serve and evaluate

Importing the configuration does not access the training dataset, index or
base checkpoint. Set FLUXVLA_GROOT_TOKENIZER, and explicitly bind exported
weights and the same run's statistics:

```bash
export FLUXVLA_GROOT_STATISTICS=/path/to/run/dataset_statistics.json
python scripts/distributed_zmq_server.py \
  --config configs/gr00tn17/gr00tn17_qwen3vl_2b_robolab_droid_full_finetune.py \
  --ckpt-path /path/to/weights.safetensors
```

Use Themis with the same model configuration. Its effective configuration
must contain extra_state_fields={ee_pos: 3, ee_quat: 4},
state_keys=\[states, ee_pos, ee_quat\], one environment and execute_horizon=8.
This requires Themis's optional RoboLab proprioceptive field support. The
existing eight-value joint/gripper vector stays intact; FluxVLA converts
the separate wxyz quaternion and position.

Raw model output is checked before axis conversion, column selection or
broadcasting: 40 rows and either 17 native or 132 padded columns, with an
optional singleton batch. Every value must be finite, including padding.
Decoding uses each prediction position's statistics, adds the same current
seven joint angles, and thresholds gripper strictly above 0.5. The result
is a finite 40 x 8 array.

For a published-policy comparison, set checkpoint_loader=model_pretrained
in themis.server and point --ckpt-path at the complete NVIDIA DROID
checkpoint directory. Clear themis.server.norm_stats_path to use its
published statistics.json. The statistics transform runs for either loader:
published modality statistics are converted once; already converted
robolab_droid bounds are validated and copied without a second conversion.
Unknown formats produce an explicit ValueError. Clear norm_stats_path when
switching to published weights if the intent is to use that checkpoint's
own statistics rather than a previously exported run file.
The default fluxvla branch loads trained raw
weights and their run statistics. Outer autocast is disabled; native
N1.7 manages its internal BF16 conversion. The process noise stream is
selected explicitly and the service is seeded once after model loading.

CPU tests cover pose conversion, full windows, weighted updates/restoration,
the real tokenizer/image pipeline and serving. They do not establish a new
GPU training run, native RoboLab success rate or distributed restore result.
