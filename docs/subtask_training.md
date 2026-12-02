# Subtask-supervised VLA and VLM training

This training-only feature adds frame-aligned subtask conditioning to LeRobot
datasets and supervised current-subtask prediction to a native Qwen3.5 VLM.
It does not add a planner, harness, serving protocol, simulator changes, or
real-robot inference integration. Existing whole-task training remains the
default.

Run all commands from the repository root. Both recipes default to
`./datasets/RoboDojo_lerobot_v3`; use this directory or a symlink to your
dataset. PI05 weights/tokenizer use `./checkpoints/pi05_base`, and Qwen3.5
weights/processor use `./checkpoints/Qwen3.5-4B`. No machine-specific mount
is required by the configs. Environment variables and `--cfg-options` can
override these defaults, including with absolute paths for shared storage.

## Download the annotated RoboDojo dataset

The prepared LeRobot v3.0 dataset is available at
[limxdynamics/FluxVLAData/RoboDojo_lerobot_v3](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/RoboDojo_lerobot_v3).
It contains 35 tasks, 3,500 episodes, 1,859,602 frames, four camera streams,
and dense subtask annotations in episode metadata (about 63.9 GB).

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  hf download limxdynamics/FluxVLAData \
  --repo-type dataset \
  --include "RoboDojo_lerobot_v3/**" \
  --local-dir ./datasets
```

Keep `data/`, `meta/`, and `videos/` together inside the downloaded directory.
Both training recipes can then use their defaults without edits. If you
already have this annotated dataset elsewhere, point
`ROBODOJO_SUBTASK_DATA_ROOT` at that local copy; no redownload is required.
Reserve sufficient free space for the dataset and frame-data caches, or
download to a larger disk and set this environment variable accordingly.

The original RoboDojo LeRobot v2.1 release remains a separate whole-task
dataset. It does not provide the dense annotations required by these recipes.

## Annotation contract

Both LeRobot 2.1 (`meta/episodes.jsonl`) and LeRobot 3
(`meta/episodes/**/*.parquet`) are supported. Each episode must provide its
length and a complete ordered partition using these fields:

```json
{
  "episode_index": 0,
  "length": 4,
  "dense_subtask_names": ["Pick up the cup", "Place the cup"],
  "dense_subtask_start_frames": [0, 2],
  "dense_subtask_end_frames": [2, 4]
}
```

Ranges are **\[start, end)**. Empty labels, missing annotations, gaps, overlaps,
and incomplete episode coverage raise errors instead of silently falling back
to whole-task conditioning. Repeated names are allowed; segment identity is
positional. Set `subtask_prefix` for another annotation prefix.

Metadata is read locally through JSONL/PyArrow, without creating Hugging Face
metadata caches. Frame-data caches are separate: the PI05 recipe defaults to
`./datasets/.cache/hf-datasets`, outside the dataset root. Use `cache_dir` or
`HF_DATASETS_CACHE` on a writable disk with sufficient free space.

## PI05 subtask conditioning

Use `instruction_source='subtask'` on `ParquetDataset` (2.1) or
`ParquetDatasetV3` (3). The default `instruction_source='task'` retains ordinary
whole-task conditioning.

In subtask mode:

- The current frame's subtask becomes `task_description` before tokenization.
- `full_task_description` and segment indices remain provenance, not model
  prompt inputs.
- Action/video windows stop at the exclusive subtask end. Padded action
  targets repeat the last valid target with a zero loss mask; they never
  supervise the next subtask.
- Current-frame images and `window_start_idx=0` are required. Terminal padding
  must not be supervised.
- Automatic transformed-action statistics respect the same subtask boundaries
  and padding masks as the training dataset.

The RoboDojo recipe preserves the existing PI05 base checkpoint, three camera
views, 14D joint-delta/absolute-gripper action convention, and 50-step action
horizon. It recomputes normalization statistics for valid subtask-local action
chunks rather than reusing whole-episode statistics.

```bash
export ROBODOJO_SUBTASK_DATA_ROOT=./datasets/RoboDojo_lerobot_v3
export HF_DATASETS_CACHE=./datasets/.cache/hf-datasets
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --config configs/pi05/pi05_paligemma_robodojo_subtask_full_finetune.py \
  --work-dir work_dirs/pi05_robodojo_subtask
```

## Qwen3.5 current-subtask supervision

`LeRobotSubtaskDataset` is model-independent and supports both metadata
versions. It partitions whole episodes within each task into train/validation
splits before sampling frames, preventing episode leakage across splits.
Defaults are a deterministic 95/5 split and up to three evenly spaced valid
frames per subtask, so long segments do not dominate purely by duration.

The pipeline is:

```text
LeRobot episode annotations and current frame
  -> BuildSubtaskMessages: current RGB views + whole-task goal
                          assistant target = current literal subtask
  -> ProcessVLMSFTInputs: native processor and assistant-only labels
  -> VLMSFTCollator -> VLMWrapper -> language loss
```

`video_keys` configures camera names/order. Shared v3 videos use the episode's
per-camera timestamp offsets; 2.1 per-episode videos are also supported. No
future images, action vectors, segment/frame IDs, or target instruction are
included in the user prompt. The target appears only in the supervised
assistant reply. The subtask recipe sets `enable_thinking=False`; leaving it
unset preserves existing SFT template behavior.

Provide native Qwen3.5 weights and processor assets, either at
`checkpoints/Qwen3.5-4B` or through `FLUXVLA_VLM_PATH`:

```bash
export ROBODOJO_SUBTASK_DATA_ROOT=./datasets/RoboDojo_lerobot_v3
export FLUXVLA_VLM_PATH=./checkpoints/Qwen3.5-4B
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --config configs/vlm/qwen3_5_4b_robodojo_subtask_full_finetune.py \
  --work-dir work_dirs/qwen3_5_4b_robodojo_subtask
```

Both recipes default to two samples/GPU and accumulation 1, with full-shard
FSDP, BF16 compute, no EMA, and local JSONL logging. Qwen3.5 validation measures
teacher-forced language loss/token accuracy, not robot task success. Other
native Qwen3.5 sizes can use the same dataset/processor pipeline.

## Reuse v3 data in existing whole-task recipes

The existing whole-task RoboDojo configs still default to LeRobot v2.1 and
`ParquetDataset`. They cannot read this v3 dataset by changing only the data
path: also set the frame dataset's `type='ParquetDatasetV3'` and keep
`instruction_source='task'`. This uses whole-task instructions even though
the data also contains dense labels; it does not enable subtask training.

For the existing whole-task PI05 recipe, the launch-time overrides are:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --config configs/pi05/pi05_paligemma_robodojo_full_finetune.py \
  --work-dir work_dirs/pi05_robodojo_v3_whole_task \
  --cfg-options \
  train_dataloader.dataset.datasets.0.type=ParquetDatasetV3 \
  'train_dataloader.dataset.datasets.0.data_root_path=[./datasets/RoboDojo_lerobot_v3]' \
  train_dataloader.dataset.datasets.0.instruction_source=task \
  train_dataloader.dataset.datasets.0.cache_dir=./datasets/.cache/hf-datasets
```

For other model recipes, apply the same changes to the actual frame dataset;
the `datasets` field may be a dictionary rather than a list. Keep each
recipe's action/state transforms and normalization settings. The uploaded
`meta/stats.json` uses equal episode weighting rather than frame weighting;
do not substitute its mean/std for recipe-specific transformed-action stats.
The subtask PI05 recipe instead recomputes subtask-local statistics.

Dataset paths do not replace model checkpoint paths or the simulator's
`robodojo_root`, which points to RoboDojo source code and assets.

## CPU regression coverage

The CPU CI list includes both subtask dataset suites. They cover version
compatibility, strict annotation validation, clipped windows and masks,
normalization alignment, episode-isolated splits, current-frame video
addressing, and native multimodal processor/model forward/backward behavior.

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest --cpu-model-tests \
  test/test_datasets/test_parquet_subtask.py \
  test/test_datasets/test_lerobot_subtask_vlm.py \
  test/test_configs/test_pi05_lr_schedulers.py -q
```
