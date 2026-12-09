# Training on MCAP Recordings

`McapDataset` trains VLA policies directly from raw [MCAP](https://mcap.dev)
robot recordings, without converting them to LeRobot first. It is a drop-in
sibling of `ParquetDataset`: it is wrapped by `DistributedRepeatingDataset`,
batched by `DictCollator`, and produces the same sample layout as
`ParquetDataset` + `ProcessParquetInputs`, so the existing prompt, image and
normalization transforms are reused unchanged.

## Installation

The MCAP readers are part of the base requirements:

```bash
pip install mcap==1.7.0 mcap-ros2-support==0.7.0
```

ROS 2 (CDR) and JSON channels are decoded out of the box. Protobuf channels
are decoded when `mcap-protobuf-support` is installed. A ROS installation is
not required.

## Recording requirements

- **One episode per file.** Directories are searched recursively for `*.mcap`.
- **Complete, indexed files.** Random access needs the MCAP summary section;
  truncated or still-open files raise an error (or are skipped with
  `skip_invalid_files=True`).
- **Images or H.264/H.265 video.** Per-frame `sensor_msgs/CompressedImage`
  (JPEG/PNG), raw `sensor_msgs/Image` (`rgb8`, `bgr8`, `mono8`) and
  `foxglove_msgs/CompressedVideo` with `h264`/`h265` Annex B frames are
  supported. See [Video streams](#video-streams) for encoder requirements.
- **Task instruction in metadata.** By default the instruction is read from
  the `task` key of the `episode` metadata record. Use `task_metadata`,
  `default_task` and `task_map` to change this.

Supported low-dimensional messages are joint states (`sensor_msgs/JointState`
and `foxglove.JointStates`), poses (`geometry_msgs/PoseStamped`), transforms
(`tf2_msgs/TFMessage`, `foxglove.FrameTransforms`) and any numeric field
selected by a dotted path, including `Vector3`/`Point`/`Quaternion` fields.

## Configuration

```python
_ARMS_AND_HANDS = ['/left_arm_joints', '/right_arm_joints',
                   '/executor_left', '/executor_right']

dataset=dict(
    type='DistributedRepeatingDataset',
    name_mappings={'observation.state': ['proprio']},
    statistic_keys=['observation.state', 'action'],
    datasets=[
        dict(
            type='McapDataset',
            data_root_path=['./datasets/tron2_wuji2_mcap'],
            state_features=_ARMS_AND_HANDS,
            action_features=[t + '_cmd' for t in _ARMS_AND_HANDS],
            camera_topics=['/camera_high', '/camera_left', '/camera_right'],
            fps=30,
            action_window_size=32,
            embodiment_id=30,
            transforms=[...],  # same transforms as a ParquetDataset config
        )
    ])
```

A complete GR00T N1.5 example is
[`configs/gr00tn15/gr00tn15_eagle_3b_tron2_wuji2_mcap_full_finetune.py`](../configs/gr00tn15/gr00tn15_eagle_3b_tron2_wuji2_mcap_full_finetune.py).

### Feature specs

`state_features` and `action_features` are lists of specs, concatenated in
order. A spec is either a topic name or a dict:

| Key                           | Meaning                                                                                                                              |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `topic`                       | MCAP topic (required).                                                                                                               |
| `field`                       | Joint-state field (`position`, `velocity`, `effort`; default `position`), or a dotted path for other messages (`pose`, `data`, ...). |
| `joints`                      | Joint names to select, in output order. Default: all joints in message order.                                                        |
| `child_frame`, `parent_frame` | Pose of `child_frame` in `parent_frame` from TF, as `[x, y, z, qx, qy, qz, qw]`. Resolved through the TF tree (see below).           |
| `relative_to`                 | A reference pose spec. The feature pose is expressed in that frame, `inv(T_ref) @ T`, both sampled at the same frame time.           |
| `rotation`                    | Pose output: `quat` (`[x, y, z, qx, qy, qz, qw]`), `rot6d` (`[x, y, z, R[:, 0], R[:, 1]]`) or `quat_rot6d` (13 values).              |
| `name`                        | Optional unique feature name.                                                                                                        |

Poses are returned as `[x, y, z, qx, qy, qz, qw]` unless `rotation` is set.
For example, end-effector poses in the moving head-camera frame, matching a
`xyz+quat_xyzw+rot6d` LeRobot `eepose` layout:

```python
_HEAD = dict(topic='/tf', parent_frame='base_link', child_frame='camera_high')
state_features = [
    dict(topic='/tf', parent_frame='base_link', child_frame='left_eef',
         relative_to=_HEAD, rotation='quat_rot6d'),
]
action_features = [
    dict(topic='/left_eef_cmd', relative_to=_HEAD, rotation='quat_rot6d'),
]
```

### Clock and alignment

Every stream is aligned to a common frame clock with a causal zero-order hold:
each frame uses the newest sample logged at or before the frame time.

- `fps=30` samples frames on a uniform grid spanning the interval in which
  every stream has data.
- Without `fps`, frames are the messages of `clock_topic`, defaulting to the
  first camera.
- A frame is invalid when a state/action sample is older than `max_age_s` or a
  camera frame is older than `camera_max_age_s`. Invalid frames are never used
  as sample starts, and their actions are masked out of `action_masks`.
- `time_source='log_time'` (default) uses MCAP log times;
  `time_source='header'` uses the message header stamps.

Each sample uses the frame's state, the next `action_window_size` actions
starting `window_start_idx` frames later, and one image per camera. Actions
past the episode end repeat the last action with `action_masks` set to 0,
matching `ParquetDataset`.

### Statistics and caching

`McapDataset` publishes per-episode statistics (`min`, `max`, `mean`, `std`,
`q01`, `q99`, `count`) under `observation.state`, `action` and `timestamp`, so
`DistributedRepeatingDataset` aggregates them exactly like LeRobot
`episodes_stats.jsonl`. Explicit `dataset_statistics` in the wrapper still take
precedence.

The aligned index of each file is cached under `~/.cache/fluxvla/mcap_index`
(`cache_dir`; `None` disables caching). The cache key includes the file path,
size, modification time and the alignment options, so edited recordings or
changed configs are re-indexed automatically. Images are decoded on demand.

### TF tree

TF specs are resolved through the transform tree, so `parent_frame` does not
have to be the direct parent of `child_frame`. Edges from the spec's TF topic
(usually `/tf`) are zero-order-hold aligned per frame, edges published on
`/tf_static` are constant, and the chain is composed at every frame. For
example, with `base_link → head_yaw → head_pitch → camera_high`, the spec
`dict(topic='/tf', parent_frame='base_link', child_frame='camera_high')`
returns the moving head-camera pose. Direct edges return the recorded values
unchanged. A frame with two parents or unconnected frames raise an error.

## Video streams

For `CompressedVideo` topics the index records which messages are keyframes
(H.264 IDR or H.265 IRAP NAL units). A sample is decoded with PyAV from the
nearest preceding keyframe up to the requested frame, so its cost grows with
the keyframe interval: decoding a 1080p frame from a 250-frame GOP takes about
0.5 s. Record training data with:

- a short keyframe interval (`-g 30` or less; `-g 1` decodes like JPEG),
- no B-frames (`-bf 0`), as also required by Foxglove,
- SPS/PPS (and VPS for H.265) repeated before every keyframe.

Frames before the first keyframe of a recording are marked invalid.

## Notes

- Compared with a LeRobot export made by a recorder that minimizes cross-stream
  skew, the hold rule can select the preceding low-dimensional sample on some
  frames (one sample period, about 12 ms at 80 Hz). Camera frames match.
- `McapDataset` reads files lazily per DataLoader worker, so it works with
  `persistent_workers` and forked workers.
