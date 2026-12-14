# Training on MCAP Recordings

`McapDataset` trains VLA policies directly from raw ROS 2
[MCAP](https://mcap.dev) robot recordings, without converting them to LeRobot
first. It is a sibling of `ParquetDataset`: it is wrapped by
`DistributedRepeatingDataset` and batched by `DictCollator`, and
`ProcessMcapInputs` plays the role of `ProcessParquetInputs`, so the existing
prompt, image and normalization transforms are reused unchanged.

## Installation

The MCAP readers are part of the base requirements:

```bash
pip install mcap==1.7.0 mcap-ros2-support==0.7.0
```

A ROS installation is not required.

## Recording requirements

- **ROS 2 (CDR) messages.** Supported schemas are `sensor_msgs/JointState`,
  `geometry_msgs/PoseStamped`, `tf2_msgs/TFMessage` and, through a dotted
  `field` path, any numeric field of other messages.
- **One episode per file.** Directories are searched recursively for `*.mcap`.
- **Complete, indexed files.** Random access needs the MCAP summary section;
  truncated or still-open files raise an error.
- **JPEG/PNG images or H.264 video.** `sensor_msgs/CompressedImage` and
  `foxglove_msgs/CompressedVideo` with `h264` Annex B frames are supported.
  See [Video streams](#video-streams) for encoder requirements.
- **Task instruction in metadata.** By default the instruction is read from
  the `task` key of the `episode` metadata record. Use `task_metadata`,
  `default_task` and `task_map` to change this.

## Configuration

```python
dataset=dict(
    type='DistributedRepeatingDataset',
    name_mappings={'observation.state': ['proprio']},
    statistic_keys=['observation.state', 'action'],
    datasets=[
        dict(
            type='McapDataset',
            data_root_path=['./datasets/tron2_wuji2_mcap'],
            state_features=['/left_arm_joints', '/right_arm_joints'],
            action_features=['/left_arm_joints_cmd', '/right_arm_joints_cmd'],
            camera_topics=['/camera_high', '/camera_left', '/camera_right'],
            fps=30,
            action_window_size=32,
            transforms=[
                dict(
                    type='ProcessMcapInputs',
                    embodiment_id=30,
                    mcap_keys=['observation.state', 'timestamp', 'actions',
                               'info', 'stats', 'action_masks'],
                    name_mappings={'observation.state': ['states']}),
                ...,  # same transforms as a ParquetDataset config
            ],
        )
    ])
```

A complete GR00T N1.5 example is
[`configs/gr00tn15/gr00tn15_eagle_3b_tron2_wuji2_mcap_full_finetune.py`](../configs/gr00tn15/gr00tn15_eagle_3b_tron2_wuji2_mcap_full_finetune.py).

`McapDataset` returns `observation.state`, `actions`, `action_masks`,
`timestamp`, `task_description`, `info` and `stats`. `ProcessMcapInputs`
copies `mcap_keys` (renamed through `name_mappings`), reads one frame per
camera from the recording referenced in `info`, and adds `images`,
`img_masks`, `task_description` and `embodiment_ids`.

### Feature specs

`state_features` and `action_features` are lists of specs, concatenated in
order. A spec is either a topic name or a dict:

| Key                           | Meaning                                                                                                                    |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `topic`                       | MCAP topic (required).                                                                                                     |
| `field`                       | Joint-state field (`position`, `velocity`, `effort`; default `position`), or a dotted path to a numeric field (`data`).    |
| `joints`                      | Joint names to select, in output order. Default: all joints in message order.                                              |
| `child_frame`, `parent_frame` | Pose of `child_frame` in `parent_frame` from a `TFMessage` topic, resolved through the TF tree (see below).                |
| `relative_to`                 | A reference pose spec. The feature pose is expressed in that frame, `inv(T_ref) @ T`, both sampled at the same frame time. |
| `rotation`                    | Pose output: `quat` (default, `[x, y, z, qx, qy, qz, qw]`), `rot6d` (`[x, y, z, R[:, 0], R[:, 1]]`) or `quat_rot6d`.       |
| `name`                        | Optional unique feature name.                                                                                              |

Quaternions use SciPy's sign on the first frame and stay sign-continuous
afterwards. For example, end-effector poses in the moving head-camera frame,
matching a `xyz+quat_xyzw+rot6d` LeRobot `eepose` layout:

```python
state_features=[
    dict(topic='/tf', parent_frame='base_link', child_frame='left_eef',
         relative_to=dict(topic='/tf', parent_frame='base_link',
                          child_frame='camera_high'),
         rotation='quat_rot6d'),
],
static_tf_topics=['/tf_static'],
```

### Clock and alignment

Every stream is aligned to a common frame clock on MCAP log times with a
causal zero-order hold: each frame uses the newest sample logged at or before
the frame time.

- `fps=30` samples frames on a uniform grid spanning the interval in which
  every stream has data.
- Without `fps`, frames are the messages of `clock_topic`, defaulting to the
  first camera.
- A frame is invalid when a state/action sample is older than `max_age_s` or a
  camera frame is older than `camera_max_age_s`. Invalid frames are never used
  as sample starts, and their actions are masked out of `action_masks`.
  Episodes without any valid frame raise an error.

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

Set `cache_dir` to cache the aligned index of each file (disabled by default).
The cache key includes the file path, size, modification time and the
alignment options, so edited recordings or changed configs are re-indexed.

### TF tree

TF specs are resolved through the transform tree, so `parent_frame` does not
have to be the direct parent of `child_frame`. Edges from the spec's TF topic
are zero-order-hold aligned per frame, edges from the latched topics listed in
`static_tf_topics` (usually `['/tf_static']`) are constant, and the chain is
composed at every frame. For example, with
`base_link → head_yaw → head_pitch → camera_high`, the spec
`dict(topic='/tf', parent_frame='base_link', child_frame='camera_high')`
returns the moving head-camera pose. A frame with two parents or unconnected
frames raise an error.

## Video streams

For `CompressedVideo` topics the index records which messages are H.264 IDR
keyframes. `ProcessMcapInputs` decodes a frame with PyAV from the nearest
preceding keyframe up to the requested frame, so its cost grows with the
keyframe interval: decoding a 1080p frame from a 250-frame GOP takes about
0.5 s. Record training data with:

- a short keyframe interval (`-g 30` or less; `-g 1` decodes like JPEG),
- no B-frames (`-bf 0`), as also required by Foxglove,
- SPS/PPS repeated before every keyframe.

Frames before the first keyframe of a recording are marked invalid.

## Notes

- Compared with a LeRobot export made by a recorder that minimizes cross-stream
  skew, the hold rule can select the preceding low-dimensional sample on some
  frames (one sample period, about 12 ms at 80 Hz). Camera frames match.
- `ProcessMcapInputs` opens the recording for each sample and closes it before
  returning, so no file handles are shared across DataLoader workers.
