# LeRobot subtask 数据与真机 Planner

## 同一个数据集支持 v2.1 和 v3

`LeRobotSubtaskDataset` 自动读取以下任一种 episode 元数据，不需要转换：

- LeRobot v2.1：`meta/episodes.jsonl`。
- LeRobot v3：`meta/episodes/**/*.parquet`。

数据集、`ParquetDatasetV3` 和 `TrainingSubtaskCatalog` 共用本地读取器
`fluxvla/datasets/utils/lerobot_metadata.py`。不生成 Hugging Face 元数据缓存。
若两种文件同时存在，保留原 `ParquetDatasetV3` 的 JSONL 优先规则；
选中的文件损坏或缺少标注时直接报错，不偷偷换另一份标注。

这不代表任意标准 LeRobot 数据都自带 subtask。每个 episode 仍需要
`episode_index`、`length`、恰好一个整体任务描述的 `tasks`，以及完整的
`<subtask_prefix>_subtask_names/start_frames/end_frames`。
区间使用 `[start, end)`，不允许空标签、重叠、缺口或跨 episode 边界。
默认前缀是 `dense`；视频仍由 `meta/info.json` 的模板和相机元数据寻址。
v2.1 的逐 episode 视频与 v3 的 chunk/file 视频及时间偏移均支持。

训练使用当前帧所在 subtask；在线 planner 只按总任务选择训练候选词表，
不会使用在线帧号查训练轨迹。两版采用相同的标注校验、去重和候选编号逻辑。

## 真机入口

以下 runner 共用顶层 `policy` / `observation_adapter` 配置和规划生命周期：

- Aloha / AlohaRTC
- Franka（joint / cartesian、单臂 / 双臂）
- reBot Dual / reBot DualRTC
- Tron2 / Tron2RTC
- UR / URRTC
- OLI / OLIRTC（交互或连续模式，使用 mros，不依赖 rospy）

保留机器人自己的观测、反归一化、夹爪处理和动作布局。
无需在每个 runner 的构造函数中重复添加 planner 参数。
配置只解决接入问题：必须使用匹配该机器人动作空间、相机、统计量和技能标注的
VLA / planner，不应把 RoboDojo 的模型和动作配置直接用于另一种真机。

## RTC / 异步执行的规划边界

Planner 模式使用一个可取消的动作发送线程，并在下一次规划前等待真实执行确认。
它不是把原来的无限预取队列直接接到 planner 上：

1. 停止并等待旧发送线程退出，再采集当前观测。
2. Planner 与 VLA 使用同一份观测。
3. 执行动作；停止、超时或新 episode 都不能让旧发送线程继续发布。
4. 只回传实际发布的输入动作步数，不用 `sleep(horizon / rate)` 推算执行成功。
5. 同一 subtask 继续时，RTC 使用原始预测中**实际未执行的后缀**；
   不把规划耗时当成机器人已经执行的步数。
6. 换 subtask 或 episode 时清空旧前缀和历史。

因此支持 RTC runner 的前缀条件和异步发送，但在 planner 决策点增加了执行屏障，
不保留跨规划点的推理／执行重叠。这是为了避免旧技能队列覆盖新技能；
不是无性能代价的原生异步预取。`policy=None` 时保留原有纯 VLA RTC／异步流水线。

Tron2 的 MoveJ / ServoJ 都回传输入动作步数，ServoJ 的插值点不计成额外模型步数；
首个预测 waypoint 会明确发送，单动作 chunk 也不再只发送夹爪。

原模型／传输限制仍保留：UR RTC 只支持 prefix 方法；Planner + RTC 要求本地模型，
旧远程传输没有携带归一化前缀，不能假装远程调用已经用了 RTC。
不使用 RTC 的 Planner + 远程 VLA 路径不受影响。
Aloha 的独立移动底盘 `use_robot_base=True` 仍明确拒绝 planner，
不能把停止手臂发送当成已经安全停止底盘。

可在 `inference` 中设置：

- `execute_horizon`：每次确认的最大动作步数。
- `policy_max_observation_age_s`：观测过期阈值，默认 10 秒。
- `policy_execution_timeout_s`：发送超时，默认 120 秒。
- `policy_stop_timeout_s`：停止线程等待时间，默认 5 秒。

动作发送计数不是物理到位或任务成功的证明。Planner 成功判定仍按其配置执行，
上述接入不依赖仿真器成功信号。

## 验证范围

新增测试覆盖原生 JSONL / parquet、v2.1 / v3 视频寻址、候选一致性，以及
上述全部真机与 RTC 入口、执行确认、取消、线程退出、前缀隔离和 OLI 连续模式。
使用假的传感器和发送接口，不连接真实机器人；真机安全与任务成功率仍需实际验收。
