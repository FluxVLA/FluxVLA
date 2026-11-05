# FluxVLA Engine：具現知能向け「ワンストップ」の VLA エンジニアリング基盤

<p align="center">
  <img src="assets/fluxvla.png" alt="FluxVLA" width="600">
</p>

<div align="center">
<a href="https://arxiv.org/abs/2609.17210"><img src="https://img.shields.io/badge/arXiv-2609.17210-b31b1b" alt="arXiv"></a>
<a href="https://huggingface.co/limxdynamics/FluxVLAEngine"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<a href="https://fluxvla.limxdynamics.com"><img src="https://img.shields.io/badge/Documentation-Purple?color=8A2BE2&logo=readthedocs"></a>
<a href="https://fluxvla.limxdynamics.com/zh/"><img src="https://img.shields.io/badge/中文文档-red?logo=readthedocs"></a>
<a href="https://github.com/limxdynamics/FluxVLA/issues/1"><img src="https://img.shields.io/badge/微信-green?logo=wechat"></a>
<a href="https://github.com/limxdynamics/FluxVLA/issues/1"><img src="https://img.shields.io/badge/飛書-3370FF?logo=lark&logoColor=white"></a>
</div>

<div align="center">

[English](README.md) | [簡体中文](README_zh-CN.md) | 日本語

</div>

FluxVLA Engine は、具現知能（Embodied Intelligence）の実運用を見据えた、エンドツーエンドの全チェーン一体型エンジニアリングプラットフォームです。統一設定、標準インターフェース、モジュール分離、デプロイ可能性を中核とした設計思想により、データから実機へのデプロイまでをつなぐ完全なエンジニアリング・クローズドループを構築します。また「標準化された産学研の基盤」を目標として、VLA 研究・開発におけるエンジニアリング上の参入障壁を大幅に引き下げます。

## 実機デモ

<p align="center">
  <img src="docs/fluxvla-real-robot-demo-compressed.gif" alt="FluxVLA の実機タスクデモ" width="800">
</p>
<p align="center">
  <em>移動マニピュレーション、卓上整理、双腕での布折り、バッグからの物体取り出し（倍速再生）。</em>
</p>

## フレームワーク

<p align="center">
  <img src="assets/framework.png" alt="Framework Architecture" width="800">
</p>

## パフォーマンス

#### LIBERO

| Codebase                         |                                                     Libero-Spatial                                                      |                                                      Libero-Object                                                      |                                                      Libero-Goal                                                      |                                                      Libero-Long                                                      |                                                Libero-Average                                                |
| -------------------------------- | :---------------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: |
| FluxVLA(SmolVLA)                 |      [86.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_libero_spatial_full_finetune_bs64)      |      [92.4](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_libero_object_full_finetune_bs64)       |      [91.4](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_libero_goal_full_finetune_bs64)       |       [68.8](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_libero_10_full_finetune_bs64)        |                                                     84.7                                                     |
| FluxVLA(Cosmos3-Edge)            |                                                          95.6                                                           |                                                          95.6                                                           |                                                         91.6                                                          |                                                         94.8                                                          | [94.4](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/cosmos3_edge_libero_full_finetune_bs2048) |
| FluxVLA(GR00T N1.5)              |  [97.4](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_libero_spatial_full_finetune_bs64)   |   [96.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_libero_object_full_finetune_bs64)   |   [94.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_libero_goal_full_finetune_bs64)   |  [93.0±1.5](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_libero_10_full_finetune_bs64)  |                                                     95.3                                                     |
| FluxVLA(GR00T N1.7)              | [96.5](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_native_libero_spatial_full_finetune_bs64)  |  [97.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_native_libero_object_full_finetune_bs64)  |  [97.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_native_libero_goal_full_finetune_bs64)  | [92.0±1.0](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_native_libero_10_full_finetune_bs64) |                                                    95.93                                                     |
| FluxVLA(Qwen3VL 0.6B+GR00T N1.5) | [96.0](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_qwen3vl_0.6b_libero_object_full_finetune_bs64) | [99.4](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_qwen3vl_0.6b_libero_object_full_finetune_bs64) | [95.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_qwen3vl_0.6b_libero_goal_full_finetune_bs64) |  [94.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_qwen3vl_0.6b_libero_10_full_finetune_bs64)  |                                                    96.20                                                     |
| FluxVLA(DreamZero)               | [98.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dreamzero_libero_spatial_full_finetune_w_cache_bs64) | [98.8](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dreamzero_libero_object_full_finetune_w_cache_bs64)  | [93.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dreamzero_libero_goal_full_finetune_w_cache_bs64)  |  [94.8](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dreamzero_libero_10_full_finetune_w_cache_bs64)   |                                                    96.25                                                     |
| FluxVLA(PI0)                     |   [98.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_libero_spatial_full_finetune_bs64)   |   [98.8](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_libero_object_full_finetune_bs64)    |   [96.8](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_libero_goal_full_finetune_bs64)    |    [93.2](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_libero_10_full_finetune_bs64)     |                                                    96.85                                                     |
| FluxVLA(Cosmos3-Nano)            |                                                          96.0                                                           |                                                          99.6                                                           |                                                         94.0                                                          |                                                         98.0                                                          | [96.9](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/cosmos3_nano_libero_full_finetune_bs2048) |
| FluxVLA(FastWAM)                 |                                                          96.6                                                           |                                                          99.4                                                           |                                                         97.6                                                          |                                                         96.2                                                          |    [97.45](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_libero_full_finetune_bs16)    |
| FluxVLA(PI0.5)                   |  [98.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_libero_spatial_full_finetune_bs64)   |   [99.6](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_libero_object_full_finetune_bs64)   |   [98.0](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_libero_goal_full_finetune_bs64)   |  [95.6±1.0](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_libero_10_full_finetune_bs64)  |                                                    97.95                                                     |
| FluxVLA(FastWAM-IDM)             |                                                          99.8                                                           |                                                          98.0                                                           |                                                         98.4                                                          |                                                         96.2                                                          |  [98.10](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_idm_libero_full_finetune_bs16)  |
| FluxVLA(FastWAM-Joint)           |                                                          99.2                                                           |                                                          98.8                                                           |                                                         99.6                                                          |                                                         95.8                                                          | [98.35](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_joint_libero_full_finetune_bs16) |
| FluxVLA(DiT4DiT)                 |                                                          96.20                                                          |                                                          99.60                                                          |                                                         99.20                                                         |                                                         99.60                                                         | [98.65](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dit4dit_libero_all_full_finetune_bs256)  |

#### RoboCasa GR1

| モデル              | 学習データ          | Cabinet | Drawer | Microwave | Generalization | Average                                                                                                                                         |
| ------------------- | ------------------- | ------- | ------ | --------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| FluxVLA(GR00T N1.5) | 24 タスク、30 デモ  | 22.7%   | 35.7%  | 32.5%     | 48.9%          | [44.3%(50trials)](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_robocasa_gr1_24x30_finetune_bs64)                  |
| FluxVLA(GR00T N1.7) | 24 タスク、全データ | 53.00%  | 51.00% | 47.00%    | 45.11%         | [46.42%（各タスク 50 試行）](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_native_robocasa_full_finetune_bs512)         |
| FluxVLA(FastWAM)    | 24 タスク、全データ | 55.00%  | 47.00% | 47.00%    | 50.00%         | [49.92%（各タスク 50 試行）](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_robocasa_full_data_full_finetune_bs256)        |
| FluxVLA(PI0)        | 24 タスク、全データ | 60.00%  | 56.00% | 48.00%    | 49.33%         | [51.00%（各タスク 50 試行）](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_robocasa_full_data_full_finetune_bs256)  |
| FluxVLA(PI0.5)      | 24 タスク、全データ | 60.00%  | 51.00% | 52.00%    | 50.44%         | [51.42%（各タスク 50 試行）](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_robocasa_full_data_full_finetune_bs256) |
| FluxVLA(DiT4DiT)    | 24 タスク、全データ | 63.00%  | 52.00% | 59.00%    | 57.00%         | [57.25%（各タスク 50 試行）](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dit4dit_robocasa_full_data_full_finetune_bs64)         |

#### 注記

- `Cabinet`：`PnPBottleToCabinetClose` + `PnPWineToCabinetClose`。
- `Drawer`：`PnPCanToDrawerClose` + `PnPCupToDrawerClose`。
- `Microwave`：`PnPMilkToMicrowaveClose` + `PnPPotatoToMicrowaveClose`。
- `Generalization`：残り 18 個のポストトレーニング新規タスク。
- RoboCasa の結果は、各タスク 50 試行で評価しています。

#### RoboDojo

RoboDojo の完全評価は 42 個のベンチマークタスクで構成されます。30 個の独立タスクは各 50 試行、12 個の汎化タスクは標準レイアウト 25 試行とランダムレイアウト 25 試行で評価し、モデルおよびシードごとに計 2,100 episode となります。指標の表記は進捗スコア / 成功率（%）です。平均は、汎化（Gen-Std と Gen-Rand の平均）、精度、長期ホライゾン、記憶、オープンタスクを等しく重み付けした値です。

| モデル                |                                                                                                                                     平均 | 標準汎化（Gen-Std） | ランダム汎化（Gen-Rand） |           精度 | 長期ホライゾン |           記憶 | オープンタスク |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------: | ------------------: | -----------------------: | -------------: | -------------: | -------------: | -------------: |
| FluxVLA(VPP2)         |                                                                              [39.62 / 32.56%](https://huggingface.co/Haodong082399/VPP2) |      52.21 / 46.56% |           19.92 / 11.22% | 43.28 / 35.58% | 56.60 / 37.08% | 57.98 / 57.56% |   4.19 / 3.67% |
| FluxVLA(Cosmos3-Nano) |                   [3.03 / 0.93%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/cosmos3_nano_robodojo_full_finetune_bs2048) |        3.95 / 1.33% |             1.20 / 0.67% |   2.29 / 0.00% |   8.74 / 2.75% |   1.23 / 0.67% |   0.30 / 0.25% |
| FluxVLA(GR00T N1.7)   | [3.08 / 1.45%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_qwen3vl_2b_robodojo_full_finetune_freeze_vlm_bs256) |        6.52 / 4.33% |             0.85 / 0.33% |   2.11 / 0.50% |   6.19 / 1.50% |   3.13 / 2.67% |   0.30 / 0.25% |
| FluxVLA(DiT4DiT)      |                         [4.84 / 2.45%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dit4dit_robodojo_full_finetune_bs128) |        5.67 / 3.33% |             0.83 / 0.00% |   4.49 / 0.00% |  12.17 / 6.50% |   2.45 / 2.33% |   1.83 / 1.75% |
| FluxVLA(SmolVLA)      |                         [5.29 / 2.98%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_robodojo_full_finetune_bs512) |        8.15 / 5.33% |             0.30 / 0.00% |   8.70 / 4.50% |   8.89 / 4.75% |   3.97 / 2.33% |   0.67 / 0.67% |
| FluxVLA(FastWAM)      |                          [5.29 / 2.97%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_robodojo_full_finetune_bs32) |        7.07 / 3.67% |             0.52 / 0.33% |   3.96 / 0.25% |  14.99 / 9.50% |   2.95 / 2.33% |   0.78 / 0.75% |
| FluxVLA(GR00T N1.5)   |                  [5.50 / 3.17%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_robodojo_full_finetune_bs640) |        6.48 / 3.33% |             1.62 / 0.67% |   2.38 / 0.00% |  15.36 / 9.25% |   5.48 / 4.33% |   0.25 / 0.25% |
| FluxVLA(PI0)          |                   [5.96 / 3.37%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_robodojo_full_finetune_bs256) |       13.05 / 9.67% |             0.78 / 0.00% |   7.62 / 4.00% |  11.76 / 6.00% |   3.52 / 2.00% |   0.00 / 0.00% |
| FluxVLA(PI0.5)        |                 [13.61 / 8.83%](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_robodojo_full_finetune_bs256) |      22.65 / 16.00% |             6.25 / 2.33% | 18.28 / 10.25% | 28.04 / 18.75% |   5.10 / 4.00% |   2.20 / 2.00% |

VPP2 は公開された `joint2b_s100000` checkpoint を使用し、環境シード 0、1、2 の平均（計 6,300 試行）を報告しています。平均成功率は **32.56% ± 0.32 パーセントポイント**（母標準偏差）です。詳細は[検証結果](docs/vpp2.md#validation-results)を参照してください。

#### RoboTwin

[Motus](https://arxiv.org/html/2512.13030v1#S5.SS2)、[LingBot-VA](https://arxiv.org/html/2601.21998v2#S4.SS3.SSS2)、[StarVLA](https://arxiv.org/html/2604.05014v1#S5.SS4) でも採用されているマルチタスク学習設定を使用します。各タスクの clean デモ 50 件と randomized デモ 500 件を用いて、全 50 タスクで単一のポリシーを共同学習します。これは、各タスクの clean デモ 50 件で単一タスク学習を行う元の RoboTwin ベンチマークの設定とは異なります。

RoboTwin 公式スクリプトを使用し、Clean（Easy）と Random（Hard）のそれぞれで、各タスクを 100 エピソード評価します。報告する結果はすべて同じ評価 seed（`0`）を使用しており、複数の seed の平均ではありません。付属の設定では `unseen` 指示を使用します。スコアは成功率（%）です。`Average` は Clean と Random の平均で、モデルのチェックポイントへのリンクを含みます。

| Model                    |     Clean |    Random |                                                                                                                                  Average |
| ------------------------ | --------: | --------: | ---------------------------------------------------------------------------------------------------------------------------------------: |
| FluxVLA(PI0)             |     68.26 |     67.76 |                 [68.01](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_robotwin_all_data_full_finetune_bs128) |
| FluxVLA(Cosmos3)         |     82.40 |     77.96 |                 [80.18](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/cosmos3_nano_robotwin_all_data_full_finetune_bs1024) |
| FluxVLA(PI0.5)           |     81.04 |     83.56 |                [82.30](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_robotwin_all_data_full_finetune_bs128) |
| FluxVLA(SmolVLA)         |     87.02 |     85.88 |                       [86.45](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/smolvla_robotwin_all_data_full_finetune_bs512) |
| FluxVLA(PI0.5, SLA init) |     86.34 |     86.92 | [86.63](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_paligemma_robotwin_sla_pretrained_all_data_full_finetune_bs256) |
| FluxVLA(GR00T N1.5)      |     89.34 |     88.34 |                [88.84](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_eagle_3b_robotwin_all_data_full_finetune_bs128) |
| FluxVLA(GR00T N1.7)      |     88.70 |     89.14 |          [88.92](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/gr00t_n17_qwen3vl_2b_robotwin_all_data_full_finetune_bs256) |
| FluxVLA(DiT4DiT)         |     90.78 |     89.54 |                       [90.16](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/dit4dit_robotwin_all_data_full_finetune_bs256) |
| FluxVLA(FastWAM)         | **90.86** | **89.96** |                   [**90.41**](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_robotwin_all_data_full_finetune_bs256) |

## 📢 最新情報

**\[2026/11/10\]** 🔥 FluxVLA は [RLinf](https://github.com/RLinf/RLinf) を同期 PPO/GAE 強化学習バックエンドとして統合しました。PI0.5 の LIBERO-10 と RoboTwin、SmolVLA の LIBERO-10 での RL 学習に対応します。インストール、学習、評価、チェックポイント再開、エクスポートは [RLinf 統合ガイド](docs/rlinf.md) を参照してください。

**\[2026/11/05\]** 🔥 VPP2 に対応しました。

**\[2026/10/27\]** 🔥 RoboTwin 評価に対応しました。

**\[2026/10/24\]** 🔥 FluxVLA は、Anthropic 互換の Messages API、および OpenAI 互換の Chat Completions と Responses API を介した、LIBERO と RoboCasa GR1 での MiniMax M3.1 Flash 評価に対応しました。

**\[2026/10/15\]** 🔥 [FluxThemis](https://github.com/FluxVLA/FluxThemis) を介した RoboDojo 評価に対応しました。

**\[2026/09/16\]** 🔥 FluxVLA Engine の[技術レポート](https://arxiv.org/abs/2609.17210)を arXiv で公開しました。

**\[2026/09/09\]** 🔥 FluxVLA は OpenAI Responses API を介した GPT-6 Astra のチェックポイント不要な LIBERO 評価に対応しました。マルチビュー観測、LIBERO ネイティブのアクション制御、環境変数による認証情報設定、整理されたロールアウト成果物を含みます。

**\[2026/09/09\]** 🔥 FluxVLA-native GR00T N1.7 をオープンソース化しました。LIBERO、RoboCasa、Franka ロボット向けの学習・推論ワークフローを含みます。

**\[2026/08/25\]** 🔥 FluxVLA-native DiT4DiT に対応しました。LIBERO と RoboCasa の学習・推論ワークフローを含みます。

**\[2026/08/20\]** 🔥 FluxVLA-native Cosmos3（Nano、Super、Edge）に対応しました。ポストトレーニングと推論ワークフローを含みます。

**\[2026/08/13\]** 🔥 世界行動モデル FastWAM をサポートしました。

**\[2026/08/10\]** 🔥 FluxVLA は NVIDIA Jetson Orin へのデプロイに対応し、GR00T-N1.5 のエッジ高速推論で 7.4 Hz を達成しました。Orin の初期フラッシュ手順は [docs/orin_flashing.md](docs/orin_flashing.md)、FluxVLA Docker セットアップの起動手順は [docs/orin_docker_runtime.md](docs/orin_docker_runtime.md) を参照してください。

**\[2026/06/30\]** 🔥 Franka の単腕・双腕実機推論をサポートしました。joint/eepose 制御設定とデプロイガイドを含みます。詳細は [docs/franka.md](docs/franka.md) を参照してください。

**\[2026/06/25\]** 🔥 GR00T-RTC 高速化版をサポートしました。RTX 5090 デバイス上で 45 Hz を達成しています。

**\[2026/06/22\]** 🔥 Oli ヒューマノイド全身（移動操作）向けの最小実機推論パス（operator、runner、サンプル設定）を追加しました。詳細は [docs/oli_whole_body.md](docs/oli_whole_body.md) を参照してください。

**\[2026/06/17\]** 🔥 ARM 報酬モデリングと RA-BC/AW-BC 再重み付けをサポートしました。セットアップと使い方は [docs/arm.md](docs/arm.md) を参照してください。

**\[2026/06/10\]** 🔥 GR00T による RoboCasa GR1 シミュレーションタスクに対応しました。

**\[2026/06/04\]** 🔥 Pi0.5-RTC の Triton バックエンドをサポートしました。詳細は [inference_acceleration](docs/inference_acceleration.md) を参照してください。

**\[2026/05/28\]** 🔥 双腕操作向けのモデル分離型 DAgger パイプライン [FluxDAgger](https://github.com/FluxVLA/FluxDAgger) を公開しました。さまざまな VLA と報酬モデルを容易に接続できます。

**\[2026/05/28\]** 🔥 具身操作シミュレーション Benchmark [FluxBisim](https://github.com/FluxVLA/FluxBisim) を公開しました。

**\[2026/05/09\]** 🔥 SmolVLA をサポートしました。

**\[2026/04/24\]** 🔥 Pi0.5-RTC をサポートしました。

**\[2026/04/22\]** 🔥 ZMQ ベースのリモート推論フレームワークをサポートしました。

**\[2026/04/15\]** 🔥 DreamZero WAM をサポートしました。

**\[2026/04/08\]** 🔥 FluxVLA をオープンソース化しました。

## 🛠️ インストール

以下のいずれかのインストール方法を選択してください：

- **推奨：ワンコマンドインストーラ**：通常の学習、シミュレーション評価、実機推論環境に適しています。
- **既存の FluxVLA 環境を更新**：以前の FluxVLA 環境があり、変更された依存関係だけを更新したい場合に使います。
- **ゼロから手動インストール**：各パッケージのインストール手順を完全に制御したい場合のみ使います。

### 推奨：ワンコマンドインストーラ

```bash
conda create -n fluxvla python=3.10 -y
conda activate fluxvla

# モードを 1 つ選択：real-only、sim-only、rlinf-only、または all。
bash scripts/install_env.sh sim-only
# bash scripts/install_env.sh real-only
```

RL モードには、FluxVLA で検証済みのリビジョンに固定した公式
[RLinf](https://github.com/RLinf/RLinf) ソースが必要です：

```bash
git clone https://github.com/RLinf/RLinf.git src/RLinf
git -C src/RLinf checkout --detach 88988ad5999619953b18d10b15bea1d3a6e1cfce
export RLINF_ROOT="$PWD/src/RLinf"

bash scripts/install_env.sh rlinf-only --profile cu128
# 実機、シミュレーション、RL の依存関係をまとめて入れる場合：
# bash scripts/install_env.sh all --profile cu128
```

`rlinf-only` はモデル依存関係、RLinf、Ray をインストールし、デフォルトではシミュレータやアセットを含みません。`all` は実機、シミュレーション、RL の全依存関係をインストールします。`RLINF_ROOT` と `cu128` が必要なのは、この 2 つの RL モードだけです。互換性のため、`full`（モード省略時のデフォルト）は引き続き実機 + シミュレーションのみで、RLinf を含みません。`sim` / `real` は従来の別名として維持し、`fluxvla-all` は `all` の別名です。シミュレータ準備と学習コマンドは [RLinf 統合ガイド](docs/rlinf.md) を参照してください。

<details>
<summary><b>インストーラで問題がある場合：モードと CUDA profile の選択を確認</b></summary>

`sim-only` は LIBERO、RoboCasa、RoboTwin のシミュレーション実行時の依存関係をインストールします。`real-only` は実機とリモート推論の依存関係を、`full` は両方をインストールします。追加のシミュレータ設定は以下のとおりです：

- **RoboCasa：** `sim-only` と `full` では、`./src` 配下の固定バージョンのソース checkout とシミュレータアセットをデフォルトでインストールします。`real-only --with-robocasa` でもインストールできます。アセットは `scripts/download_robocasa_assets.py` が `FLUXVLA_ROBOCASA_ASSET_ENDPOINT`（デフォルトは `HF_ENDPOINT`、次に `https://hf-mirror.com`）を使用してダウンロードします。アセットのみをスキップするには `--skip-robocasa-assets`、ソース checkout とアセットの両方をスキップするには `--skip-robocasa` を指定してください。
- **RoboTwin：** `sim-only` と `full` は Python 依存関係をデフォルトでインストールします。デフォルトの `auto` モードでは、cuRobo のソースディレクトリが存在すると、そのビルド（互換性のある PyTorch が必要）と、既存の RoboTwin checkout のアセット・パス設定が実行されます。`--with-robotwin --profile cu128` を追加すると、不足している固定バージョンのソースを取得し、不足しているアセットと embodiment パスを準備して、PyTorch 2.8 向けに cuRobo をビルドします（`nvcc` が必要）。`--skip-robotwin` を指定すると、Python 依存関係のインストールは維持したまま、これらの設定手順をスキップします。デフォルトの checkout は `src/RoboTwin` です。場所を変更する場合は、インストール時に `FLUXVLA_ROBOTWIN_ROOT` を設定し、評価時の `ROBOTWIN_ROOT` にも同じパスを指定してください。

インストーラはまず現在の CUDA toolkit / `nvcc` バージョンから PyTorch CUDA profile を自動選択します。CUDA >= 12.8 なら `cu128`、それ以外は `cu124` を選びます。toolkit が見つからない場合は、ドライバが報告する CUDA バージョンと GPU 世代にフォールバックします。`--profile cu128` または `--profile cu124` で明示的に上書きできます。

PyTorch のインストール後、FlashAttention wheel は実際の Python tag、PyTorch バージョン、CUDA メジャーバージョン、C++ ABI、CPU アーキテクチャに基づいて選択されます。対象プラットフォームに合う事前ビルド wheel がない場合は、`FLASH_ATTN_WHEEL_URL` を明示的に指定するか、`--skip-flash-attn` を指定してください。

`av` は、conda の依存解決が遅くなるのを避けるため、デフォルトでまず pip wheel からインストールされます。利用可能な wheel がない場合は conda にフォールバックします。conda-forge パッケージを明示的に使いたい場合は `FLUXVLA_AV_INSTALLER=conda` を設定してください。

Linux x86_64 では、TorchCodec の前に conda-forge から `ffmpeg=7` もインストールされます。TorchCodec には `libavutil.so.59` などの FFmpeg 共有ライブラリが必要です。`imageio-ffmpeg` の単体実行ファイルや PyAV wheel は、その共有ライブラリの代わりにはなりません。既存の Torch 2.8 環境は次のコマンドで修復できます：

```bash
conda install -y -c conda-forge "ffmpeg=7"
python -m pip install --force-reinstall "torchcodec==0.7.0"
python -c "from torchcodec.decoders import VideoDecoder; print('TorchCodec OK')"
```

実機 runner では、システム側の ROS インストール自体は引き続き必要です。ROS Noetic マシンでは、推論を起動する前に ROS を source してください：

```bash
source /opt/ros/noetic/setup.bash
```

</details>

<details>
<summary><b>インストーラで問題がある場合：キャッシュ済みまたはミラー済みの FlashAttention wheel を使う</b></summary>

FlashAttention wheel は大きいため、遅いネットワークでは GitHub release のダウンロードが時間の大半を占めることがあります。繰り返しインストールする場合は、正確に一致する wheel ファイルを `./wheelhouse/`、`./wheels/`、または `~/.cache/fluxvla/wheels/` に置くと、インストーラがオンライン取得より先に使用します。ローカルファイルや社内ミラーを指定することもできます：

```bash
FLASH_ATTN_WHEEL_FILE=/path/to/flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl \
bash scripts/install_env.sh sim-only --profile cu128

FLASH_ATTN_WHEEL_BASE_URLS="https://your-mirror.example.com/fluxvla/wheels" \
bash scripts/install_env.sh sim-only --profile cu128
```

</details>

<details>
<summary><b>インストーラで問題がある場合：pip ミラーとタイムアウトをカスタマイズ</b></summary>

インストーラは、まず既存の pip 設定を尊重します。そのインデックスにパッケージがない場合、または pip インデックスが設定されていない場合は、PyPI と複数の一般的なミラーを探査し、応答状況に応じて再試行します。遅い／不安定なネットワークでは、候補インデックスとタイムアウトをカスタマイズできます：

```bash
PIP_INDEX_CANDIDATES="https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple https://pypi.tuna.tsinghua.edu.cn/simple https://pypi.org/simple" \
PIP_INSTALL_TIMEOUT=7200 \
PIP_NETWORK_TIMEOUT=900 \
GH_PROXY=https://ghfast.top \
bash scripts/install_env.sh full
```

</details>

### 既存の FluxVLA 環境を更新

FluxVLA(v0.1.0) をすでに clone / install 済みの場合、conda 環境を作り直す必要はありません。最新コードを取得し、現在のシミュレーション / モデルスタックで変更されたパッケージだけを更新します：

```bash
bash scripts/update_env.sh
```

すでに checkout を更新済みの場合は `--skip-pull`、FluxVLA を editable mode で再インストールしたくない場合は `--skip-project` を指定してください。
更新スクリプトは、DiT4DiT 互換の Diffusers revision、`peft==0.19.1`、`av==14.2.0` を含む統一 base 依存関係全体を更新します。

<details>
<summary><b>等価な手動コマンド</b></summary>

```bash
git pull
conda install -y -c conda-forge "ffmpeg=7"
python -m pip install --upgrade -r requirements-base.txt
python -m pip install --upgrade --only-binary=:all: "av==14.2.0"
python -m pip install --upgrade "torchcodec==0.7.0"  # Torch 2.8。Torch 2.6 は 0.2.1
python -m pip install "mujoco==3.2.6" gymnasium lxml bddl==1.0.1 hydra-core==1.2.0 robomimic==0.2.0
python -m pip install --force-reinstall --no-deps "libero @ git+https://github.com/yinchimaoliang/LIBERO.git@058fda1ddebe92918af091cb6816759ca6d003f0"
python -m pip install --force-reinstall --no-deps "robosuite @ git+https://github.com/yinchimaoliang/robosuite.git@e293cc32ff3c48957a4ebcad09952432b0dc9049"
python -m pip install --no-build-isolation -e .
python -c "import av, diffusers, peft, transformers; from diffusers import Cosmos2_5_PredictBasePipeline; print(av.__version__, diffusers.__version__, peft.__version__, transformers.__version__)"
```

</details>

RoboCasa GR00T サポートは引き続き任意です。インストーラは `sim-only` と `full` で、`./src` 配下の Isaac-GR00T と RoboCasa GR1 ローカル checkout を管理します。RoboCasa 設定を使わない場合は `--skip-robocasa` を指定してください。

更新ヘルパーは PyTorch や FlashAttention を再インストールしません。既存の `flash-attn==2.5.5` 環境は、現在インストールされている PyTorch/CUDA build に対してまだ import できる場合のみ、そのまま使うことを推奨します：

```bash
python - <<'PY'
import torch, flash_attn
from flash_attn.flash_attn_interface import flash_attn_func, flash_attn_varlen_func
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("flash-attn", flash_attn.__version__)
PY
```

現在のインストーラや下記の手動コマンドで PyTorch をアップグレードした場合は、対応する FlashAttention wheel も再インストールしてください。インストーラは現在、サポートされる PyTorch profile に対して `flash-attn==2.8.3.post1` をデフォルトで使用します。

### ゼロから手動インストール

手動パスは `scripts/install_env.sh` を使わない場合のみ利用してください。まず PyTorch、次に FlashAttention、最後に FluxVLA の残りの依存関係をインストールします。

<details>
<summary><b>1. conda 環境を作成する</b></summary>

```bash
conda create -n fluxvla python=3.10 -y
conda activate fluxvla
```

</details>

<details>
<summary><b>2. PyTorch（CUDA バージョン）をインストールする</b></summary>

> **重要**：`pip install -r requirements.txt` を実行する前に、必ず公式の CUDA インデックスから PyTorch を先にインストールしてください。デフォルトの PyPI インデックスでは CUDA 対応ビルドを取得できません。

```bash
# CUDA 12.8
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

他の CUDA バージョンの場合は、`cu128` を該当する値（例：`cu118`、`cu121`）に置き換えてください。詳細は [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) および [https://pytorch.org/get-started/previous-versions/](https://pytorch.org/get-started/previous-versions/) を参照してください。

</details>

<details>
<summary><b>3. flash-attention をインストールする</b></summary>

ワンコマンドインストーラは、公式 release assets から事前ビルド済み FlashAttention wheel をダウンロードします。手動インストールでは、ソースからビルドするのではなく、Python、PyTorch、C++ ABI に一致する wheel をインストールしてください：

```bash
PYTAG=$(python - <<'PY'
import sys
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)
ABI=$(python - <<'PY'
import torch
print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())
PY
)

pip install --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.8cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"
```

PyTorch 2.6 をインストールしている場合は、wheel URL 内の `torch2.8` を `torch2.6` に置き換えてください。

FlashAttention wheel は、インストール済みの Python、PyTorch、CUDA、C++ ABI に強く依存します。`flash-attn==2.5.5` は禁止ではありませんが、現在の PyTorch/CUDA スタック向けに正確にビルドされている場合のみ安全です。PyTorch をアップグレードした後は、必ず対応する FlashAttention wheel を再インストールしてください。

</details>

<details>
<summary><b>4. FFmpeg と av をインストールする</b></summary>

```bash
conda install -c conda-forge "ffmpeg=7" av=14.2.0
```

</details>

<details>
<summary><b>5. fluxvla とその他の依存関係をインストールする</b></summary>

```bash
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

> **補足**：`requirements.txt` は `requirements-base.txt`、`requirements-sim.txt`、`requirements-real.txt` をまとめるファイルになりました。PyTorch はインストールしないため、先に CUDA 版 PyTorch を入れるか、`scripts/install_env.sh` を使用してください。
> TorchCodec は PyTorch とバージョンを合わせる必要があるため、環境スクリプトが別途インストールします。x86_64
> の手動インストールでは、Torch 2.8 に `torchcodec==0.7.0`、Torch 2.6 に
> `torchcodec==0.2.1` を使用します。TorchCodec には conda / システムの
> FFmpeg 共有ライブラリも必要であり、PyAV や `imageio-ffmpeg` だけでは
> 不十分です。Linux aarch64 は PyAV fallback を使用します。

</details>

<details>
<summary><b>Jetson Orin Docker 設定</b></summary>

Jetson Orin の初期フラッシュと JetPack セットアップは [docs/orin_flashing.md](docs/orin_flashing.md)、検証済みの FluxVLA Docker ランタイム手順は [docs/orin_docker_runtime.md](docs/orin_docker_runtime.md) を参照してください。

検証済みの Orin ランタイムは Docker イメージとして公開されています：

```bash
docker pull fluxvla/fluxvla:fluxvla-orin-1.0.0
scripts/run_docker.sh
```

`scripts/run_docker.sh` はこのイメージをデフォルトで使用し、現在のリポジトリをコンテナ内の `/workspace/FluxVLA` にマウントします。詳細は [docs/orin_docker_runtime.md](docs/orin_docker_runtime.md) を参照してください。

</details>

<details>
<summary><b>RoboCasa GR00T ソース checkout（任意）</b></summary>

GR00T N1.5 と N1.7 の設定は、それぞれ `configs/gr00tn15/` と `configs/gr00tn17/` に配置されています。RoboCasa GR00T N1.5 設定（例：`configs/gr00tn15/gr00tn15_eagle_3b_robocasa_30_eps_full_finetune.py`）では、固定された Isaac-GR00T と RoboCasa GR1 task checkout が必要です。ワンクリックインストーラは `sim-only` と `full` でこれらをデフォルト処理し、`./src` に配置します：

```bash
bash scripts/install_env.sh sim-only
```

`FLUXVLA_ROBOCASA_SRC_ROOT=/path/to/src` で別の checkout root を指定できます。これらのソースインストールをスキップする場合は `--skip-robocasa`、`real-only` モードで強制的に含める場合は `--with-robocasa` を使ってください。ランタイム依存関係とパッチ済み robosuite build は `requirements-sim.txt` からインストールされます。

インストーラを使わない場合、等価な手動コマンドは次の通りです：

```bash
pip install "mujoco==3.2.6" gymnasium lxml
pip install "robosuite @ git+https://github.com/yinchimaoliang/robosuite.git@e293cc32ff3c48957a4ebcad09952432b0dc9049"

git clone https://github.com/NVIDIA/Isaac-GR00T.git ./src/Isaac-GR00T
git -C ./src/Isaac-GR00T checkout 4af2b622892f7dcb5aae5a3fb70bcb02dc217b96
pip install --no-deps -e ./src/Isaac-GR00T

git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git \
  ./src/robocasa-gr1-tabletop-tasks
git -C ./src/robocasa-gr1-tabletop-tasks checkout 4840e671596f93ca03651524b9f72ffb1aadfeff
pip install --no-deps -e ./src/robocasa-gr1-tabletop-tasks
```

editable インストールでは `--no-deps` を推奨します。RoboCasa 関連パッケージが FluxVLA のモデルスタックで固定された依存を置き換えないようにするためです。RoboCasa のアセットとデータセットの準備は[データとアセットの準備](#データとアセットの準備)を参照してください。

</details>

<details>
<summary><b>オンライン評価環境（LIBERO / EGL）</b></summary>

レイトレーシング非対応のデバイス（例：A100）で LIBERO を評価したい場合は、[EGL Device GPU Rendering Configuration](https://github.com/google-deepmind/mujoco/issues/572#issuecomment-2419965230) を参照してください。

`scripts/install_env.sh sim-only` と `scripts/install_env.sh full` は、MuJoCo EGL を自動的に探査します。EGL デバイスが見えない場合、インストーラは以下のシステムパッケージをインストールし、NVIDIA GLVND vendor ファイルを作成し、`MUJOCO_GL=egl` の conda activation hook を書き込みます。このチェックを厳格にしたい場合は `FLUXVLA_EGL_SETUP=always`、スキップしたい場合は `--skip-egl-setup` を使ってください。

**システム依存関係のインストール**

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
sudo apt-get update
sudo apt-get install -y libegl1 libglvnd0 libopengl0 libegl-dev libgl1-mesa-dev libx11-dev libglew-dev libosmesa6-dev
```

**環境チェック**

`/proc/1/environ` に以下の環境変数が含まれていることを確認してください：

- `NVIDIA_DRIVER_CAPABILITIES=all`
- `NVARCH=x86_64`
- `NVIDIA_REQUIRE_CUDA=cuda>=12.4`
- `brand=tesla` かつ `driver>=470`

**EGL 設定ファイルの作成**

`/usr/share/glvnd/egl_vendor.d/10_nvidia.json` を作成し、内容は以下の通りにしてください：

```json
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "libEGL_nvidia.so.0"
    }
}
```

環境がすでにこの変数を export していない場合は、評価起動時に `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` を設定してください。

</details>

<details>
<summary><b>pre-commit フックの設定（任意だが推奨）</b></summary>

コードの品質と一貫性を担保するため（特に C++/CUDA コード）、pre-commit フックを導入することを推奨します：

```bash
pip install pre-commit
pre-commit install
```

これにより、コミット前に自動でコードのチェックとフォーマットが行われます。

</details>

<details>
<summary><b>Weights & Biases（wandb）の設定</b></summary>

[Weights & Biases](https://wandb.ai/) は、実験のトラッキングと可視化に使われます。設定手順は次の通りです：

1. wandb をインストール（`requirements.txt` に含まれています）：

```bash
pip install wandb
```

2. wandb アカウントにログイン：

```bash
wandb login
```

3. 環境変数を設定：

```bash
export WANDB_PROJECT=fluxvla        # プロジェクト名（デフォルト：fluxvla）
export WANDB_ENTITY=your-team-name  # チーム名またはユーザー名（デフォルト：None）
export WANDB_MODE=online            # online、offline、または disabled（デフォルト：online）
```

4. 学習時に wandb のログを無効化したい場合は、次を設定：

```bash
export WANDB_MODE=disabled
```

補足：すべての wandb 設定は環境変数から読み取られるため、設定ファイルに追加設定は不要です。

</details>

<details>
<summary><b>TensorBoard の設定（オプション）</b></summary>

[TensorBoard](https://www.tensorflow.org/tensorboard) はオプションのログバックエンドとして、実験メトリクスの可視化に使用できます。設定手順は次の通りです：

1. 設定ファイルの `active_trackers` に `'tensorboard'` を追加：

```python
metric=dict(
    type='VLAMetric',
    active_trackers=('jsonl', 'wandb', 'tensorboard'),
    ...
)
```

設定ファイルを変更せずに、コマンドラインから有効化することも可能です：

```bash
--cfg-options 'runner.metric.active_trackers=[jsonl,wandb,tensorboard]'
```

2. トレーニング後、TensorBoard を起動してメトリクスを確認：

```bash
tensorboard --logdir work_dirs/tensorboard
```

補足：各実験のイベントファイルは `{work_dir}/tensorboard/{run_id}/` に保存され、複数の実験を自動的に比較できます。`TENSORBOARD_LOG_PATH` 環境変数が設定されている場合、そのパスがログディレクトリとして直接使用されます。

</details>

## データとアセットの準備

<details>
<summary><b>用意済みのデータをそのまま使う</b></summary>

必要なデータセットをダウンロードし、`./datasets` ディレクトリに配置してください。設定に応じて、必要なデータセットだけをダウンロードします。

| データセット            | ダウンロードリンク                                                                                                                                                                                       |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| libero-object           | [limxdynamics/FluxVLAData/libero_object_no_noops_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/libero_object_no_noops_lerobotv2.1)                                     |
| libero-spatial          | [limxdynamics/FluxVLAData/libero_spatial_no_noops_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/libero_spatial_no_noops_lerobotv2.1)                                   |
| libero-10               | [limxdynamics/FluxVLAData/libero_10_no_noops_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/libero_10_no_noops_lerobotv2.1)                                             |
| libero-goal             | [limxdynamics/FluxVLAData/libero_goal_no_noops_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/libero_goal_no_noops_lerobotv2.1)                                         |
| RoboCasa GR1 (30 demos) | [limxdynamics/FluxVLAData/robocasa_gr1_24tasks_first30ep](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/robocasa_gr1_24tasks_first30ep)                                             |
| RoboCasa GR1            | [limxdynamics/FluxVLAData/robocasa_lerobot_V2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/robocasa_lerobot_V2.1)                                                               |
| RoboTwin Clean          | [limxdynamics/FluxVLAData/robotwin_lerobotv2.1/robotwin_clean_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/robotwin_lerobotv2.1/robotwin_clean_lerobotv2.1)           |
| RoboTwin Random         | [limxdynamics/FluxVLAData/robotwin_lerobotv2.1/robotwin_randomized_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/robotwin_lerobotv2.1/robotwin_randomized_lerobotv2.1) |
| RoboDojo                | [RoboDojo-Benchmark/RoboDojo（LeRobot v2.1）](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo_lerobot_v21_video)                                                     |
| RoboDojo v3 + subtasks  | [limxdynamics/FluxVLAData/RoboDojo_lerobot_v3](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/RoboDojo_lerobot_v3)                                                                   |
| ARM manual test         | [limxdynamics/FluxVLAData/ARM_manual_test_10Episodes_lerobotv3.0](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/ARM_manual_test_10Episodes_lerobotv3.0)                             |
| RealRobot_AgileX_aloha  | [limxdynamics/FluxVLAData/RealRobot_AgileX_aloha_lerobot_v2](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/RealRobot_AgileX_aloha_lerobot_v2)                                       |
| RealRobot_UR3_Chem      | [limxdynamics/FluxVLAData/RealRobot_UR3_Chem_lerobot_v2](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/RealRobot_UR3_Chem_lerobot_v2)                                               |

例えば、`libero-10` データセットをダウンロードする場合：

```bash
huggingface-cli download limxdynamics/FluxVLAData --repo-type dataset --include "libero_10_no_noops_lerobotv2.1/*" --local-dir ./datasets
```

`libero_10_no_noops_lerobotv2.1` を、ダウンロードしたいデータセットに対応するフォルダ名に置き換えてください。

subtask 条件付き PI05 の学習や Qwen3.5 による subtask 予測には、dense
subtask アノテーション付き LeRobot v3.0 データをダウンロードします
（35 タスク、3,500 episode、約 63.9 GB）：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  hf download limxdynamics/FluxVLAData \
  --repo-type dataset \
  --include "RoboDojo_lerobot_v3/**" \
  --local-dir ./datasets
```

`./datasets/RoboDojo_lerobot_v3` 内の `data/`、`meta/`、`videos/` をまとめて
保持してください。両 subtask 学習設定はこのディレクトリを既定で読み込みます。
別の場所に保存する場合は `ROBODOJO_SUBTASK_DATA_ROOT` を設定します。
データとフレームデータのキャッシュに十分な容量を確保してください。同じ
アノテーション版のローカルデータがあれば、再ダウンロードは不要です。

既存の全タスク RoboDojo 設定は引き続き LeRobot v2.1 を既定で使用します。
この v3 データを使うには、フレームデータセットの `data_root_path` と
`type='ParquetDatasetV3'` の両方を変更し、`instruction_source='task'` と
元の正規化設定を保持します。パスだけの変更では不十分です。
シミュレータの `robodojo_root` はソースコードとアセットの場所であり、
このデータセットの場所には変更しません。両学習設定と全タスク PI05 の
上書き例は [subtask 学習ガイド](docs/subtask_training.md) を参照してください。

公開済みの 30 デモのサブセットで RoboCasa GR00T を学習する場合は、データセットを `./datasets` にダウンロードします：

```bash
huggingface-cli download limxdynamics/FluxVLAData \
  --repo-type dataset \
  --include "robocasa_gr1_24tasks_first30ep/*" \
  --local-dir ./datasets
```

全量の RoboCasa GR1 データで学習する場合は、include パターンを `robocasa_lerobot_V2.1/*` に置き換えてください。

RoboTwin の学習では、Clean と Randomized の両データセットを `./datasets` にダウンロードします：

```bash
huggingface-cli download limxdynamics/FluxVLAData \
  --repo-type dataset \
  --include "robotwin_lerobotv2.1/*" \
  --local-dir ./datasets
```

付属の設定は、両データセットを `./datasets/robotwin_lerobotv2.1/` から直接読み込みます。データは [StarVLA/RoboTwin-Randomized](https://huggingface.co/datasets/StarVLA/RoboTwin-Randomized/tree/main) に由来し、ドメインごとに LeRobot v2.1 形式で統合されています。

</details>

<details>
<summary><b>LLaVA-665K の raw データ：VLM SFT と VLA/VLM 混合学習</b></summary>

LIBERO と同様にデータを `./datasets` に置き、リポジトリのルートからコマンドを実行します。
設定は `./datasets/llava665k` の元の JSON と展開済み画像を直接読み込みます。
**JSONL/Parquet への変換や `catalog.json` は不要です。**

1. 古い 150K アノテーションではなく、**665K 混合アノテーション**を取得します：

```bash
hf download liuhaotian/LLaVA-Instruct-150K llava_v1_5_mix665k.json \
  --repo-type dataset --local-dir ./datasets/llava665k
```

2. [LLaVA 公式の準備手順](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/README.md#visual-instruction-tuning)
   に従い、次の **5 種類の画像**をすべてダウンロードして展開します。
   アノテーションのダウンロードには画像は含まれません。

| ソース        | ダウンロード                                                                                                                                         | `./datasets/llava665k` 内の展開先 |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| COCO          | [train2017.zip](http://images.cocodataset.org/zips/train2017.zip)                                                                                    | `coco/train2017/`                 |
| GQA           | [images.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip)                                                                              | `gqa/images/`                     |
| OCR-VQA       | [Download script](https://drive.google.com/drive/folders/1_GYPY5UkUy7HIcR0zq3ZCFgeZN7BAfm_?usp=sharing)                                              | `ocr_vqa/images/`                 |
| TextVQA       | [train_val_images.zip](https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip)                                                           | `textvqa/train_images/`           |
| Visual Genome | [images.zip](https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip), [images2.zip](https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip) | `vg/VG_100K/`, `vg/VG_100K_2/`    |

OCR-VQA は LLaVA の指定どおり `.jpg` のファイル名を使用します。
画像の相対パスを維持し、余分な階層を追加しないでください。最終構成は次のとおりです：

```text
datasets/
├── libero_10_no_noops_lerobotv2.1/
└── llava665k/
    ├── llava_v1_5_mix665k.json
    ├── coco/train2017/
    ├── gqa/images/
    ├── ocr_vqa/images/
    ├── textvqa/train_images/
    └── vg/
        ├── VG_100K/
        └── VG_100K_2/
```

完全なデータが別のディスクや OSS マウントにある場合は、シンボリックリンクで再利用できます。
`./datasets/llava665k` が存在しない場合にのみ、リンク元を実際のディレクトリに置き換えて実行します：

```bash
mkdir -p ./datasets
ln -s /path/to/existing/llava665k ./datasets/llava665k
```

初回読み込み時に `./datasets/.cache/vlm/` へ小さなバイトオフセット索引を自動作成し、
以後は再利用します。キャッシュは書き込み可能にする必要がありますが、raw データは
読み取り専用でも構いません。画像欠損や無効なサンプルはエラー／再試行の対象となり、
自動ダウンロードや修復は行いません。

3. 下記の **Checkpoint の準備**に従い、対応する重みを `./checkpoints` に置いて設定を選びます：

| 学習                  | 設定                                                                                   |
| --------------------- | -------------------------------------------------------------------------------------- |
| Pi05 SFT              | [Pi05 LLaVA-665K](configs/pi05/pi05_paligemma_llava665k_full_finetune.py)              |
| Qwen3-VL-2B SFT       | [Qwen3-VL-2B](configs/vlm/qwen3vl_2b_llava665k_full_finetune.py)                       |
| RoboTwin + LLaVA-665K | [Pi05 RoboTwin](configs/pi05/pi05_paligemma_robotwin_llava665k_mixed_full_finetune.py) |
| RoboCasa + LLaVA-665K | [Pi05 RoboCasa](configs/pi05/pi05_paligemma_robocasa_llava665k_mixed_full_finetune.py) |

混合学習には上記の RoboTwin/RoboCasa データも必要です。
例えば `./checkpoints/pi05_base` を準備した後、2 GPU で Pi05 SFT を起動します：

```bash
NPROC_PER_NODE=2 bash scripts/train.sh \
  configs/pi05/pi05_paligemma_llava665k_full_finetune.py \
  ./work_dirs/pi05_vlm_sft
```

**TextVQA 生成評価**：
[`TextVQA_0.5.1_val.json`](https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json)
を `./datasets/textvqa/` に保存し、画像は
`./datasets/llava665k/textvqa/train_images/` を再利用します。検証用アノテーションを
SFT の学習データに追加しないでください。上記コマンドに `--eval-after-train` を
追加すると、`eval.type='TextVQAEvalRunner'` が学習済みモデルと base モデルを比較します。
LLaVA 学習データの追加分割は行いません。
両方の Qwen 設定もこの評価に対応しています。Qwen と純粋な Pi05 SFT は
1 エポックを最後まで学習し、エポック終了時に保存します。GPU ごとのバッチサイズを 4、
勾配累積を 2 とし、2 GPU での実効バッチサイズは 16 のままです。

入出力、データ比率、タスク順序と制約は [VLM データと学習](docs/vlm_data.md)
を参照してください。ロボット動作データは既存の LeRobot pipeline を使用します。

</details>

<details>
<summary><b>変換後の正規化統計量の計算</b></summary>

学習データ、ロボットのアクション定義、アクションホライズン、または終端 padding
の方針を変更した場合は、正規化統計量を再計算してください。自動学習フローと
コマンドラインツールは同じ実装を呼び出すため、profile とデータセット設定が同じなら
同じ統計量を生成します。

`auto_compute_statistics` を有効にした config では、起動時に次の優先順位で処理します：

1. インラインの `dataset_statistics` があれば、それを使用する；
2. なければ、`dataset_statistics_path` があれば、そのパスから読み込む；
3. どちらもなければ、rank 0 で変換後の統計量を一度だけ計算し、作業ディレクトリに
   `dataset_statistics.json` と `dataset_statistics_metadata.json` を保存する。

PI0.5 の UR3、双腕 Franka、Tron2 学習 config は、この自動フローを使用します。
ALOHA config は、学習時の正規化とアクションの逆正規化の両方で、
`gs://openpi-assets/checkpoints/pi05_base/assets/trossen/norm_stats.json`
にある OpenPI PI0.5 公式 Trossen 統計量を使用します。RoboCasa は、
起動のたびに全データセットを走査しないよう、データセット固有の統計量を
リポジトリ内に保持します。リポジトリのルートからデータセット固有の
統計量を手動で計算するには：

```bash
conda activate fluxvla

# UR3：6 関節は相対アクション、グリッパーは絶対アクション。
python tools/compute_transformed_dataset_stats.py /path/to/ur3 \
  --profile ur3 --action-horizon 50 \
  --variable-name _PI05_UR3_STATS --output /tmp/ur3_stats.py

# 双腕 Franka の関節位置：関節は相対アクション、グリッパーは絶対アクション。
python tools/compute_transformed_dataset_stats.py /path/to/franka \
  --profile franka-qpos --action-horizon 50 \
  --variable-name _PI05_FRANKA_QPOS_STATS \
  --output /tmp/franka_qpos_stats.py

# 双腕 Franka のデカルト姿勢：すべて絶対アクション。
python tools/compute_transformed_dataset_stats.py /path/to/franka \
  --profile franka-eepose --action-horizon 50 \
  --variable-name _PI05_FRANKA_EEPOSE_STATS \
  --output /tmp/franka_eepose_stats.py

# Tron2：アーム、頭部、グリッパーの qpos 目標はすべて絶対値。
python tools/compute_transformed_dataset_stats.py /path/to/tron2 \
  --profile tron2 --action-horizon 50 \
  --variable-name _TRON2_STATS --output /tmp/tron2_stats.py

# RoboCasa GR1：両腕と腰の関節は相対アクション、Fourier ハンド命令は絶対値。
python tools/compute_transformed_dataset_stats.py /path/to/robocasa_lerobot_V2.1 \
  --profile robocasa-joint-delta --action-horizon 16 \
  --statistic-name robocasa_gr1_24tasks_joint_delta \
  --variable-name _PI05_ROBOCASA_STATS \
  --output /tmp/pi05_robocasa_joint_delta_stats.py
```

このツールは、設定されたロボット座標系／符号の変換を最初に適用し、次に指定した
アクション次元だけを差分へ変換して、最後に統計量を計算します。完全に絶対アクションを
使用するポリシーでは `--profile absolute` または `--no-delta` を使用できます。
たとえば、アクション列がすでに絶対 qpos である GR00T ポリシーでは
`auto_compute_statistics=dict(profile='absolute')` を指定できます。データセットの
列が異なる場合は、`state_key` または `action_key` を上書きしてください。

出力には `mean`、`std`、`min`、`max`、`q01`、`q99` が含まれるため、
mean/std、min/max、または PI0.5 の分位点正規化に利用できます。自動計算は学習 config
から `action_window_size`、`window_start_idx`、`supervise_terminal_padding`、
`statistic_name` をそのまま引き継ぎます。

OpenPI との一致を保つため、ローカル学習データから ALOHA 統計量を
再生成しないでください。リポジトリ内の `_PI05_ALOHA_STATS` は、
PI0.5 Trossen 公式アセットの直接コピーです。異なる ALOHA キャリブレーションや
データドメイン向けに、意図的にデータセット固有の統計量を使用する場合のみ、
次のコマンドで置き換え用の統計量を生成します：

```bash
python tools/compute_transformed_dataset_stats.py /path/to/aloha \
  --profile aloha --action-key observation.state \
  --gripper-input-range=-0.01,0.08 --action-horizon 50 \
  --variable-name _PI05_ALOHA_STATS --output /tmp/aloha_stats.py
```

公式統計量を上書きする場合は、同じ置き換え辞書を
`train_dataloader.dataset.dataset_statistics` と
`inference.denormalize_action.norm_stats` の両方に使用してください。

従来の `tools/compute_pi05_norm_stats.py` コマンドも、汎用ツールの互換ラッパーとして
引き続き利用できます。

終端 padding はデフォルトで統計に含まれます。設定が padding アクションを loss
から除外する場合は `--exclude-terminal-padding` を追加してください。アクションウィンドウの開始位置はデフォルトで
`0` です。設定で意図的に別のオフセットを使う場合にのみ `--window-start-index`
を指定します。大規模データセットでは、`--temp-dir /path/with/free-space`
を使い、一時メモリマップファイルを十分な空き容量のあるディスクに配置してください。

利用可能な profile、カスタム状態／アクションキー、相対アクション mask
などの上書きオプションは、`python tools/compute_transformed_dataset_stats.py --help`
で確認できます。

</details>

<details>
<summary><b>ARM データセット</b></summary>

組み込みの ARM サンプル設定 `configs/arm/arm_clip_aloha_example.py` は、progress ラベル付きの LeRobot v3.x データセットが `./datasets/ARM_manual_test_10Episodes_lerobotv3.0` にあることを前提にしています。

公開済みのサンプルデータセットは、次のコマンドで期待される場所にダウンロードできます：

```bash
huggingface-cli download limxdynamics/FluxVLAData \
  --repo-type dataset \
  --include "ARM_manual_test_10Episodes_lerobotv3.0/*" \
  --local-dir ./datasets
```

ARM の学習は、このデータセットの `progress` 列を直接読み取ります。`progress` を持たない policy / DAgger データセットで RA-BC / AW-BC を使う場合は、まず ARM checkpoint を学習または読み込み、`scripts/compute_arm_awbc_progress.py` で `arm_progress.parquet` を生成してください。詳細は [docs/arm.md](docs/arm.md) と [tools/arm_awbc/README.md](tools/arm_awbc/README.md) を参照してください。

</details>

<details>
<summary><b>アセットの準備</b></summary>

RoboCasa GR1 tabletop tasks では、以下の FluxVLA アセットダウンローダーをサポートされた手順として使用してください。表にはスクリプトが利用する上流アーカイブを示しています。これらを手動でダウンロードして展開するだけでは不十分です。スクリプトはディレクトリ構成の修正と、固定された RoboCasa GR1 checkout 向けの Objaverse XML メタデータ正規化も行います。

| アセットアーカイブ                                         | ダウンロードリンク                                                                                               | ローカルディレクトリ                                       |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `objaverse.zip`, `textures.zip`, `generative_textures.zip` | [robocasa/robocasa-assets](https://huggingface.co/datasets/robocasa/robocasa-assets)                             | `./src/robocasa-gr1-tabletop-tasks/robocasa/models/assets` |
| `fixtures.zip`                                             | [jianzhang96/robocasa-assets](https://huggingface.co/datasets/jianzhang96/robocasa-assets)                       | `./src/robocasa-gr1-tabletop-tasks/robocasa/models/assets` |
| `sketchfab.zip`, `lightwheel.zip`                          | [nvidia/PhysicalAI-DigitalCousin-Assets](https://huggingface.co/datasets/nvidia/PhysicalAI-DigitalCousin-Assets) | `./src/robocasa-gr1-tabletop-tasks/robocasa/models/assets` |

`scripts/install_env.sh` を使う場合、このダウンローダーは `--skip-robocasa` または `--skip-robocasa-assets` が指定されない限り、RoboCasa ソース checkout と一緒にデフォルトで実行されます。手動インストールやアセット更新では、FluxVLA リポジトリのルートから次のコマンドを実行してください。指定した Hugging Face endpoint 経由で必要なアーカイブをダウンロードし、RoboCasa アセットディレクトリに展開し、Objaverse XML メタデータを正規化します：

```bash
python scripts/download_robocasa_assets.py --endpoint https://hf-mirror.com
```

アーカイブや展開済みアセットがすでにローカルに存在する場合でも、XML 互換性処理を適用するためにこのスクリプトを実行してください。アセットがすでに `./src/robocasa-gr1-tabletop-tasks/robocasa/models/assets` に展開済みの場合は、検証と XML 正規化だけを実行できます：

```bash
python scripts/download_robocasa_assets.py --normalize-only
```

シンボリックリンクは必須ではありません。アセットが別のローカルディスクや共有ストレージにすでに存在する場合の便宜的な手段です。

</details>

<details>
<summary><b>SARM データセット</b></summary>

FluxVLA の SARM ワークフローは、標準的な LeRobot v2.1 / v3.x データセットをサポートします。通常の observation / action フィールドに加えて、episodes メタデータに SARM subtask アノテーション列が必要です。

公開済みの SARM サンプルデータセット:

- LeRobot v3.x 版の学習 / 推論向け手動 sparse+dense アノテーション付きデータ: [limxdynamics/FluxVLAData/SARM_manual_test_10Episodes_lerobotv3.0](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/SARM_manual_test_10Episodes_lerobotv3.0)
- LeRobot v3.x 版の手動または VLM アノテーション用未注釈データ: [limxdynamics/FluxVLAData/SARM_vlm_test_10Episodes_lerobotv3.0](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/SARM_vlm_test_10Episodes_lerobotv3.0)
- 新しい LeRobot v2.1 manual 変換版。学習 / 推論や旧来ツール互換向け: [limxdynamics/FluxVLAData/SARM_manual_test_10Episodes_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/SARM_manual_test_10Episodes_lerobotv2.1)
- 新しい LeRobot v2.1 vlm 変換版。手動 stage 書き込みや VLM 自動アノテーション向け: [limxdynamics/FluxVLAData/SARM_vlm_test_10Episodes_lerobotv2.1](https://huggingface.co/datasets/limxdynamics/FluxVLAData/tree/main/SARM_vlm_test_10Episodes_lerobotv2.1)

`./datasets` へは次のようにダウンロードできます:

```bash
huggingface-cli download limxdynamics/FluxVLAData --repo-type dataset --include "SARM_manual_test_10Episodes_lerobotv3.0/*" --local-dir ./datasets
huggingface-cli download limxdynamics/FluxVLAData --repo-type dataset --include "SARM_vlm_test_10Episodes_lerobotv3.0/*" --local-dir ./datasets
huggingface-cli download limxdynamics/FluxVLAData --repo-type dataset --include "SARM_manual_test_10Episodes_lerobotv2.1/*" --local-dir ./datasets
huggingface-cli download limxdynamics/FluxVLAData --repo-type dataset --include "SARM_vlm_test_10Episodes_lerobotv2.1/*" --local-dir ./datasets
```

`manual_*` はそのまま学習 / 推論に使えます。`vlm_*` は手動 stage 書き込みや VLM 自動アノテーションの開始点として使います。`meta/episodes.jsonl` と episode 単位動画を前提とするツールでは v2.1 を、ネイティブな LeRobot v3.x metadata を保ちたい場合は v3.0 を優先してください。

LeRobot v3.x の SARM データセットを使う前に、動画メタデータを確認してください:

- LeRobot v3.x では、複数 episode を 1 本の MP4 にまとめても、1 episode ごとに 1 本の MP4 でも構いません。

- 複数 episode が同じ MP4 を共有する場合は、各 episode の `from_timestamp` / `to_timestamp` がその動画内の区間を正しく表している必要があります。

- 動画がすでに `file-000.mp4`、`file-001.mp4` のように episode ごとに分かれている場合は、各 episode が対応する `file_index` を指し、`from_timestamp` は通常 `0.0` に戻ります。

- ディレクトリ内に複数の MP4 があるのに、すべての episode が `file-000.mp4` を指している場合、その metadata は壊れているため、使用前に修正してください。

- SARM データセット構成、アノテーション列の契約、progress 推論の使い方は [docs/sarm.md](docs/sarm.md) を参照してください。

- 手動 stage 書き込みや VLM ベースの自動アノテーションは [tools/sarm_annotate/README.md](tools/sarm_annotate/README.md) を参照してください。

</details>

<details>
<summary><b>プライベートデータセットのディレクトリ構造</b></summary>

プライベートデータでロボットのアクションを学習する場合は、LeRobot Dataset v2.1 形式を用意してください（例：ALOHA ロボットの HDF5 ファイルを変換）。画像・テキスト SFT では、上記 LLaVA-665K セクションの JSON/JSONL パイプラインを使用します。

SARM については、必要な SARM アノテーション列が含まれていれば、FluxVLA は LeRobot v2.1 と v3.x の両方を扱えます。必要なメタデータ形式は [docs/sarm.md](docs/sarm.md) にまとめています。

データセットのディレクトリ構造は次のとおりです：

```
├── data
│   └── chunk-000
│   │   └── episode_000000.parquet
│   │   └── episode_000001.parquet
│   │   └── ...（さらに多くの parquet ファイル）
│   │   └── episode_00000N.parquet
│   └── chunk-001
│   └── ...（さらに多くの chunk）
│   └── chunk-00N
├── meta
│   └── episodes.jsonl
│   └── episodes_stats.jsonl
│   └── info.json
│   └── tasks.jsonl
├── videos
│   └── chunk-000
│   │   └── camera name 0
│   │   │   └── episode_000000.mp4
│   │   │   └── episode_000001.mp4
│   │   │   └── ...（さらに多くの mp4 ファイル）
│   │   │   └── episode_00000N.mp4
│   │   └── camera name 1
│   │   └── ...（さらに多くのカメラ）
│   │   └── camera name N
│   └── chunk-001
│   └── ...（さらに多くの chunk）
│   └── chunk-00N
```

</details>

## 🤗 チェックポイント準備

必要な事前学習済みチェックポイントをダウンロードし、`./checkpoints` ディレクトリに配置してください。設定に応じて必要なチェックポイントだけをダウンロードします。

ARM と SARM のワークフローでは、通常は学習 / 推論用の CLIP チェックポイントが必要です。SARM の VLM ベース自動アノテーションでは、公式 SARM で使われている Qwen3-VL チェックポイントも必要です。詳細は [docs/arm.md](docs/arm.md) と [docs/sarm.md](docs/sarm.md) を参照してください。

<details>
<summary><b>VLA モデル</b></summary>

| モデル                   | サイズ | ダウンロードリンク                                                                                                                  |
| ------------------------ | ------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| GR00T N1.5               | 3B     | [🤗 Hugging Face](https://huggingface.co/nvidia/GR00T-N1.5-3B/tree/main)                                                            |
| OpenVLA                  | 7B     | [🤗 Hugging Face](https://huggingface.co/openvla/openvla-7b)                                                                        |
| FastWAM_base             | 5B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/fastwam_base)                                         |
| Cosmos-Predict2.5-2B     | 2B     | [🤗 Hugging Face](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)                                                               |
| PI0_base                 | 3B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_base)                                             |
| PI0 RoboCasa（全データ） | 3B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi0_paligemma_robocasa_full_data_full_finetune_bs256) |
| PI05_base                | 3B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_base)                                            |
| SLA_base                 | 3B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/sla_base)                                             |
| PI05_libero              | 3B     | [🤗 Hugging Face](https://huggingface.co/limxdynamics/FluxVLAEngine/tree/main/pi05_libero)                                          |
| SmolVLA                  | 450M   | [🤗 Hugging Face](https://huggingface.co/lerobot/smolvla_base)                                                                      |

Pi05 LLaVA SFT／混合学習では、ベースの重みと tokenizer を設定の指定先へまとめて取得します：

```bash
hf download limxdynamics/FluxVLAEngine --include "pi05_base/*" \
  --local-dir ./checkpoints
```

SLA の事前学習済み重みから PI0.5 を初期化する場合は、重みと tokenizer の両方を含む `sla_base` を取得します：

```bash
hf download limxdynamics/FluxVLAEngine --include "sla_base/*" \
  --local-dir ./checkpoints
```

config が期待するディレクトリ構成を維持したまま PI0 の RoboCasa full-data checkpoint をダウンロードします：

```bash
hf download limxdynamics/FluxVLAEngine \
  --include "pi0_paligemma_robocasa_full_data_full_finetune_bs256/*" \
  --local-dir ./checkpoints
```

DiT4DiT の実行には
[Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
の Diffusers checkpoint が必要です。
`configs/dit4dit/dit4dit_libero_all_full_finetune.py` が期待する revision とディレクトリ構成でダウンロードしてください：

```bash
hf download nvidia/Cosmos-Predict2.5-2B \
  --revision diffusers/base/post-trained \
  --local-dir ./checkpoints/Cosmos-Predict2.5-2B
```

パフォーマンス表からリンクされている FluxVLA DiT4DiT LIBERO checkpoint をダウンロードします：

```bash
hf download limxdynamics/FluxVLAEngine \
  --include "dit4dit_libero_all_full_finetune_bs256/*" \
  --local-dir ./checkpoints
```

デフォルトの Cosmos から学習する設定では、[公式 DiT4DiT LIBERO checkpoint](https://huggingface.co/mondo-robotics/dit4dit-model/tree/main/dit4dit_libero) は必須ではありません。公式モデルを再現する場合、または `model.pretrained_name_or_path` を `_official_dit4dit_ckpt` に設定する場合のみダウンロードしてください：

```bash
hf download mondo-robotics/dit4dit-model \
  --include "dit4dit_libero/*" \
  --local-dir ./checkpoints/dit4dit-model
```

</details>

<details>
<summary><b>視覚言語モデル（VLM）</b></summary>

| モデル     | サイズ | ダウンロードリンク                                                                   |
| ---------- | ------ | ------------------------------------------------------------------------------------ |
| Qwen2.5-VL | 3B     | [🤗 Hugging Face](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)                |
| Qwen3-VL   | 2B     | [🤗 Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)                  |
| Qwen3-VL   | 30B    | [🤗 Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)             |
| SmolVLM2   | 500M   | [🤗 Hugging Face](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) |

Qwen3-VL-2B SFT の設定では、processor と tokenizer を含む完全な checkpoint を取得します：

```bash
hf download Qwen/Qwen3-VL-2B-Instruct \
  --local-dir ./checkpoints/Qwen3-VL-2B-Instruct
```

</details>

<details>
<summary><b>大規模言語モデル（LLM）</b></summary>

| モデル   | サイズ | ダウンロードリンク                                                           |
| -------- | ------ | ---------------------------------------------------------------------------- |
| Qwen 2.5 | 3B     | [🤗 Hugging Face](https://huggingface.co/Qwen/Qwen2.5-3B)                    |
| Qwen 2.5 | 7B     | [🤗 Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B)                    |
| Llama 2  | 7B     | [🤗 Hugging Face](https://huggingface.co/meta-llama/Llama-2-7b-hf/tree/main) |

</details>

<details>
<summary><b>視覚バックボーンネットワーク</b></summary>

| モデル              | ダウンロードリンク                                                                   |
| ------------------- | ------------------------------------------------------------------------------------ |
| CLIP ViT-B/32       | [🤗 Hugging Face](https://huggingface.co/openai/clip-vit-base-patch32)               |
| ViT-Large (DINOv2)  | [🤗 Hugging Face](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m) |
| ViT-SO400M (SigLIP) | [🤗 Hugging Face](https://huggingface.co/timm/ViT-SO400M-14-SigLIP)                  |
| SigLIP2             | [🤗 Hugging Face](https://huggingface.co/google/siglip2-base-patch16-224)            |
| paligemma           | [🤗 Hugging Face](https://huggingface.co/google/paligemma-3b-pt-224)                 |

> **ヒント**：`huggingface-cli download <model-name> --local-dir ./checkpoints/<model-name>` を使うとダウンロードを高速化できます。

組み込みの ARM と SARM 設定では、CLIP ファイルを `./checkpoints/clip-vit-base-patch32` に配置してください：

```bash
huggingface-cli download openai/clip-vit-base-patch32 --local-dir ./checkpoints/clip-vit-base-patch32
```

VLM ベースの自動アノテーションを使う場合は、公式 SARM VLM を `./checkpoints/Qwen3-VL-30B-A3B-Instruct` に配置してください。

</details>

## 🌟 特徴

<details>
<summary><b>All-in-one：1 つの設定ファイルで全工程を管理</b></summary>

- データ、モデル、学習、評価、推論、デプロイに必要な主要パラメータを 1 つの設定ファイルで統一管理できます（再現性とデプロイ性が向上します）。

</details>

<details>
<summary><b>異なる VLA および WAM モデルに対応</b></summary>

- **VLA モデル：** OpenVLA、LlavaVLA、SmolVLA、X-VLA、GR00T N1.5、GR00T N1.7、Pi0、Pi0.5。
- **WAM モデル：** DreamZero、FastWAM（IDM と Joint の各バリアントを含む）、Cosmos3（Nano、Super、Edge）、DiT4DiT。

</details>

<details>
<summary><b>API ベースのモデル推論に対応</b></summary>

- API とツール呼び出しポリシーによる GPT-6 Astra および MiniMax M3.1 Flash の推論をサポートし、ローカルのモデルチェックポイントは不要です。
- [階層型タスク実行](#hierarchical-inference)にも対応します。オンライン GPT が検証済みのサブタスクを選択して完了を確認し、既存の PI05 パイプラインが動作を実行します。API のみのポリシーとは異なり、ローカルの PI05 実行にはチェックポイントと正規化統計が必要です。

</details>

<details>
<summary><b>異なるモジュールに対応</b></summary>

- Llama、Gemma、Qwen 系の LLM バックボーンをサポートします。
- DINOv2、SigLIP の視覚バックボーンをサポートします。
- PaliGemma、Qwen-VL の VLM バックボーンをサポートします。
- 元の LLaVA JSON/JSONL による画像・テキスト SFT と、タスク別の transforms／collator を使う Pi05 VLA/VLM 交互学習に対応します。

</details>

<details>
<summary><b>報酬モデリングワークフローに対応</b></summary>

- [SARM](https://github.com/xdofai/opensarm) の学習、アノテーション、progress 推論をサポートし、LeRobot v2.1/v3.x データセットに対応しています。詳細は [docs/sarm.md](docs/sarm.md) を参照してください。
- [ARM](https://arxiv.org/abs/2604.03037) の報酬モデリング、progress 再構成、RA-BC / AW-BC サンプル再重み付けをサポートします。詳細は [docs/arm.md](docs/arm.md) を参照してください。

</details>

<details>
<summary><b>異なる学習戦略に対応</b></summary>

- FSDP と DDP の併用に対応し、LoRA 学習モードもサポートします。
- train 後に即 eval（eval-after-train）に対応します。
- checkpoint から学習を再開できます。

</details>

<details>
<summary><b>データと重みのフォーマット</b></summary>

- Parquet データセットをサポートし、LeRobot 形式のデータも読み込み可能です。
- safetensors 形式のモデル重みをサポートします。

</details>

<details>
<summary><b>評価と推論の能力</b></summary>

- マルチ GPU によるレイトレーシング非対応デバイスでの libero 評価をサポートします。
- LIBERO と RoboCasa の評価サマリーを Feishu Sheets に自動アップロードできます。詳細は [Feishu Evaluation Reporting](docs/feishu_eval_reporting.md) を参照してください。
- ZMQ ベースのリモート推論インフラをサポートします。サーバー/クライアントアーキテクチャにより、モデル推論を GPU サーバーにオフロードし、リソースが限られたエッジデバイスへのデプロイを可能にします。詳細は [リモート推論サービス](docs/remote_inference_serving.md) を参照してください。
- [RTC（Real-Time Chunking）](docs/rtc.md) をサポートし、チャンク間の軌跡の連続性を向上させます。
- GR00T と PI0.5 の推論を高速化します。詳細は [Inference Acceleration](docs/inference_acceleration.md) を参照してください。Triton の融合カーネル、CUDA Graph のキャプチャ、CUDA のカスタム演算子が含まれます。
- Oli ヒューマノイド全身（移動操作）向けの最小実機推論パスを提供します（rospy センサー入力 + WebSocket 制御。ベース / ハンドコマンドはロボット SDK 統合ポイントです）。詳細は [docs/oli_whole_body.md](docs/oli_whole_body.md) を参照してください。

</details>

<p align="center">
  <img src="assets/VLA_speedup.png" alt="VLA Speedup" width="800">
</p>

## 使い方

VPP2 は、FluxVLA ネイティブサーバーと FluxThemis 評価クライアントを通じて、公開された RoboDojo checkpoint に対応しています。セットアップ、推論、3 シード評価は [VPP2 ガイド](docs/vpp2.md) を、結果と評価範囲は[検証結果](docs/vpp2.md#validation-results)を参照してください。

<a id="hierarchical-inference"></a>

### オンライン GPT + PI05 の階層型推論

[aloha_pi05_gpt6.py](configs/hierarchical/aloha_pi05_gpt6.py) を使用し、既存の
`gpt-6-astra` オンラインサービスを Aloha PI05 実行器に接続します。

- `OpenAISubtaskPlanner` が設定済みのスキル一覧からサブタスクを選びます。
- `OpenAIPredicateMonitor` が現在のカメラ観測からサブタスクと全体タスクの完了を確認します。
- 検証済みのサブタスク指示だけを、既存の Dataset → PI05 → 動作実行パイプラインに渡します。全体タスクの文章や Planner の JSON を直接 VLA に渡すことはありません。

**リポジトリのルートからオンラインプレビューを開始します：**

```bash
export OPENAI_API_KEY='your-api-key'
# 任意：既存の GPT 実行で使用するゲートウェイを再利用します。
# export OPENAI_BASE_URL='https://your-gateway.example/v1'
# 任意：プロバイダーの API キーを格納する環境変数名を指定します。
# export OPENAI_API_KEY_ENV='MY_GPT_KEY'

python scripts/inference.py \
  --config configs/hierarchical/aloha_pi05_gpt6.py \
  --task-description "Put the red cup into the tray." \
  --goal-conditions '{"placed:cup:tray": true}'
```

実行前に Aloha の ROS トピックと生の RGB カメラ入力を設定してください。
選択したサービスには、設定したモデル、Responses の画像入力、厳密な JSON Schema
出力への対応が必要です。通常のチャット API だけでは使用できません。
API キーを設定ファイルに書き込まないでください。

**`dry_run=True` はオンラインプレビューであり、オフラインモードではありません。**
カメラ画像は設定した GPT サービスに送信され、API 料金が発生する場合がありますが、
PI05 の読み込みやロボットへの動作指令は行いません。スキル、チェックポイント、
正規化統計、ハードウェアの停止機構を検証した後、上のコマンドに
`--ckpt-path /absolute/path/to/checkpoint.safetensors` と
`--cfg-options inference.dry_run=False` を追加すると実行を有効化できます。
現在は、固定ベースのアームによる同期実行のみ対応し、RTC は使用できません。

**タスクは Runner の必須初期化設定ではなく、実行時に渡します：**

```python
from mmengine import Config
from fluxvla.engines import build_runner_from_cfg

cfg = Config.fromfile('configs/hierarchical/aloha_pi05_gpt6.py')
cfg.inference.cfg = cfg
runner = build_runner_from_cfg(cfg.inference)
result = runner.run(
    task_description='Put the red cup into the tray.',
    goal_conditions={'placed:cup:tray': True},
)
```

同じ Runner でタスクを順番に実行でき、各回でタスク状態をリセットして実行器を再利用します。
新しいタスクには明示的な `goal_conditions` が必要です。自然言語から完了条件を
自動生成する機能はありません。この設定例が定義するのはカップをトレイに置くスキルであり、
任意のロボット動作への対応を意味しません。構造化生成とローカル検証で不正な決定を拒否し、
完了は Planner の宣言ではなく観測証拠に基づいて判断します。
オフライン再生はテスト用です。スキル定義、完了判定、イベントログ、実行制限の詳細は
[階層型推論ガイド](docs/hierarchical_inference.md)を参照してください。

<details>
<summary><b>ローカルデバッグ</b></summary>

```
/root/miniconda3/envs/fluxvla/bin/torchrun --standalone --nnodes 1 --nproc-per-node [NUM_GPUS] scripts/train.py --config [CONFIG_PATH] --work-dir [WORK_DIR] --cfg-options train_dataloader.per_device_batch_size=[PER_DEVICE_BATCH_SIZE]
```

例：

```
export WANDB_MODE=disabled
/root/miniconda3/envs/fluxvla/bin/torchrun --standalone --nnodes 1 --nproc-per-node 2 scripts/train.py --config configs/pi05/pi05_paligemma_libero_10_full_finetune.py --work-dir ./checkpoints/pi05_paligemma_libero_10_full_finetune --cfg-options train_dataloader.per_device_batch_size=2
```

RoboCasa GR00T のスモーク学習の例：

```bash
WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false \
torchrun --standalone --nnodes 1 --nproc-per-node 1 scripts/train.py \
  --config configs/gr00tn15/gr00tn15_eagle_3b_robocasa_30_eps_full_finetune.py \
  --work-dir work_dirs/smoke_groot_robocasa_train \
  --cfg-options \
    runner.type=FSDPTrainRunner \
    runner.sharding_strategy=no-shard \
    train_dataloader.per_device_batch_size=1 \
    runner.enable_gradient_checkpointing=False \
    runner.max_steps=2 \
    runner.save_iter_interval=1 \
    runner.max_keep_ckpts=2 \
    "runner.metric.active_trackers=('jsonl',)"
```

</details>

<details>
<summary><b>ローカル評価</b></summary>

```
/root/miniconda3/envs/fluxvla/bin/torchrun --standalone --nnodes 1 --nproc-per-node [NUM_GPUS] scripts/eval.py --config [CONFIG_PATH] --ckpt-path [CKPT_PATH] --cfg-options [CFG_OPTIONS]
```

例：

```
export WANDB_MODE=disabled
/root/miniconda3/envs/fluxvla/bin/torchrun --standalone --nnodes 1 --nproc-per-node 2 scripts/eval.py --config configs/pi05/pi05_paligemma_libero_10_full_finetune.py --ckpt-path checkpoints/pi05_paligemma_libero_10_full_finetune_bs64/checkpoints/step-028548-epoch-18-loss=0.0111.safetensors
```

RoboCasa GR00T の評価の例：

```bash
MUJOCO_GL=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false \
PYTHONHASHSEED=7 \
torchrun --standalone --nnodes 1 --nproc-per-node 1 scripts/eval.py \
  --config configs/gr00tn15/gr00tn15_eagle_3b_robocasa_30_eps_full_finetune.py \
  --ckpt-path work_dirs/gr00t_eagle_3b_robocasa_gr1_24x30_finetune_bs64/checkpoints/step-010000.safetensors \
  --cfg-options \
    eval.norm_stats_path=work_dirs/official_groot_gr1_dataset_statistics.json \
    eval.output_dir=work_dirs/gr00t_eagle_3b_robocasa_eval \
    eval.num_trials_per_task=50 \
    eval.seed=7
```

`eval.seed` は RoboCasa の episode seeds と、評価中の確率的な GR00T action sampling seeds を制御します。`PYTHONHASHSEED` は独立しており、Python 起動前に設定する必要があります。報告済みの RoboCasa 結果を再現する場合は、同じ値を使うことを推奨します。

RoboTwin GR00T N1.5 の評価例（全 50 タスク、Clean と Random）：

```bash
WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false \
torchrun --standalone --nnodes 1 --nproc-per-node 2 scripts/eval.py \
  --config configs/gr00tn15/gr00tn15_eagle_3b_robotwin_all_data_full_finetune.py \
  --ckpt-path checkpoints/gr00t_eagle_3b_robotwin_all_data_full_finetune_bs128/checkpoints/step-142386-epoch-03-loss=0.0027.safetensors \
  --cfg-options \
    eval.norm_stats_path=checkpoints/gr00t_eagle_3b_robotwin_all_data_full_finetune_bs128/dataset_statistics.json \
    eval.result_output_dir=work_dirs/gr00t_robotwin_eval \
    "eval.task_suite_name=['clean','random']" \
    eval.num_trials_per_task=100 \
    eval.instruction_type=unseen \
    eval.seed=0
```

`eval.seed` は、候補エピソードの開始 seed を `100000 * (1 + seed)` に設定します。RoboTwin はこの seed を順に増やし、エキスパートによる検証に失敗したシーンをスキップして、指定した数の有効なエピソードを評価します。また、この seed はシーンのランダム化、指示の選択、確率的なポリシーサンプリングにも影響します。

</details>

<details>
<summary><b>クラスター学習</b></summary>

```
export WANDB_MODE=disabled
bash scripts/train.sh [CONFIG] [WORK_DIR] --cfg-options train_dataloader.per_device_batch_size=[PER_DEVICE_BATCH_SIZE] train_dataloader.batch_size=[GLOBAL_BATCH_SIZE] runner.max_steps=[MAX_STEPS] runner.save_interval=[SAVE_INTERVAL] runner.max_keep_ckpts=[MAX_KEEP_CKPTS] --eval-after-train
```

</details>

<details>
<summary><b>checkpoint から学習を再開する</b></summary>

checkpoint から学習を再開するには、`--resume-from` パラメータで checkpoint ファイルのパスを指定します。学習は保存されている global step、epoch、モデル状態、最適化器状態から継続されます。

**ローカル学習の例：**

```
export WANDB_MODE=disabled
/root/miniconda3/envs/fluxvla/bin/torchrun --standalone --nnodes 1 --nproc-per-node 2 scripts/train.py \
  --config configs/pi05/pi05_paligemma_libero_10_full_finetune.py \
  --work-dir ./work_dirs/pi05_paligemma_libero_10_full_finetune \
  --resume-from ./work_dirs/pi05_paligemma_libero_10_full_finetune/checkpoints/checkpoint_epoch_5.pt \
  --cfg-options train_dataloader.per_device_batch_size=2
```

**クラスター学習の例：**

```
export WANDB_MODE=disabled
bash scripts/train.sh [CONFIG] [WORK_DIR] \
  --resume-from [CHECKPOINT_PATH] \
  --cfg-options train_dataloader.per_device_batch_size=[PER_DEVICE_BATCH_SIZE] runner.max_steps=[MAX_STEPS]
```

</details>

<details>
<summary><b>クラスター評価</b></summary>

```
export WANDB_MODE=disabled
bash scripts/eval.sh [CONFIG] [CKPT_PATH] --cfg-options [CFG_OPTIONS]
```

</details>

<details>
<summary><b>実ロボットでの推論</b></summary>

実機ロボット上で推論を実行する際は、まずロボット側で環境をセットアップし、その上で次のコマンドを実行してください：

```
python scripts/inference_real_robot.py --config [CONFIG] --ckpt-path [CKPT_PATH]
```

これは既存の直接 VLA 推論用エントリーポイントです。[オンライン GPT の階層型推論](#hierarchical-inference)
には、上記の `scripts/inference.py` を使用し、`--task-description` と `--goal-conditions`
を実行時に渡してください。`scripts/inference_real_robot.py` はこの 2 つの引数に対応していません。

</details>

## よくある質問（FAQ）

<details>
<summary><b>Q：モデルまたはデータセットのダウンロード時に Hugging Face へ接続できない。</b></summary>

<b>A：</b> Hugging Face の接続問題（ダウンロードが遅い、タイムアウト、接続拒否など）が発生する場合は、コマンド実行前に次の環境変数を設定し、[hf-mirror](https://hf-mirror.com) を利用してください：

```bash
export HF_ENDPOINT="https://hf-mirror.com"
```

</details>

<details>
<summary><b>Q：<code>conda install av</code> の環境解決が非常に遅い。</b></summary>

<b>A：</b>依存関係の解決を高速化するために `libmamba` ソルバを使えます：

```bash
conda install -c conda-forge av=14.2.0 --solver=libmamba
```

</details>

<details>
<summary><b>Q：LIBERO 上での GR00T の評価結果が不安定。</b></summary>

<b>A：</b>これは想定される挙動です。GR00T の LIBERO 上での性能は、乱数シード、ハードウェア環境、学習 epoch 数に敏感です。これらの要因の小さな変化でも、評価結果が大きく揺れる可能性があります。複数の乱数シードで実験し、評価結果に基づいて最適な checkpoint を選ぶことをおすすめします。

</details>

<details>
<summary><b>Q：<code>pip install -r requirements.txt</code> 実行時に <code>egl_probe</code> のビルドが失敗し、<code>RuntimeError: CMake must be installed</code> と表示される。</b></summary>

<b>A：</b> `egl_probe` はビルドに CMake が必要です。conda（推奨）または apt で CMake をインストールしてください：

```bash
conda install -c conda-forge cmake
# または
sudo apt install cmake
```

> **補足**：`pip install cmake` は使わないでください。pip の `cmake` は Python のラッパーであり、pip がビルド環境を分離するため失敗する可能性があります。

</details>

<details>
<summary><b>Q：<code>egl_probe</code> のビルドが失敗し、<code>Compatibility with CMake < 3.5 has been removed from CMake</code> と表示される。</b></summary>

<b>A：</b> これは通常、あなたの CMake バージョンが `egl_probe` の `CMakeLists.txt` に対して新しすぎることが原因です。インストール前に次の環境変数を設定してください：

```bash
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install -r requirements.txt
```

</details>

<details>
<summary><b>Q：インストール後に NumPy バージョンのエラーが出る（例：<code>RuntimeError: Numpy is not available</code> またはバージョン互換性警告）。</b></summary>

<b>A：</b> インストール中に一部の依存関係が固定された NumPy バージョンを書き換えることがあります。正しいバージョンを直接入れ直してください：

```bash
pip install numpy==1.26.4
```

</details>

## コントリビューション

貢献の手順とガイドラインは [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) を参照してください。

クイック約束（最小限）：

- **先に相談**：新機能／新モデル／大きな変更は、まず GitHub Issue で目的・設計・範囲を共有してください。
- **upstream からブランチ作成**：`upstream/main` を起点にし、`feat/`、`fix/`、`docs/` などの接頭辞を推奨します（詳細はガイド参照）。
- **PR 前にチェック**：ローカルの pre-commit が通り、CI が green であることを確認してください。
- **コミットメッセージ**：Conventional Commits を推奨します（例はガイド参照）。

## サポート

本リポジトリを利用中に問題が発生した場合は、お気軽にご連絡ください。[mason@limxdynamics.com](mailto:mason@limxdynamics.com) と [wayne@limxdynamics.com](mailto:wayne@limxdynamics.com) まで直接お問い合わせいただくか、GitHub の issue からヘルプを依頼できます。

## 🙏 引用・謝辞

FluxVLA を研究やプロジェクトで利用した場合は、以下の文献を引用してください：

```bibtex
@misc{li2026fluxvlaengineonestopvla,
  title={FluxVLA Engine: A One-Stop VLA Engineering Platform for Embodied Intelligence},
  author={Yinhao Li and Weixin Mao and Zihan Lan and Jikun Rong and Qirui Hu and Yiming Zhang and Weipeng Deng and Bowen Shen and Minzhao Zhu and Yiming Mao and Yan Yang and Chenguang Cui and Hongyuan Chen and Xu Huang and Zheyi Zhao and Pinxi Shen and Bozhen He and Zhen Fu and Yifan Wang and Zexin Zhang and Ang Gao and Haoyu Chen and Chengqi Shi and Hua Chen},
  year={2026},
  eprint={2609.17210},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.17210},
}

@InProceedings{Mao_2026_CVPR,
    author    = {Mao, Yiming and Yu, Zixi and Mao, Weixin and Li, Yinhao and Hu, Qirui and Lan, Zihan and Zhu, Minzhao and Chen, Hua},
    title     = {ARM: Advantage Reward Modeling for Long-Horizon Manipulation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {4468-4477}
}

@article{Huang_2026_IROS,
  title={Long-Term Memory for VLA-based Agents in Open-World Task Execution},
  author={Huang, Xu and Mao, Weixin and Li, Yinhao and Chen, Hua and Zhao, Jiabao},
  journal={arXiv preprint arXiv:2604.15671},
  year={2026}
}
```

**謝辞:** 本プロジェクトは、以下のオープンソースプロジェクトおよびコミュニティの活動から恩恵を受けています。心より感謝いたします：[LeRobot](https://github.com/huggingface/lerobot)、[NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/main)、[DreamZero](https://arxiv.org/abs/2602.15922)（[code](https://github.com/dreamzero0/dreamzero)）、[OpenVLA](https://github.com/openvla/openvla)、[OpenPI (pi0)](https://github.com/Physical-Intelligence/openpi)、[LLaVA](https://github.com/haotian-liu/LLaVA)、[DeepSpeed](https://github.com/deepspeedai/DeepSpeed)、[Qwen](https://github.com/QwenLM)、[Triton](https://github.com/triton-lang/triton)、[RTC](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)、[Training RTC](https://arxiv.org/pdf/2512.05964)、[Realtime-VLA](https://github.com/Dexmal/realtime-vla)。もし謝辞に漏れがありましたら、issue または pull request でお知らせください。適切に謝辞へ反映します。

## ロードマップ

- さらに多くの視覚バックボーンネットワークをサポート。
- さらに多くの VLM バックボーンをサポート。
- さらに多くの VLA 手法をサポート。
- 推論チェーン（CoT）データを用いた学習を拡張。
- logger 機能を完全実装。
- Isaac Sim に対応。
