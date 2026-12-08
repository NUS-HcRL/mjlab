# 八方向重力 AMP：从零训练第一阶段

日期：2026-12-07。用户已授权执行，正式训练已开始。

最新状态：用户要求立即优先训练80%组，本50%组已停止；保留最近保存的
`model_11000.pt`和5000/10000检查点验收结果，未完成40000轮。
80%组已从零开始，见`PLAN_q25_80_comparison.md`。

## 固定设计

- 随机初始化actor、critic、判别器和优化器，不加载base39999或任何微调策略。
  入口显式`resume=False`，runner拒绝预训练checkpoint加载。
- PPO+AMP，第一阶段40000轮、6144环境、30步/轮、seed42；新增环境步数
  7,372,800,000。按原第一阶段使用lr=1e-4，判别器持续更新。
- 判别器加入projected gravity；每个AMP观测仍2帧，拼接相邻窗口通常覆盖
  3个不同采样时刻、40ms。actor输入保持原样，不新增手写重力reward。
- 八方向最大编号参考：Back3、Front3、Left1、Right1、LeftFront3、LeftBack3、
  RightFront3、RightBack3，来自`motion_file/pm_fall4_handlift:v0`。
  八段原字节复制到本轮`experts/`并记录SHA256，源文件不改。
- 恢复原两阶段设计中第一阶段的完整Scenario-8场景分布：稳定状态、走路受推
  接管状态、滑倒、绊倒及剩余推力。推力与安全阈值课程从起点逐步推进，未固定
  为前向专项的最终阈值或200N单一推力。
- 原第一阶段安全奖励、权重、碰撞几何与摩擦设置不变；Q25=26Nm（50%），
  使用现有动作尺度同步。不加入护具身份奖励、不转身惩罚或四risk联合reward。
- 沿用A1的历史边界处理：terminal和不完整历史不进入AMP replay，也不计对应
  style reward。此修正和handlift数据版本不同于旧40k工程基线，不能把两者差异
  全归因于重力。要量化重力的独立贡献，仍需同条件从零无重力对照。

## 验收和巡检

- 预先选定checkpoint 5000、10000、20000、39999，实际分别完成5001、10001、
  20001、40000次更新；前3个采用现有每1000轮保存的编号，明确记录偏移。
- 每个checkpoint按原sample_plan缩小10倍：站立40、走路受推40、滑倒5、
  绊倒20，共105正式试次，另有8次预热。使用现有MNN导出校验、峰值400N
  验收、四risk公式、样本有效性检查，保留全部原始数据并生成固定选择录像。
- 验收使用独立ROS2/MuJoCo副本并串行占用仿真测试资源；训练继续运行。
  某一早期检查点验收失败会保存错误并继续等待后续检查点，不删除记录或把
  无摔倒/受推前失效算作成功。
- 最终第一阶段验收后再决定护具第二阶段；本队列未默认追加第二阶段。
- 现有每10分钟巡检已登记训练和验收队列，包括W&B、日志、进度与磁盘。

## 路径和验证

- 分支：mjlab `train/two-stage-pad-ppo`；engineai `test/two-stage-pad-ppo`。
- 训练状态：`logs/gravity_scratch/20261207/status.json`。
- 训练日志：同目录`train.log`；冻结参考及哈希：`experts/manifest.json`。
- 训练run：`logs/rsl_rl/pm1_falling_amp_two_stage_gravity_scratch/*_gravity_scratch_20261207_seed42`。
  `initialization.json`和`initial_random_state.pt`保存训练前的随机初始化证据。
- 验收队列：`evaluation_queue.json`；结果：
  `evaluation/iter_<编号>/eval_stage1_scaled10/`。
- 服务：`mjlab-gravity-scratch-20261207.service`、
  `mjlab-gravity-scratch-eval-20261207.service`。
- 7项配置/初始化/历史边界检查通过，64环境从零3轮训练及导出冒烟通过；
  正式6144环境已进入迭代。没有声称运行pytest。
- 验收队列首次启动遇到训练manifest尚未生成的竞争，已补齐启动等待并重启
  验收队列。失败日志保留为`evaluation_queue_startup_race.log`，训练未受影响。

## 2026-12-08 停止（Claude）

- 80%组在 38480 轮按用户要求停止（训练与验收队列服务均已 stop），保留 model_38000.pt。
- 临时加测 iter 37000（105 次缩小验收）：≥400N 97/105（站立 40/40、走路 36/40、绊倒 20/20、滑倒 1/5），
  对比 12-05 无重力 stage1 40k 的 29/104。训练曲线同轮次 forbidden 终止约 28 vs 3.7、episode 长度约 110 vs 210。
- 配置对比（env.yaml）：与 12-05 stage1 相比差异仅为 handlift 参考、判别器加重力、历史边界 guard、Q25 80%；
  动作尺度运行时相同（0.2457）。50% 组 10k 也是 102/104，故 Q25 非主因。
- 判别器输入（两组均）：root 高度、heading 系 root 线/角速度、关节位置/速度，2 帧；include_root_rot=False，
  无 link 位置。加重力 = 首次给判别器躯干倾角信息，不是冗余。
- 原 AMP 分支 base（pm1_falling_amp/2026-11-10）：Q25 52 Nm（100%）、动作尺度 0.4915、参考用 Front_1 系列。
