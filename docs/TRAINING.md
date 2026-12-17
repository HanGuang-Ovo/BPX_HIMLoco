# 训练、回放与导出

[环境和奖励](../src/bpx_himloco/tasks/rough_env_cfg.py) 与 [网络和优化器](../src/bpx_himloco/tasks/agents/rsl_rl_ppo_cfg.py) 仍是训练参数入口。[训练环境版本](../configs/training/versions.toml) 仅用于检查本机安装。`scripts/training_python.sh` 在子进程中加载 Isaac Lab、Kit 和兼容的 Warp。若需本地 Warp，可用 [training-fixes.txt](../requirements/training-fixes.txt) 安装到工程的 `.training-deps`，路径覆盖见 [README](../README.md)。

```bash
bash scripts/training_python.sh scripts/check_training_env.py
bash scripts/training_python.sh scripts/train.py --headless --num-envs 20 --check
bash scripts/training_python.sh scripts/train.py --headless --num-envs 32 --steps 24 --iterations 2 --out outputs/demo
bash scripts/training_python.sh scripts/play.py --headless --checkpoint outputs/demo/model_2.pt --num-envs 16 --play-steps 100
bash scripts/training_python.sh scripts/export_policy.py outputs/demo/model_2.pt
```

检查训练机是否有可用 GPU 时给 `check_training_env.py` 加 `--require-cuda`。小规模 CPU 验证可给 `train.py` 和 `play.py` 加 `--device cpu`。实际启动 Kit 需要可写的用户缓存目录。

上述训练会创建 `outputs/demo/`。如果目录已存在，请在整组命令里换一个名字。自检只检查环境，看到 `BPX_CHECK_OK` 后退出。训练结束时核对 `metrics.jsonl` 有两轮数据、末轮为 2，导出后应有 `model_2.onnx` 和 `model_2.npz`。可直接用固定零指令验证这对文件。

```bash
conda run -n bpx-sim2sim python scripts/sim2sim.py outputs/demo/model_2.onnx \
  --verify --direct-policy --command 0 0 0 --no-viewer --no-realtime --seconds 3
```

## 续训时更新哪些参数

`--resume` 从完整训练断点恢复网络、两个优化器和配置，开始新回合。仿真状态、历史帧和随机数流重新初始化。以下命令从第 2 轮接着训练一轮，在新目录生成 `model_3.pt`。建议显式指定 `--iterations`，省略时用断点保存的轮数作为本次追加量。

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/demo/model_2.pt --iterations 1 --out outputs/demo_resume
```

[配置解析](../src/bpx_himloco/config.py)先读取断点，再应用明确指定的覆盖项。以下六个开关都要与 `--resume` 合用，可按需组合。比较实验时先用相同断点做一次普通续训，再逐项切换。

| 开关 | 从当前源码更新 | 仍沿用断点 |
|---|---|---|
| `--resume-rewards` | 整套默认奖励，含权重、门限和总分下限。加 `--reward-stage` 可选择旧方案 | 网络与优化器 |
| `--resume-commands` | 三组专项直行的概率、速度区间及 `command_grid` | 站立比例和三轴指令量程 |
| `--resume-randomization` | 执行器延迟、关节摩擦、周期外力的周期与幅值，以及角速度、重力、关节速度三项噪声 | 材料、PD 增益、复位和速度推扰设置 |
| `--resume-terrain` | 地形列数与各类型比例 | 行数、尺寸和踏深 |
| `--resume-stairs` | 起始踏深 | 最终踏深、阶高和地形比例 |
| `--resume-him` | 速度监督时刻、后继输入和交换损失归约 | 原型数、网络结构和损失权重 |

[训练器](../src/bpx_himloco/tasks/agents/him_runner.py)分别恢复两种课程。并行数相同时，只有地形类型改变的环境回到 0 级。并行数变化时所有地形等级从 0 开始。全局指令网格只在断点保存了进度且 `command_grid`、`vx`、`vy`、`wz` 配置全部相同时恢复，独立于并行数。

`--num-envs`、`--steps`、`--iterations`、`--save-every`、`--seed` 和镜像参数可单独覆盖。用新目录的 `args.json` 看传入的开关，用 `config.json` 核对实际参数。检查点保存的是参数与状态，奖励公式和终止条件仍由运行时源码决定。下文带时间戳的路径来自本机实验，其他工作区请换成已有的兼容断点。

## 速度指令课程与随机化

新训练默认每回合保持一条指令，最长 20 s。20% 的回合站立。其余回合先按出生地形抽取纯直行，横向速度和偏航角速度均为零。

| 出生地形 | 非站立回合中的直行抽样概率 | 前进速度 |
|---|---:|---:|
| 上下楼梯 | 50% | 0.35～0.65 m/s |
| 平地 | 40% | 0.20～1.00 m/s |
| 其他地形 | 10% | 0.12～0.30 m/s |

剩余回合由[指令生成器](../src/bpx_himloco/tasks/mdp/commands.py)对 vx、wz 联合采样，vy 在 ±0.5 m/s 内均匀抽取。例如平地每 100 个回合的期望分配是 20 个站立、32 个专项直行和 48 个普通运动。前两组不参与网格成绩统计。

- [网格](../src/bpx_himloco/tasks/mdp/command_grid.py)两轴的取值范围均为 −1 到 1，中心间距 0.5。新训练在 25 格中激活中心位于 ±0.5 以内的 9 格。格内连续采样，所以初始激活区域可达 ±0.75。另保留 10% 全量程探索。
- 每段指令的平均绝对误差须同时满足 vx 小于 0.25 m/s、wz 小于 0.5 rad/s，才计成功。同一次结算中命中同一格的多个环境先合并，该格只增加一次统计。累计至少 5 次且成功率的指数移动平均达到 0.9 时，激活上下左右相邻格。
- 在 `metrics.jsonl` 或 TensorBoard 的 `BPX/` 下对照 `command_grid_active_cells`、`command_grid_max_cells`、`command_grid_active_abs_vx` 和 `command_grid_active_abs_wz`。这些值描述指令范围。楼梯通过情况另看 `stairs_up_cross_rate` 和 `stairs_down_cross_rate`。

默认 `terrain_forward=True`、`resample_s=None`、`low_speed_sampling_prob=0.0`。将 `command_grid` 设为 `None` 可让普通指令恢复均匀抽样。普通续训沿用检查点设置。首版网格断点缺少 `terrain_forward` 时，仍使用原来的全地形网格抽样。

新训练沿用 `20261216-134259` 的随机化。执行器延迟为 0～2 个物理步，关节摩擦为 0～0.05，每 8 个策略步施加一次各轴 ±30 N 的外力。角速度、重力投影、关节速度观测噪声幅值分别为 0.2 rad/s、0.05、1.5 rad/s。训练终端和 TensorBoard 的 `BPX/randomization_settings` 标记实际状态。

从旧训练第 2900 轮续训并仅应用当前指令课程可运行

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261216-134259/model_2900.pt \
  --resume-commands --iterations 300
```

## 默认奖励

新训练默认启用 25 项奖励，单步总分下限为 −10。保留 HIMLoco 的网络、优化器、回合终止和训练器数值检查。启动时查看 `奖励方案 default`，参数可在实验 `config.json` 的 `rewards.weights` 与 `rewards.params` 中复查。旧检查点的普通续训、回放和导出保留历史设置。

```bash
# 新训练
bash scripts/training_python.sh scripts/train.py --headless

# 从旧模型切换到当前默认奖励，保留原网络和优化器
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261216-111916/model_4300.pt --resume-rewards --iterations 300
```

站立项有三种不同的判定方式，排查停车时的缺脚现象要分别看。

| 观察对象 | 触发条件 |
|---|---|
| 窄核跟踪与 `feet_contact_stand` | 三轴指令绝对值都小于 0.1。每脚只在连续站立和连续离地均超过 0.20 s 后扣分。旧断点缺少 `grace_s` 时按 0 恢复 |
| `feet_slip_stand` 和 `joint_pos_stand_l2` | 三轴指令严格为零 |
| 日志 `stand_missing_rate` | 指令向量模长小于 0.1 时，统计任一脚整步无竖直支撑的步数占比。支撑门限为 1 N，不设宽限期 |

训练使用 [RewardsCfg 权重与门限](../src/bpx_himloco/tasks/rough_env_cfg.py) 和 [奖励实现](../src/bpx_himloco/tasks/mdp/rewards.py)。躯干碰撞奖励仅看最近 3 个子步，HIMLoco 触地终止与诊断看完整策略步。奖励计算时屏蔽异常样本，PPO 仍执行 HIMLoco 自身的非有限值检查。切换前的 [源码归档](../backups/himloco_rewards_20261216/source.zip) 和 [参数快照](../backups/himloco_rewards_20261216/rewards.json) 单独保留。

## 盲走基线与断点对照

新实验默认使用 32 个原型。显式分支从六帧历史预测同回合下一帧机体系线速度，隐式分支的目标输入为后继帧的 `3:48`，交换损失采用全元素平均。回合结束时使用复位前的末帧。普通续训恢复旧断点原有设置，回放与导出保持旧接口。下面的命令在新的实验目录中沿用断点的网络结构、优化器、地形比例和目标踏面深度。

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261215-194939/model_1850.pt \
  --resume-him --resume-stairs --resume-rewards --resume-commands --iterations 300
```

做对照时，从同一断点、相同步数开始，每组只选一个开关。`--resume-him` 应用 `HIMCfg.predict_next_velocity`、`HIMCfg.target_uses_velocity` 和 `HIMCfg.swap_mean` 的当前默认值，分别控制速度标签、目标编码器输入和损失归约。普通续训时缺少速度标签开关的旧断点仍监督当前帧。上述 1850 断点即使加上 `--resume-him` 也保留 16 个原型。要使用 32 个原型，请省略 `--resume` 和全部 `--resume-*` 参数新建训练。切换后保留旧优化器动量，直接与从零开始的训练比较时要考虑这一点。全元素平均已包含除以原型数，无需同时缩小 `swap_weight`。

`--resume-stairs` 只更新起始深度。新课程保留已恢复的等级，低级别踏面较宽。固定踏面实验将 `TerrainCfg.stair_start_width` 设成与 `stair_width` 相同。MuJoCo 单地形楼梯使用模型中的最终踏深，综合场地按 [mixed 配置](../configs/sim2sim/bpx_mixed.toml) 的 `step_width` 分组。比较不同课程时，应在相同几何和指令下复测，不能只比较平均等级。

## 楼梯与四足承重续训

以下示例从已有的 1800 轮断点新建实验，沿用原地形比例、课程等级和站立概率。只更新奖励及速度指令课程。运行中的训练不会自动加载新代码。

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261215-194939/model_1800.pt \
  --resume-rewards --resume-commands --iterations 300
```

先分别对照 `stairs_up_cross_rate`、`stairs_down_cross_rate` 及对应的等级。通过指机身到达出生地块楼梯外沿且回合正常超时，跨轮用各方向的回合数加权。再看 `moving_min_load_share`、`stand_min_load_share` 与各足承重份额。抽样变化会改变回合难度，需在相同 MuJoCo 指令下复测平地、上下楼和停车。建议沿用 0.5 m/s、楼梯难度 0.3 和 0.5，并检查 0.15、0.25 m/s 平地起步。

## 平地步态续训

从第 3500 轮续训时，下面的示例切换到当前整套默认奖励，同时更新速度指令课程、地形比例和镜像设置。实验写入新目录。注意 `--resume-rewards` 会一起读取工作区当前的高度与腾空时间等设置。

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261216-004945/model_3500.pt \
  --resume-rewards --resume-commands --resume-terrain \
  --mirror-augmentation --mirror-loss-coeff 0.02 --iterations 300
```

默认十列中的最后两列为连续平地。各地形的普通运动指令共用同一个速度课程。`flat_level` 只表示课程行号，平地几何不随行号改变。

用 `metrics.jsonl` 对照 `symmetry`、`moving_long_air_rate`、`stand_missing_rate` 和四足的 `moving_*_load_share`。新模型需在相同速度下复测平地前进、转弯和停止，另行确认台阶表现。轮数仅为示例。

## 能耗与滑移对照

每次启动选择一个阶段，整个实验使用同一组数值。建议用同一个检查点、相同种子与并行数分别续训。基线省略 `--resume-rewards` 和 `--reward-stage`，完整恢复断点。只有显式传入 `--reward-stage 1/2/3` 才选择下表的原 HIMLoco 方案。续训指定阶段必须同时传入 `--resume-rewards`，会重新读取整组奖励。旧实验中的其他自定义奖励也会被替换。

| 参数 | 阶段 1 | 阶段 2 | 阶段 3 |
|---|---:|---:|---:|
| effort | −3e-5 | −3e-5 | −3e-5 |
| power | −5e-5 | −5e-5 | −5e-5 |
| acceleration | −1.5e-7 | −1.5e-7 | −1.5e-7 |
| feet_slide | 0 | 0 | −0.10 |
| yaw_std（rad/s） | 0.50 | 0.50 | 0.35 |

```bash
bash scripts/training_python.sh scripts/train.py --headless \
  --resume outputs/20261215-220631/model_1300.pt \
  --resume-rewards --reward-stage 1 --iterations 300
```

**当前阶段 1 和 2 的展开参数完全相同。** 阶段 3 同时改变滑移权重和偏航核宽，比较结果无法单独归因于其中一项。

在 [himloco_rewards.py](../src/bpx_himloco/tasks/himloco_rewards.py) 的函数签名调整原方案默认值，在对应函数的 `@_from_stage` 修改后续阶段的覆盖值。配置快照、终端和断点均记录实际参数。力矩平方在关节静止时仍能反映负载，绝对机械功率衡量运动做功。两者都不能直接当作电池能耗。

- 每个策略步末，按足端世界系竖直力大于 `support_force_n` 的样本计算水平速度。奖励使用各支撑足速度平方和。日志 `BPX/support_slide_rms_m_s` 和 `metrics.jsonl` 记录本轮所有支撑足样本的速度均方根，无支撑时省略。滚动与触地冲击也会进入这个近似指标。
- `yaw_drift` 在三个阶段均默认为 −0.5。纯前进或倒退指令下按最近 `balance_window_s` 内航向变化的最短角距离平方扣分。窗口未满、站立、侧移和主动转弯时跳过。部署端保持原指令和观测。
- 新实验默认开启 PPO 与 HIM 镜像增强。Actor 另按 `mirror_loss_coeff=0.02` 加权镜像动作均方误差，日志 `symmetry` 为未加权值。两项独立于奖励阶段。只保留数据增强用 `--mirror-augmentation --mirror-loss-coeff 0`，全部关闭用 `--no-mirror-augmentation --mirror-loss-coeff 0`。普通续训继承断点，旧断点缺少系数时按 0 恢复。
- 对照时同看 `xy_error`、逐足承重、低速起步、倒退姿态和楼梯稳定通过情况。重点检查是否靠降低速度减少功率，以及能否在登顶后继续沿原方向行走。
