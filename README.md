# BPX HIMLoco ｜ 多地形盲走

在 Isaac Lab 2.2.1 的 **ManagerBasedRLEnv** 里训练 BPX 速度跟踪策略，用 ONNX 在 MuJoCo 里闭环测试。训练端使用官方 **RSL-RL 2.3.3**。工程扩展其 ActorCritic、PPO、RolloutStorage 和 OnPolicyRunner，增加 HIM 和末帧处理。部署端只读取指令、IMU、关节编码器和上一步动作。

**源码与资料**　[环境与奖励](src/bpx_himloco/tasks/rough_env_cfg.py) · [网络与优化器](src/bpx_himloco/tasks/agents/rsl_rl_ppo_cfg.py) · [SIM2SIM 配置](configs/sim2sim/bpx_flat.toml) · [图文教程](docs/tutorial.html) · [训练入口](scripts/train.py) · [机器人接口](src/bpx_himloco/contract.py) · [来源与许可](THIRD_PARTY_NOTICES.md) · [工程变更记录](CHANGELOG.md)

**先选入口**　从零开始请跑下方两轮小实验。已有完整训练断点 `.pt` 可直接[回放、续训或导出](docs/TRAINING.md)。已有 BPX HIM 的 `.onnx` 可直接进入 [MuJoCo](docs/SIM2SIM.md)，无需启动 Isaac Lab。图文教程请用浏览器打开本地 `docs/tutorial.html`。

`outputs/` 和 `policies/` 内的模型由 [Git 忽略规则](.gitignore) 排除，克隆后需自行导出或指定已有策略。两轮小实验只验证训练和推理流程。历史评测的条件与限制见[变更记录](CHANGELOG.md)。工程没有实机接口。

**开发指南**　[工程结构](docs/ARCHITECTURE.md) · [训练与导出](docs/TRAINING.md) · [MuJoCo 和实时曲线](docs/SIM2SIM.md) · [检查与测试](docs/VALIDATION.md)

兼容原有的 `bash scripts/lab.sh`、`scripts/export.py` 和 `python -m bpx_him.sim2sim` 命令。

## 1　现有机器上直接运行

所有命令在项目根目录执行。请使用 Bash，正式训练和 MuJoCo 分开运行。`scripts/training_python.sh` 在子进程内激活本机实际存在的 **`isaaclab`** 环境，不会把 Kit 库留在当前终端。

```bash
cd ~/BPX_HIMLoco

# 先查资源与软件版本。训练环境检查加 --require-cuda 可要求 GPU 可用。
python3 scripts/check_project.py
bash scripts/training_python.sh scripts/check_training_env.py

# 检查真实训练环境和末帧处理，看到 BPX_CHECK_OK 后自动退出
bash scripts/training_python.sh scripts/train.py --headless --num-envs 20 --check

# 训练两轮，导出 ONNX 和同名 NPZ，再用固定零指令验证推理
bash scripts/training_python.sh scripts/train.py --headless --num-envs 32 --steps 24 --iterations 2 --out outputs/demo
bash scripts/training_python.sh scripts/export_policy.py outputs/demo/model_2.pt
conda run -n bpx-sim2sim python scripts/sim2sim.py outputs/demo/model_2.onnx --verify --direct-policy --command 0 0 0 --no-realtime --seconds 3
```

小规模 CPU 验证可在两条 `train.py` 命令末尾加 `--device cpu`。资源检查允许默认策略暂时缺失。导出后，`--verify` 会先用 8 组参考输入对比动作，再开始闭环。仿真走满 3 秒只说明程序运行到了设定时长。

`--out` 必须是新目录，重复实验可改名或去掉，默认自动生成 `outputs/年月日-时分秒/`。启动后会依次看到地形与管理器、实验目录、Actor 和 Critic 的结构。出现 `Learning iteration 1/…` 时，第一轮更新已完成。仿真器首次加载可能需要较长时间。

### 使用 Gymnasium 和官方训练面板

训练任务名为 `BPX-Velocity-Rough-HIMLoco-v0`。入口支持 `--task`、`--num_envs` 和 `--max_iterations`。不指定 `--out` 时仍使用时间戳目录。

```bash
# 按 Python 配置启动新训练，默认 2048 个环境，每轮 24 步，共 3000 轮
bash scripts/training_python.sh scripts/train.py --headless

# 显式指定任务和规模
bash scripts/training_python.sh scripts/train.py --headless --task BPX-Velocity-Rough-HIMLoco-v0 --num_envs 512 --max_iterations 3000

# 在 Isaac Lab 回放上面小实验的检查点，无梯度、无参数更新。去掉 --headless 可开窗口
bash scripts/training_python.sh scripts/play.py --headless --checkpoint outputs/demo/model_2.pt --num-envs 16 --play-steps 500
```

| 运行环节 | 本工程与官方组件的分工 |
|---|---|
| 创建环境 | [tasks](src/bpx_himloco/tasks/__init__.py) 注册任务，`gym.make` 实例化 `BPXEnv`。管理器仍由 Isaac Lab 管理 |
| 环境包装 | [HIMVecEnvWrapper](src/bpx_himloco/tasks/vec_env.py) 继承 `RslRlVecEnvWrapper`，补充整帧历史，兼容旧断点的非负总分设置。默认奖励在环境中处理单步总分下限 |
| 网络 | [HIMActorCritic](src/bpx_himloco/tasks/agents/him_actor_critic.py) 用官方 MLP 和动作分布接口，先把历史编码成速度和隐变量 |
| 更新 | [HIMPPO](src/bpx_himloco/tasks/agents/him_ppo.py) 在同一小批上先更新估计器，调用父类 `PPO.update()` 更新策略和价值。GAE 由官方 `RolloutStorage.compute_returns()` 计算 |
| 训练 | [HIMRunner](src/bpx_himloco/tasks/agents/him_runner.py) 显式组装扩展类，直接继承 `OnPolicyRunner.learn()`，调用父类 `log()` 和 `save()` |

训练使用单进程、单设备。项目启动器将 `src/` 放入模块搜索路径，保留根目录的 `bpx_him` 仅用于兼容原 MuJoCo 命令。运行依赖源码树中的 `assets/` 。无需修改官方 RSL-RL 包。2.3.3 的自适应 KL 调度内置 1e-5 和 1e-2 两个边界，PPOCfg 的 `min_lr` 和 `max_lr` 可进一步收紧区间。

### 在 Python 里改参数

新训练使用 HIM + PPO，默认开启左右镜像增强，Actor 镜像损失系数为 0.02。打开 [rough_env_cfg.py](src/bpx_himloco/tasks/rough_env_cfg.py) 即可修改环境和奖励。修改在下次启动时生效。在项目根目录运行下面的命令即可校验并打印新实验参数，无需启动仿真器。

```bash
PYTHONPATH=src python3 -c 'from pprint import pprint; from bpx_himloco.config import load_config; pprint(load_config(), sort_dicts=False)'
```

| 配置类 | 可修改的参数 |
|---|---|
| `TrainingCfg` | 并行数、每轮采样步数、训练轮数、保存间隔和种子 |
| `RewardsCfg` | 在 `rough_env_cfg.py` 中调整 25 个分项的权重和参数 |
| `MINIMUM_STEP_REWARD` | 单步总奖励下限，默认 −10 |
| `ControlCfg` | 仿真步长、分频、PD、力矩限制、动作和观测缩放 |
| `TaskCfg` | 速度指令、终止条件、课程门限 |
| `TerrainCfg`、`RandomizationCfg` | 七类地形的比例与尺寸、域随机化和外力 |

[agents/rsl_rl_ppo_cfg.py](src/bpx_himloco/tasks/agents/rsl_rl_ppo_cfg.py) 中的 `HIMCfg` 控制历史帧数、原型数、编码器和辅助损失，`PPOCfg` 控制 Actor/Critic、探索标准差、学习率、梯度上限和批次。修改网络尺寸后请新建实验。要将原型数改到 64，把 `HIMCfg` 中的 `num_prototypes: int = 32` 改为 `num_prototypes: int = 64`。

- **新实验**用 Python 默认值。命令行显式设置的 `--num-envs`、`--steps`、`--iterations`、`--save-every`、`--seed` 优先。
- **普通续训**用 `--resume` 恢复检查点配置，`--iterations` 表示追加轮数。想单独采用当前源码的奖励、指令、随机化、地形或 HIM 设置，见[续训开关表](docs/TRAINING.md#续训时更新哪些参数)。修改 Python 默认值不会自动覆盖旧断点。
- **复查实验**查看输出目录中的 `config.json`。它记录本次生效的全部参数，仅供核对。训练、Isaac Lab 回放和导出都不读取 SIM2SIM 的 TOML。
- **旧模型**读取旧版完整检查点时自动提取当时使用的参数，保留原文件。带有 BPX 接口标记但缺少配置的早期检查点从权重推断网络尺寸，恢复旧控制接口。旧 bpx 算法的速度标签和损失归约与当前训练不同，此类模型只支持回放和导出。

### 单独调整奖励

新训练默认启用 25 项奖励。权重和门限见 [RewardsCfg](src/bpx_himloco/tasks/rough_env_cfg.py)，[计算公式](src/bpx_himloco/tasks/mdp/rewards.py) 由 [注册模块](src/bpx_himloco/tasks/mdp/reward_registry.py) 接入 Isaac Lab。将某项权重改成 0 即可关闭该项。每个策略步累加各项的「原始值 × 权重 × 策略步长」，仅将低于 −10 的有限步总分抬至 −10。分项日志在截断前统计。

- 线速度和偏航跟踪的权重分别为 2.0 和 1.5。三轴指令绝对值均小于 0.1 时增加窄核跟踪与四足接触约束。全零指令下另加足端滑移和关节站姿约束。
- `feet_contact_stand` 要求连续站立和该脚连续离地都超过 `grace_s=0.20` 秒。每只超时的脚每个策略步扣 0.02 分（权重 −1，步长 0.02 s）。各脚落地后独立重新计时，退出站立或复位时清零。将 `grace_s` 设为 0 可恢复首步扣分。旧断点未保存门限时按 0 恢复。`stand_missing_rate` 仍统计原始缺足情况。
- 机身高度以有效测高点的均值为地面参考，目标 0.42 m，误差除以 0.10 m 后平方。足端以水平距离 0.15 m 内最近的有效射线为准，目标是 `toe_link` 原点距地 0.10 m，高度误差平方按足端水平速度加权。
- 横向足距区间为 0.26～0.42 m，同侧前后足距下限为 0.40 m。平衡项比较触地时间占比，时间常数 0.7 s。原四足冲量和碰撞指标继续记录，未加入新奖励。
- 仅传 `--resume` 会继承原断点。加 `--resume-rewards` 切换到当前默认奖励配置。启动时核对终端的奖励方案与实验 `config.json` 中的 `rewards.scheme`。

自检时核对终端的 `奖励方案 default`、`每步总奖励下限` 和 `生效奖励`。改动权重前可用[教程中的算例](docs/tutorial.html#ppo)检查单步得分。

<details>
<summary>历史对照 · 原 HIMLoco 分阶段奖励（仅显式选择或恢复旧断点时使用）</summary>


原方案保存在 [himloco_rewards.py](src/bpx_himloco/tasks/himloco_rewards.py)。显式传 `--reward-stage 1` 可使用当前源码定义的旧版阶段 1。与 `--resume` 一起使用时还需加 `--resume-rewards`。其他阶段详见[分阶段对照](docs/TRAINING.md#能耗与滑移对照)。以下参数仅适用于原方案。

- `roll=-5.0` 和 `pitch=-0.5` 分别约束机体系重力在 y 和 x 轴的投影平方。旧断点可沿用 `tilt`，避免同时启用两套姿态代价。
- `feet_width=-10.0` 按航向坐标系中左足减右足的横向间距计算，前后足各自低于 0.28 m 时惩罚差值平方，后足乘 1.0。楼梯、测高高差超过 5 cm、转向或侧移只计四分之一，站立时关闭。
- `height=-20.0`，利用现有扫描中机身前后各 30 cm、左右各 20 cm 的 35 个点估算局部地面。剔除无效点和与中位数相差超过 25 cm 的点，无有效点时跳过。目标 0.40 m，允许偏差 0.015 m。低于 0.36 m 额外惩罚。旧断点未启用局部高度时保留全扫描均值公式。
- 以下上楼实验项默认关闭。启用后使用训练环境的阶高、足端运动和接触力，不改变策略输入。`stair_lift=0` 在落稳时检查本次峰值抬升是否达到阶高加 2.5 cm。`foot_blocked=0` 在沿指令方向持续顶阶超过 0.10 s 时扣分。`stair_landing=0` 在足端首次到达更高踏面且连续支撑 0.04 s 后计分，后足乘 1.25。把三项权重都设为 0 可关闭逐足楼梯跟踪。
- `stair_progress=0`，按指令方向和首次穿过的台阶段计算每步有效进度占目标步长的比例。往返同一级无法重复得分。下楼时世界系下降速度超出 0.6 m/s 后逐渐减少进度得分，达到 1.2 m/s 后归零。
- `linear` 在平移指令模长为 0.1～0.3 m/s 时用 `slow_linear_std=0.35`，其他指令保持 `linear_std=0.5`。
- `clearance=-0.2`，各地形使用相同的净空系数（`stair_clearance_scale=1.0`），只对摆动中低于机体系目标 `foot_height=-0.25` m 的足端按高度差平方和相对水平速度计罚。旧断点普通续训保留原目标和双侧偏差公式。
- `feet_stumble=-0.5`，同一物理子步足端水平接触力超过 10 N 且大于竖直分量绝对值的 3 倍时触发。`calf_collision=-0.2`，小腿接触力模长超过 10 N 时触发。同一部位每个策略步最多计一次，间隔不超过 50 ms 的连续撞击合并。阈值由 `collision_force_n` 和 `stumble_ratio` 配置。
- [逐足支撑](src/bpx_himloco/tasks/gait.py) 按物理子步检查向上接触力是否超过 `support_force_n=1.0` N。运动时 `long_air_time=-0.5`，每足连续无支撑超过 `max_air_time_s=0.45` s 后线性增加代价，到 0.9 s 封顶为 1，无需等待落地。
- `light_support=-0.2`，在每台机器人的完整承重窗口内取最轻足的冲量份额。低于 18% 时按相对缺口平方扣分，测高高差超过 5 cm 时下限放宽至 12%。站立与运动都计算，窗口无载时跳过。
- `contact_balance=-0.1`，运动时在最近 `balance_window_s=1.0` s 内累计四足竖直冲量，按四足份额的变异系数平方计罚。窗口未满或全足无载时跳过。测高点最大高差超过 `balance_relief_m=0.05` m 时，代价降至四分之一，允许跨障时转移重心。
- 指令向量模长小于 0.1 时按站立处理。`stand_contact=-0.5` 按整个策略步都没有支撑的脚数扣分，`idle=-0.3` 惩罚关节角偏离默认站姿。其余指令按运动处理，包括原地转向。
- 接触力只来自仿真。旧断点未包含的碰撞和步态奖励均按零权重恢复，已有 `idle` 沿用原值。训练统计仍可用，策略输入和实机接口不变。切换方案会替换整组奖励，包括抬脚、碰撞和总分截断设置。

`ONLY_POSITIVE_REWARDS` 只影响原方案。当前阶段 1 和 2 展开的参数相同，阶段 3 另启用支撑足滑移代价并收紧偏航跟踪核宽。

</details>

## 2　环境和移植

| 用途 | 本机验证的组件 |
|---|---|
| 训练、导出 | Conda `isaaclab`，Python 3.11.16，Isaac Lab 2.2.1（含 isaaclab_rl），rsl-rl-lib 2.3.3，Isaac Sim 5.0，Sim 提供 PyTorch 2.7.0+cu128、NumPy 1.26.0，Warp 1.8.1，TensorBoard，ONNX 1.22.0 |
| 跨仿真 | Conda `bpx-sim2sim`，Python 3.11，MuJoCo 3.13.0、onnxruntime 1.30.0、NumPy 2.4.6，CPU 推理 |
| 硬件 | 本机主机 NVIDIA RTX 4060 Laptop 8 GB，驱动 580.178.04。显存受桌面和其他进程影响 |

工程内已有 URDF、训练 USD 及其全部子层、MJCF 和网格。**不需要先运行 DreamWaQ**。启动器优先找本项目 `.training-deps/warp`，其次只读使用 `../BPX_DreamWaQ/.training-deps/warp`。本机 Kit 自带和 Conda 中的 Warp 版本不同，在启动 Kit 前固定选择兼容的 1.8.1。没有修改共享 Conda 或 Sim 安装。

搬到另一台机器时，先配置 Python 3.11 的 Isaac Lab 2.2.1 与 Isaac Sim 5.0 二进制安装，确保 Lab 源码包已经安装到训练环境，再按需设置以下路径。`BPX_WARP_DIR` 指向包含 `warp/` 的**父目录**。若环境确实名为 `Isaaclab`，设置 `BPX_TRAIN_ENV=Isaaclab`。

```bash
export BPX_CONDA_ROOT="$HOME/miniconda3"
export BPX_TRAIN_ENV=isaaclab
export BPX_ISAACLAB_ROOT="$HOME/IsaacLab-2.2.1"
export BPX_ISAACSIM_ROOT="$HOME/Isaac_Sim"

# 仅在缺少兼容包且需要独立部署时，安装到工程本地，无需替换 Conda 内的 Warp
conda run -n isaaclab python -m pip install --no-deps --target .training-deps warp-lang==1.8.1

# 检查实际加载的版本和 GPU
bash scripts/training_python.sh -c 'import importlib.metadata as m, rsl_rl; print(m.version("rsl-rl-lib"), rsl_rl.__file__)'
nvidia-smi
bash scripts/training_python.sh -c 'import warp, torch, onnx, tensorboard; print(warp.__version__, torch.__version__, torch.cuda.is_available())'
conda run -n bpx-sim2sim python -c 'import mujoco, onnxruntime; print(mujoco.__version__, onnxruntime.__version__)'
```

常规 GPU 训练需能访问显卡和 Isaac Sim 用户缓存，小规模自检可加 `--device cpu`。请勿在 `bpx-sim2sim` 里 source Kit 的初始化脚本。新机器可在独立的 Python 3.11 环境中执行 `conda run -n bpx-sim2sim python -m pip install -r requirements/sim2sim.txt`。若要修改模型，注意当前直接加载 `assets/robots/bpx/usd/bpx.usd`，只改 URDF 不会更新仿真。需用相同的转换选项重新生成 USD 层，并同步 MJCF 的惯量、关节轴和限位。

## 3　训练参数与论文的差异

论文为 Long 等的 [Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response（ICLR 2024）](https://arxiv.org/pdf/2312.11460)。建议把图 2、式 (2)、附录 A 表 5–7 与[作者估计器](https://github.com/InternRobotics/HIMLoco/blob/main/rsl_rl/rsl_rl/modules/him_estimator.py)和[环境观测](https://github.com/InternRobotics/HIMLoco/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)一起看。本文档中的索引从 0 开始，右端不含。

新实验用同回合下一帧 Critic 的 `45:48` 监督机体系速度（默认提前 20 ms 预测，复位时取旧回合末帧），目标编码器使用同回合后继帧的 `3:48`（去掉指令，保留 42 维本体和 3 维真实线速度）。交换损失在批次与原型维一起取平均。普通续训保留断点的原型数、目标输入与归约方式。缺少 `predict_next_velocity` 的旧断点继续监督当前帧。比较日志时，旧归约的 `swap` 需除以原型数才能对齐尺度。默认 32 个原型、16 维隐变量、初始动作标准差 0.45，PPO 和 HIM 的梯度范数上限均为 10。

本工程按 BPX 调整了奖励和采样量。论文附录用 4096 × 200，作者[基础配置](https://github.com/InternRobotics/HIMLoco/blob/main/legged_gym/legged_gym/envs/base/legged_robot_config.py)列出 100 步。当前默认使用 2048 × 24，5 个 epoch，每次打乱分 4 批。每轮采样 49,152 条，执行 20 次 HIM 和 20 次 PPO 更新。批量变化会影响学习曲线。采用 ELU、Adam、初始学习率 0.001、目标 KL 0.01、自适应学习率、γ=0.99、λ=0.95、PPO 裁剪 0.2、熵系数 0.01。

与原实验的其他差异包括 BPX 形体、PhysX 任务实现、域随机化范围、地形尺寸、速度指令、干净的特权观测和重置处理。没有复刻论文中所有质量、质心、负载和材料扰动，也未迁移 DreamWaQ 的 VAE 或实机模块。地形课程按沿指令的有效行程和速度跟踪表现调整。

## 4　任务和张量接口

- `src/bpx_himloco/tasks/rough_env_cfg.py` 的 `BPXRoughEnvCfg` 组合场景和各管理器。`BPXEnv` 继承 `ManagerBasedRLEnv`，在自动重置前抓取结束环境的旧回合末帧。纯超时使用末帧价值自举，躯干触地不自举，两者均截断 GAE。重置后清空相应环境的旧历史。
- 在原六种地形后追加 20% 纯平地。每块 8 × 8 m，10 行难度、10 列类型。随机起伏 1–6 cm 占 10%，方块 3–12 cm 占 20%。从中心出发，下台阶占 10%，上台阶（`pyramid_stairs_inv`）占 20%，级高 3–15 cm。训练踏面深度在 0–2、3–4、5–7、8–9 级依次为 30、25、20、15 cm。MuJoCo 单地形楼梯读取模型中的目标踏深，综合场地由 TOML 单独配置。正反坡各 10%，坡度比最高 0.4。Lab 的随机高度场不随难度改变。满级再升级由 Lab 随机分配行。
- 每个策略步将机体系实际平面速度投影到平移指令方向，再乘策略步长累加。逆行会扣减，超速部分不计。站立、原地旋转和平移指令模长不超过 `task.min_speed`（默认 0.1 m/s）的步不累计行程。整回合无合格平移指令时保持等级。
- 有合格平移指令时，躯干触地（接触力超过 1 N）或有效行程不足同期指令路程的 50%（`demotion_ratio`）会降级。触地与超时同时发生时按触地处理。倾角本身不会触发终止。
- 升级要正常走满回合、满足上述行程比例、有效行程超过 4 m（边长 × `promotion_ratio`），且回合平均平面速度误差模长不超过 0.25 m/s，平均偏航角速度绝对误差不超过 0.30 rad/s。机身中心还需曾走出该列的出生平台，台阶、方块和坡面分别按半宽 1.5、1、1 m 判断。其他情况保持等级。
- 回合最长 20 s，默认整回合保持同一条指令。20% 回合站立，非站立回合中楼梯、平地、其他地形分别有 50%、40%、10% 的概率专项直行，其余使用前向速度和偏航角速度的联合网格课程。训练与 Isaac Lab 回放按超时或躯干触地结束回合。倾角影响姿态奖励，`tilt_limit` 用于 MuJoCo 直接策略模式。默认域随机化沿用 `20261216-134259`，详见[训练指南](docs/TRAINING.md#速度指令课程与随机化)。
- 两端采用相同的名义控制参数。训练端会随机化增益和延迟，MuJoCo 可显式覆盖策略 PD。5 ms 物理步，每 4 步出一次动作。12 维动作先截在 ±5，再按 `q*=q₀+0.5a` 转成位置目标。显式 PD 每个物理步重算，`Kp=50`、`Kd=1.2`、±30 N·m。默认角分别是髋外展 0、髋俯仰 0.7、膝 −1.4 rad，每组按 FL、FR、HL、HR 排列。MuJoCo 按名字重新索引。
- Actor 单帧如下。均匀噪声在乘尺度之前加入，表内列出半宽。Critic 采用干净的相同顺序，再接真实机体线速度 ×2、局部力 3 维和 17 × 11 高程扫描，共 238 维。高度以机身参考高度减去地面高度和 0.5 m，截在 ±1 后乘 5。

| 切片 | 项 | 倍率 | 训练噪声 |
|---|---|---|---|
| 0:3 | 指令 vx、vy、wz | 2、2、0.25 | 无 |
| 3:6 | 机体角速度 | 0.25 | 0.2 rad/s |
| 6:9 | 机体系单位重力 | 1 | 0.05 |
| 9:21 | 关节角减默认角 | 1 | 0.01 rad |
| 21:33 | 关节角速度 | 0.05 | 1.5 rad/s |
| 33:45 | 上一步实际下发的限幅动作 | 1 | 无 |

`history` 是最新帧在前的 6 × 45，首步余下 225 维补零。源编码器 270→128→64→19，分出速度 3 与单位隐向量 16。Actor 读 45+3+16，隐藏层 512、256、128，输出 12。Critic 隐藏层相同，输出标量。目标编码器 45→128→64→16，只在训练时使用。ONNX 输入输出均为 float32，形状分别是 `[B,270]`、`[B,12]`，历史由调用端维护。

## 5　记录、续训和评估

终端按轮次显示官方训练面板。尚无回合结束时，先显示吞吐、噪声和损失。首次回合结束后，`Mean reward` 与 `Mean episode length` 才有数据，按最近最多 100 个已结束回合统计。只有本轮发生复位，才会出现本轮的 `Episode_Reward/*`、`Curriculum/terrain` 和 `Episode_Termination/*`。分项奖励沿用 Isaac Lab 按最大回合秒数归一化的值，默认步总奖励的下限为 −10，面板中的分项之和不能直接当作回合总分。

地形课程和指令课程分别记录。前者决定下一回合的地形行号，后者决定普通运动指令的采样范围。下表指标写入 `metrics.jsonl`，TensorBoard 中带 `BPX/` 前缀。升降级与行程按本轮结束的合格回合统计，未结束的回合跨轮累计。没有合格回合时省略相应比率与行程。

| 指标 | 含义 |
|---|---|
| `command_grid_active_cells`、`command_grid_max_cells` | 已激活格数与总格数。新训练从 9/25 格开始，只有普通网格指令参与成绩统计 |
| `command_grid_active_abs_vx`、`command_grid_active_abs_wz` | 已激活区域的速度绝对值上界，含半格宽。全量程探索可抽到区域外的指令 |
| `terrain_eligible` | 本轮结束且有合格平移指令的回合数 |
| `terrain_up_rate`、`terrain_down_rate` | 触发升级、降级的回合比例，含满级重抽和 0 级触底 |
| `terrain_progress_m`、`terrain_target_m` | 平均有效行程与同期指令期望行程，单位 m |
| `terrain_platform_hold_rate` | 仅因未走出平台而保级的回合占比 |
| `terrain_level_0` 至 `terrain_level_9` | 本轮结束时每级环境占比，数量随地形行数变化 |
| `stairs_up_level`、`stairs_down_level`、`boxes_level` 等 | 本轮末按地形类型分组的平均难度等级 |
| `feet_stumble`、`calf_collision` | 本轮所有环境的足端疑似撞击、小腿碰撞次数。后缀 `_per_1k` 表示每千个环境策略步的次数 |
| `swing_count`、`swing_peak_lift_m` | 完整摆动次数和平均峰值抬升量。按足端相对起脚前的世界坐标高度变化统计，不能当作足底离地净空。无完整摆动时省略峰值 |
| `stairs_up_cross_rate`、`stairs_down_cross_rate` | 各方向有平移目标且已结束的回合中，机身中心达到最外阶且正常超时的比例。跨轮按对应的 `stairs_up_episodes`、`stairs_down_episodes` 加权，无样本时省略 |
| `moving_min_load_share`、`stand_min_load_share` | 每个有效窗口先取单台机器人最轻足的承重份额，再分别对运动和站立样本求均值 |
| `moving_long_air_rate`、`stand_missing_rate` | 各自指令下至少一足持续无支撑超时、站立缺足的环境策略步占比。没有对应指令时省略 |
| `moving_{fl,fr,hl,hr}_load_share` | 本轮运动指令下左前、右前、左后、右后各足占全部竖直支撑冲量的比例。无支撑冲量时省略。跨环境平均可能掩盖不同机器人悬空不同腿的情况，需同时看超时率 |

[步态诊断](src/bpx_himloco/tasks/gait.py)与奖励分别计算。`stand_missing_rate` 用三轴指令向量模长小于 0.1 判定站立，任一脚整步都没有超过 1 N 的向上支撑力即记一次，不扣除 0.20 s 宽限期。因此该指标非零时，`feet_contact_stand` 仍可能为零。

TensorBoard 的 Text 面板在首轮记录 `BPX/obstacle_settings`、`BPX/randomization_settings` 和启用网格时的 `BPX/command_grid_settings`。

TensorBoard 中查看 `Train/mean_reward`、`Loss/velocity_mse`、`Loss/swap` 和 `BPX/xy_error`。JSONL 中的 `reward` 仍是每个控制步的均值。可用 `params/env.json` 和 `params/agent.json` 核对 Isaac Lab 配置。

新检查点按 RSL-RL 约定保存 `model_state_dict`、`optimizer_state_dict` 和 `iter`，`infos` 存放训练配置、HIM 优化器、地形等级和已启用的指令网格状态。训练、回放和导出由 [checkpoint.py](src/bpx_himloco/tasks/agents/checkpoint.py) 兼容读取旧 BPX 检查点。轮号从 1 开始，续训从下一轮接上。

```bash
# 已有 outputs/demo/model_2.pt 时，新增 100 轮，最终轮号为 102
bash scripts/training_python.sh scripts/train.py --headless --num-envs 32 --resume outputs/demo/model_2.pt --iterations 100 --save-every 25 --out outputs/continued

# 如需用当前 rough_env_cfg.py 中的奖励参数续训，改用以下命令
bash scripts/training_python.sh scripts/train.py --headless --resume outputs/demo/model_2.pt --resume-rewards --iterations 100

# 同时更新奖励和障碍地形采样，保留原检查点中的地形尺寸
bash scripts/training_python.sh scripts/train.py --headless --resume outputs/demo/model_2.pt --resume-rewards --resume-terrain --iterations 100

# 另开终端查看日志
bash scripts/training_python.sh -m tensorboard.main --logdir outputs --host 127.0.0.1 --port 6006

# 指定新导出文件名，同时生成同名 .npz 数值对照文件
bash scripts/training_python.sh scripts/export_policy.py outputs/continued/model_102.pt --out outputs/continued/walk.onnx
# 无手柄时默认自动起身；接入手柄可在命令末尾加 --gamepad（左摇杆前后/横移，右摇杆转向，趴姿按 RB 起身）
conda run -n bpx-sim2sim python scripts/sim2sim.py outputs/continued/walk.onnx --verify --terrain stairs --difficulty 0.25 --seconds 12 --command 0.5 0 0 --viewer
```

- `--seed` 默认 42，没有可用 GPU 时小规模运行需显式加 `--device cpu`，`--save-every` 默认 50，最后一轮总会保存。`args.json` 是命令参数，`metrics.jsonl` 每轮一行，`events.out.*` 用于 TensorBoard。`model_N.pt` 含模型、两个 Adam、轮次与地形级别。请保留对应源码版本和参数文件。
- 续训默认保持原奖励。同规模恢复地形级别，换类型的环境回到 0 级。并行数改变时全部从 0 级开始。指令网格单独恢复。旧配置和检查点缺少两个跟踪门限时，自动补入 `task.max_xy_error=0.25` 和 `task.max_yaw_error=0.30`。续训从新回合执行新课程，原断点不变。仿真状态、历史和随机数流重新初始化，不保证逐样本复现。中断后从最近已完整写入的检查点恢复。仅加载可信来源的模型。
- `reward` 为按当前截断设置计算的平均步奖励，`fall_rate` 为每条采样真实终止占比，`timeout_rate` 为纯超时占比，`xy_error` 为平均平面速度误差模长，`terrain` 为当前平均行号。`velocity_mse` 在放大后的速度空间计算。`kl` 与 `lr` 要结合观察，初期小批次可能波动很大。
- MuJoCo 默认启用与 DreamWaQ 相同的起身/行走状态机：机器人以趴姿出生，无手柄时自动起身，有手柄时按 RB（Linux 按钮码 311）启动；等待和起身期间速度指令保持为零，站立后按指令进入行走。手柄用 Linux input-event 直接读取：左摇杆 `vx/vy`、右摇杆水平 `wz`，支持 `--gamepad-device/--gamepad-index/--list-gamepads`、死区与轴映射参数，`--gamepad-deadman` 可要求按住 LB 才接受非零指令。`--direct-policy` 跳过状态机、站立出生直接执行策略；`--no-realtime` 关闭实时限速。
- MuJoCo 可选 `flat rough boxes stairs downstairs slope downhill mixed`，默认平地，窗口开关由 TOML 或命令行决定。`--difficulty` 取 0–1，`--seed` 控制随机路面。单地形直道沿 +X，前 1 m 为助跑区。综合场地由 `[terrain]` 参数控制，楼梯从 X = 2 m 开始，`--difficulty` 不调节其阶高。地形是测试近似，含上、下行平台，不复用训练网格。`--verify` 先核对 8 组固定输入，再启动仿真。`completed` 只说明时间走完，`tilt_limit` 表示达到倾角阈值，`closed` 表示用户关窗。`x_m` 为末端世界 X，`rmse` 顺序为 vx、vy、wz。务必结合距离与画面判断是否经过障碍。

### 用 TOML 配置 MuJoCo 和手柄

打开 [configs/sim2sim/bpx_flat.toml](configs/sim2sim/bpx_flat.toml)（或综合多地形配置 [bpx_mixed.toml](configs/sim2sim/bpx_mixed.toml)），在 `[paths]` 修改 `policy` 切换 ONNX 策略。两份配置分别指向本机 `outputs/20261216-134259/model_2900.onnx` 和 `outputs/20261217-113235/model_3400.onnx`。只想比较地形时，两次都用 `--policy` 指向同一份模型。`mjcf` 是 BPX 机器人 XML。TOML 中的两类路径均可用绝对路径或相对工程根目录的路径。

```bash
conda activate bpx-sim2sim
python scripts/sim2sim.py --list-gamepads
python scripts/sim2sim.py

# 临时切换到上台阶，沿用配置里的模型与手柄
python scripts/sim2sim.py --terrain stairs --difficulty 0.3

# 不用手柄和窗口，按固定指令快速验证。--verify 需要同名 .npz
python scripts/sim2sim.py --no-gamepad --no-viewer --no-realtime --seconds 8 --verify

# 沿用平地配置的策略，切到综合场地第 5 条楼梯通道（阶高 8 cm、踏深 15 cm）
python scripts/sim2sim.py --terrain mixed --stair-level 5 --command 0.5 0 0 --seconds 16
```

- 默认开启窗口和手柄，按 RB 起身。固定速度可在 `[gamepad]` 设 `enabled = false`，再改 `[command]`。手柄设备可按 `index` 或 `device` 选择，两者只填一个。
- 复制 TOML 后用 `--config 路径` 切换配置。命令行覆盖同名配置，显式传 `--command` 默认改用固定速度。只传 ONNX 位置参数且不指定 `--config` 时，保留原有无窗口、无手柄、10 秒的默认行为。临时替换模型并保留其余配置可用 `--policy 路径.onnx`。
- `[simulation]` 管理时长、窗口、实时运行、验证和启动方式。`[terrain]` 管理地形、难度和种子。`[init_controller]` 只调整起身过程，`[supervisor]` 调整速度平滑和状态切换。策略分频、动作缩放和观测历史随 ONNX 加载。站立与行走 PD 默认沿用 ONNX，可通过 [`policy_pd`](docs/SIM2SIM.md#策略-pd) 覆盖。
- `[visualization]` 控制状态栏、相机与曲线。主窗口默认附带 12 关节力矩图，加 `--velocity-plot` 显示速度跟踪，`--no-torque-plot` 关闭力矩图。`--log outputs/sim2sim/run.csv` 逐物理步写入新日志。曲线窗口使用 Tkinter。MuJoCo 主窗口默认选中机身，按住 Ctrl 拖动鼠标右键施力，松开后清零。详见[综合场地、监控与拖动外力](docs/SIM2SIM.md)。

## 6　代码入口和自检

| 文件 | 建议阅读重点 |
|---|---|
| [rough_env_cfg.py](src/bpx_himloco/tasks/rough_env_cfg.py) · [config.py](src/bpx_himloco/config.py) | 参数、启动校验、命令行覆盖和旧断点恢复 |
| [contract.py](src/bpx_himloco/contract.py) | 关节名称、部署元数据及旧版模型的固定默认值 |
| [任务配置](src/bpx_himloco/tasks/agents/rsl_rl_ppo_cfg.py) · [参数映射](src/bpx_himloco/tasks/agents/parameters.py) | 使用 Python 参数生成官方 RslRlOnPolicyRunnerCfg 及其网络、算法参数 |
| [rough_env.py](src/bpx_himloco/tasks/rough_env.py) · [rough_env_cfg.py](src/bpx_himloco/tasks/rough_env_cfg.py) | 场景、观测、事件、奖励与课程配置，捕获复位前的末帧 |
| [curriculums.py](src/bpx_himloco/tasks/mdp/curriculums.py) · [terrain_progress.py](src/bpx_himloco/tasks/terrain_progress.py) | 有效行程与课程升降级 |
| [commands.py](src/bpx_himloco/tasks/mdp/commands.py) · [command_grid.py](src/bpx_himloco/tasks/mdp/command_grid.py) | 站立、专项直行和普通运动指令的抽样，网格统计与扩展 |
| [events.py](src/bpx_himloco/tasks/mdp/events.py) | 回合外力记录与施加 |
| [rewards.py](src/bpx_himloco/tasks/mdp/rewards.py) · [reward_registry.py](src/bpx_himloco/tasks/mdp/reward_registry.py) | 默认奖励公式与按断点方案注册到 Isaac Lab |
| [him_estimator.py](src/bpx_himloco/tasks/agents/him_estimator.py) · [him_actor_critic.py](src/bpx_himloco/tasks/agents/him_actor_critic.py) | 源编码、目标编码、Sinkhorn、Actor 的梯度隔离 |
| [him_ppo.py](src/bpx_himloco/tasks/agents/him_ppo.py) · [him_runner.py](src/bpx_himloco/tasks/agents/him_runner.py) | 采样、GAE、更新、日志和恢复 |
| [export_policy.py](scripts/export_policy.py) · [runner.py](src/bpx_himloco/sim2sim/runner.py) | 图导出、动作对照、模型映射和闭环 |

```bash
python3 scripts/check_project.py
PYTHONPATH=src python3 -m unittest discover -s tests/project -v
bash scripts/training_python.sh scripts/check_training_env.py
bash scripts/training_python.sh -m unittest discover -s tests/training -v
conda run -n bpx-sim2sim env PYTHONPATH=src python -m unittest discover -s tests/sim2sim -v
```

各项检查的覆盖范围见[验证步骤](docs/VALIDATION.md)。早期 GPU 小实验的面板归档在 `backups/outputs_20261216/rsl_test.log` 和 `rsl_default.log`。当时的奖励、原型数和损失归约与新实验有差异，不能用其中的损失数值作为当前训练的验收标准。

## 7　常见问题

- **找不到 torch、omni 或 Warp 接口**　使用 `bash scripts/training_python.sh`，检查 Kit 路径、`BPX_WARP_DIR` 和实际解释器。普通 `conda activate isaaclab` 在本机不会自动加载 Sim 自带的 PyTorch。
- **CUDA 不可见或显存不足**　先在主机终端执行 `nvidia-smi`。确认目标 GPU 可见，再用 `--headless --num-envs 32` 排除显存问题。减小 `--steps` 只减少采样存储，不会缩小地形网格。
- **提示文件存在**　为新实验指定其他 `--out`。导出器会同时检查 ONNX 和 NPZ，不覆盖已有文件。
- **推理正常但不走**　先看指令、训练轮数和速度误差，再分别测试站立、直行、转向。核对关节顺序、重力符号、历史顺序和 PD。未收敛策略很可能只保持静止。
- **要重新渲染教程配图**　环境支持 EGL 时运行 `MUJOCO_GL=egl conda run -n bpx-sim2sim python -m scripts.render_docs`，会重新写入 `docs/*.png`。正常阅读无需安装渲染依赖。
