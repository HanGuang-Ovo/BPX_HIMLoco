# BPX HIMLoco ｜ 多地形盲走

在 Isaac Lab 2.2.1 的 **ManagerBasedRLEnv** 里训练 BPX 速度跟踪策略，用 ONNX 在 MuJoCo 里闭环测试。训练端使用官方 **RSL-RL 2.3.3**。工程扩展其 ActorCritic、PPO、RolloutStorage 和 OnPolicyRunner，增加 HIM 和末帧处理。部署端只读取指令、IMU、关节编码器和上一步动作。

**从这里开始**　[参数配置](configs/himloco.yaml) · [图文教程](docs/tutorial.html) · [训练入口](scripts/train.py) · [机器人接口](src/bpx_himloco/contract.py) · [来源与许可](THIRD_PARTY_NOTICES.md) · [工程变更记录](CHANGELOG.md)

本工程交付可启动的训练流程。`outputs/` 内的短程检查点仅供验证读写和推理，未训练到收敛，未验证越障能力。没有实机接口。

## 1　现有机器上直接运行

所有命令在项目根目录执行。请使用 Bash，正式训练和 MuJoCo 分开运行。`scripts/lab.sh` 在子进程内激活本机实际存在的 **`isaaclab`** 环境，不会把 Kit 库留在当前终端。

```bash
cd ~/BPX_HIMLoco

# 仅检查环境。看到 BPX_CHECK_OK 即完成，会自动退出。
bash scripts/lab.sh scripts/train.py --headless --num-envs 20 --check

# 启动训练。这里显式指定 512 台。去掉 --num-envs 512 时按 YAML 使用 2048 台。
bash scripts/lab.sh scripts/train.py --headless --num-envs 512 --iterations 3000
```

第二条训练命令可独立使用。3000 是示例预算，不能保证特定性能。省略 `--headless` 可在有桌面的主机观察训练，建议先用 20 个环境。若只想验证“采样 → 更新 → 保存 → 导出 → 推理”，用下面的小实验。

```bash
bash scripts/lab.sh scripts/train.py --headless --profile paper --num-envs 32 --steps 24 --iterations 2 --out outputs/demo
bash scripts/lab.sh scripts/export.py outputs/demo/model_2.pt
conda run -n bpx-sim2sim python -m bpx_him.sim2sim outputs/demo/model_2.onnx --verify --direct-policy --no-realtime --seconds 3
```

`--out` 必须是新目录，重复实验可改名或去掉，默认自动生成 `outputs/年月日-时分秒/`。启动后会依次看到地形与管理器、实验目录、Actor 和 Critic 的结构。出现 `Learning iteration 1/…` 时，第一轮更新已完成。仿真器首次加载可能需要较长时间。

### 与 DreamWaQ 一样使用 Gymnasium 和官方训练面板

训练任务名为 `BPX-Velocity-Rough-HIMLoco-v0`。入口支持原有命令，也支持 `--task`、`--num_envs` 和 `--max_iterations`。不指定 `--out` 时仍使用时间戳目录。

```bash
# 按 YAML 启动
bash scripts/lab.sh scripts/train.py --headless

# 显式指定任务和规模
bash scripts/lab.sh scripts/train.py --headless --task BPX-Velocity-Rough-HIMLoco-v0 --num_envs 512 --max_iterations 3000

# 在 Isaac Lab 回放上面小实验的检查点，无梯度、无参数更新。去掉 --headless 可开窗口
bash scripts/lab.sh scripts/play.py --headless --checkpoint outputs/demo/model_2.pt --num-envs 16 --play-steps 500
```

| 运行环节 | 本工程与官方组件的分工 |
|---|---|
| 创建环境 | [tasks](src/bpx_himloco/tasks/__init__.py) 注册任务，`gym.make` 实例化 `BPXEnv`。管理器仍由 Isaac Lab 管理 |
| 环境包装 | [HIMVecEnvWrapper](src/bpx_himloco/tasks/vec_env.py) 继承 `RslRlVecEnvWrapper`，补充整帧历史，按奖励方案决定是否截断负的步总奖励 |
| 网络 | [HIMActorCritic](src/bpx_himloco/modules/actor_critic.py) 用官方 MLP 和动作分布接口，先把历史编码成速度和隐变量 |
| 更新 | [HIMPPO](src/bpx_himloco/algorithms/him_ppo.py) 在同一小批上先更新估计器，调用父类 `PPO.update()` 更新策略和价值。GAE 由官方 `RolloutStorage.compute_returns()` 计算 |
| 训练 | [HIMRunner](src/bpx_himloco/algorithms/him_runner.py) 显式组装扩展类，直接继承 `OnPolicyRunner.learn()`，调用父类 `log()` 和 `save()` |

训练使用单进程、单设备。项目启动器将 `src/` 放入模块搜索路径，保留根目录的 `bpx_him` 仅用于兼容原 MuJoCo 命令。运行依赖源码树中的 `assets/` 和 `configs/`。无需修改官方 RSL-RL 包。2.3.3 的自适应 KL 调度内置 1e-5 和 1e-2 两个边界，YAML 的 `min_lr` 和 `max_lr` 可进一步收紧区间。

### 改参数只需编辑 [configs/himloco.yaml](configs/himloco.yaml)

例如，保持论文的速度监督与奖励，只把原型数量改为 64。找到 `profiles → paper → num_prototypes`，将原来的 16 改为 64。下方仅展示相关行，保留文件中其他内容。

```yaml
training:
  profile: paper

profiles:
  paper:
    num_prototypes: 64
```

保存后新开训练即可。不需要修改 `him_estimator.py`。启动时终端会打印实际使用的算法方案、奖励方案、原型数、隐变量维度与历史长度。下面的命令分别展示直接使用默认文件、以及为对照实验单独保留副本的方式。

```bash
# 使用 configs/himloco.yaml 中的全部默认值
bash scripts/lab.sh scripts/train.py --headless

# 或复制整份配置，编辑副本，再显式指定它。-n 避免覆盖已有副本。
cp -n configs/himloco.yaml configs/experiment.yaml
# 编辑 configs/experiment.yaml 并保存后执行
bash scripts/lab.sh scripts/train.py --headless --config configs/experiment.yaml --num-envs 256
```

| YAML 中的位置 | 能调什么 |
|---|---|
| `training` | 默认方案、并行数、采样步数、训练轮次、保存间隔、种子 |
| `profiles.paper`、`profiles.bpx` | 各自的原型数、初始探索标准差、PPO 梯度上限 |
| `rewards.paper`、`rewards.bpx` | 两套同名同序的奖励参数，包括跟踪宽度、目标高度、滞空基准和 15 项 `weights` |
| `him` | 历史帧数、隐向量宽度、编码器隐藏层、温度、Sinkhorn 参数和辅助损失权重 |
| `ppo` | Actor/Critic 隐藏层、学习率及范围、折扣、GAE、裁剪、熵、KL、更新次数和批数 |
| `control` | 仿真步长、分频、PD、力矩限制、动作和观测缩放 |
| `task`、`terrain`、`randomization` | 指令、终止、课程、六类地形占比和几何范围、域随机化与外力 |

- **新实验**默认读取项目内的 YAML，`--config` 可选择另一份完整文件。显式给出的 `--profile`、`--reward-profile`、`--num-envs`、`--steps`、`--iterations`、`--save-every`、`--seed` 优先于文件内的值。参数在启动时读取，运行中编辑文件不会改变当前实验。建议科学计数法写成 `1.0e-5`。重复键、未知键和不合法的维度会在启动仿真前报错。
- **复查实验**可查看输出目录中的 `config.yaml`，它记录包含命令行覆盖在内的完整参数。修改网络层数、历史长度、原型数或隐变量后请新建实验。输入宽度会自动变成 45 × 历史帧数，Actor 输入宽度为 48 + 隐变量维度。
- **续训**使用检查点内保存的配置，无需还原本地 YAML，也不要同时传 `--config`。可通过命令行调整运行参数，算法方案与实际生效的奖励方案需一致。要用另一组算法参数从头训练时，去掉 `--resume`。
- **导出与 MuJoCo** 从检查点重建网络，把历史长度、控制参数、地形几何和倾角阈值写入 ONNX 元数据。MuJoCo 直接读取模型，部署环境无需 PyYAML。旧 ONNX 保留原来的六帧接口。早期检查点若未保存完整配置，网络尺寸从权重推断，控制参数按旧版恢复，其余缺失项由当前 YAML 补齐。若原实验曾手改其他参数，请在旧断点续训前核对。

### 单独调整奖励

`training.profile` 选择算法。默认 `training.reward_profile: auto` 跟随算法，显式填写 `paper` 或 `bpx` 可固定奖励。以下命令使用论文算法搭配 BPX 奖励，只执行环境自检。查看终端的“算法方案”“奖励方案”和“生效奖励”即可核对。

```bash
bash scripts/lab.sh scripts/train.py --headless --profile paper --reward-profile bpx --num-envs 20 --check
```

每个环境每步将各项奖励加权求和并乘以策略步长，再按当前奖励方案的 `only_positive_rewards` 处理总分。新训练默认 `rewards.paper.only_positive_rewards: false`，保留负值。`rewards.bpx.only_positive_rewards: true` 将负值截为 0。启动时终端打印实际模式。续训和回放读取检查点中的开关，缺少开关的旧配置和旧检查点沿用截断行为。

两套方案都由 [rewards.py](src/bpx_himloco/tasks/mdp/rewards.py) 的同一份 `RewardsCfg` 构造。权重为 0 时跳过注册。保留所有键，修改数值即可。默认各启用 11 项。

| 默认启用范围 | 权重字段 |
|---|---|
| 两套都启用 | `linear`、`yaw`、`vertical`、`wobble`、`tilt`、`acceleration`、`action_rate` |
| 仅 paper | `power`、`height`、`clearance`、`smoothness` |
| 仅 bpx | `effort`、`limits`、`idle`、`air_time` |

例如，只给 paper 加滞空奖励时，将 `rewards.paper.weights.air_time` 从 0 改成 0.2，保留 `rewards.paper.air_time_s` 为 0.3 秒。前者决定奖励强度，后者决定落脚得分的正负分界。0.2 仅用于演示。用 `--profile paper --reward-profile paper --check` 检查，预期出现 12 项。若要新增一种公式，在 `rewards.py` 实现函数并加入 `RewardsCfg`，在 `config.py` 的 `REWARD_KEYS` 注册名称，再给两套 YAML 填写权重。

旧版完整 YAML 和含配置的检查点在读取时自动转换，原文件不变。旧路径 `profiles.paper.rewards.linear` 对应 `rewards.paper.weights.linear`，`profiles.bpx.air_time_s` 对应 `rewards.bpx.air_time_s`。原来缺少的奖励项补零，旧配置不要与新字段混写。

下文中的参数表和维度描述对应项目初始默认值。

## 2　环境和移植

| 用途 | 本机验证的组件 |
|---|---|
| 训练、导出 | Conda `isaaclab`，Python 3.11.16，Isaac Lab 2.2.1（含 isaaclab_rl），rsl-rl-lib 2.3.3，Isaac Sim 5.0，Sim 提供 PyTorch 2.7.0+cu128、NumPy 1.26.0，Warp 1.8.1，TensorBoard，PyYAML 6.0.2，ONNX 1.22.0 |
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
bash scripts/lab.sh -c 'import importlib.metadata as m, rsl_rl; print(m.version("rsl-rl-lib"), rsl_rl.__file__)'
nvidia-smi
bash scripts/lab.sh -c 'import warp, torch, onnx, tensorboard; print(warp.__version__, torch.__version__, torch.cuda.is_available())'
conda run -n bpx-sim2sim python -c 'import mujoco, onnxruntime; print(mujoco.__version__, onnxruntime.__version__)'
```

训练端需能访问 GPU 和 Isaac Sim 用户缓存。请勿在 `bpx-sim2sim` 里 source Kit 的初始化脚本。新机器按需在独立的 `bpx-sim2sim` 环境安装上表三项依赖即可。若要修改模型，注意当前直接加载 `assets/usd/bpx.usd`，只改 URDF 不会更新仿真。需用相同的转换选项重新生成 USD 层，并同步 MJCF 的惯量、关节轴和限位。

## 3　如何选择训练配置

论文为 Long 等的 [Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response（ICLR 2024）](https://arxiv.org/pdf/2312.11460)。建议把图 2、式 (2)、附录 A 表 5–7 与[作者估计器](https://github.com/InternRobotics/HIMLoco/blob/main/rsl_rl/rsl_rl/modules/him_estimator.py)和[环境观测](https://github.com/InternRobotics/HIMLoco/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)一起看。本文档中的索引从 0 开始，右端不含。

| 决策 | `--profile paper`（默认） | `--profile bpx` |
|---|---|---|
| 显式速度标签 | 当前 Critic 的 `45:48` | 后继 Critic 的 `45:48` |
| 目标编码器 | 后继干净本体 `0:45` | 沿用作者 `3:48`，去掉指令，末尾含真速度 |
| 隐变量 / 原型 | 16 维 / 16 个 | 16 维 / 32 个 |
| 交换损失 | 原型求和，批次平均 | 按作者实现全部平均 |
| 默认奖励（auto） | 表 5 的 11 项，机身及足高适配 BPX | BPX 跟踪、姿态、力矩、站姿、足端滞空等 11 项 |
| 动作初始标准差 | 0.45，考虑 BPX 的 0.5 rad 动作尺度 | 1.0 |
| PPO / HIM 梯度范数上限 | 10 / 10 | 1 / 10 |

两套配置均为 BPX 迁移。论文附录用 4096 × 200，作者[基础配置](https://github.com/InternRobotics/HIMLoco/blob/main/legged_gym/legged_gym/envs/base/legged_robot_config.py)列出 100 步。当前 YAML 使用 2048 × 50，5 个 epoch，每次打乱分 4 批。每轮采样 102,400 条，执行 20 次 HIM 和 20 次 PPO 更新。批量变化会影响学习曲线。两套均采用 ELU、Adam、初始学习率 0.001、目标 KL 0.01、自适应学习率、γ=0.99、λ=0.95、PPO 裁剪 0.2、熵系数 0.01。

与原实验的其他差异包括 BPX 形体、PhysX 任务实现、域随机化范围、地形尺寸、速度指令、干净的特权观测和重置处理。没有复刻论文中所有质量、质心、负载和材料扰动，也未迁移 DreamWaQ 的 VAE、网格速度课程或实机模块。地形课程按沿指令的有效行程和速度跟踪表现调整。两套配置的损失尺度不同，比较算法时应固定评测指令与场景，不宜直接比 `swap` 数值。

## 4　任务和张量接口

- `src/bpx_himloco/tasks/rough_env_cfg.py` 的 `BPXRoughEnvCfg` 组合场景和各管理器。`BPXEnv` 继承 `ManagerBasedRLEnv`，在自动重置前抓取结束环境的旧回合末帧。超时使用末帧价值自举，摔倒不自举，两者均截断 GAE。重置后清空相应环境的旧历史。
- 六种地形来自 BPX_DreamWaQ。每块 8 × 8 m，10 行难度、10 列类型。随机起伏 1–6 cm、方块 3–12 cm、正反楼梯高 3–15 cm 且踏面深 15 cm，各占 20%，正反坡各 10%，坡度比最高 0.4。Lab 的随机高度场不随难度改变。满级再升级由 Lab 随机分配行。
- 每个策略步将机体系实际平面速度投影到平移指令方向，再乘策略步长累加。逆行会扣减，超速部分不计。站立、原地旋转和平移指令模长不超过 `task.min_speed`（默认 0.1 m/s）的步不累计行程。整回合无合格平移指令时保持等级。
- 有平移指令的回合，摔倒、躯干触地或有效行程不足同期指令路程的 50%（`demotion_ratio`）时降级。即使最后一步同时超时，也按摔倒或触地处理。
- 升级要正常走满回合、满足上述行程比例、有效行程超过 4 m（边长 × `promotion_ratio`），且回合平均平面速度误差模长不超过 0.25 m/s，平均偏航角速度绝对误差不超过 0.30 rad/s。机身中心还需曾走出该列的出生平台，台阶、方块和坡面分别按半宽 1.5、1、1 m 判断。其他情况保持等级。
- 最长 20 s。指令按机体系均匀采样，`vx∈[-1,1]`、`vy∈[-0.5,0.5]` m/s、`wz∈[-1,1]` rad/s，20% 概率全零。躯干接触超过 1 N 或倾角超过 0.5 rad 终止。启动随机化摩擦、PD 增益和关节摩擦，每回合随机初姿和 0–2 物理步延迟。另有速度推扰及每 8 个策略步持续 1 步的躯干局部外力，各轴 ±30 N。
- 两端控制一致。5 ms 物理步，每 4 步出一次动作。12 维动作先截在 ±5，再按 `q*=q₀+0.5a` 转成位置目标。显式 PD 每个物理步重算，`Kp=50`、`Kd=1.2`、±30 N·m。默认角分别是髋外展 0、髋俯仰 0.7、膝 −1.4 rad，每组按 FL、FR、HL、HR 排列。MuJoCo 按名字重新索引。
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

终端按轮次显示官方训练面板。尚无回合结束时，先显示吞吐、噪声和损失。首次回合结束后，`Mean reward` 与 `Mean episode length` 才有数据，按最近最多 100 个已结束回合统计。只有本轮发生复位，才会出现本轮的 `Episode_Reward/*`、`Curriculum/terrain` 和 `Episode_Termination/*`。分项奖励沿用 Isaac Lab 按最大回合秒数归一化的值，总奖励按所选方案处理负值，面板中的分项之和不能直接当作回合总分。

课程诊断写入 `metrics.jsonl`，TensorBoard 的同名指标带 `BPX/` 前缀。统计按本轮结束的合格回合加权，未结束的回合会跨轮累计。没有合格回合时仅写数量和等级分布，跳过比率和行程。

| 指标 | 含义 |
|---|---|
| `terrain_eligible` | 本轮结束且有合格平移指令的回合数 |
| `terrain_up_rate`、`terrain_down_rate` | 触发升级、降级的回合比例，含满级重抽和 0 级触底 |
| `terrain_progress_m`、`terrain_target_m` | 平均有效行程与同期指令期望行程，单位 m |
| `terrain_platform_hold_rate` | 仅因未走出平台而保级的回合占比 |
| `terrain_level_0` 至 `terrain_level_9` | 本轮结束时每级环境占比，数量随地形行数变化 |

TensorBoard 中查看 `Train/mean_reward`、`Loss/velocity_mse`、`Loss/swap` 和 `BPX/xy_error`。JSONL 中的 `reward` 仍是每个控制步的均值。新增 `params/env.yaml` 和 `params/agent.yaml` 供核对 Isaac Lab 配置。复制实验做新训练时用根目录的 `config.yaml`。

新检查点按 RSL-RL 约定保存 `model_state_dict`、`optimizer_state_dict` 和 `iter`，`infos` 存放训练配置、HIM 优化器和地形等级。训练、回放和导出由 [checkpoint.py](src/bpx_himloco/checkpoint.py) 兼容读取旧 BPX 检查点。轮号从 1 开始，续训从下一轮接上。

```bash
# 已有 outputs/demo/model_2.pt 时，新增 100 轮，最终轮号为 102
bash scripts/lab.sh scripts/train.py --headless --num-envs 32 --profile paper --resume outputs/demo/model_2.pt --iterations 100 --save-every 25 --out outputs/continued

# 另开终端查看日志
bash scripts/lab.sh -m tensorboard.main --logdir outputs --host 127.0.0.1 --port 6006

# 指定新导出文件名，同时生成同名 .npz 数值对照文件
bash scripts/lab.sh scripts/export.py outputs/continued/model_102.pt --out outputs/continued/walk.onnx
# 无手柄时默认自动起身；接入手柄可在命令末尾加 --gamepad（左摇杆前后/横移，右摇杆转向，趴姿按 RB 起身）
conda run -n bpx-sim2sim python -m bpx_him.sim2sim outputs/continued/walk.onnx --verify --terrain stairs --difficulty 0.25 --seconds 12 --command 0.5 0 0 --viewer
```

- `--seed` 默认 42，`--device` 默认使用本机 CUDA，`--save-every` 默认 50，最后一轮总会保存。`args.json` 是命令参数，`metrics.jsonl` 每轮一行，`events.out.*` 用于 TensorBoard。`model_N.pt` 含模型、两个 Adam、轮次与地形级别。请保留对应源码版本和参数文件。
- 续训保持算法和奖励方案一致。并行环境数不变时恢复地形级别，改变时从零级开始。旧配置和检查点缺少两个跟踪门限时，自动补入 `task.max_xy_error=0.25` 和 `task.max_yaw_error=0.30`。续训从新回合执行新课程，原断点不变。仿真状态、历史和随机数流重新初始化，不保证逐样本复现。中断后从最近已完整写入的检查点恢复。仅加载可信来源的模型。
- `reward` 为按当前截断设置计算的平均步奖励，`fall_rate` 为每条采样真实终止占比，`timeout_rate` 为纯超时占比，`xy_error` 为平均平面速度误差模长，`terrain` 为当前平均行号。`velocity_mse` 在放大后的速度空间计算。`kl` 与 `lr` 要结合观察，初期小批次可能波动很大。
- MuJoCo 默认启用与 DreamWaQ 相同的起身/行走状态机：机器人以趴姿出生，无手柄时自动起身，有手柄时按 RB（Linux 按钮码 311）启动；等待和起身期间速度指令保持为零，站立后按指令进入行走。手柄用 Linux input-event 直接读取：左摇杆 `vx/vy`、右摇杆水平 `wz`，支持 `--gamepad-device/--gamepad-index/--list-gamepads`、死区与轴映射参数，`--gamepad-deadman` 可要求按住 LB 才接受非零指令。`--direct-policy` 跳过状态机、站立出生直接执行策略；`--no-realtime` 关闭实时限速。
- MuJoCo 可选 `flat rough boxes stairs downstairs slope downhill`，默认平地、无窗口。`--difficulty` 取 0–1，`--seed` 控制随机路面。直道沿 +X，前 1 m 为助跑区。地形是测试近似，含上、下行平台，不复用训练网格。`--verify` 先核对 8 组固定输入，再启动仿真。`completed` 只说明时间走完，`tilt_limit` 表示达到倾角阈值，`closed` 表示用户关窗。`x_m` 为末端世界 X，`rmse` 顺序为 vx、vy、wz。务必结合距离与画面判断是否经过障碍。

## 6　代码入口和自检

| 文件 | 建议阅读重点 |
|---|---|
| [himloco.yaml](configs/himloco.yaml) · [config.py](src/bpx_himloco/config.py) | 参数、启动校验、命令行覆盖和旧断点恢复 |
| [contract.py](src/bpx_himloco/contract.py) | 关节名称、部署元数据及旧版模型的固定默认值 |
| [任务配置](src/bpx_himloco/tasks/agents/rsl_rl_ppo_cfg.py) · [参数映射](src/bpx_himloco/algorithms/parameters.py) | 从 YAML 生成官方 RslRlOnPolicyRunnerCfg 及其网络、算法参数 |
| [rough_env.py](src/bpx_himloco/tasks/rough_env.py) · [rough_env_cfg.py](src/bpx_himloco/tasks/rough_env_cfg.py) | 组装管理器，定义指令、动作、终止条件，捕获复位前的末帧 |
| [scene.py](src/bpx_himloco/tasks/scene.py) | BPX 模型、执行器、地面、接触传感器和测高射线 |
| [terrain.py](src/bpx_himloco/tasks/terrain.py) · [curriculum.py](src/bpx_himloco/tasks/mdp/curriculum.py) · [terrain_progress.py](src/bpx_himloco/tasks/terrain_progress.py) | 六类地形生成器、有效行程与课程升降级 |
| [observations.py](src/bpx_himloco/tasks/mdp/observations.py) | 策略与 Critic 观测、噪声和缩放 |
| [events.py](src/bpx_himloco/tasks/mdp/events.py) | 域随机化、回合重置、推扰和外力 |
| [rewards.py](src/bpx_himloco/tasks/mdp/rewards.py) | 两套方案共享的奖励函数、传感器选择、权重与启停 |
| [him_estimator.py](src/bpx_himloco/modules/him_estimator.py) · [actor_critic.py](src/bpx_himloco/modules/actor_critic.py) | 源编码、目标编码、Sinkhorn、Actor 的梯度隔离 |
| [him_ppo.py](src/bpx_himloco/algorithms/him_ppo.py) · [him_runner.py](src/bpx_himloco/algorithms/him_runner.py) | 采样、GAE、更新、日志和恢复 |
| [export.py](scripts/export.py) · [mujoco_runner.py](src/bpx_himloco/sim2sim/mujoco_runner.py) | 图导出、动作对照、模型映射和闭环 |

```bash
bash scripts/lab.sh -m unittest discover -s tests -p test_config.py -v
bash scripts/lab.sh -m unittest discover -s tests -p test_learning.py -v
bash scripts/lab.sh -m unittest discover -s tests -p test_curriculum.py -v
bash scripts/lab.sh -m unittest discover -s tests -p test_resume.py -v
conda run -n bpx-sim2sim python -m unittest discover -s tests -p test_mujoco.py -v
```

本机通过 21 项训练端测试及 8 项 MuJoCo 测试（含起身 IK、状态机与手柄标定）。以下为本次课程更新前的 GPU 验证记录，包含 `bpx` 环境自检、`paper` 的 24 环境两轮更新、续至第 3 轮、旧版 64 原型检查点续训及无窗口回放。另用 2048 个环境 × 24 个策略步完成一轮训练，共 49,152 条样本，面板见 `outputs/rsl_default.log`。24 环境面板样例见 `outputs/rsl_test.log`。第 2 轮策略的 PyTorch 与 ONNX 最大动作差约 1.79×10⁻⁷。七种场景均完成 3 秒闭环，但平地给定 0.5 m/s 前进指令时净 X 约 −0.220 m，尚未走到障碍。未测试长时间显存占用、桌面窗口、收敛或论文基准。

## 7　常见问题

- **找不到 torch、omni 或 Warp 接口**　使用 `bash scripts/lab.sh`，检查 Kit 路径、`BPX_WARP_DIR` 和实际解释器。普通 `conda activate isaaclab` 在本机不会自动加载 Sim 自带的 PyTorch。
- **CUDA 不可见或显存不足**　先在主机终端执行 `nvidia-smi`。确认目标 GPU 可见，再用 `--headless --num-envs 32` 排除显存问题。减小 `--steps` 只减少采样存储，不会缩小地形网格。
- **提示文件存在**　为新实验指定其他 `--out`。导出器会同时检查 ONNX 和 NPZ，不覆盖已有文件。
- **推理正常但不走**　先看指令、训练轮数和速度误差，再分别测试站立、直行、转向。核对关节顺序、重力符号、历史顺序和 PD。未收敛策略很可能只保持静止。
- **要重新渲染教程配图**　环境支持 EGL 时运行 `MUJOCO_GL=egl conda run -n bpx-sim2sim python -m scripts.render_docs`，会重新写入 `docs/*.png`。正常阅读无需安装渲染依赖。
