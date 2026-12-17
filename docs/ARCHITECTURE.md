# 工程结构

从工程根目录运行入口脚本。训练用 Isaac Lab 的 Python 环境，MuJoCo 使用独立的 `bpx-sim2sim` 环境。两者共用本工程的机器人资源和策略接口。

| 位置 | 负责的工作 |
| --- | --- |
| [paths.py](../src/bpx_himloco/paths.py)、[assets.py](../src/bpx_himloco/assets.py) | 项目根目录、配置、产物及 BPX 资源路径 |
| [assets/robots/bpx](../assets/robots/bpx/) | URDF、MJCF、USD 和依赖文件，旧资源目录以相对符号链接兼容 |
| [tasks](../src/bpx_himloco/tasks/) | Gymnasium 注册、场景、地形、观测、动作和仿真环境包装 |
| [tasks/agents](../src/bpx_himloco/tasks/agents/) | HIM 编码器、Actor-Critic、PPO、Runner、训练历史与检查点 |
| [tasks/mdp](../src/bpx_himloco/tasks/mdp/) | 奖励函数、奖励注册、课程和事件。[奖励公式](../src/bpx_himloco/tasks/mdp/rewards.py)，调参入口见 [rough_env_cfg.py](../src/bpx_himloco/tasks/rough_env_cfg.py) |
| [contract.py](../src/bpx_himloco/contract.py)、[tasks/obs_contract.py](../src/bpx_himloco/tasks/obs_contract.py) | 两端共用的模型接口，以及仅在训练中读取的速度标签和后继帧范围 |
| [runtime](../src/bpx_himloco/runtime/) | 关节顺序、机体系速度、观测和历史、ONNX 校验、手柄、起身轨迹、状态机与动作过渡 |
| [sim2sim](../src/bpx_himloco/sim2sim/) | CLI、TOML、MuJoCo 模型、几何适配、物理循环、监控和日志 |
| [policies](../policies/) 与 `outputs/` | 手动选定的部署模型与实验原始产物 |

## 从训练到仿真

1. [train.py](../scripts/train.py) 用 Python 配置或断点恢复参数，启动 Kit 后通过 `gym.make` 装配任务。`play.py` 使用相同环境配置。训练和回放都不读取 sim2sim TOML。
2. [export_policy.py](../scripts/export_policy.py) 从检查点生成 ONNX 和同名 NPZ。默认输出到断点旁，可用 `--out` 指定新文件。
3. [sim2sim.py](../scripts/sim2sim.py) 进入 [cli.py](../src/bpx_himloco/sim2sim/cli.py)。加载器验证 ONNX 的 `contract` 和输入宽度，读取 `deployment`。早期未带部署参数的 HIM 权重沿用冻结的接口。
4. [runner.py](../src/bpx_himloco/sim2sim/runner.py) 保留直接策略与起身状态机两条路径。机器人按关节名取值，按整帧构造历史，最新帧在前，复位后旧帧为零。当前权重使用 6 × 45 维输入、12 维动作。
5. [monitor.py](../src/bpx_himloco/sim2sim/monitor.py) 在物理步结束后读取仿真量并分发给 CSV、力矩图和速度图。主窗口按原有节奏同步。绘图进程只接收数值副本。

保留 `scripts/lab.sh`、`scripts/export.py`、`python -m bpx_him.sim2sim` 以及 `algorithms/`、`modules/`、`checkpoint.py` 的兼容导入。新代码直接引用上表中的模块，避免维护两份实现。
