# 资料与资源

- BPX 的 URDF、网格、MJCF 和已转换的 USD 取自本机 `../BPX_DreamWaQ/assets/robots/bpx`，保留 [BSD-3-Clause 许可](assets/LICENSE)。原 `usd/config.yaml` 的转换路径已改为项目内相对路径。教程图片由本工程使用 MuJoCo 从这些模型渲染。
- 场景、地形生成器、控制参数、部分重置和随机化配置沿用或改编自本机 `BPX_DreamWaQ/src/bpx_dreamwaq/tasks/rough_env_cfg.py`。未导入其训练包或策略。训练启动器可只读复用其 Warp 兼容包。
- 算法依据 Long 等人的 [ICLR 2024 论文](https://arxiv.org/abs/2312.11460)，参考 [InternRobotics/HIMLoco](https://github.com/InternRobotics/HIMLoco) 的估计器与配置实现 HIM 扩展。上游仓库标注 [CC BY-NC-SA 4.0](https://github.com/InternRobotics/HIMLoco/blob/main/LICENSE)，请遵守适用的署名、非商业使用及相同方式共享条件。模型的 BSD 许可只适用于相应资产。
- 训练调用已安装的 [RSL-RL](https://github.com/leggedrobotics/rsl_rl) 2.3.3（BSD-3-Clause），使用其官方 ActorCritic、OnPolicyRunner、PPO 和 RolloutStorage。
- Isaac Lab、Isaac Sim、Warp、PyTorch、MuJoCo、ONNX 及 ONNX Runtime 由本机环境提供，分别适用其自身许可。
- 关节力矩与速度窗口、曲线测试及 MuJoCo 窗口关闭处理参考本机 `BPX_DreamWaQ` 的 `sim2sim/torque_plot.py`、`velocity_plot.py`、`runner.py` 和 `tests/sim2sim/test_torque_plot.py`。窗口使用本工程的关节顺序、机体系速度和时钟，运行时不导入 DreamWaQ。

- 新训练奖励取自本机 BPX_DreamWaQ 提交 `9cf6b3e94493d222b5c5f0a81d7cdc58912a5401` 的 `tasks/rough_env_cfg.py`、`tasks/mdp/rewards.py`、`tasks/rough_env.py` 与 `tasks/mdp/numerical_guard.py`。使用本地副本，通用项复用 Isaac Lab。
- 速度指令网格调度器参考同一 BPX_DreamWaQ 提交的 `tasks/mdp/command_grid.py`，训练接入沿用本工程的地形统计和复位流程。
