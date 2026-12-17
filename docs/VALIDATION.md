# 验证步骤

在工程根目录分别运行以下检查。项目资源检查使用 Python 3.11 标准库。训练和 MuJoCo 测试各用自己的环境。

```bash
python3 scripts/check_project.py
PYTHONPATH=src python3 -m unittest discover -s tests/project -v
bash scripts/training_python.sh scripts/check_training_env.py
bash scripts/training_python.sh -m unittest discover -s tests/training -v
conda run -n bpx-sim2sim env PYTHONPATH=src python -m unittest discover -s tests/sim2sim -v
```

- 工程检查核对 URDF、MJCF 引用的网格、USD 子层、配置路径和默认策略是否存在。新工作区尚未导出策略时会提示。
- 训练测试覆盖超时与末帧、HIM 估计器和 PPO 更新、断点续训、碰撞统计和地形课程。真实环境自检见 [TRAINING.md](TRAINING.md)，成功时显示 `BPX_CHECK_OK`。
- 仿真测试在真实 MuJoCo 模型上运行。曲线和窗口测试用替代窗口检查每个物理步的采样值、关节顺序、状态栏、队列拥塞、暂停显示和日志保护，无需桌面。
- 验证已有权重时使用 [SIM2SIM.md](SIM2SIM.md) 中的 `--verify`。直接策略和起身模式应分开运行。对照重构前后结果时保持相同权重、地形、种子、指令、运行时长和控制模式，比较每步历史、动作、关节力矩和机身状态。短程一致性不代表策略已通过越障评估。

若要逐字节复核本机第 3600 轮模型，可在导出命令前指定 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。CPU 线程数会影响 PyTorch 参考动作的末位浮点数。默认设置保持不变，日常用 `--verify` 检查数值一致性即可。
