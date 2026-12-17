# 可独立使用的策略

这里可以存放选定的 ONNX 和同名 NPZ。训练断点、日志和默认导出文件仍留在 `outputs/`。本目录的模型文件已加入 Git 忽略规则。

在工程根目录执行以下命令。导出器要求文件名未被占用，已有文件会保留。

```bash
bash scripts/training_python.sh scripts/export_policy.py outputs/20261215-160655/model_3600.pt --out policies/walk.onnx
conda run -n bpx-sim2sim python scripts/sim2sim.py --policy policies/walk.onnx --verify --no-gamepad --no-viewer --no-realtime --seconds 8
```

部署参数已写入 ONNX 元数据。`--verify` 还会读取 `policies/walk.npz` 中的 8 组输入和参考动作。
