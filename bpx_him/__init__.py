"""保留旧版 MuJoCo 命令。新代码在 src/bpx_himloco，部署环境无需安装训练依赖。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
