"""从源码工作区启动 MuJoCo，无需安装训练环境。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from bpx_himloco.sim2sim.cli import main

    raise SystemExit(main())
