"""检查训练启动器实际加载的版本，不启动 Kit、不安装依赖。"""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
import tomllib

from bpx_himloco.paths import CONFIGS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="没有可用 GPU 时返回失败")
    args = parser.parse_args()
    with (CONFIGS_DIR / "training/versions.toml").open("rb") as stream:
        expected = tomllib.load(stream)
    try:
        import warp
        import torch
        import numpy
        import gymnasium
        import onnx
        from isaaclab.app import AppLauncher  # noqa: F401

        lab = Path(os.environ["ISAACLAB_PATH"]) / "VERSION"
        sim = Path(os.environ["ISAACSIM_PATH"]) / "VERSION"
        actual = {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "isaaclab": lab.read_text().strip().lstrip("v"),
            "isaacsim": sim.read_text().strip().split("-")[0],
            "isaaclab_extension": version("isaaclab"),
            "warp": warp.__version__,
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "gymnasium": gymnasium.__version__,
            "rsl_rl": version("rsl-rl-lib"),
            "onnx": onnx.__version__,
        }
    except (ImportError, KeyError, OSError) as exc:
        print(f"无法加载训练环境，请通过 scripts/training_python.sh 运行。{exc}", file=sys.stderr)
        return 1
    for name, value in expected.items():
        print(f"{name}  {actual.get(name)}", "" if actual.get(name) == value else f"（预期 {value}）")
    cuda = torch.cuda.is_available()
    print("CUDA 可用" if cuda else "CUDA 不可用，仅检查了软件环境")
    return int(actual != expected or (args.require_cuda and not cuda))


if __name__ == "__main__":
    raise SystemExit(main())
