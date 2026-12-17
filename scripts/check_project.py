"""从任意工作目录检查 BPX 工作区，无需仿真环境。"""
from pathlib import Path
import sys
from xml.etree.ElementTree import ParseError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bpx_himloco.validation import check_project


def main():
    try:
        policy = check_project()
    except (OSError, KeyError, ValueError, ParseError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("BPX 资源与默认配置路径检查通过")
    print("默认策略", policy, "已找到" if policy.is_file() else "尚未导出，请指定已有 ONNX")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
