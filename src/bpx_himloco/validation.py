"""用标准库检查资源和默认配置，允许新工作区暂时没有本地训练结果。"""
import tomllib
from xml.etree import ElementTree as ET

from .assets import BPX_MJCF, BPX_URDF, BPX_USD
from .paths import CONFIGS_DIR, PROJECT_ROOT


def check_project():
    config = CONFIGS_DIR / "sim2sim/bpx_flat.toml"
    with config.open("rb") as stream:
        paths = tomllib.load(stream)["paths"]
    mjcf = PROJECT_ROOT / paths["mjcf"]
    required = {BPX_URDF, BPX_MJCF, BPX_USD, mjcf, CONFIGS_DIR / "training/versions.toml"}
    if BPX_URDF.is_file():
        urdf = ET.parse(BPX_URDF)
        required.update(BPX_URDF.parent / mesh.attrib["filename"] for mesh in urdf.findall(".//mesh[@filename]"))
    for layer in ("base", "physics", "robot", "sensor"):
        required.add(BPX_USD.parent / "configuration" / f"bpx_{layer}.usd")
    for model in {BPX_MJCF, mjcf}:
        if model.is_file():
            xml = ET.parse(model)
            compiler = xml.find("compiler")
            mesh_dir = model.parent / (compiler.get("meshdir", ".") if compiler is not None else ".")
            required.update(mesh_dir / mesh.attrib["file"] for mesh in xml.findall(".//mesh[@file]"))
    missing = sorted(path for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError("缺少工程资源\n" + "\n".join(map(str, missing)))
    return PROJECT_ROOT / paths["policy"]
