"""BPX 机器人描述文件，保留模型内部的相对引用。"""
from .paths import ASSETS_DIR

ROBOT_DIR = ASSETS_DIR / "robots/bpx"
BPX_URDF = ROBOT_DIR / "bpx/urdf/bpx.urdf"
BPX_MJCF = ROBOT_DIR / "mjcf/bpx.xml"
BPX_USD = ROBOT_DIR / "usd/bpx.usd"
