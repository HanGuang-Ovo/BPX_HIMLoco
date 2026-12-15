"""训练和 MuJoCo 共用的接口。修改顺序、尺度或控制参数后须重新训练。"""
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets"
LEGS = ("fl", "fr", "hl", "hr")
KINDS = ("hip_roll", "hip_pitch", "knee")
# 模型文件按腿排列，策略按关节类型排列。两端都必须显式按名字查找。
JOINTS = tuple(f"{leg}_{kind}_joint" for kind in KINDS for leg in LEGS)
DEFAULT = (0.0,) * 4 + (0.7,) * 4 + (-1.4,) * 4
# 以下控制值及历史长度仅供没有元数据的旧版文件和独立模型预览使用。
# 新训练请直接修改 configs/himloco.yaml。
KP, KD, LIMIT = 50.0, 1.2, 30.0
DT, DECIMATION = 0.005, 4
ACTION_SCALE, ACTION_CLIP = 0.5, 5.0
FRAME, HISTORY, ACTIONS = 45, 6, len(JOINTS)
INPUT = FRAME * HISTORY
CRITIC = FRAME + 3 + 3 + 187
CMD_SCALE = (2.0, 2.0, 0.25)
GYRO_SCALE, DQ_SCALE, VEL_SCALE = 0.25, 0.05, 2.0
# 与检查点及 ONNX 元数据绑定，拒绝误用其他工程的同维度策略。
FORMAT = "BPX-HIM-v1-cmd-gyro-gravity-q-dq-action-newest-first"


def deployment(config):
    """只把部署需要的参数写入 ONNX。MuJoCo 无需安装 PyYAML。"""
    return {
        "history_length": config["him"]["history_length"],
        "control": config["control"],
        "tilt_limit": config["task"]["tilt_limit"],
        "terrain": config["terrain"],
    }


# v1 文件没有携带控制参数。冻结当时的接口，保证修改新实验配置不影响旧策略。
LEGACY_CONTROL = dict(dt=DT, decimation=DECIMATION, kp=KP, kd=KD, torque_limit=LIMIT,
                      action_scale=ACTION_SCALE, action_clip=ACTION_CLIP, cmd_scale=CMD_SCALE,
                      gyro_scale=GYRO_SCALE, dq_scale=DQ_SCALE)
LEGACY_DEPLOYMENT = dict(
    history_length=HISTORY, control=LEGACY_CONTROL, tilt_limit=0.5,
    terrain=dict(stair_height=[0.03, 0.15], stair_width=0.15, slope=[0.0, 0.4],
                 rough_height=[0.01, 0.06], box_height=[0.03, 0.12], box_width=0.45),
)
