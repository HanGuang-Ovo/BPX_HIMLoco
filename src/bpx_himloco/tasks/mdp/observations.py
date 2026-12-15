"""策略和价值网络的单帧观测。历史帧由 HIMVecEnvWrapper 按时间堆叠。"""
import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Noise

from ...contract import JOINTS, VEL_SCALE
from .events import disturbance


@configclass
class Frame(ObsGroup):
    """前 3 维指令刻意放在最前。噪声在乘尺度之前添加，幅值用物理单位。"""
    cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    gyro = ObsTerm(func=mdp.base_ang_vel, noise=Noise(n_min=-0.2, n_max=0.2))
    gravity = ObsTerm(func=mdp.projected_gravity, noise=Noise(n_min=-0.05, n_max=0.05))
    q = ObsTerm(func=mdp.joint_pos_rel, noise=Noise(n_min=-0.01, n_max=0.01),
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)})
    dq = ObsTerm(func=mdp.joint_vel_rel, noise=Noise(n_min=-1.5, n_max=1.5),
                 params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)})
    previous = ObsTerm(func=mdp.last_action)


@configclass
class Privileged(Frame):
    """干净的 45 维 + 线速度 3 + 外力 3 + 高程 187。仅 Critic 能读完整向量。"""
    velocity = ObsTerm(func=mdp.base_lin_vel, scale=VEL_SCALE)
    force = ObsTerm(func=disturbance)
    heights = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                      clip=(-1.0, 1.0), scale=5.0)


@configclass
class ObservationsCfg:
    policy = Frame(enable_corruption=True)
    critic = Privileged(enable_corruption=False)


def configure_observations(observations, control):
    """两组观测采用相同的缩放。部署端从 ONNX 元数据读取同一套参数。"""
    for frame in (observations.policy, observations.critic):
        frame.cmd.scale = tuple(control["cmd_scale"])
        frame.gyro.scale = float(control["gyro_scale"])
        frame.dq.scale = float(control["dq_scale"])
