"""两种方案共享的奖励函数和 Isaac Lab 配置。权重与目标值见 YAML 的 rewards。"""
import torch
import isaaclab.envs.mdp as mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg as Term, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse


def joint_power(env):
    """对电机分别取绝对机械功率，避免制动关节与做功关节互相抵消。"""
    data = env.scene["robot"].data
    return (data.applied_torque * data.joint_vel).abs().sum(1)


def foot_clearance(env, asset_cfg, foot_height):
    """用相对机身的足尖高度，水平摆动越快，偏离目标高度的代价越大。"""
    data = env.scene["robot"].data
    ids = asset_cfg.body_ids
    orientation = data.root_quat_w[:, None, :].expand(-1, len(ids), -1)
    position = data.body_pos_w[:, ids] - data.root_pos_w[:, None, :]
    velocity = data.body_lin_vel_w[:, ids] - data.root_lin_vel_w[:, None, :]
    # 旋转机身上的相对速度还包含 ω × r 项，转换到旋转坐标系前先扣除。
    velocity -= torch.cross(data.root_ang_vel_w[:, None, :].expand_as(position), position, dim=-1)
    height = quat_apply_inverse(orientation, position)[..., 2]
    speed = quat_apply_inverse(orientation, velocity)[..., :2].norm(dim=-1)
    # foot_height 使用机体系坐标，机身以下为负。
    return ((height - foot_height).square() * speed).sum(1)


class Smoothness(ManagerTermBase):
    """二阶差分。ActionManager 已提供前一帧，本项只需再记一帧。"""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.older = torch.zeros_like(env.action_manager.action)

    def reset(self, env_ids=None):
        self.older[env_ids if env_ids is not None else slice(None)] = 0

    def __call__(self, env):
        manager = env.action_manager
        diff = manager.action - 2 * manager.prev_action + self.older
        self.older.copy_(manager.prev_action)
        return diff.square().sum(1)


def swing(env, sensor_cfg, air_time_s):
    """在落脚时结算滞空时间，避免每一帧都奖励抬脚不落地。站立时关闭。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    touch = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    moving = env.command_manager.get_command("base_velocity").norm(dim=1) > 0.1
    return ((air - air_time_s) * touch).sum(dim=1) * moving


def stand(env):
    """零指令时鼓励回到名义站姿。"""
    robot = env.scene["robot"].data
    idle = env.command_manager.get_command("base_velocity").norm(dim=1) < 0.1
    return (robot.joint_pos - robot.default_joint_pos).square().sum(1) * idle


@configclass
class RewardsCfg:
    """每项只注册一次。声明顺序同时保留两套原有方案的求和顺序。"""

    linear = Term(func=mdp.track_lin_vel_xy_exp, params={"command_name": "base_velocity"})
    yaw = Term(func=mdp.track_ang_vel_z_exp, params={"command_name": "base_velocity"})
    vertical = Term(func=mdp.lin_vel_z_l2)
    wobble = Term(func=mdp.ang_vel_xy_l2)
    tilt = Term(func=mdp.flat_orientation_l2)
    effort = Term(func=mdp.joint_torques_l2)
    acceleration = Term(func=mdp.joint_acc_l2)
    power = Term(func=joint_power)
    height = Term(func=mdp.base_height_l2, params={
        "sensor_cfg": SceneEntityCfg("height_scanner")})
    clearance = Term(func=foot_clearance, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*toe_link")})
    action_rate = Term(func=mdp.action_rate_l2)
    smoothness = Term(func=Smoothness)
    limits = Term(func=mdp.joint_pos_limits)
    idle = Term(func=stand)
    air_time = Term(func=swing, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*toe_link")})


def make_rewards(params):
    """每个环境单独创建一份配置，允许任意组合两套方案的奖励项。"""
    rewards = RewardsCfg()
    rewards.linear.params["std"] = params["linear_std"]
    rewards.yaw.params["std"] = params["yaw_std"]
    rewards.height.params["target_height"] = params["target_height"]
    rewards.clearance.params["foot_height"] = params["foot_height"]
    rewards.air_time.params["air_time_s"] = params["air_time_s"]

    for name, weight in params["weights"].items():
        if weight == 0:
            # 设为 None 后，RewardManager 跳过注册，连平滑项的历史缓冲也无需分配。
            setattr(rewards, name, None)
        else:
            # Isaac Lab 在计算时统一乘以策略步长，这里保留每秒权重。
            getattr(rewards, name).weight = float(weight)
    return rewards
