"""材料与执行器随机化、回合重置、推扰及外力记录。"""
import torch
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.utils import configclass


def disturbance(env):
    """当前写入仿真器的局部外力。管理器初始化期间尚未发生第一次扰动。"""
    if not hasattr(env, "force_b"):
        env.force_b = torch.zeros(env.num_envs, 3, device=env.device)
    return env.force_b


def pulse(env, env_ids, asset_cfg, period, magnitude):
    """按配置的策略步周期给躯干施加 1 步随机外力。下一步必须清零，否则会持续施力。"""
    phase = env.common_step_counter % period
    if phase not in (0, 1):
        return
    force = disturbance(env)
    if phase == 0:
        force.uniform_(-magnitude, magnitude)
    else:
        force.zero_()
    env.scene["robot"].set_external_force_and_torque(
        force[:, None, :], torch.zeros_like(force[:, None, :]), body_ids=asset_cfg.body_ids
    )


@configclass
class EventCfg:
    """域随机化与重置事件。"""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "num_buckets": 64,
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            # 使用模式保留显式关节索引，避开本机 Lab 2.2.1 全关节 slice 的赋值维度问题。
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"]
            ),
            "operation": "abs",
            "distribution": "uniform",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
    )
    external = EventTerm(
        func=pulse, mode="interval", is_global_time=True,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso")},
    )


def configure_events(events, rand, step_dt):
    """YAML 的区间是列表，交给 Isaac Lab 的事件函数前统一转成二元组。"""
    material = events.physics_material.params
    for name in ("static_friction", "dynamic_friction", "restitution"):
        material[name + "_range"] = tuple(rand[name])
    events.actuator_gains.params.update(
        stiffness_distribution_params=tuple(rand["kp_factor"]),
        damping_distribution_params=tuple(rand["kd_factor"]),
    )
    events.joint_friction.params["friction_distribution_params"] = tuple(rand["joint_friction"])
    xy = tuple(rand["reset_xy"])
    events.reset_base.params["pose_range"] = {"x": xy, "y": xy, "yaw": tuple(rand["reset_yaw"])}
    events.reset_robot_joints.params.update(
        position_range=tuple(rand["joint_position"]), velocity_range=tuple(rand["joint_velocity"])
    )
    events.push_robot.interval_range_s = tuple(rand["push_interval_s"])
    push = tuple(rand["push_velocity"])
    events.push_robot.params["velocity_range"] = {"x": push, "y": push}
    events.external.interval_range_s = (step_dt, step_dt)
    events.external.params.update(period=rand["force_period"], magnitude=rand["force_n"])
