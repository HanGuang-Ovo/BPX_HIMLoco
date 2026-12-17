"""以物理步频率记录状态和控制量，关节列始终按策略顺序排列。"""
from contextlib import contextmanager
import csv

from ..runtime.joints import LEGS


@contextmanager
def open_log(path, joint_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "time", "behavior_mode", "controller", "policy", "terrain", "terrain_region",
            "command_vx", "command_vy", "command_wz",
            "body_vx", "body_vy", "body_vz", "body_wx", "body_wy", "body_wz",
            "base_x", "base_y", "base_z", "ground_z", "base_clearance", "tilt", "feet_contact",
            *(f"{group}_{name}" for group in ("joint_pos", "joint_vel", "joint_target", "action", "torque")
              for name in joint_names),
            *(f"{leg}_normal_force_n" for leg in LEGS),
        ])
        yield writer


def write_step(writer, robot, mode, controller, policy, command, linear, angular, target, action, torque):
    data = robot.data
    position = data.qpos[:3]
    ground, region = robot.ground_surface()
    writer.writerow([
        data.time, mode, controller, policy, robot.terrain, region,
        *command, *linear, *angular, *position, ground, position[2] - ground,
        robot.tilt_angle(), robot.feet_in_contact(),
        *data.qpos[robot.q], *data.qvel[robot.dq], *target, *action, *torque,
        *robot.foot_normal_forces(),
    ])
