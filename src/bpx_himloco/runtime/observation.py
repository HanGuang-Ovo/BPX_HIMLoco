"""构造 HIM 单帧观测，保持缩放和拼接时的计算精度。"""
import numpy as np

from .joints import DEFAULT


def build_frame(command, angular_velocity, gravity, position, velocity, previous, control):
    return np.concatenate((
        np.multiply(command, control["cmd_scale"]),
        angular_velocity * control["gyro_scale"],
        gravity,
        position - DEFAULT,
        velocity * control["dq_scale"],
        previous,
    ))
