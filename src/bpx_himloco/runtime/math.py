"""机体坐标系与质心速度换算。"""
import numpy as np


def body_linear_velocity(rotation, world_velocity, angular_velocity, com_offset):
    """根 link 原点的世界系速度换算到机体系，并补偿质心偏移。"""
    return rotation.T @ world_velocity + np.cross(angular_velocity, com_offset)
