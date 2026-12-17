"""沿 xz 平面做左右镜像。只在训练的小批次中使用，保留原样本和时间顺序。"""
import torch

from ...contract import ACTIONS, CRITIC, FRAME
from ..obs_contract import SUCCESSOR_DIM


def mirror_joints(values):
    """每组关节按 FL、FR、HL、HR 排列。仅髋外展的旋转轴需要换号。"""
    joints = values.unflatten(-1, (3, 2, 2)).flip(-1)
    joints[..., 0, :, :].neg_()
    return joints.flatten(-3)


def mirror_frames(values):
    """逐帧反射指令、角速度、重力以及关节角、关节速度和上一动作。"""
    frames = values.unflatten(-1, (-1, FRAME))
    # 线速度和重力是极向量，只有 y 翻转。角速度是轴向量，x 和 z 翻转。
    signs = values.new_tensor([1, -1, -1, -1, 1, -1, 1, -1, 1])
    joints = mirror_joints(frames[..., 9:].unflatten(-1, (3, ACTIONS)))
    return torch.cat((frames[..., :9] * signs, joints.flatten(-2)), dim=-1).flatten(-2)


def mirror_critic(values):
    """HIM 使用前 48 维，完整 Critic 还包含机体系外力和随航向旋转的扫描网格。"""
    if values.shape[-1] not in (SUCCESSOR_DIM, CRITIC):
        raise ValueError("镜像需要 48 维 HIM 标签或完整 Critic 观测")
    signs = values.new_tensor([1, -1, 1])
    parts = [mirror_frames(values[..., :FRAME]), values[..., FRAME:SUCCESSOR_DIM] * signs]
    if values.shape[-1] == CRITIC:
        parts.append(values[..., SUCCESSOR_DIM:SUCCESSOR_DIM + 3] * signs)
        # GridPatternCfg 的 xy 顺序是每行 17 个 x 点，共 11 行，反转 y 行。
        grid = values[..., SUCCESSOR_DIM + 3:].unflatten(-1, (11, 17))
        parts.append(grid.flip(-2).flatten(-2))
    return torch.cat(parts, dim=-1)


def augment(*, obs, actions, env, obs_type):
    """RSL-RL 的增强接口。PPO 仍使用原样本计算 KL、熵和学习率。"""
    if obs is not None:
        reflected = mirror_frames(obs) if obs_type == "policy" else mirror_critic(obs)
        obs = torch.cat((obs, reflected))
    if actions is not None:
        actions = torch.cat((actions, mirror_joints(actions)))
    return obs, actions
