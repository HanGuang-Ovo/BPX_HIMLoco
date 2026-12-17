"""将 rough_env_cfg.py 中的奖励接入 Isaac Lab，管理跨步状态和注册。"""
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from ...runtime.joints import JOINTS, LEGS
from .. import himloco_rewards as cfg
from ..rough_env_cfg import REWARD_TERMS
from . import rewards as reward_terms


def _entity(selector):
    """每项创建独立的实体配置，避免 Isaac Lab 解析 ID 时污染快照。"""
    if selector == "policy_joints":
        return SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)
    if selector in ("ordered_toes", "ordered_contacts"):
        name = "robot" if selector == "ordered_toes" else "contact_forces"
        return SceneEntityCfg(name, body_names=[f"{leg}_toe_link" for leg in LEGS], preserve_order=True)
    if selector in ("toes", "contacts"):
        name = "robot" if selector == "toes" else "contact_forces"
        return SceneEntityCfg(name, body_names=".*toe_link")
    if selector == "torso_contacts":
        return SceneEntityCfg("contact_forces", body_names="torso")
    return SceneEntityCfg(selector)


def undesired_contacts(env, threshold, sensor_cfg):
    """按最近三帧接触历史计算躯干碰撞项。终止和诊断保留完整四个子步。"""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :3, sensor_cfg.body_ids]
    return (torch.norm(forces, dim=-1).amax(dim=1) > threshold).sum(dim=1)


def _default_terms(params):
    overrides = {
        "dof_torques_l2": reward_terms.joint_torques_l2,
        "dof_acc_l2": reward_terms.joint_acc_l2,
        "undesired_contacts": undesired_contacts,
    }
    terms = {}
    for name in REWARD_TERMS:
        weight = params["weights"][name]
        if weight == 0:
            terms[name] = None
            continue
        func = overrides[name] if name in overrides else getattr(reward_terms, name)
        kwargs = {key: _entity(value) if key in ("asset_cfg", "sensor_cfg") else value
                  for key, value in params["params"][name].items()}
        terms[name] = RewardTermCfg(func=func, weight=float(weight), params=kwargs)
    return terms


class Smoothness(ManagerTermBase):
    """ActionManager 提供当前和前一步动作，这里只需再保存一帧。"""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.older = torch.zeros_like(env.action_manager.action)

    def reset(self, env_ids=None):
        # 各环境的回合独立结束，避免将上一回合的动作带入新回合。
        self.older[env_ids if env_ids is not None else slice(None)] = 0

    def __call__(self, env):
        value = cfg.smoothness(env, self.older)
        self.older.copy_(env.action_manager.prev_action)
        return value


# 物理子步的碰撞、支撑与滚动窗口已在 BPXEnv.record_contacts 中更新。
# RewardManager 只读本步结果，确保奖励与日志一致，且每个策略步只推进一次历史。
def feet_stumble(env):
    return env.obstacles.feet_stumble


def calf_collision(env):
    return env.obstacles.calf_collision


def long_air_time(env):
    return env.gait.long_air_time


def contact_balance(env):
    return env.gait.contact_balance


def stand_contact(env):
    return env.gait.stand_contact


_ADAPTERS = {
    "smoothness": Smoothness,
    "feet_stumble": feet_stumble,
    "calf_collision": calf_collision,
    "long_air_time": long_air_time,
    "contact_balance": contact_balance,
    "stand_contact": stand_contact,
}


def make_rewards(params):
    """使用生效快照注册奖励。普通续训时不能用当前源码默认值覆盖旧权重和门限。"""
    if params.get("scheme") == "default":
        return _default_terms(params)
    terms = {}
    for func in cfg.REWARD_FUNCTIONS:
        name = func.__name__
        weight = params["weights"][name]
        if weight == 0:
            terms[name] = None
            continue
        # 两个 Tracker 在构建时已读取本次实验的参数。无状态函数由 Lab 传入生效值。
        kwargs = {}
        if name not in _ADAPTERS:
            kwargs = {key: params[key] for key in func.__kwdefaults__ if key != "weight"}
        terms[name] = RewardTermCfg(func=_ADAPTERS.get(name, func), weight=float(weight), params=kwargs)
    return terms
