"""外力记录与施加。EventCfg 配置在 rough_env_cfg.py 中集中定义。"""
import torch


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
