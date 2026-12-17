"""奖励计算时屏蔽异常样本。保留 HIMLoco 原有的终止与优化器检查。"""
import torch


def invalid_reward_state(data):
    """使用原任务的逐分量门限，异常环境不参与本步奖励累加。"""
    fields = (data.root_pos_w, data.root_quat_w, data.root_lin_vel_w, data.root_ang_vel_w,
              data.joint_pos, data.joint_vel, data.applied_torque)
    invalid = ~torch.isfinite(torch.cat(fields, dim=-1)).all(dim=-1)
    invalid |= (data.root_lin_vel_w.abs() > 20.0).any(dim=-1)
    invalid |= (data.root_ang_vel_w.abs() > 50.0).any(dim=-1)
    invalid |= (data.joint_vel.abs() > 100.0).any(dim=-1)
    return invalid


def guard_rewards(manager):
    """在 Lab 完成足端索引解析和有状态奖励初始化后包装奖励项。"""
    for name in manager.active_terms:
        cfg = manager.get_term_cfg(name)
        cfg.func = QuarantinedRewardTerm(cfg.func)
        manager.set_term_cfg(name, cfg)
    return QuarantinedRewardManager(manager)


def floor_step_reward(reward, minimum):
    """仅对加权求和后的有限值设下限，保留非有限值供训练器检查。"""
    return torch.where(reward.isfinite(), reward.clamp_min(minimum), reward)


class QuarantinedRewardTerm:
    """Mask raw invalid per-env rewards before weighting and episode accumulation."""

    def __init__(self, func):
        self.func = func

    def __getattr__(self, name):
        return getattr(self.func, name)

    def __call__(self, env, **params):
        value = self.func(env, **params)
        invalid = getattr(env, "_numerical_invalid", None)
        return value if invalid is None else torch.where(invalid, torch.zeros_like(value), value)


class QuarantinedRewardManager:
    """Delegate reward computation, excluding aborted episodes from reward logs."""

    def __init__(self, manager):
        self.manager = manager

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def reset(self, env_ids=None):
        invalid = getattr(self.manager._env, "_numerical_invalid", None)
        if invalid is None:
            return self.manager.reset(env_ids)
        ids = torch.arange(invalid.numel(), device=invalid.device)
        if env_ids is not None:
            ids = ids[env_ids]
        good = ids[~invalid[ids]]
        info = {}
        if good.numel():
            for key, values in self.manager._episode_sums.items():
                info["Episode_Reward/" + key] = values[good].mean() / self.manager._env.max_episode_length_s
        # Clear both healthy and faulty episode sums and all stateful reward terms.
        self.manager.reset(env_ids)
        return info
