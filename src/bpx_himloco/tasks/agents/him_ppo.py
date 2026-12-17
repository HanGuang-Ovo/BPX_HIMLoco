"""为官方 PPO 增加同回合后继标签与 HIM 优化，沿用官方的策略更新和 GAE。"""
from itertools import chain

import torch
from torch.distributions import Normal, kl_divergence
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage

from ...contract import FRAME, VEL_SCALE
from ..obs_contract import SUCCESSOR_DIM
from .symmetry import augment, mirror_critic, mirror_frames


class HIMStorage(RolloutStorage):
    """每条经验额外保存干净后继帧的前 48 维。它们只供 HIM 训练使用。"""

    def __init__(self, *args, update_him, policy, **kwargs):
        super().__init__(*args, **kwargs)
        self.update_him = update_him
        self.policy = policy
        self.kl = []
        self.successor = self.observations.new_empty(self.num_transitions_per_env, self.num_envs, SUCCESSOR_DIM)
        self.timeouts = torch.zeros_like(self.dones, dtype=torch.bool)
        self.step_rewards = torch.empty_like(self.rewards)

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """用同一索引取得历史与标签。先更新 HIM，再向官方 PPO.update 交付标准批次。

        2.3.3 的基类生成器不返回样本索引。此处只扩展前馈网络的分批过程，
        每个 epoch 重新打乱，不能整除时把余数分配到前几批。
        """
        tensors = (self.observations, self.privileged_observations, self.actions, self.values,
                   self.advantages, self.returns, self.actions_log_prob, self.mu, self.sigma)
        flat = [v.flatten(0, 1) for v in tensors]
        successor = self.successor.flatten(0, 1)
        if not torch.stack([v.isfinite().all() for v in [*flat, successor]]).all():
            raise FloatingPointError("采样中出现 NaN 或 Inf，已停止更新")
        self.kl.clear()
        for _ in range(num_epochs):
            order = torch.randperm(len(successor), device=self.device)
            for ids in order.tensor_split(num_mini_batches):
                batch = [v[ids] for v in flat]
                self.update_him(batch[0], batch[1], successor[ids])
                # 最后三项依次是循环网络隐状态、掩码、RND 状态，本任务均不使用。
                yield (*batch, (None, None), None, None)
                # 恢复执行时，策略仍缓存刚才 PPO 前向计算的分布，不需要再跑一遍网络。
                with torch.no_grad():
                    old = Normal(batch[7], batch[8])
                    # 镜像批次的后半段没有独立采样的旧分布，诊断与 PPO 的 KL 采用同一批原样本。
                    new = self.policy.distribution
                    if new.loc.shape != old.loc.shape:
                        new = Normal(new.loc[:len(ids)], new.scale[:len(ids)])
                    self.kl.append(kl_divergence(old, new).sum(-1).mean())


class HIMPPO(PPO):
    def __init__(self, policy, settings, **kwargs):
        self.settings = settings
        augmentation = settings["ppo"]["mirror_augmentation"]
        coeff = settings["ppo"]["mirror_loss_coeff"]
        if augmentation or coeff > 0:
            kwargs["symmetry_cfg"] = dict(use_data_augmentation=augmentation, use_mirror_loss=coeff > 0,
                                          mirror_loss_coeff=coeff, data_augmentation_func=augment, _env=None)
        super().__init__(policy, **kwargs)
        # 保持旧优化器的参数顺序，便于恢复历史 Adam 动量。HIM 独立优化。
        params = chain(policy.actor.parameters(), policy.critic.parameters(), [policy.log_std])
        self.optimizer = torch.optim.Adam(params, lr=self.learning_rate)
        self.aux = torch.optim.Adam(policy.him.parameters(), lr=self.learning_rate)
        self._stats = []

    @property
    def learning_rate(self):
        return self._lr

    @learning_rate.setter
    def learning_rate(self, value):
        # 官方 KL 调度写入 learning_rate 后才更新 Adam，允许 PPO 配置 进一步限制区间。
        ppo = self.settings["ppo"]
        self._lr = max(ppo["min_lr"], min(ppo["max_lr"], value))

    def init_storage(self, training_type, num_envs, num_transitions_per_env,
                     actor_obs_shape, critic_obs_shape, actions_shape):
        self.storage = HIMStorage(
            training_type, num_envs, num_transitions_per_env, actor_obs_shape,
            critic_obs_shape, actions_shape, device=self.device, update_him=self._update_him, policy=self.policy,
        )

    def process_env_step(self, rewards, dones, infos):
        """自动复位之后的新观测属于下一回合，不能作为本次动作的响应。"""
        storage, t = self.storage, self.storage.step
        successor = storage.successor[t]
        successor.copy_(infos["observations"]["critic"][:, :SUCCESSOR_DIM])
        storage.step_rewards[t, :, 0].copy_(rewards)
        timeout = infos["time_outs"].bool() & ~infos["terminated"].bool()
        storage.timeouts[t, :, 0].copy_(timeout)
        if infos["terminal"] is not None:
            ids, final = infos["terminal"]
            successor[ids] = final[:, :SUCCESSOR_DIM]
            # 只有纯超时才加入旧末帧的价值。保持 dones，官方 GAE 会截断跨回合递推。
            rewards = rewards.clone()
            rewards[ids] += self.gamma * self.policy.evaluate(final).squeeze(-1) * timeout[ids]
        # 这里已按末帧处理超时，不再让父类按当前帧进行第二次自举。
        super().process_env_step(rewards, dones, {})

    def _update_him(self, history, current, successor):
        params = self.settings["him"]
        if self.settings["ppo"]["mirror_augmentation"]:
            # HIM 独立更新，须把相同变换用于真实后继（包括复位前末帧）和两种速度标签。
            current = current[:, :SUCCESSOR_DIM]
            history = torch.cat((history, mirror_frames(history)))
            current = torch.cat((current, mirror_critic(current)))
            successor = torch.cat((successor, mirror_critic(successor)))
        mse, swap = self.policy.him.losses(history, successor, current)
        loss = params["velocity_weight"] * mse + params["swap_weight"] * swap
        self.aux.param_groups[0]["lr"] = self.learning_rate
        self.aux.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.him.parameters(), params["max_grad_norm"], error_if_nonfinite=True)
        self.aux.step()
        # 父类对整个 policy 做梯度裁剪，必须先清除 HIM 梯度。
        self.aux.zero_grad(set_to_none=True)
        self._stats.append(torch.stack((mse, swap)).detach())

    def update(self):
        self._stats.clear()
        losses = super().update()
        losses["velocity_mse"], losses["swap"] = torch.stack(self._stats).mean(0).tolist()
        return losses

    @torch.no_grad()
    def diagnostics(self):
        """官方 clear() 仅重置写指针，此时仍可统计整轮采样。"""
        s = self.storage
        obs = s.privileged_observations
        scale = obs.new_tensor(self.settings["control"]["cmd_scale"][:2])
        xy = obs[..., FRAME:FRAME + 2] / VEL_SCALE - obs[..., :2] / scale
        return dict(reward=s.step_rewards.mean().item(), kl=torch.stack(s.kl).mean().item(),
                    fall_rate=(s.dones.bool() & ~s.timeouts).float().mean().item(),
                    timeout_rate=s.timeouts.float().mean().item(), xy_error=xy.norm(dim=-1).mean().item())
