"""官方向量环境包装器负责动作限幅和 done。额外适配 HIM 的时间序列。"""
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from ..algorithms.history import push
from ..contract import FRAME


class HIMVecEnvWrapper(RslRlVecEnvWrapper):
    def __init__(self, env, history_length, clip_actions, *, only_positive_rewards=True):
        super().__init__(env, clip_actions=clip_actions)
        self.only_positive_rewards = only_positive_rewards
        if self.num_obs != FRAME:
            raise ValueError(f"策略帧宽度应为 {FRAME}，实际为 {self.num_obs}")
        self.num_obs *= history_length
        self.history = None

    def _start(self, frame, infos):
        zeros = frame.new_zeros(self.num_envs, self.num_obs)
        self.history = push(zeros, frame)
        self._infos = infos
        return self.history, infos

    def reset(self):
        return self._start(*super().reset())

    def get_observations(self):
        # 重复查询不能再次推进时间，也不能重新采样噪声。
        if self.history is None:
            return self._start(*super().get_observations())
        return self.history, self._infos

    def step(self, actions):
        if self.history is None:
            self.get_observations()
        frame, reward, dones, infos = super().step(actions)
        self.history = push(self.history, frame, dones)
        self._infos = infos
        # 只处理每个环境的步总奖励，保留 Lab 的原始奖励和分项日志。
        if self.only_positive_rewards:
            reward = reward.clamp_min(0)
        return self.history, reward, dones, infos
