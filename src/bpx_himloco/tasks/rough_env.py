"""在 Isaac Lab 内部自动复位之前取出真正的后继帧。"""
from isaaclab.envs import ManagerBasedRLEnv

from .mdp.events import disturbance
from .terrain_progress import TerrainProgress


class BPXEnv(ManagerBasedRLEnv):
    """保留 Lab 的采样与自动复位流程，维护课程统计和旧回合末帧。"""
    terminal = None

    def load_managers(self):
        super().load_managers()
        self.terrain_progress = TerrainProgress(self.scene.terrain, self.step_dt)

    def step(self, action):
        self.terminal = None
        obs, reward, terminated, truncated, extras = super().step(action)
        # 同时触地和超时时按照真实终止处理。只把本步新产生的回合统计交给 Runner。
        extras["terminated"] = terminated
        extras["terminal"] = self.terminal
        if self.terminal is None:
            extras.pop("log", None)
        return obs, reward, terminated, truncated, extras

    def _reset_idx(self, env_ids):
        if self.common_step_counter > 0:
            final = self.observation_manager.compute_group("critic")
            self.terminal = (env_ids, final[env_ids])
        disturbance(self)[env_ids] = 0
        super()._reset_idx(env_ids)
