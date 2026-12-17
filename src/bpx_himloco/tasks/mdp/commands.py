"""将 DreamWaQ 的联合网格接到 Isaac Lab 指令管理器。"""
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from ..terrain_progress import sample_forward
from .command_grid import GridAdaptiveCommandScheduler


class GridVelocityCommand(CommandTerm):
    """站立和专项直行固定整回合，只有普通运动指令参与网格课程。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.grid = GridAdaptiveCommandScheduler(device=self.device, **cfg.grid_params)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.cell = torch.full_like(self.command_counter, -1)  # -1 表示不参与网格统计
        self.steps = self.command_counter.clone()
        self.error = torch.zeros(self.num_envs, 2, device=self.device)
        self.metrics["error_vel_xy"] = torch.zeros_like(self.time_left)
        self.metrics["error_vel_yaw"] = torch.zeros_like(self.time_left)

    @property
    def command(self):
        return self._command

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            indices = torch.arange(self.num_envs, device=self.device)
            env_ids = indices if env_ids is None else indices[env_ids]
        return super().reset(env_ids)

    def record_step(self):
        """在物理更新后、自动复位前采样，区间末步仍归到原来的网格。"""
        xy = self.command[:, :2] - self.robot.data.root_lin_vel_b[:, :2]
        yaw = (self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]).abs()
        valid = xy.isfinite().all(dim=1) & yaw.isfinite() & (self.command_counter > 0)
        invalid_state = getattr(self._env, "_numerical_invalid", None)
        if invalid_state is not None:
            valid &= ~invalid_state
        scale = self._env.step_dt / self._env.max_episode_length_s
        self.metrics["error_vel_xy"] += torch.where(valid, xy.norm(dim=1), 0.0) * scale
        self.metrics["error_vel_yaw"] += torch.where(valid, yaw, 0.0) * scale
        in_grid = valid & (self.cell >= 0)
        self.steps += in_grid
        error = torch.stack((xy[:, 0].abs(), yaw), dim=1)
        self.error += torch.where(in_grid[:, None], error, 0.0)

    def _resample_command(self, env_ids):
        finished = env_ids[self.steps[env_ids] > 0]
        mean = self.error[finished] / self.steps[finished, None]
        self.grid.record_interval(self.cell[finished], mean[:, 0], mean[:, 1])
        self.steps[env_ids] = 0
        self.error[env_ids] = 0

        # CommandTerm.reset 会先清空 counter。仅回合开始时重新抽签站立。
        reset_ids = env_ids[self.command_counter[env_ids] == 0]
        self.is_standing_env[reset_ids] = (
            torch.rand(len(reset_ids), device=self.device) < self.cfg.rel_standing_envs
        )
        standing = self.is_standing_env[env_ids]
        fixed = standing.clone()
        self._command[env_ids] = 0
        if self.cfg.terrain_forward and reset_ids.numel():
            # 在零指令上沿用旧抽样器。专项速度严格为正，未抽中的回合才交给网格。
            terrain = self._env.terrain_progress
            forward = sample_forward(
                self._command[reset_ids], self.is_standing_env[reset_ids],
                terrain.stairs[reset_ids], self._env.cfg.settings["task"], flat=terrain.flat[reset_ids],
            )
            self._command[reset_ids] = forward
            fixed |= self._command[env_ids, 0] > 0
        fixed_ids = env_ids[fixed]
        self.cell[fixed_ids] = -1
        self.time_left[fixed_ids] = torch.inf
        moving = env_ids[~fixed]
        if moving.numel():
            cell, vx, wz, slow = self.grid.sample_with_low_speed_mask(len(moving))
            self.cell[moving] = cell
            vy = torch.empty_like(vx).uniform_(*self.cfg.vy_range)
            slow_vy = torch.empty_like(vx).uniform_(*self.cfg.low_speed_vy_range)
            self._command[moving] = torch.stack((vx, torch.where(slow, slow_vy, vy), wz), dim=1)

    def _update_metrics(self):
        # 由终止检查在复位及重采样前更新。
        pass

    def _update_command(self):
        # 指令在每个采样区间保持不变。
        pass


@configclass
class GridVelocityCommandCfg(CommandTermCfg):
    class_type: type = GridVelocityCommand
    terrain_forward: bool = False  # 首版网格断点未启用分地形直行
    rel_standing_envs: float = 0.2
    vy_range: tuple[float, float] = (-0.5, 0.5)
    low_speed_vy_range: tuple[float, float] = (-0.1, 0.1)
    grid_params: dict = {}
