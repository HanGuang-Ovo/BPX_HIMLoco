"""在 Isaac Lab 内部自动复位之前取出真正的后继帧。"""
import torch
from isaaclab.envs import ManagerBasedRLEnv

from ..runtime.joints import LEGS
from .gait import GaitTracker
from .mdp.events import disturbance
from .mdp.reward_guard import floor_step_reward, guard_rewards, invalid_reward_state
from .obstacles import ObstacleTracker, StairContacts
from .terrain_progress import TerrainProgress, sample_forward


class BPXEnv(ManagerBasedRLEnv):
    """保留 Lab 的采样与自动复位流程，维护课程统计和旧回合末帧。"""
    terminal = None

    def load_managers(self):
        super().load_managers()
        velocity = self.command_manager.get_term("base_velocity")
        self.grid_command = velocity if self.cfg.settings["task"]["command_grid"] is not None else None
        self.terrain_progress = TerrainProgress(self.scene.terrain, self.step_dt)
        self.obstacles = ObstacleTracker(self.num_envs, self.device, self.cfg.settings)
        rewards = self.cfg.settings["rewards"]
        self.reward_floor = rewards.get("minimum_step_reward")
        self.use_reward_guard = rewards.get("scheme") == "default"
        if self.use_reward_guard:
            self.reward_manager = guard_rewards(self.reward_manager)
        weights = rewards["weights"]
        self.stair_contacts = None
        if any(weights.get(k) for k in ("stair_lift", "foot_blocked", "stair_landing")):
            self.stair_contacts = StairContacts(self.num_envs, self.device, self.cfg.settings)
        self.gait = GaitTracker(self.num_envs, self.device, self.cfg.settings)
        self.toe_ids, toes = self.scene["robot"].find_bodies(
            [f"{leg}_toe_link" for leg in LEGS], preserve_order=True
        )
        sensor = self.scene.sensors["contact_forces"]
        _, calves = sensor.find_bodies(".*calf_link")
        if len(toes) != 4 or len(calves) != 4:
            raise ValueError("BPX 需要四个足端和四个小腿接触体")
        self.contact_ids, _ = sensor.find_bodies(toes + calves, preserve_order=True)

    def record_contacts(self, command):
        contact = self.scene.sensors["contact_forces"].data
        forces = contact.net_forces_w_history[:, :, self.contact_ids]
        data = self.scene["robot"].data
        if self.use_reward_guard:
            self._numerical_invalid = invalid_reward_state(data)
        airborne = contact.current_air_time[:, self.contact_ids[:4]] > 0
        toe_pos = data.body_pos_w[:, self.toe_ids]
        self.obstacles.record(forces, airborne, toe_pos[..., 2])
        if self.stair_contacts is not None:
            p = self.terrain_progress
            origin = self.scene.env_origins
            # 半径按机身和足端共同判断。机身登顶后，后足可能仍顶住最后一级。
            radius = (toe_pos[..., :2] - origin[:, None, :2]).abs().amax(dim=-1)
            straddling = (radius.amax(dim=1) >= p.inner) & (radius.amin(dim=1) <= p.outer)
            active = p.stairs_up & p.translating & (p.near_steps | straddling)
            # 使用实际出生点恢复本级随机生成的阶高，换地形后随 env_origins 自动刷新。
            rise = (-origin[:, 2] / p.riser_count).clamp_min(0)
            x, y = command[:, :2].unbind(dim=1)
            yaw = data.heading_w
            cos, sin = yaw.cos(), yaw.sin()
            direction = torch.stack((cos * x - sin * y, sin * x + cos * y), dim=1)
            direction = torch.nn.functional.normalize(direction, dim=1)
            self.stair_contacts.record(forces[:, :, :4], toe_pos[..., 2], data.body_lin_vel_w[:, self.toe_ids, :2],
                                       airborne, direction, active, rise)
        heights = self.scene.sensors["height_scanner"].data.ray_hits_w[..., 2]
        data = self.scene["robot"].data
        self.gait.record(forces[:, :, :4, 2], command, heights,
                         toe_velocity_xy=data.body_lin_vel_w[:, self.toe_ids, :2],
                         heading=data.heading_w if self.gait.heading_history is not None else None)

    def step(self, action):
        self.terminal = None
        obs, reward, terminated, truncated, extras = super().step(action)
        if self.reward_floor is not None:
            reward = floor_step_reward(reward, self.reward_floor)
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
        self.obstacles.reset(env_ids)
        if self.stair_contacts is not None:
            self.stair_contacts.reset(env_ids)
        self.gait.reset(env_ids)
        super()._reset_idx(env_ids)
        # Lab 在父类复位中切换地形行，必须等级别确定后才更新楼梯几何。
        self.terrain_progress.update_stairs(env_ids, self.scene.terrain.terrain_levels)

        # 手动 reset 在首次观测前不调用 command_manager.compute，站立指令需立即生效。
        if self.grid_command is None:
            velocity = self.command_manager.get_term("base_velocity")
            standing = velocity.is_standing_env[env_ids]
            command = velocity.command[env_ids].masked_fill(standing[:, None], 0.0)
            velocity.command[env_ids] = sample_forward(
                command, standing, self.terrain_progress.stairs[env_ids], self.cfg.settings["task"],
                flat=self.terrain_progress.flat[env_ids],
            )
        # Lab 随后会写入执行器延迟队列。零动作对应默认角，不能沿用上回合的目标。
        robot = self.scene["robot"]
        robot.set_joint_position_target(robot.data.default_joint_pos[env_ids], env_ids=env_ids)
