"""训练专用接触统计。每个策略步采样一次，奖励与日志共用同一批事件。"""
import math

import torch

from .himloco_rewards import tracker_params, calf_collision, feet_stumble
from .himloco_rewards import clearance_cost as clearance_cost  # 保留旧脚本的导入路径


class StairContacts:
    """逐足记录踏面支撑和顶阶时长。立面接触会中断传感器滞空，不能直接当作落脚。"""

    def __init__(self, num_envs, device, settings):
        cfg = tracker_params(settings)
        self.dt = settings["control"]["dt"]
        self.force = cfg["collision_force_n"]
        self.support = cfg["support_force_n"]
        self.speed = cfg["blocked_speed_m_s"]
        self.hold = math.ceil(cfg["landing_hold_s"] / self.dt)
        self.offset = torch.arange(settings["control"]["decimation"], device=device).view(1, -1, 1)
        self.support_steps = torch.zeros(num_envs, 4, dtype=torch.long, device=device)
        self.blocked_steps = torch.zeros_like(self.support_steps)
        self.ground = torch.zeros_like(self.support_steps, dtype=torch.float)
        self.highest = torch.full_like(self.ground, -torch.inf)
        self.peak = torch.zeros_like(self.ground)
        self.swung = torch.zeros_like(self.ground, dtype=torch.bool)
        self.stair_swing = torch.zeros_like(self.swung)

    def reset(self, ids):
        for buf in (self.support_steps, self.blocked_steps, self.ground, self.peak, self.swung, self.stair_swing):
            buf[ids] = 0
        self.highest[ids] = -torch.inf

    def _duration(self, mask, previous):
        # 接触历史由新到旧。第一个不满足条件的子步会截断计时，整步连续才能跨步累计。
        n = mask.shape[1]
        latest = torch.where(mask, n, self.offset).amin(dim=1)
        return torch.where(latest == n, previous + n, latest)

    def record(self, forces, toe_z, toe_vxy, airborne, direction, active, rise):
        """力为 [环境, 子步, 足, xyz]。速度和单位指令方向均在世界系，计时按物理子步。"""
        self.rise = rise
        horizontal = forces[..., :2]
        vertical = forces[..., 2]
        against = -(horizontal * direction[:, None, None, :]).sum(dim=-1)
        stalled = (toe_vxy * direction[:, None, :]).sum(dim=-1).abs() < self.speed
        wall = (against > self.force) & (against > vertical.abs())
        self.blocked_steps = self._duration(wall & stalled[:, None, :] & active[:, None, None], self.blocked_steps)
        self.blocked_s = self.blocked_steps * self.dt

        # 水平反力占主导的撞阶不更新支撑面。出生后第一次站稳只建立基准，不算跨阶。
        support = (vertical > self.support) & (vertical > horizontal.norm(dim=-1))
        self.support_steps = self._duration(support, self.support_steps)
        stable = self.support_steps >= self.hold
        ready = self.highest.isfinite()
        self.swung |= airborne & ready
        # 最后一只后足越过外沿后，确认稳定支撑还需若干子步，此时 active 可能已经关闭。
        # 逐足保留本次摆动经过楼梯的记录，落稳即清除，避免在顶层平地反复计分。
        self.stair_swing |= self.swung & active[:, None]
        self.peak = torch.maximum(self.peak, toe_z - self.ground)
        self.lift = self.peak
        self.landed = stable & self.stair_swing
        # 半级高度用于容忍足端姿态和接触形变。历史最高支撑高度跨步保留，回落后不能刷分。
        self.new_tread = self.landed & (toe_z - self.highest > rise[:, None] * 0.5)
        self.highest = torch.where(stable, torch.maximum(self.highest, toe_z), self.highest)
        self.ground = torch.where(stable, toe_z, self.ground)
        self.peak = self.peak.masked_fill(stable, 0.0)
        self.swung &= ~stable
        self.stair_swing &= ~stable


class ObstacleTracker:
    def __init__(self, num_envs, device, settings):
        cfg = tracker_params(settings)
        self.force = cfg["collision_force_n"]
        self.ratio = cfg["stumble_ratio"]
        control = settings["control"]
        self.gap = int(0.05 / control["dt"] + 1e-6)
        # 接触历史索引 0 为最新子步。offset 将索引换算为从 1 开始的正序时间，
        # 例如 4 个子步对应 [4, 3, 2, 1]，便于分别求最早和最晚的碰撞时刻。
        self.offset = torch.arange(control["decimation"], 0, -1, device=device).view(1, -1, 1)
        # 每个足端和每条小腿独立记录上次撞击。初值 −gap 允许复位后第一次撞击立即计数。
        self.last = torch.full((num_envs, 8), -self.gap, device=device, dtype=torch.long)
        self.ground = torch.zeros(num_envs, 4, device=device)
        self.peak = torch.zeros_like(self.ground)
        self.ready = torch.zeros_like(self.ground, dtype=torch.bool)
        self.swinging = torch.zeros_like(self.ready)
        self.totals = torch.zeros(4, device=device)
        self.samples = 0

    def reset(self, ids):
        self.last[ids] = -self.gap
        self.ready[ids] = False
        self.swinging[ids] = False
        self.peak[ids] = 0

    def record(self, forces, swinging, toe_z):
        """forces 为 [环境, 子步, 四足端再四小腿, xyz]，力的分量必须来自同一子步。"""
        stumble = feet_stumble(forces[:, :, :4], collision_force_n=self.force, stumble_ratio=self.ratio)
        calf = calf_collision(forces[:, :, 4:], self.force)
        hits = torch.cat((stumble, calf), dim=-1)
        # 每个部位在本策略步最多扣一次。连续接触延长冷却，跨采样轮保留状态。
        steps = hits.shape[1]
        # 无碰撞时 first = steps + 1、last = 0。用最早撞击判断是否已过 50 ms 间隔，
        # 再用最晚撞击更新计时，避免持续接触被误拆成多个事件。
        first = torch.where(hits, self.offset, steps + 1).amin(dim=1)
        last = torch.where(hits, self.offset, 0).amax(dim=1)
        new = (last > 0) & (first - self.last > self.gap)
        # 把相对时间平移到下一策略步的起点。早于合并间隔的历史都可用 −gap 代表。
        self.last = (torch.where(last > 0, last, self.last) - steps).clamp_min(-self.gap)
        self.feet_stumble = new[:, :4].float().sum(dim=1)
        self.calf_collision = new[:, 4:].float().sum(dim=1)

        # 记录完整摆动中足端相对离地前一帧的最大竖直位移，忽略出生后的首次落地。
        landed = self.ready & self.swinging & ~swinging
        self.totals += torch.stack((self.feet_stumble.sum(), self.calf_collision.sum(),
                                    (self.peak * landed).sum(), landed.sum()))
        self.samples += forces.shape[0]
        # ground 保存最近支撑时的足端世界系 z。落脚时先结算上一段峰值，再更新基准并清零。
        # 该位移用于日志，跨台阶时会包含踏面高差，不能直接视为足底到地面的净空。
        self.ground = torch.where(swinging, self.ground, toe_z)
        self.peak = torch.maximum(self.peak, toe_z - self.ground) * swinging
        self.ready |= ~swinging
        self.swinging.copy_(swinging)

    def take_metrics(self):
        toes, calves, lift, count = self.totals.tolist()
        metrics = {"feet_stumble": int(toes), "calf_collision": int(calves), "swing_count": int(count)}
        if self.samples:
            # 分母为本轮累计的环境策略步数。一个环境同一步可有多个部位碰撞。
            metrics.update(feet_stumble_per_1k=1000 * toes / self.samples,
                           calf_collision_per_1k=1000 * calves / self.samples)
        if count:
            metrics["swing_peak_lift_m"] = lift / count
        self.samples = 0
        self.totals.zero_()
        return metrics
