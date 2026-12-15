"""地形课程的回合统计。仅依赖张量和地形配置，便于脱离仿真器验证。"""
from bisect import bisect_right
from itertools import accumulate

import torch


def _platform_half_widths(terrain):
    """按 Isaac Lab 2.2.1 TerrainGenerator 的课程列分配规则匹配出生平台。"""
    generator = terrain.cfg.terrain_generator
    types = list(generator.sub_terrains.values())
    cumulative = list(accumulate(t.proportion for t in types))
    widths = []
    for column in range(generator.num_cols):
        index = bisect_right(cumulative, (column / generator.num_cols + 0.001) * cumulative[-1])
        widths.append(getattr(types[index], "platform_width", 0.0) / 2)
    return torch.tensor(widths, device=terrain.terrain_types.device)[terrain.terrain_types]


class TerrainProgress:
    def __init__(self, terrain, step_dt):
        self.step_dt = step_dt
        self.tile_size = terrain.cfg.terrain_generator.size[0]
        self.platform = _platform_half_widths(terrain)
        self.target = torch.zeros_like(self.platform)
        self.along = torch.zeros_like(self.platform)
        self.xy_error = torch.zeros_like(self.platform)
        self.yaw_error = torch.zeros_like(self.platform)
        self.extent = torch.zeros_like(self.platform)
        self._totals = self.platform.new_zeros(6)

    def record(self, command, linear_xy, yaw_rate, offset_xy, min_speed):
        """每个策略步只调用一次。用当前机体系消除转弯影响，逆行扣减，超速不多记。"""
        xy = command[:, :2]
        speed = xy.norm(dim=1)
        moving = speed > min_speed
        projected = (linear_xy * xy).sum(dim=1) / speed.clamp_min(1e-8)
        self.target += torch.where(moving, speed, 0.0)
        self.along += torch.where(moving, torch.minimum(projected, speed), 0.0)
        self.xy_error += (linear_xy - xy).norm(dim=1)
        self.yaw_error += (yaw_rate - command[:, 2]).abs()
        # 出生平台是正方形。保留整个回合的最大偏移，转弯返回中心仍算走出过平台。
        torch.maximum(self.extent, offset_xy.abs().amax(dim=1), out=self.extent)

    def finish(self, ids, steps, terminated, time_outs, promotion_ratio, demotion_ratio,
               max_xy_error, max_yaw_error):
        """仅结算结束的环境。首次、手动复位和无平移的回合不改变等级。"""
        target = self.target[ids] * self.step_dt
        distance = self.along[ids] * self.step_dt
        eligible = (steps > 0) & (target > 0) & (terminated | time_outs)
        down = eligible & (terminated | (distance < target * demotion_ratio))
        tracked = (self.xy_error[ids] <= steps * max_xy_error) & (self.yaw_error[ids] <= steps * max_yaw_error)
        passed = eligible & ~down & time_outs & tracked & (distance > self.tile_size * promotion_ratio)
        left_platform = self.extent[ids] > self.platform[ids]
        up = passed & left_platform

        # 跨策略步按回合数加权。统计升降级请求，0 级截断和顶级重抽由 Lab 处理。
        self._totals += torch.stack((eligible.sum(), up.sum(), down.sum(), (distance * eligible).sum(),
                                     (target * eligible).sum(), (passed & ~left_platform).sum()))
        for buffer in (self.target, self.along, self.xy_error, self.yaw_error, self.extent):
            buffer[ids] = 0
        return up, down

    def take_metrics(self):
        """只清零本轮日志。跨训练轮次的未结束回合继续累计。"""
        count, up, down, distance, target, platform = self._totals.tolist()
        self._totals.zero_()
        metrics = {"terrain_eligible": int(count)}
        if count:
            metrics.update(terrain_up_rate=up / count, terrain_down_rate=down / count,
                           terrain_progress_m=distance / count, terrain_target_m=target / count,
                           terrain_platform_hold_rate=platform / count)
        return metrics
