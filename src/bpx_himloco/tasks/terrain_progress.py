"""地形课程的回合统计。仅依赖张量和地形配置，便于脱离仿真器验证。"""
from bisect import bisect_right
from itertools import accumulate

import torch


def stair_widths(terrain):
    """每行使用固定踏面，行内的随机难度只影响阶高。首尾深度相同即为旧版固定楼梯。"""
    levels = terrain["levels"]
    start, end = terrain["stair_start_width"], terrain["stair_width"]
    if start == end or levels == 1:
        return (end,) * levels
    stages = min(4, levels)
    # 10 级对应 0–2、3–4、5–7、8–9。消除插值尾差，避免整阶取整时多出或少掉一级。
    return tuple(round(start + (end - start) * (row * stages // levels) / (stages - 1), 9)
                 for row in range(levels))


def _column_types(proportions, columns, device):
    """与 Isaac Lab 2.2.1 的课程列分配保持一致。"""
    cumulative = list(accumulate(proportions))
    kinds = [bisect_right(cumulative, (i / columns + 0.001) * cumulative[-1]) for i in range(columns)]
    return torch.tensor(kinds, device=device)


def remap_levels(levels, old, new):
    """同规模续训时，只有地形类型改变的环境才从零级重新开始。"""
    def types(cfg):
        columns = cfg["columns"]
        ids = torch.arange(len(levels), device=levels.device)
        col = torch.div(ids, len(levels) / columns, rounding_mode="floor").long()
        return _column_types(cfg["proportions"], columns, levels.device)[col]

    changed = types(old) != types(new)
    return levels.masked_fill(changed, 0), int(changed.sum())


def sample_forward(command, standing, stairs, task, *, flat=None):
    """只在复位时替换部分非站立指令。保留原有三轴范围和站立抽签结果。"""
    if flat is None:
        flat = torch.zeros_like(stairs)
    groups = (("stair", stairs), ("flat", flat), ("slow", ~(stairs | flat)))
    if not any(task[f"{group}_forward_probability"] for group, _ in groups):
        return command
    if any(not task[key][0] <= 0 <= task[key][1] for key in ("vy", "wz")):
        return command
    draw, speed = torch.rand(2, len(command), device=command.device)
    for group, mask in groups:
        if not task[f"{group}_forward_probability"]:
            continue
        low, high = task[f"{group}_forward_vx"]
        low, high = max(low, task["vx"][0]), min(high, task["vx"][1])
        if high < low:
            continue
        selected = mask & ~standing & (draw < task[f"{group}_forward_probability"])
        command[:, 0] = torch.where(selected, low + (high - low) * speed, command[:, 0])
        command[:, 1:].masked_fill_(selected[:, None], 0.0)
    return command


class TerrainProgress:
    def __init__(self, terrain, step_dt):
        self.step_dt = step_dt
        self.tile_size = terrain.cfg.terrain_generator.size[0]
        generator = terrain.cfg.terrain_generator
        types = generator.sub_terrains
        columns = terrain.terrain_types
        kinds = _column_types([t.proportion for t in types.values()], generator.num_cols, columns.device)
        self.kinds = kinds[columns]
        self.names = [{"pyramid_stairs": "stairs_down", "pyramid_stairs_inv": "stairs_up"}.get(k, k)
                      for k in types]
        self.type_counts = self.kinds.bincount(minlength=len(types)).tolist()
        self.flat = torch.zeros_like(columns, dtype=torch.bool)
        if "flat" in self.names:
            self.flat = self.kinds == self.names.index("flat")
        widths = [getattr(t, "platform_width", 0.0) / 2 for t in types.values()]
        self.platform = torch.tensor(widths, device=columns.device)[self.kinds]
        # 正金字塔从顶部向外走是下楼，倒金字塔从底部向外走是上楼。
        # 按当前生成器的列分配确定方向。旧断点的地形比例可能不同。
        self.stairs_up = torch.zeros_like(columns, dtype=torch.bool)
        self.stairs_down = torch.zeros_like(self.stairs_up)
        self.inner = torch.zeros_like(self.platform)
        self.outer = torch.zeros_like(self.platform)
        self.riser_count = torch.ones_like(self.platform)
        self._stair_geometry = []
        for i, t in enumerate(types.values()):
            if self.names[i] not in ("stairs_up", "stairs_down"):
                continue
            mask = self.kinds == i
            if self.names[i] == "stairs_up":
                self.stairs_up = mask
            else:
                self.stairs_down = mask
            # 与 Isaac Lab 的整阶取整一致。地块外圈为平面，不能把整个 8 m 都算作楼梯。
            outer = self.tile_size / 2 - t.border_width
            self.outer[mask] = outer
            depths = getattr(t, "widths_by_level", ()) or (t.step_width,)
            steps = [int((outer - t.platform_width / 2) // depth) + 1 for depth in depths]
            # 倒金字塔还有从最外一级到边框的高度差，出生点 z = −(steps + 1) × 单级高度。
            geometry = self.platform.new_tensor([(outer - n * depth, n + 1) for n, depth in zip(steps, depths)])
            self.inner[mask], self.riser_count[mask] = geometry[0]
            if len(depths) > 1 and depths[0] != depths[-1]:
                self._stair_geometry.append((mask, geometry))
        self.stairs = self.stairs_up | self.stairs_down
        if self._stair_geometry:
            self.update_stairs(slice(None), terrain.terrain_levels)
        self._stair_totals = self.platform.new_zeros(2, 2)
        self.target = torch.zeros_like(self.platform)
        self.along = torch.zeros_like(self.platform)
        self.xy_error = torch.zeros_like(self.platform)
        self.yaw_error = torch.zeros_like(self.platform)
        self.extent = torch.zeros_like(self.platform)
        self._totals = self.platform.new_zeros(6)

    def update_stairs(self, ids, levels):
        """在升降级或断点恢复后同步实际踏面，避免用旧级别的内沿和阶数计算辅助奖励。"""
        for mask, geometry in self._stair_geometry:
            inner, count = geometry[levels[ids]].unbind(dim=1)
            self.inner[ids] = torch.where(mask[ids], inner, self.inner[ids])
            self.riser_count[ids] = torch.where(mask[ids], count, self.riser_count[ids])

    def level_metrics(self, levels):
        """按实际分配的地形统计，跳过没有环境的类型。"""
        sums = self.kinds.new_zeros(len(self.names)).scatter_add_(0, self.kinds, levels.long())
        return {f"{name}_level": total / n
                for name, total, n in zip(self.names, sums.tolist(), self.type_counts) if n}

    def record(self, command, linear_xy, yaw_rate, offset_xy, min_speed):
        """每个策略步只调用一次。用当前机体系消除转弯影响，逆行扣减，超速不多记。"""
        xy = command[:, :2]
        speed = xy.norm(dim=1)
        moving = speed > min_speed
        projected = (linear_xy * xy).sum(dim=1) / speed.clamp_min(1e-8)
        self.translating = moving
        target_speed = torch.where(moving, speed, 0.0)
        along_speed = torch.where(moving, torch.minimum(projected, speed), 0.0)
        self.target += target_speed
        self.along += along_speed
        self.target_step = target_speed * self.step_dt
        self.along_step = along_speed * self.step_dt
        self.xy_error += (linear_xy - xy).norm(dim=1)
        self.yaw_error += (yaw_rate - command[:, 2]).abs()
        # 出生平台是正方形。保留整个回合的最大偏移，转弯返回中心仍算走出过平台。
        radius = offset_xy.abs().amax(dim=1)
        self.near_steps = self.stairs & (radius >= self.inner - 0.3) & (radius <= self.outer)
        # 先与上一步的历史最大值比较，再更新。非楼梯列的两条边界都为零。
        start = torch.maximum(self.inner, self.extent)
        self.new_stair_distance = (torch.minimum(radius, self.outer) - start).clamp_min(0)
        torch.maximum(self.extent, radius, out=self.extent)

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
        # 以有平移目标的已结束回合为分母。到达最后一级外沿且坚持到超时才算通过，
        # 不将离开出生平台、绕圈累计里程或到达后摔倒算作成功。
        crossed = (self.extent[ids] >= self.outer[ids]) & time_outs & ~terminated
        for i, stairs in enumerate((self.stairs_up, self.stairs_down)):
            attempts = eligible & stairs[ids]
            self._stair_totals[i] += torch.stack((attempts.sum(), (attempts & crossed).sum()))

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
        for name, (attempts, crossed) in zip(("stairs_up", "stairs_down"), self._stair_totals.tolist()):
            if attempts:
                metrics[f"{name}_episodes"] = int(attempts)
                metrics[f"{name}_cross_rate"] = crossed / attempts
        self._stair_totals.zero_()
        if count:
            metrics.update(terrain_up_rate=up / count, terrain_down_rate=down / count,
                           terrain_progress_m=distance / count, terrain_target_m=target / count,
                           terrain_platform_hold_rate=platform / count)
        return metrics
