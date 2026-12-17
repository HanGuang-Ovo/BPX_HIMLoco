"""逐足支撑统计。只用于训练奖励和日志，不写入策略观测。"""
import torch

from ..runtime.joints import LEGS
from .himloco_rewards import tracker_params, contact_balance, long_air_time, stand_contact


class GaitTracker:
    def __init__(self, num_envs, device, settings):
        cfg = tracker_params(settings)
        control = settings["control"]
        self.dt = control["dt"]
        self.substeps = control["decimation"]
        self.force = cfg["support_force_n"]
        self.air_limit = cfg["max_air_time_s"]
        self.relief = cfg["balance_relief_m"]
        # dt 是单个物理子步的秒数。承重每个策略步写一次，窗口长度取最接近的整数步。
        # 默认 1 s / (0.005 s × 4) = 50 个策略步，允许窗口内不同的脚轮流承重。
        self.window = round(cfg["balance_window_s"] / (self.dt * self.substeps))
        # history[时间槽, 环境, 足] 为该策略步的竖直支撑冲量（N·s），足序为左前、右前、左后、右后。
        # 所有环境同步写同一时间槽。各环境可在不同步复位，age 单独记录本回合已写入的步数。
        self.index = 0
        self.history = torch.zeros(self.window, num_envs, len(LEGS), device=device)
        self.age = torch.zeros(num_envs, dtype=torch.long, device=device)
        # unloaded 存每足连续无支撑的物理子步数，保留小于一个策略步的时间分辨率。
        self.unloaded = torch.zeros(num_envs, len(LEGS), dtype=torch.long, device=device)
        self.offset = torch.arange(self.substeps, device=device).view(1, -1, 1)
        # 以下两个累加器只供本轮日志使用，与跨轮的计时和承重窗口分开维护。
        self.impulse = torch.zeros(len(LEGS), device=device)
        self.counts = torch.zeros(4, device=device)
        self.minimums = torch.zeros(4, device=device)
        # 最新接触力与本步末的足速配对。训练日志即使关闭滑移惩罚也保留基线。
        self.slide_totals = torch.zeros(2, device=device)
        self.heading_history = None
        if cfg["weights"]["yaw_drift"]:
            self.heading_history = torch.zeros(self.window, num_envs, device=device)

    def reset(self, ids):
        # 只清除结束回合的环境。共享写指针继续前进，已计入本轮日志的样本也保留。
        self.history[:, ids] = 0
        self.age[ids] = 0
        self.unloaded[ids] = 0

    def record(self, vertical_force, command, terrain_heights, *, toe_velocity_xy=None, heading=None):
        """每个策略步调用一次。力的维度为 [环境, 由新到旧的物理子步, 四足]。"""
        # command 为 [vx, vy, wz]。原地旋转也需要换脚，所以这里保留偏航分量。
        # 支撑只看世界系向上的力（N）。传感器检测到侧向接触时，足端仍有可能不承重。
        moving = command.norm(dim=1) >= 0.1
        supporting = vertical_force > self.force
        if toe_velocity_xy is not None:
            # 不能把早先子步的触地与当前已离地的摆动速度相乘。
            supported = supporting[:, 0]
            self.slide_speed_sq = toe_velocity_xy.square().sum(dim=2).masked_fill(~supported, 0.)
            self.slide_totals += torch.stack((self.slide_speed_sq.sum(), supported.sum()))
        if self.heading_history is not None:
            # index 即将覆盖整窗以前的数据。age 在环境单独复位时清零，屏蔽旧回合。
            previous = self.heading_history[self.index]
            self.heading_delta = (heading - previous).masked_fill(self.age < self.window, 0.)
            previous.copy_(heading)
        # 最新子步的下标是 0，所以最小的有效下标就是最近一次支撑后经过的子步数。
        # 例如 [假, 假, 真, 假] 得到 2，前一步的计时已被本步支撑打断。
        # 若整步都没有支撑，last 等于哨兵值 substeps，需要在旧计时上追加整步。
        last = torch.where(supporting, self.offset, self.substeps).amin(dim=1)
        missing = last == self.substeps
        self.unloaded.copy_(torch.where(missing, self.unloaded + self.substeps, last))
        air = self.unloaded * self.dt
        self.long_air_time = long_air_time(air, moving, max_air_time_s=self.air_limit)
        self.stand_contact = stand_contact(missing, moving)

        # 累计竖直冲量，跨训练轮保留完整窗口。复位后先填满窗口再计算失衡。
        impulse = vertical_force.masked_fill(~supporting, 0).sum(dim=1) * self.dt
        # 写满后循环覆盖最早的时间槽。每步都记录载荷，只有当前指令为运动时才计入均衡代价。
        self.history[self.index].copy_(impulse)
        self.index = (self.index + 1) % self.window
        self.age += 1
        # 先逐环境统计，再汇总日志。不同环境悬空的腿不同，直接平均四足载荷会掩盖缺足。
        load = self.history.sum(dim=0)
        total = load.sum(dim=1, keepdim=True)
        self.valid = (self.age >= self.window) & (total[:, 0] > 0)
        self.share = load / total.clamp_min(1e-8)
        self.min_share = self.share.amin(dim=1)
        self.rough = terrain_heights.amax(dim=1) - terrain_heights.amin(dim=1) > self.relief
        self.contact_balance = contact_balance(self, moving)
        walking, standing = self.valid & moving, self.valid & ~moving
        self.minimums += torch.stack(((self.min_share * walking).sum(), walking.sum(),
                                      (self.min_share * standing).sum(), standing.sum()))

        # 日志按环境和策略步计数。即使同一环境有两足超时，该步也只算一次异常。
        # counts 依次记录运动总步数、运动超时步数、站立总步数、站立缺足步数。
        self.impulse += (impulse * moving[:, None]).sum(dim=0)
        self.counts += torch.stack((
            moving.sum(), (moving & (air > self.air_limit).any(dim=1)).sum(),
            (~moving).sum(), (~moving & missing.any(dim=1)).sum(),
        ))

    def take_metrics(self):
        """按环境策略步统计异常比例。仅清空日志累加量，保留进行中的步态。"""
        moving, long_air, idle, missing = self.counts.tolist()
        load = self.impulse.tolist()
        self.counts.zero_()
        self.impulse.zero_()
        metrics = {}
        speed_sq, contacts = self.slide_totals.tolist()
        self.slide_totals.zero_()
        if contacts:
            metrics["support_slide_rms_m_s"] = (speed_sq / contacts) ** 0.5
        walk_min, walk_count, stand_min, stand_count = self.minimums.tolist()
        self.minimums.zero_()
        if walk_count:
            metrics["moving_min_load_share"] = walk_min / walk_count
        if stand_count:
            metrics["stand_min_load_share"] = stand_min / stand_count
        # 没有对应样本时省略指标，以区别于“有样本且异常率为 0”。
        if moving:
            metrics["moving_long_air_rate"] = long_air / moving
        if idle:
            metrics["stand_missing_rate"] = missing / idle
        total = sum(load)
        # 承重份额先汇总所有运动环境的冲量再求比例。不同环境可能悬空不同的腿，
        # 即使四项平均接近 25%，也应结合 moving_long_air_rate 判断是否持续缺足。
        if total:
            metrics.update({f"moving_{leg}_load_share": value / total for leg, value in zip(LEGS, load)})
        return metrics
