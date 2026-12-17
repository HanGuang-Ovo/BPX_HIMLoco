"""旧版 HIMLoco 奖励副本。用于历史断点和显式 --reward-stage 1/2/3。"""

# ── 奖励函数 ──────────────────────────────────────────────────────────
# 每一项直接修改 def 行里的 weight 和参数默认值，下面就是对应的计算公式。
# weight 由 Isaac Lab 读取并统一相乘。函数返回未加权的原始值，避免重复乘权重。
# 默认每个策略步 4 × 0.005 s，单步总分 = 0.02 × Σ(权重 × 原始值)。
# 权重为 0 时不注册该项。普通续训沿用断点的数值，--resume-rewards --reward-stage 1 应用这里的新值。
# 总分截断由 vec_env.py 在求和后执行，不影响分项奖励日志。
ONLY_POSITIVE_REWARDS = False


def _from_stage(stage, **overrides):
    """在函数旁标出对照实验的改动。只在创建配置时展开，不包装仿真热路径。"""
    def register(func):
        if not overrides.keys() <= func.__kwdefaults__.keys():
            raise ValueError(f"{func.__name__} 的阶段参数没有对应的函数默认值")
        func.reward_stage = (stage, overrides)
        return func
    return register


# 速度跟踪。误差等于核宽度时得分约为 0.368，核宽度越小，对相同偏差越敏感。
def linear(env, *, weight=1.0, linear_std=0.5, slow_linear_std=0.35, slow_max_speed=0.30):
    """机体系平面速度跟踪。vx、vy 和 linear_std 均使用 m/s。"""
    import torch

    command = env.command_manager.get_command("base_velocity")
    error = command[:, :2] - env.scene["robot"].data.root_lin_vel_b[:, :2]
    speed = command[:, :2].norm(dim=1)
    # 仅收紧低速平移，保持站立、原地转向和中高速行走的容差。0.15 m/s 指令下
    # 完全不动的得分从 0.914 降到 0.832。旧断点通过相同的两个核宽恢复原公式。
    slow = (speed >= 0.1) & (speed <= slow_max_speed)
    variance = torch.where(slow, slow_linear_std**2, linear_std**2)
    return (-error.square().sum(dim=1) / variance).exp()


@_from_stage(3, yaw_std=0.35)
def yaw(env, *, weight=0.5, yaw_std=0.5):
    """机体系绕 z 轴角速度跟踪，单位 rad/s。"""
    command = env.command_manager.get_command("base_velocity")
    error = command[:, 2] - env.scene["robot"].data.root_ang_vel_b[:, 2]
    return (-error.square() / yaw_std**2).exp()


# 机身稳定。vertical、wobble 约束速度，roll、pitch 分别约束姿态。
def vertical(env, *, weight=-2.0):
    """机体系 z 轴速度的平方，减少上下弹跳。"""
    return env.scene["robot"].data.root_lin_vel_b[:, 2].square()


def wobble(env, *, weight=-0.05):
    """横滚、俯仰角速度平方和，保留绕 z 轴转向的自由度。"""
    return env.scene["robot"].data.root_ang_vel_b[:, :2].square().sum(dim=1)


def tilt(env, *, weight=0.0):
    """保留旧断点的合并姿态项。新训练关闭，避免与 roll、pitch 重复计罚。"""
    return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=1)


def roll(env, *, weight=-5.0):
    """机体系重力侧向分量的平方，抑制持续侧倾。"""
    return env.scene["robot"].data.projected_gravity_b[:, 1].square()


def pitch(env, *, weight=-0.5):
    """机体系重力纵向分量的平方，允许上坡和跨阶时适度俯仰。"""
    return env.scene["robot"].data.projected_gravity_b[:, 0].square()



def feet_width(env, *, weight=-10.0, min_foot_width=0.28, hind_width_scale=1.0):
    """在水平面内沿机身左右轴量足距（m）。保留符号，交叉落脚时继续增大代价。"""
    import torch

    data = env.scene["robot"].data
    feet = data.body_pos_w[:, env.toe_ids, :2]  # FL、FR、HL、HR
    left_minus_right = feet[:, ::2] - feet[:, 1::2]
    heading = data.heading_w
    lateral = torch.stack((-heading.sin(), heading.cos()), dim=1)
    widths = (left_minus_right * lateral[:, None, :]).sum(dim=-1)
    front, hind = (min_foot_width - widths).clamp_min(0).square().unbind(dim=1)

    # 平整地面直行时全额约束。转向、侧移和复杂地形允许调整落脚，站立由 idle 处理。
    cmd = env.command_manager.get_command("base_velocity")
    moving = cmd.norm(dim=1) > env.cfg.settings["task"]["min_speed"]
    straight = (cmd[:, 1:] == 0).all(dim=1)
    relaxed = env.gait.rough | env.terrain_progress.stairs | ~straight
    return (front + hind_width_scale * hind) * moving * torch.where(relaxed, 0.25, 1.0)


# 关节负载。各项量纲和数值范围不同，比较影响时应查看加权后的贡献。
def effort(env, *, weight=-3.0e-5):
    """12 个关节实际施加的力矩平方和，单位 (N·m)²。"""
    # 即使关节接近静止，大力矩支撑也有代价。保留按地形主动转移重心的自由。
    # 例如平方和为 700 时，默认每个 20 ms 策略步扣 0.00028 分。
    return env.scene["robot"].data.applied_torque.square().sum(dim=1)


def acceleration(env, *, weight=-1.5e-7):
    """关节角加速度平方和，抑制瞬时冲击。"""
    return env.scene["robot"].data.joint_acc.square().sum(dim=1)


def power(env, *, weight=-5.0e-5):
    """对电机分别取绝对机械功率，避免制动关节与做功关节互相抵消。"""
    data = env.scene["robot"].data
    # 力矩 τ（N·m）乘以关节角速度 q̇（rad/s）得到机械功率（W）。
    # 先逐关节取绝对值再对 12 个关节求和。即使保持大力矩，静止关节在此项也贡献 0。
    return (data.applied_torque * data.joint_vel).abs().sum(1)


@_from_stage(3, weight=-0.10)
def feet_slide(env, *, weight=0.0):
    """只计当前受力足的世界系水平速度平方和，单位 (m/s)²。"""
    # 每步与诊断共用同一份结果。摆动足、只有侧向碰撞的足和垂直抬落均不计入。
    # 足端刚体速度是滑移的近似量，滚动接触和落脚冲击也可能产生非零读数。
    return env.gait.slide_speed_sq.sum(dim=1)


def yaw_drift(env, *, weight=-0.5):
    """可选直行漂移代价。比较承重窗口两端的航向，单位 rad²。"""
    import torch

    # 只在明确要求直行时启用。保留主动转弯、侧移和站立时的原奖励。
    # 用周期差处理跨越 ±π 的情况。新回合未填满窗口时跳过，不引入绝对朝向目标。
    cmd = env.command_manager.get_command("base_velocity")
    straight = (cmd[:, 0].abs() > env.cfg.settings["task"]["min_speed"]) & (cmd[:, 1:] == 0).all(dim=1)
    delta = env.gait.heading_delta
    return torch.atan2(delta.sin(), delta.cos()).square() * straight


def height(env, *, weight=-20.0, target_height=0.40, height_tolerance=0.015,
           min_height=0.36, low_height_scale=3.0, local_height=True,
           height_half_x=0.30, height_half_y=0.20, height_outlier_m=0.25):
    """按机身附近的踏面估计离地高度，允许正常起伏，过低时额外计罚。长度单位为 m。"""
    import torch

    scanner = env.scene.sensors["height_scanner"]
    hits = scanner.data.ray_hits_w[..., 2]
    base_z = env.scene["robot"].data.root_pos_w[:, 2]
    if not local_height:
        # 旧断点普通续训保持全扫描均值和原运算顺序，不叠加容差与低姿态惩罚。
        return (base_z - (target_height + hits.mean(dim=1))).square()

    # 扫描网格随航向旋转，直接用局部射线起点选区。网格固定，每个环境实例只建一次索引。
    # 当前 0.1 m 的间隔下保留 7 × 5 个点。完整扫描仍提供给 Critic 和地形统计。
    if getattr(env, "_height_window", None) != (height_half_x, height_half_y):
        xy = scanner.ray_starts[0, :, :2].abs()
        inside = (xy[:, 0] <= height_half_x + 1e-6) & (xy[:, 1] <= height_half_y + 1e-6)
        env._height_ids = inside.nonzero(as_tuple=True)[0]
        if not env._height_ids.numel():
            raise ValueError("机身高度参考区域内没有测高点")
        env._height_window = (height_half_x, height_half_y)
    local = hits.index_select(1, env._height_ids)
    # 用局部中位数剔除突变离群值，再对有效点求均值。整片漏测时跳过这一项，
    # 不能把世界系 0 m 当作地面，否则高台上的机器人会被错误地要求下蹲。
    finite = torch.isfinite(local)
    median = local.masked_fill(~finite, torch.nan).nanmedian(dim=1, keepdim=True).values
    valid = finite & ((local - median).abs() <= height_outlier_m)
    count = valid.sum(dim=1)
    ground = local.masked_fill(~valid, 0.0).sum(dim=1) / count.clamp_min(1)
    above_ground = base_z - ground
    # 目标区间内不扣分。低于 min_height 时额外叠加单侧平方项。
    outside = ((above_ground - target_height).abs() - height_tolerance).clamp_min(0)
    low = (min_height - above_ground).clamp_min(0)
    return torch.where(count > 0, outside.square() + low_height_scale * low.square(), 0.0)


def clearance(env, *, weight=-0.2, foot_height=-0.25, swing_clearance=True, stair_clearance_scale=1.0):
    """用相对机身的足尖高度，水平摆动越快，偏离目标高度的代价越大。"""
    import torch
    from isaaclab.utils.math import quat_apply_inverse

    data = env.scene["robot"].data
    ids = env.toe_ids
    # 每个环境只有一个机身姿态。将四元数扩展到四足，便于批量旋转 [环境, 4, 3] 向量。
    # 先在世界系中减去机身位置和线速度，消除整机平移带来的影响。
    orientation = data.root_quat_w[:, None, :].expand(-1, len(ids), -1)
    position = data.body_pos_w[:, ids] - data.root_pos_w[:, None, :]
    velocity = data.body_lin_vel_w[:, ids] - data.root_lin_vel_w[:, None, :]
    # 旋转机身上的相对速度还包含 ω × r 项，转换到旋转坐标系前先扣除。
    velocity -= torch.cross(data.root_ang_vel_w[:, None, :].expand_as(position), position, dim=-1)
    # 逆旋转后取机体系 z 坐标（m）与 xy 速度模长（m/s），每项形状都是 [环境, 4]。
    # 例：目标为 −0.25 m，实际为 −0.32 m，摆动足还差 0.07 m。地面高度不参与此差值。
    toe_height = quat_apply_inverse(orientation, position)[..., 2]
    speed = quat_apply_inverse(orientation, velocity)[..., :2].norm(dim=-1)
    # 传入摆动掩码时只惩罚抬脚不足。传 None 时保留旧检查点对全部足端计算双侧误差的行为。
    cost = clearance_cost(toe_height, speed, foot_height, env.obstacles.swinging if swing_clearance else None)
    if swing_clearance and stair_clearance_scale != 1.0:
        # 上楼第一阶前半个机身长度就开始鼓励抬脚。只放大已有的摆动不足代价，
        # 不奖励悬脚或原地踏步。下楼要向下探脚，保留原系数。
        progress = env.terrain_progress
        climbing = progress.near_steps & progress.stairs_up & progress.translating
        cost = cost * torch.where(climbing, stair_clearance_scale, 1.0)
    return cost


# 以下四项仅供楼梯消融，默认不依赖阶高、跨阶位置和落脚事件计算奖励。
# 关闭后保留通用碰撞与支撑统计，楼梯通过率仍可用于评估。
def stair_progress(env, *, weight=0.0, descent_speed_limit=0.6):
    """只为沿指令穿过台阶的新行程加分。下楼时限制快速下坠所能获得的奖励。"""
    import torch

    p = env.terrain_progress
    # 正方形楼梯从中心平台向四边展开，用到中心的最大轴向距离表示跨阶进度。
    # 只计算本步首次走过的台阶段。来回蹭同一阶、绕圈或走到相邻地块都不能重复获奖。
    # 再取指令方向上的实际位移与目标位移的较小值，避免横漂、逆行、超速刷分。
    distance = torch.minimum(p.new_stair_distance, p.along_step.clamp_min(0))
    fraction = distance / p.target_step.clamp_min(1e-8)
    # 世界系竖直速度单位 m/s。正常下台阶不折扣，超过门限后线性衰减到两倍门限。
    # 只减去进度奖励，避免和原有 vertical、tilt 惩罚重复扣分。
    descent = -env.scene["robot"].data.root_lin_vel_w[:, 2]
    scale = (2.0 - descent / descent_speed_limit).clamp(0, 1)
    return fraction * torch.where(p.stairs_down, scale, 1.0)


def stair_lift(env, *, weight=0.0, lift_margin_m=0.025):
    """上楼摆动结束时，按相对起脚踏面的真实抬升量计算不足比例。"""
    s = env.stair_contacts
    # 例如 9 cm 的台阶要求至少抬升 11.5 cm。世界系足端连杆位移不随躯干下蹲而虚增。
    # 仅对完成的摆动结算一次。超过目标不再加分，避免诱导踢腿。
    target = s.rise[:, None] + lift_margin_m
    shortfall = (1.0 - s.lift / target).clamp(0, 1)
    return (shortfall.square() * s.landed).sum(dim=1)


def foot_blocked(env, *, weight=0.0, blocked_grace_s=0.10, blocked_speed_m_s=0.10):
    """上楼时，足端沿指令方向几乎不动且持续承受反向立面力才扣分。"""
    # 速度门限由 StairContacts 在采样时使用。力门限与 feet_stumble 共用。
    # 允许短暂触碰，持续顶阶超过 0.10 s 开始扣分，0.20 s 后每只脚封顶为 1。
    duration = env.stair_contacts.blocked_s
    return ((duration - blocked_grace_s) / blocked_grace_s).clamp(0, 1).sum(dim=1)


def stair_landing(env, *, weight=0.0, hind_landing_scale=1.25, landing_hold_s=0.04):
    """只奖励跨到更高踏面并建立稳定支撑的首次落脚，左右后足适当加权。"""
    # 接触跟踪器在 landing_hold_s 后确认落脚。同一足落回原踏面不重复获奖。
    new = env.stair_contacts.new_tread.float()
    return new[:, :2].sum(dim=1) + hind_landing_scale * new[:, 2:].sum(dim=1)


def clearance_cost(height, speed, target, swinging=None):
    """旧断点对全部腿计算双侧偏差，新训练只约束摆动中低于目标的足端。"""
    # height 和 speed 的形状均为 [环境, 四足]。高度沿机身 z 轴向上为正，
    # 因此 target − height > 0 表示抬得不够高。swinging 由接触传感器的滞空状态给出。
    error = target - height
    if swinging is not None:
        error = error.clamp_min(0) * swinging
    # 使用机体系相对水平速度加权。足端水平速度为 0 时，即使高度有偏差也不计罚。
    return (error.square() * speed).sum(dim=1)


def action_rate(env, *, weight=-0.02):
    """策略动作的一阶差分平方和，抑制相邻动作跳变。"""
    manager = env.action_manager
    return (manager.action - manager.prev_action).square().sum(dim=1)


def smoothness(env, older, *, weight=-0.01):
    """二阶差分平方和。older 是 mdp/rewards.py 为每个环境单独保存的前两步动作。"""
    manager = env.action_manager
    # 增量相等时 action_rate 仍有代价，smoothness 为 0。这里使用原始动作，
    # 未乘关节角缩放系数，也未除以步长平方。
    diff = manager.action - 2 * manager.prev_action + older
    return diff.square().sum(dim=1)


def limits(env, *, weight=0.0):
    """累加关节超出软限位的角度（rad），范围内的关节贡献 0。"""
    robot = env.scene["robot"].data
    lower, upper = robot.soft_joint_pos_limits.unbind(dim=-1)
    return ((lower - robot.joint_pos).clamp_min(0) + (robot.joint_pos - upper).clamp_min(0)).sum(dim=1)


def idle(env, *, weight=-0.3):
    """零指令时鼓励回到名义站姿。"""
    robot = env.scene["robot"].data
    # 包含很小的非零指令。对 12 个实际关节角与默认角的差值平方求和（rad²）。
    # 关节靠近默认角时仍可能有足端悬空，因此另用 stand_contact 检查支撑。
    standing = env.command_manager.get_command("base_velocity").norm(dim=1) < 0.1
    return (robot.joint_pos - robot.default_joint_pos).square().sum(1) * standing


def air_time(env, *, weight=0.3, air_time_s=0.3):
    """在落脚时结算滞空时间，避免每一帧都奖励抬脚不落地。站立时关闭。"""
    sensor = env.scene.sensors["contact_forces"]
    toes = env.contact_ids[:4]  # 按腿名匹配的四个足端，不含小腿
    # touch 选出当前仍接触、且这次接触开始于最近一个策略步内的足端。
    # last_air_time 保存刚结束的滞空时长（s）。持续支撑时即使该数值还在，touch 也已为假。
    touch = sensor.compute_first_contact(env.step_dt)[:, toes]
    air = sensor.data.last_air_time[:, toes]
    # 指令是 [vx, vy, wz]，含原地转向。按指令门控，实际速度低的起步阶段也可以获得奖励。
    # 注意边界：此项用 > 0.1，idle 用 < 0.1，gait.py 将恰好 0.1 归入运动。
    moving = env.command_manager.get_command("base_velocity").norm(dim=1) > 0.1
    # 每只新落地的脚独立结算。默认滞空 0.4 s 对应 +0.1，0.2 s 对应 −0.1（均未加权）。
    # air_time_s 是落脚得分的零点。持续无支撑的计时门限由 max_air_time_s 单独控制。
    return ((air - air_time_s) * touch).sum(dim=1) * moving


# 碰撞与步态。BPXEnv.record_contacts 在奖励结算前调用两个 Tracker，一次更新全部子步。
# 两个碰撞函数分别产生 [环境, 子步, 四腿] 的命中掩码，ObstacleTracker 逐部位合并
# 50 ms 内的重复撞击并统计次数。即便权重设为 0，仍保留碰撞和步态日志。
def feet_stumble(toes, *, weight=-0.5, collision_force_n=10.0, stumble_ratio=3.0):
    """足端疑似撞击立面。collision_force_n 是足端和小腿共用的绝对力门限（N）。"""
    # 正常承重也会有很大的竖直力，要求同一子步的水平合力还超过竖直力绝对值的指定倍数。
    horizontal = toes[..., :2].norm(dim=-1)
    return (horizontal > collision_force_n) & (horizontal > stumble_ratio * toes[..., 2].abs())


def calf_collision(calves, collision_force_n, *, weight=-0.2):
    """小腿碰撞检查三维合力模长，不限制撞击方向。门限与 feet_stumble 共用。"""
    return calves.norm(dim=-1) > collision_force_n


def long_air_time(air, moving, *, weight=-0.5, max_air_time_s=0.45):
    """运动时逐足惩罚连续无支撑，单位 s。无需等到落脚才扣分。"""
    # air 为 [环境, 四足]。超过门限后线性增加，达到两倍门限时每足代价封顶为 1。
    # 默认无载 0.675 s 时单足代价为 0.5。多只脚超时会累加。
    excess = ((air - max_air_time_s) / max_air_time_s).clamp(0, 1)
    return excess.sum(dim=1) * moving


def contact_balance(gait, moving, *, weight=-0.1, balance_window_s=1.0, balance_relief_m=0.05):
    """运动时比较各足滚动承重份额。GaitTracker 初始化时用 balance_window_s 分配历史窗口。"""
    import torch

    # 设各足份额为 p_i，变异系数平方为 mean((4p_i − 1)²)。
    # 四足均分得 0，三足均分且一足无载得 1/3，单足承受全部冲量得 3。
    # 只要窗口内总冲量均衡，两组对角腿轮流支撑也可得 0。
    imbalance = (gait.share * gait.share.shape[1] - 1).square().mean(dim=1)
    # 扫描点最大高差超过门限（m）时允许重心转移，持续无载仍照常计罚。
    return imbalance * moving * gait.valid * torch.where(gait.rough, 0.25, 1.0)


def light_support(env, *, weight=-0.2, min_load_share=0.18, rough_min_load_share=0.12):
    """对窗口内承重最少的脚补充约束，站立和运动均生效。份额按支撑冲量计算。"""
    import torch

    gait = env.gait
    # 楼梯、坡道等地形允许更大的重心转移，但持续轻载不再跟随均衡项打四分之一折。
    # 默认平地最轻足占 9% 时原始代价为 0.25。达到下限就不再扣分，零载时封顶为 1。
    floor = torch.where(gait.rough, rough_min_load_share, min_load_share)
    return (1.0 - gait.min_share / floor).clamp_min(0).square() * gait.valid


def stand_contact(missing, moving, *, weight=-0.5, support_force_n=1.0):
    """站立时按整步无支撑的脚数扣分。三项步态统计共用 support_force_n（N）。"""
    # GaitTracker 逐物理子步检查世界系竖直力是否超过门限，生成 [环境, 四足] 的 missing。
    # 少一只脚时，默认单步贡献为 1 × (−0.5) × 0.02 = −0.01。
    return missing.float().sum(dim=1) * ~moving


# 按奖励管理器的求和顺序排列。函数签名中的关键字默认值是唯一调参入口。
REWARD_FUNCTIONS = (
    linear, yaw, vertical, wobble, tilt, roll, pitch, feet_width, effort, acceleration, power, height, clearance,
    action_rate, smoothness, limits, idle, air_time, feet_stumble, calf_collision,
    long_air_time, contact_balance, stand_contact, stair_progress, light_support,
    stair_lift, foot_blocked, stair_landing, feet_slide, yaw_drift,
)


def reward_defaults(stage=1):
    """默认只启用力矩项。阶段 2、3 累加函数旁标出的调整，快照保存展开后的数值。"""
    if stage not in (1, 2, 3):
        raise ValueError("奖励阶段只能为 1、2 或 3")
    params = {"only_positive_rewards": ONLY_POSITIVE_REWARDS, "weights": {}}
    for func in REWARD_FUNCTIONS:
        # 只提取 * 后的默认值，避免把 env、传感器张量和历史状态写进配置。
        defaults = func.__kwdefaults__.copy()
        if hasattr(func, "reward_stage"):
            first_stage, overrides = func.reward_stage
            if stage >= first_stage:
                defaults.update(overrides)
        params["weights"][func.__name__] = defaults.pop("weight")
        params.update(defaults)
    return params


def tracker_params(settings):
    """新训练继续记录历史碰撞与支撑指标，诊断参数不参与默认奖励计算。"""
    rewards = settings["rewards"]
    if rewards.get("scheme") == "default":
        diagnostics = reward_defaults()
        diagnostics["weights"]["yaw_drift"] = 0.0
        return diagnostics
    return rewards
