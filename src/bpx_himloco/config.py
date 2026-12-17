"""读取与校验训练配置。此模块不启动仿真器，可在加载 Kit 前指出配置错误。"""
import math
from copy import deepcopy
from dataclasses import asdict

from .contract import FORMAT, FRAME, LEGACY_CONTROL

RUN_KEYS = ("num_envs", "steps", "iterations", "save_every", "seed")
# 在 Kit 启动前检查拼写，此时还不能导入带有 Isaac Lab 依赖的 rewards.py。
LEGACY_REWARD_KEYS = (
    "linear", "yaw", "vertical", "wobble", "tilt", "effort", "acceleration", "power",
    "height", "clearance", "action_rate", "smoothness", "limits", "idle", "air_time",
)
OBSTACLE_REWARD_KEYS = LEGACY_REWARD_KEYS + ("feet_stumble", "calf_collision")
GAIT_REWARD_KEYS = ("long_air_time", "contact_balance", "stand_contact")
STAIR_REWARD_KEYS = ("stair_progress", "light_support")
CLIMB_REWARD_KEYS = ("stair_lift", "foot_blocked", "stair_landing")
PRE_CLIMB_KEYS = OBSTACLE_REWARD_KEYS + GAIT_REWARD_KEYS + STAIR_REWARD_KEYS
PRE_SLIDE_KEYS = PRE_CLIMB_KEYS + CLIMB_REWARD_KEYS
MOTION_REWARD_KEYS = ("feet_slide", "yaw_drift")
POSTURE_REWARD_KEYS = ("roll", "pitch", "feet_width")
WIDTH_PARAMS = ("min_foot_width", "hind_width_scale")
REWARD_KEYS = PRE_SLIDE_KEYS + MOTION_REWARD_KEYS + POSTURE_REWARD_KEYS
CLIMB_POSITIVE = ("height_half_x", "height_half_y", "height_outlier_m", "lift_margin_m",
                  "blocked_grace_s", "blocked_speed_m_s", "hind_landing_scale", "landing_hold_s")
CLIMB_PARAMS = CLIMB_POSITIVE + ("local_height", "height_tolerance", "min_height", "low_height_scale")
GAIT_PARAMS = ("max_air_time_s", "balance_window_s", "support_force_n", "balance_relief_m")
STAIR_PARAMS = ("slow_linear_std", "slow_max_speed", "stair_clearance_scale", "descent_speed_limit",
                "min_load_share", "rough_min_load_share")
FLAT_COMMAND_PARAMS = ("flat_forward_probability", "flat_forward_vx")
COMMAND_PARAMS = ("stair_forward_probability", "stair_forward_vx",
                  "slow_forward_probability", "slow_forward_vx") + FLAT_COMMAND_PARAMS
HIM_OBJECTIVE_KEYS = ("target_uses_velocity", "swap_mean", "predict_next_velocity")
LEGACY_NOISE = {"gyro_noise": 0.2, "gravity_noise": 0.05, "dq_noise": 1.5}
RESUME_RANDOMIZATION_KEYS = ("delay_steps", "joint_friction", "force_period", "force_n", *LEGACY_NOISE)


def _restore_legacy_objectives(cfg):
    """按字段恢复两代旧训练目标，不覆盖已保存的开关或原型数量。"""
    him = cfg["him"]
    # 最早的版本无目标开关。中间版本已支持后继输入和全元素平均，但速度标签仍取 t。
    if not set(HIM_OBJECTIVE_KEYS).intersection(him):
        him.update(target_uses_velocity=False, swap_mean=False)
    him.setdefault("predict_next_velocity", False)
    cfg["terrain"].setdefault("stair_start_width", cfg["terrain"]["stair_width"])


def _command_defaults():
    from .tasks.rough_env_cfg import TaskCfg
    task = _snapshot(TaskCfg())
    return {key: task[key] for key in (*COMMAND_PARAMS, "command_grid")}


def _restore_uniform_commands(task):
    task.update(_command_defaults())
    task["command_grid"] = None
    task.update(stair_forward_probability=0.0, slow_forward_probability=0.0, flat_forward_probability=0.0)


def _restore_pre_stair_rewards(rewards):
    from .tasks.himloco_rewards import reward_defaults
    defaults = reward_defaults()
    rewards.update({key: defaults[key] for key in STAIR_PARAMS})
    rewards.update(slow_linear_std=rewards["linear_std"], stair_clearance_scale=1.0)
    rewards["weights"].update(dict.fromkeys(STAIR_REWARD_KEYS, 0.0))


def _restore_pre_climb_rewards(rewards):
    from .tasks.himloco_rewards import reward_defaults
    defaults = reward_defaults()
    rewards.update({key: defaults[key] for key in CLIMB_PARAMS})
    rewards["local_height"] = False
    rewards["weights"].update(dict.fromkeys(CLIMB_REWARD_KEYS, 0.0))


def _keys(section, expected, path):
    """对照字段名检查拼写，避免参数写错后看似启动成功，实际没有生效。"""
    if not isinstance(section, dict):
        raise ValueError(f"{path} 必须是配置分组")
    extra = set(section) - set(expected)
    missing = set(expected) - set(section)
    if extra or missing:
        raise ValueError(f"{path} 字段不匹配，多余 {extra}，缺少 {missing}")


def _numbers(section, path, *, positive="", integers="", ranges="", other=""):
    """检查标量和闭区间。显式区分整数与浮点，避免将 True 当成 1。"""
    positive, integers, ranges = positive.split(), integers.split(), ranges.split()
    _keys(section, positive + integers + ranges + other.split(), path)
    for key, value in section.items():
        name = f"{path}.{key}"
        if key in ranges:
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError(f"{name} 应填写 [最小值, 最大值]")
            _finite(value, name)
            if value[0] > value[1]:
                raise ValueError(f"{name} 下界不能超过上界")
        elif key in integers:
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} 必须为正整数")
        elif key in positive:
            _finite([value], name)
            if value <= 0:
                raise ValueError(f"{name} 必须大于 0")


def _finite(values, name):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
        raise ValueError(f"{name} 需要有限数值")


def _upgrade_config(cfg):
    """仅在旧检查点的副本上展开当时实际使用的参数，丢弃未使用的预设。"""
    if not isinstance(cfg, dict):
        raise ValueError("检查点配置必须是字典")
    if "profiles" in cfg:
        run = cfg["training"]
        profile = run.pop("profile")
        reward = run.pop("reward_profile", "auto")
        if reward == "auto":
            reward = profile
        profiles = cfg.pop("profiles")
        if profile not in profiles or reward not in profiles:
            raise ValueError("旧检查点的算法或奖励方案缺失")
        preset = profiles[profile]
        cfg["him"]["num_prototypes"] = preset["num_prototypes"]
        for key in ("init_noise_std", "max_grad_norm"):
            cfg["ppo"][key] = preset[key]
        if "rewards" in cfg:
            if reward not in cfg["rewards"]:
                raise ValueError("旧检查点的奖励参数缺失")
            cfg["rewards"] = cfg["rewards"][reward]
        else:
            # 最早的快照把权重和目标值放在算法预设里，未实现的项保持关闭。
            group = profiles[reward]
            weights = group["rewards"]
            if reward == "paper":
                inactive = ("effort", "limits", "idle", "air_time")
                targets = dict(target_height=group["target_height"], foot_height=group["foot_height"], air_time_s=0.3)
            else:
                inactive = ("power", "height", "clearance", "smoothness")
                targets = dict(target_height=0.42, foot_height=-0.32, air_time_s=group["air_time_s"])
            _keys(weights, set(LEGACY_REWARD_KEYS) - set(inactive), "旧检查点奖励")
            cfg["rewards"] = dict(linear_std=group["linear_std"], yaw_std=group["yaw_std"], **targets,
                                  weights={key: weights.get(key, 0.0) for key in LEGACY_REWARD_KEYS})
        cfg["rewards"].setdefault("only_positive_rewards", True)
        task = cfg["task"]
        if "max_xy_error" not in task and "max_yaw_error" not in task:
            task.update(max_xy_error=0.25, max_yaw_error=0.30)
    rewards = cfg["rewards"]
    # 只在旧检查点的内存副本中迁移曾用的方案名，保留训练时的参数。
    if rewards.get("scheme") == "dreamwaq":
        rewards["scheme"] = "default"
    elif "scheme" not in rewards:
        _upgrade_himloco_rewards(rewards)
    if rewards.get("scheme") == "default":
        # 旧断点从离地首步扣分。仅显式更新奖励时才使用新的站立宽限期。
        rewards["params"]["feet_contact_stand"].setdefault("grace_s", 0.0)
    if not set(COMMAND_PARAMS).intersection(cfg["task"]):
        _restore_uniform_commands(cfg["task"])
    elif not set(FLAT_COMMAND_PARAMS).intersection(cfg["task"]):
        cfg["task"].update(flat_forward_probability=0.0, flat_forward_vx=_command_defaults()["flat_forward_vx"])
    cfg["task"].setdefault("command_grid", None)
    for key, amplitude in LEGACY_NOISE.items():
        cfg["randomization"].setdefault(key, amplitude)
    _restore_legacy_objectives(cfg)
    cfg["ppo"].setdefault("mirror_augmentation", False)
    cfg["ppo"].setdefault("mirror_loss_coeff", 0.0)


def _upgrade_himloco_rewards(rewards):
    # 仅迁移整组缺失的旧格式。新快照漏写一项时仍由 validate 报错。
    if set(rewards["weights"]) == set(LEGACY_REWARD_KEYS) and not (
        {"swing_clearance", "collision_force_n", "stumble_ratio"} & rewards.keys()
    ):
        rewards.update(swing_clearance=False, collision_force_n=10.0, stumble_ratio=3.0)
        rewards["weights"].update(feet_stumble=0.0, calf_collision=0.0)
    if set(rewards["weights"]) == set(OBSTACLE_REWARD_KEYS) and not set(GAIT_PARAMS).intersection(rewards):
        from .tasks.himloco_rewards import reward_defaults
        defaults = reward_defaults()
        rewards.update({key: defaults[key] for key in GAIT_PARAMS})
        rewards["weights"].update(dict.fromkeys(GAIT_REWARD_KEYS, 0.0))
    if set(rewards["weights"]) == set(OBSTACLE_REWARD_KEYS + GAIT_REWARD_KEYS) and not set(STAIR_PARAMS).intersection(rewards):
        _restore_pre_stair_rewards(rewards)
    if set(rewards["weights"]) == set(PRE_CLIMB_KEYS) and not set(CLIMB_PARAMS).intersection(rewards):
        _restore_pre_climb_rewards(rewards)
    if set(rewards["weights"]) == set(PRE_SLIDE_KEYS):
        rewards["weights"].update(dict.fromkeys(MOTION_REWARD_KEYS, 0.0))
    if not set(POSTURE_REWARD_KEYS).intersection(rewards["weights"]) and not set(WIDTH_PARAMS).intersection(rewards):
        from .tasks.himloco_rewards import reward_defaults
        _keys(rewards["weights"], PRE_SLIDE_KEYS + MOTION_REWARD_KEYS, "旧检查点奖励")
        defaults = reward_defaults()
        rewards.update({key: defaults[key] for key in WIDTH_PARAMS})
        rewards["weights"].update(dict.fromkeys(POSTURE_REWARD_KEYS, 0.0))


def _validate_default_rewards(rewards):
    from .tasks.rough_env_cfg import REWARD_TERMS

    _keys(rewards, ("scheme", "minimum_step_reward", "only_positive_rewards", "weights", "params"), "rewards")
    _finite([rewards["minimum_step_reward"]], "rewards.minimum_step_reward")
    if rewards["only_positive_rewards"] is not False:
        raise ValueError("默认奖励方案要求 only_positive_rewards=False")
    _keys(rewards["weights"], REWARD_TERMS, "rewards.weights")
    _finite(rewards["weights"].values(), "rewards.weights")
    _keys(rewards["params"], REWARD_TERMS, "rewards.params")
    for name, (_, defaults) in REWARD_TERMS.items():
        params = rewards["params"][name]
        path = f"rewards.params.{name}"
        _keys(params, defaults, path)
        for key, value in params.items():
            if isinstance(defaults[key], str):
                if value != defaults[key]:
                    raise ValueError(f"{path}.{key} 应为 {defaults[key]}")
            else:
                _finite([value], f"{path}.{key}")
                if value < 0 or (value == 0 and key not in ("threshold", "target_height", "grace_s")):
                    raise ValueError(f"{path}.{key} 超出有效范围")
    lateral = rewards["params"]["feet_lateral_distance"]
    if lateral["minimum_distance"] > lateral["maximum_distance"]:
        raise ValueError("feet_lateral_distance 最大足距不能小于最小足距")


def _validate_himloco_rewards(rewards):
    _numbers(rewards, "rewards", positive="linear_std yaw_std collision_force_n stumble_ratio "
             + " ".join(GAIT_PARAMS + STAIR_PARAMS + CLIMB_POSITIVE + WIDTH_PARAMS),
             other="target_height foot_height air_time_s weights only_positive_rewards swing_clearance "
             "height_tolerance min_height low_height_scale local_height")
    if not rewards["rough_min_load_share"] <= rewards["min_load_share"] <= 0.25:
        raise ValueError("粗糙地形承重下限不能高于平地下限，四足均分上限为 0.25")
    for key in ("only_positive_rewards", "swing_clearance", "local_height"):
        if not isinstance(rewards[key], bool):
            raise ValueError(f"rewards.{key} 必须为 True 或 False")
    _finite([rewards["target_height"], rewards["foot_height"], rewards["air_time_s"]], "rewards")
    _finite([rewards["height_tolerance"], rewards["min_height"], rewards["low_height_scale"]], "rewards.height")
    if rewards["height_tolerance"] < 0 or rewards["low_height_scale"] < 0:
        raise ValueError("机身高度容差和额外低姿态系数不能为负")
    if rewards["local_height"] and not 0 < rewards["min_height"] <= rewards["target_height"] - rewards["height_tolerance"]:
        raise ValueError("min_height 应为正且不能高于机身目标区间的下界")
    _keys(rewards["weights"], REWARD_KEYS, "rewards.weights")
    _finite(rewards["weights"].values(), "rewards.weights")
    weights = rewards["weights"]
    if weights["tilt"] and (weights["roll"] or weights["pitch"]):
        raise ValueError("tilt 与独立的 roll、pitch 不应重复启用")


def validate(cfg):
    _keys(cfg, "training rewards him ppo control task terrain randomization".split(), "根目录")
    run = cfg["training"]
    _numbers(run, "training", integers="num_envs steps iterations save_every", other="seed")
    if type(run["seed"]) is not int:
        raise ValueError("training.seed 应为整数")
    rewards = cfg["rewards"]
    if rewards.get("scheme") == "default":
        _validate_default_rewards(rewards)
    else:
        _validate_himloco_rewards(rewards)

    him, ppo = cfg["him"], cfg["ppo"]
    _numbers(him, "him", integers="num_prototypes history_length latent_dim sinkhorn_iterations",
             positive="temperature sinkhorn_epsilon max_grad_norm",
             other="encoder_hidden target_hidden velocity_weight swap_weight " + " ".join(HIM_OBJECTIVE_KEYS))
    for key in HIM_OBJECTIVE_KEYS:
        if not isinstance(him[key], bool):
            raise ValueError(f"him.{key} 必须为 True 或 False")
    _numbers(ppo, "ppo", integers="epochs num_mini_batches",
             positive="init_noise_std max_grad_norm learning_rate min_lr max_lr clip_param desired_kl",
             other="gamma lam entropy_coef actor_hidden critic_hidden mirror_augmentation mirror_loss_coeff")
    _finite([ppo["mirror_loss_coeff"]], "ppo.mirror_loss_coeff")
    if ppo["mirror_loss_coeff"] < 0:
        raise ValueError("ppo.mirror_loss_coeff 不能为负")
    if not isinstance(ppo["mirror_augmentation"], bool):
        raise ValueError("ppo.mirror_augmentation 必须为 True 或 False")
    for section, keys in ((him, ("encoder_hidden", "target_hidden")), (ppo, ("actor_hidden", "critic_hidden"))):
        for key in keys:
            layers = section[key]
            if not isinstance(layers, list) or not layers or any(type(w) is not int or w < 1 for w in layers):
                raise ValueError(f"{key} 必须是正整数列表")
    _finite([him["velocity_weight"], him["swap_weight"], ppo["gamma"], ppo["lam"], ppo["entropy_coef"]], "HIM/PPO")
    if min(him["velocity_weight"], him["swap_weight"], ppo["entropy_coef"]) < 0:
        raise ValueError("HIM 损失权重和熵系数不能为负")
    if not (0 <= ppo["gamma"] <= 1 and 0 <= ppo["lam"] <= 1):
        raise ValueError("ppo.gamma 和 ppo.lam 必须在 [0, 1] 内")
    if not ppo["min_lr"] <= ppo["learning_rate"] <= ppo["max_lr"]:
        raise ValueError("ppo.learning_rate 超出 min_lr 和 max_lr 范围")
    if run["steps"] * run["num_envs"] < ppo["num_mini_batches"]:
        raise ValueError("每轮样本数不能小于 ppo.num_mini_batches")

    control = cfg["control"]
    _numbers(control, "control", integers="decimation",
             positive="dt kp torque_limit action_scale action_clip gyro_scale dq_scale", other="kd cmd_scale")
    _finite([control["kd"]], "control.kd")
    if control["kd"] < 0 or control["torque_limit"] > 30:
        raise ValueError("kd 不得为负，BPX 电机力矩上限为 30 N·m")
    task = cfg["task"]
    _numbers(task, "task", positive="episode_s tilt_limit contact_threshold promotion_ratio demotion_ratio "
             "max_xy_error max_yaw_error",
             ranges="vx vy wz stair_forward_vx slow_forward_vx flat_forward_vx",
             other="standing_probability min_speed stair_forward_probability slow_forward_probability "
             "flat_forward_probability command_grid")
    if task["command_grid"] is not None:
        _validate_command_grid(task, control["dt"] * control["decimation"])
    for group in ("stair", "slow", "flat"):
        prob = task[f"{group}_forward_probability"]
        _finite([prob], f"task.{group}_forward_probability")
        if not 0 <= prob <= 1 or task[f"{group}_forward_vx"][0] <= 0:
            raise ValueError(f"{group} 直行概率应在 [0, 1] 内，速度区间应为正")
    _finite([task["standing_probability"], task["min_speed"]], "task")
    if not 0 <= task["standing_probability"] <= 1 or task["min_speed"] < 0:
        raise ValueError("站立概率应在 [0, 1] 内，课程速度门限不能为负")
    if task["demotion_ratio"] > 1:
        raise ValueError("task.demotion_ratio 不能超过 1，有效行程最多等于指令期望路程")
    if "balance_window_s" in rewards and not (
        control["dt"] * control["decimation"] <= rewards["balance_window_s"] <= task["episode_s"]
    ):
        raise ValueError("rewards.balance_window_s 应在一个策略步和一个回合之间")
    terrain = cfg["terrain"]
    _numbers(terrain, "terrain", integers="levels columns", positive="box_width stair_width stair_start_width",
             ranges="rough_height box_height stair_height slope", other="proportions")
    if terrain["stair_start_width"] < terrain["stair_width"]:
        raise ValueError("起始踏面深度不能小于最终踏面深度")
    # 旧断点保留原六列类型和顺序。第七项仅供带独立平地的实验。
    for key, values, lengths in (("cmd_scale", control["cmd_scale"], (3,)), ("proportions", terrain["proportions"], (6, 7))):
        if not isinstance(values, (list, tuple)) or len(values) not in lengths:
            raise ValueError(f"{key} 允许的元素个数为 {lengths}")
        _finite(values, key)
    if 0 in control["cmd_scale"][:2]:
        raise ValueError("计算平面速度误差时需还原指令，cmd_scale 前两项不能为零")
    if terrain["slope"][0] < 0 or min(terrain[key][0] for key in ("rough_height", "stair_height", "box_height")) <= 0:
        raise ValueError("坡度不得为负，起伏、台阶与方块的高度应为正")
    ratios = terrain["proportions"]
    if min(ratios) < 0 or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError("地形占比须非负且总和为 1")
    rand = cfg["randomization"]
    _numbers(rand, "randomization", integers="force_period", other="force_n " + " ".join(LEGACY_NOISE),
             ranges="delay_steps static_friction dynamic_friction restitution kp_factor kd_factor joint_friction "
                    "reset_xy reset_yaw joint_position joint_velocity push_interval_s push_velocity")
    _finite([rand["force_n"]], "randomization.force_n")
    _finite([rand[key] for key in LEGACY_NOISE], "观测噪声幅值")
    if any(rand[key] < 0 for key in LEGACY_NOISE):
        raise ValueError("观测噪声幅值须非负")
    if any(rand[key][0] < 0 for key in ("static_friction", "dynamic_friction", "joint_friction",
                                         "kp_factor", "kd_factor", "restitution")) or rand["restitution"][1] > 1:
        raise ValueError("摩擦与增益倍数不得为负，恢复系数应在 [0, 1] 内")
    if rand["push_interval_s"][0] <= 0:
        raise ValueError("push_interval_s 必须为正")
    if rand["force_n"] < 0 or rand["force_period"] < 2:
        raise ValueError("外力幅值须非负，周期至少为 2 步")
    if any(type(n) is not int or n < 0 for n in rand["delay_steps"]):
        raise ValueError("delay_steps 要求非负整数区间")


def _validate_command_grid(task, step_dt):
    # 首版网格快照没有 terrain_forward，保留原字典以便匹配已保存的课程进度。
    path = "task.command_grid"
    if not isinstance(task["command_grid"], dict):
        raise ValueError(f"{path} 必须是配置分组")
    grid = {"terrain_forward": False, **task["command_grid"]}
    _numbers(grid, path, integers="min_samples",
             positive="vx_resolution yaw_resolution success_threshold_vx success_threshold_yaw",
             ranges="initial_vx_range initial_yaw_range low_speed_vx_range low_speed_vy_range low_speed_yaw_range",
             other="resample_s terrain_forward success_ratio_threshold ema_alpha exploration_prob low_speed_sampling_prob")
    if type(grid["terrain_forward"]) is not bool:
        raise ValueError("task.command_grid.terrain_forward 必须是布尔值")
    if grid["resample_s"] is not None:
        _finite([grid["resample_s"]], f"{path}.resample_s")
        if grid["resample_s"] < step_dt:
            raise ValueError("指令周期不得短于策略步长")
    for key, low, high in (("success_ratio_threshold", 0.5, 1), ("ema_alpha", 0, 1),
                           ("exploration_prob", 0, 1), ("low_speed_sampling_prob", 0, 1)):
        _finite([grid[key]], f"{path}.{key}")
        if not low <= grid[key] <= high or (key in ("ema_alpha", "exploration_prob") and grid[key] == 1):
            raise ValueError(f"{path}.{key} 超出有效范围")
    if grid["low_speed_vx_range"][0] < 0:
        raise ValueError("低速前进速度区间按非负幅值填写")
    for key, bounds in grid.items():
        if key.endswith("_range") and bounds[0] >= bounds[1]:
            raise ValueError(f"{path}.{key} 应为递增区间")
    for axis, speed in (("vx", "vx"), ("yaw", "wz")):
        low, high = task[speed]
        initial_low, initial_high = grid[f"initial_{axis}_range"]
        resolution = grid[f"{axis}_resolution"]
        first = max(math.ceil(low / resolution), math.ceil((initial_low - 1e-6) / resolution))
        last = min(math.floor(high / resolution), math.floor((initial_high + 1e-6) / resolution))
        if low >= high or first > last:
            raise ValueError(f"{path} 的 {speed} 初始范围与任务量程内须有可用网格中心")
    if grid["low_speed_sampling_prob"]:
        low, high = task["vy"]
        slow_low, slow_high = grid["low_speed_vy_range"]
        if max(low, slow_low) >= min(high, slow_high):
            raise ValueError("低速侧向范围和任务范围须有交集")


def randomization_summary(settings):
    rand = settings["randomization"]
    dt = settings["control"]["dt"]
    return {
        "执行器延迟 (ms)": [steps * dt * 1000 for steps in rand["delay_steps"]] if any(rand["delay_steps"]) else "关闭",
        "关节摩擦随机化": rand["joint_friction"] if any(rand["joint_friction"]) else "关闭",
        "周期外力": {"各轴幅值 (N)": rand["force_n"],
                      "周期 (策略步)": rand["force_period"]} if rand["force_n"] else "关闭",
        "角速度观测噪声 (rad/s)": rand["gyro_noise"] or "关闭",
        "重力观测噪声": rand["gravity_noise"] or "关闭",
        "关节速度观测噪声 (rad/s)": rand["dq_noise"] or "关闭",
    }


def _snapshot(cfg):
    """保留旧检查点的列表格式，并为每个实验独立复制所有可变字段。"""
    def convert(value):
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        return value

    return convert(asdict(cfg))


def load_config(*, reward_stage=None):
    """启动 Kit 前从 Python 配置类生成一份独立、可序列化的实验配置。"""
    from .tasks import rough_env_cfg as env
    from .tasks.agents import rsl_rl_ppo_cfg as agent

    cfg = {
        "training": _snapshot(env.TrainingCfg()),
        "rewards": env.reward_defaults(reward_stage),
        "him": _snapshot(agent.HIMCfg()),
        "ppo": _snapshot(agent.PPOCfg()),
        "control": _snapshot(env.ControlCfg()),
        "task": _snapshot(env.TaskCfg()),
        "terrain": _snapshot(env.TerrainCfg()),
        "randomization": _snapshot(env.RandomizationCfg()),
    }
    validate(cfg)
    return cfg


def checkpoint_config(state):
    """新断点完整恢复。旧断点只有权重，从线性层和原型矩阵恢复网络尺寸。"""
    if state["format"] != FORMAT:
        raise ValueError("策略接口与当前工程不一致")
    if "config" in state:
        cfg = deepcopy(state["config"])
        try:
            _upgrade_config(cfg)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"旧检查点参数缺失或类型错误 {exc}") from exc
        validate(cfg)
        return cfg

    cfg = load_config(reward_stage=1)
    # 只有权重的早期检查点也使用固定的非负总奖励。
    cfg["ppo"].update(mirror_augmentation=False, mirror_loss_coeff=0.0)
    cfg["rewards"]["weights"].update(dict.fromkeys(POSTURE_REWARD_KEYS, 0.0))
    cfg["rewards"]["weights"]["tilt"] = -0.2
    cfg["rewards"].update(only_positive_rewards=True, swing_clearance=False, foot_height=-0.32)
    cfg["rewards"]["weights"].update(clearance=-0.05, feet_stumble=0.0, calf_collision=0.0, idle=0.0,
                                      effort=0.0, power=-2e-5, acceleration=-2.5e-7, feet_slide=0.0, yaw_drift=0.0)
    cfg["rewards"]["yaw_std"] = 0.5
    cfg["rewards"]["weights"].update(dict.fromkeys(GAIT_REWARD_KEYS, 0.0))
    _restore_pre_stair_rewards(cfg["rewards"])
    cfg["rewards"].update(target_height=0.42)
    cfg["rewards"]["weights"]["height"] = -1.0
    _restore_pre_climb_rewards(cfg["rewards"])
    _restore_uniform_commands(cfg["task"])
    cfg["randomization"].update(LEGACY_NOISE, delay_steps=[0, 2],
                                joint_friction=[0.0, 0.05], force_n=30.0)
    cfg["terrain"]["proportions"] = [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
    cfg["terrain"]["stair_start_width"] = cfg["terrain"]["stair_width"]
    cfg["him"].update(dict.fromkeys(HIM_OBJECTIVE_KEYS, False))
    weights = state["model"]
    count, latent = weights["him.prototypes"].shape
    cfg["him"]["num_prototypes"] = count
    cfg["him"]["latent_dim"] = latent
    cfg["him"]["history_length"] = weights["him.encoder.0.weight"].shape[1] // FRAME
    for name, prefix, key in (("him", "him.encoder", "encoder_hidden"), ("him", "him.target", "target_hidden"),
                              ("ppo", "actor", "actor_hidden"), ("ppo", "critic", "critic_hidden")):
        widths = [v.shape[0] for k, v in weights.items() if k.startswith(prefix + ".") and k.endswith(".weight")]
        cfg[name][key] = widths[:-1]
    cfg["control"] = deepcopy(LEGACY_CONTROL)
    return cfg


def resolve_config(args, state=None, *, play=False):
    """续训可独立更新奖励和地形采样。回放始终沿用检查点配置。"""
    refresh_rewards = getattr(args, "resume_rewards", False)
    stage = getattr(args, "reward_stage", None)
    if stage is not None and (play or (state is not None and not refresh_rewards)):
        raise ValueError("--reward-stage 仅用于新训练或配合 --resume-rewards 更新奖励")
    refresh_terrain = getattr(args, "resume_terrain", False)
    refresh_commands = getattr(args, "resume_commands", False)
    refresh_randomization = getattr(args, "resume_randomization", False)
    refresh_him = getattr(args, "resume_him", False)
    refresh_stairs = getattr(args, "resume_stairs", False)
    if any((refresh_rewards, refresh_terrain, refresh_commands, refresh_randomization,
            refresh_him, refresh_stairs)) and (state is None or play):
        raise ValueError("--resume-rewards、--resume-commands、--resume-terrain、--resume-him、"
                         "--resume-stairs、--resume-randomization 仅可在训练时配合 --resume 使用")
    cfg = load_config() if state is None else checkpoint_config(state)
    mirror = getattr(args, "mirror_augmentation", None)
    if mirror is not None:
        if play:
            raise ValueError("镜像增强仅用于训练")
        cfg["ppo"]["mirror_augmentation"] = mirror
    coeff = getattr(args, "mirror_loss_coeff", None)
    if coeff is not None:
        if play:
            raise ValueError("--mirror-loss-coeff 仅用于训练")
        cfg["ppo"]["mirror_loss_coeff"] = coeff
    if state is not None and not play:
        # 旧版 bpx 的监督标签和交换损失不同，不能静默切换训练目标。
        old = state.get("config", {}).get("training", {})
        legacy_profile = state.get("profile", "paper" if "config" in state else "bpx")
        if old.get("profile", legacy_profile) != "paper":
            raise ValueError("旧 bpx 算法检查点仅支持回放与导出，无法按 paper 目标直接续训")
    for key in RUN_KEYS:
        override = getattr(args, key, None)
        if override is not None:
            cfg["training"][key] = override
    if refresh_rewards or stage is not None:
        from .tasks.rough_env_cfg import reward_defaults
        cfg["rewards"] = reward_defaults(stage)
    if refresh_commands:
        cfg["task"].update(_command_defaults())
    if refresh_randomization:
        from .tasks.rough_env_cfg import RandomizationCfg
        defaults = _snapshot(RandomizationCfg())
        cfg["randomization"].update({key: defaults[key] for key in RESUME_RANDOMIZATION_KEYS})
    if refresh_him:
        from .tasks.agents.rsl_rl_ppo_cfg import HIMCfg
        # 严格保留断点网络、原型数量和损失权重，只切换三个训练目标开关。
        defaults = HIMCfg()
        cfg["him"].update({key: getattr(defaults, key) for key in HIM_OBJECTIVE_KEYS})
    if refresh_stairs:
        from .tasks.rough_env_cfg import TerrainCfg
        # 仅更新起始深度，保留原实验的最终深度、阶高和地形占比。
        cfg["terrain"]["stair_start_width"] = TerrainCfg().stair_start_width
    if refresh_terrain:
        from .tasks.rough_env_cfg import TerrainCfg
        terrain = TerrainCfg()
        cfg["terrain"].update(columns=terrain.columns, proportions=list(terrain.proportions))
    validate(cfg)
    return cfg
