"""读取与校验训练配置。此模块不启动仿真器，可在加载 Kit 前指出配置错误。"""
from copy import deepcopy
import math
from pathlib import Path

import yaml

from .contract import FORMAT, FRAME, LEGACY_CONTROL

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/himloco.yaml"
RUN_KEYS = ("num_envs", "steps", "iterations", "save_every", "seed")
PROFILES = ("paper", "bpx")
# 在 Kit 启动前检查拼写，此时还不能导入带有 Isaac Lab 依赖的 rewards.py。
REWARD_KEYS = (
    "linear", "yaw", "vertical", "wobble", "tilt", "effort", "acceleration", "power",
    "height", "clearance", "action_rate", "smoothness", "limits", "idle", "air_time",
)


class _ConfigLoader(yaml.SafeLoader):
    """默认 YAML 解析器会静默覆盖重名键，此处直接标出重复项所在行。"""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError(f"第 {key_node.start_mark.line + 1} 行配置项重复或名称无效：{key}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _keys(section, expected, path):
    """对照字段名检查拼写，避免参数写错后看似启动成功，实际没有生效。"""
    if not isinstance(section, dict):
        raise ValueError(f"{path} 必须是配置分组")
    extra = set(section) - set(expected)
    missing = set(expected) - set(section)
    if extra or missing:
        raise ValueError(f"{path} 字段不匹配，多余 {extra}，缺少 {missing}")


def _numbers(section, path, *, positive="", integers="", ranges="", other=""):
    """检查标量和闭区间。显式区分整数与浮点，避免 YAML 把 true 当成 1。"""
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
        raise ValueError(f"{name} 需要有限数值，请检查科学计数法是否写成 1.0e-5")


def reward_profile(cfg):
    """在命令行覆盖算法方案之后再解析 auto，避免修改算法时仍沿用旧奖励。"""
    run = cfg["training"]
    return run["profile"] if run["reward_profile"] == "auto" else run["reward_profile"]


def _upgrade_rewards(cfg):
    """旧 YAML 和断点把奖励写在 profiles 内。仅转换内存中的副本，原文件保持不变。"""
    if not isinstance(cfg, dict) or "rewards" in cfg or not isinstance(cfg.get("training"), dict):
        return
    if "reward_profile" in cfg["training"]:
        return
    _keys(cfg.get("profiles"), PROFILES, "profiles")
    # 旧版没有的项目一律关闭。仅为关闭项补齐参数，不影响已有的跟踪宽度和目标值。
    inactive = {
        "paper": ("effort", "limits", "idle", "air_time"),
        "bpx": ("power", "height", "clearance", "smoothness"),
    }
    defaults = {"paper": {"air_time_s": 0.3}, "bpx": {"target_height": 0.42, "foot_height": -0.32}}
    cfg["training"]["reward_profile"] = "auto"
    cfg["rewards"] = {}
    for name, group in cfg["profiles"].items():
        path = f"profiles.{name}"
        fields = ("linear_std", "yaw_std", "target_height", "foot_height", "air_time_s")
        required = set(fields) - defaults[name].keys()
        _keys(group, {"num_prototypes", "init_noise_std", "max_grad_norm", "rewards"} | required, path)
        weights = group.pop("rewards")
        _keys(weights, set(REWARD_KEYS) - set(inactive[name]), path + ".rewards")
        params = {key: group.pop(key) if key in required else defaults[name][key] for key in fields}
        params["weights"] = {key: weights.get(key, 0.0) for key in REWARD_KEYS}
        cfg["rewards"][name] = params


def _upgrade_config(cfg):
    """在内存中补齐旧实验的奖励截断开关和课程门限。"""
    _upgrade_rewards(cfg)
    if not isinstance(cfg, dict):
        return
    if isinstance(cfg.get("rewards"), dict):
        for group in cfg["rewards"].values():
            if isinstance(group, dict):
                group.setdefault("only_positive_rewards", True)
    if isinstance(cfg.get("task"), dict):
        task = cfg["task"]
        if "max_xy_error" not in task and "max_yaw_error" not in task:
            task.update(max_xy_error=0.25, max_yaw_error=0.30)


def validate(cfg):
    _keys(cfg, "training profiles rewards him ppo control task terrain randomization".split(), "根目录")
    run = cfg["training"]
    _numbers(run, "training", integers="num_envs steps iterations save_every", other="profile reward_profile seed")
    if type(run["seed"]) is not int or run["profile"] not in PROFILES:
        raise ValueError("training.seed 应为整数，training.profile 应为 paper 或 bpx")
    if run["reward_profile"] not in ("auto", *PROFILES):
        raise ValueError("training.reward_profile 应为 auto、paper 或 bpx")
    _keys(cfg["profiles"], PROFILES, "profiles")
    for profile, group in cfg["profiles"].items():
        _numbers(group, f"profiles.{profile}", positive="init_noise_std max_grad_norm", integers="num_prototypes")
    _keys(cfg["rewards"], PROFILES, "rewards")
    for profile, group in cfg["rewards"].items():
        name = f"rewards.{profile}"
        _numbers(group, name, positive="linear_std yaw_std",
                 other="target_height foot_height air_time_s weights only_positive_rewards")
        if not isinstance(group["only_positive_rewards"], bool):
            raise ValueError(f"{name}.only_positive_rewards 必须为 true 或 false")
        _finite([group["target_height"], group["foot_height"], group["air_time_s"]], name)
        _keys(group["weights"], REWARD_KEYS, name + ".weights")
        _finite(group["weights"].values(), name + ".weights")

    him, ppo = cfg["him"], cfg["ppo"]
    _numbers(him, "him", integers="history_length latent_dim sinkhorn_iterations",
             positive="temperature sinkhorn_epsilon max_grad_norm",
             other="encoder_hidden target_hidden velocity_weight swap_weight")
    _numbers(ppo, "ppo", integers="epochs num_mini_batches",
             positive="learning_rate min_lr max_lr clip_param desired_kl",
             other="gamma lam entropy_coef actor_hidden critic_hidden")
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
             ranges="vx vy wz", other="standing_probability min_speed")
    _finite([task["standing_probability"], task["min_speed"]], "task")
    if not 0 <= task["standing_probability"] <= 1 or task["min_speed"] < 0:
        raise ValueError("站立概率应在 [0, 1] 内，课程速度门限不能为负")
    if task["demotion_ratio"] > 1:
        raise ValueError("task.demotion_ratio 不能超过 1，有效行程最多等于指令期望路程")
    terrain = cfg["terrain"]
    _numbers(terrain, "terrain", integers="levels columns", positive="box_width stair_width",
             ranges="rough_height box_height stair_height slope", other="proportions")
    for key, values, length in (("cmd_scale", control["cmd_scale"], 3), ("proportions", terrain["proportions"], 6)):
        if not isinstance(values, (list, tuple)) or len(values) != length:
            raise ValueError(f"{key} 要求 {length} 个元素")
        _finite(values, key)
    if 0 in control["cmd_scale"][:2]:
        raise ValueError("计算平面速度误差时需还原指令，cmd_scale 前两项不能为零")
    if terrain["slope"][0] < 0 or min(terrain[key][0] for key in ("rough_height", "stair_height", "box_height")) <= 0:
        raise ValueError("坡度不得为负，起伏、台阶与方块的高度应为正")
    ratios = terrain["proportions"]
    if min(ratios) < 0 or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError("六类地形占比须非负且总和为 1")
    rand = cfg["randomization"]
    _numbers(rand, "randomization", integers="force_period", other="force_n",
             ranges="delay_steps static_friction dynamic_friction restitution kp_factor kd_factor joint_friction "
                    "reset_xy reset_yaw joint_position joint_velocity push_interval_s push_velocity")
    _finite([rand["force_n"]], "randomization.force_n")
    if any(rand[key][0] < 0 for key in ("static_friction", "dynamic_friction", "joint_friction",
                                         "kp_factor", "kd_factor", "restitution")) or rand["restitution"][1] > 1:
        raise ValueError("摩擦与增益倍数不得为负，恢复系数应在 [0, 1] 内")
    if rand["push_interval_s"][0] <= 0:
        raise ValueError("push_interval_s 必须为正")
    if rand["force_n"] < 0 or rand["force_period"] < 2:
        raise ValueError("外力幅值须非负，周期至少为 2 步")
    if any(type(n) is not int or n < 0 for n in rand["delay_steps"]):
        raise ValueError("delay_steps 要求非负整数区间")


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.load(stream, Loader=_ConfigLoader)
    _upgrade_config(cfg)
    validate(cfg)
    return cfg


def checkpoint_config(state, path=DEFAULT_CONFIG):
    """新断点完整恢复。旧断点只有权重，从线性层和原型矩阵恢复网络尺寸。"""
    if state["format"] != FORMAT:
        raise ValueError("策略接口与当前工程不一致")
    if "config" in state:
        cfg = deepcopy(state["config"])
        _upgrade_config(cfg)
        validate(cfg)
        return cfg

    cfg = load_config(path)
    # 只有权重的早期检查点也使用固定的非负总奖励。
    for group in cfg["rewards"].values():
        group["only_positive_rewards"] = True
    profile = state.get("profile", "bpx")
    cfg["training"]["profile"] = profile
    weights = state["model"]
    count, latent = weights["him.prototypes"].shape
    cfg["profiles"][profile]["num_prototypes"] = count
    cfg["him"]["latent_dim"] = latent
    cfg["him"]["history_length"] = weights["him.encoder.0.weight"].shape[1] // FRAME
    for name, prefix, key in (("him", "him.encoder", "encoder_hidden"), ("him", "him.target", "target_hidden"),
                              ("ppo", "actor", "actor_hidden"), ("ppo", "critic", "critic_hidden")):
        widths = [v.shape[0] for k, v in weights.items() if k.startswith(prefix + ".") and k.endswith(".weight")]
        cfg[name][key] = widths[:-1]
    cfg["control"] = deepcopy(LEGACY_CONTROL)
    return cfg


def resolve_config(args, state=None):
    """新实验读取 YAML。续训恢复保存时的配置，再应用用户显式给出的运行参数。"""
    path = getattr(args, "config", None)
    if state is None:
        cfg = load_config(path or DEFAULT_CONFIG)
    else:
        if "config" in state and path:
            raise ValueError("该断点已有完整配置，续训请省略 --config。更改网络请新开实验。")
        cfg = checkpoint_config(state, path or DEFAULT_CONFIG)
        if args.profile and args.profile != cfg["training"]["profile"]:
            raise ValueError("续训时 --profile 必须与保存时一致")
    previous_rewards = reward_profile(cfg)
    for key in ("profile", "reward_profile", *RUN_KEYS):
        override = getattr(args, key, None)
        if override is not None:
            cfg["training"][key] = override
    validate(cfg)
    if state is not None and reward_profile(cfg) != previous_rewards:
        raise ValueError("续训时 --reward-profile 必须与保存时的奖励方案一致")
    return cfg
