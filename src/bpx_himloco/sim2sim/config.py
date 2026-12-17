"""读取 MuJoCo 运行参数。策略接口和行走控制参数仍由导出模型提供。"""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import tomllib

from ..assets import BPX_MJCF as DEFAULT_MJCF
from ..contract import KD, KP, LIMIT
from ..paths import CONFIGS_DIR, PROJECT_ROOT as ROOT
from ..runtime.init_controller import InitControllerConfig
from ..runtime.supervisor import SupervisorConfig

DEFAULT_CONFIG = CONFIGS_DIR / "sim2sim/bpx_flat.toml"
TERRAINS = ("flat", "rough", "boxes", "stairs", "downstairs", "slope", "downhill", "mixed")
COMPLEX_TERRAIN_KINDS = ("ramps", "cross_slope", "waves", "blocks", "hurdles", "stepping_stones")
DEFAULT_STEP_WIDTHS = (0.30, 0.15)

# 未提供 TOML 字段时沿用原命令行默认值。只开放仿真中实际使用的控制器参数。
_DEFAULTS = {
    "paths": dict(policy="", mjcf=str(DEFAULT_MJCF)),
    "simulation": dict(duration=10.0, viewer=False, realtime=True, verify=False,
                       direct_policy=False, auto_init=False),
    "visualization": dict(overlay=True, follow_camera=True, torque_plot=True, torque_window=10.0,
                          velocity_plot=False, velocity_window=10.0),
    "terrain": dict(
        kind="flat", difficulty=0.3, seed=42,
        complex_sections=COMPLEX_TERRAIN_KINDS, complex_scale=1.0,
        step_heights=(0.03, 0.08, 0.15), step_count=5,
        step_width=DEFAULT_STEP_WIDTHS, stair_width=2.0, platform_width=1.20,
    ),
    "command": dict(linear_x=0.5, linear_y=0.0, angular_z=0.0),
    "policy_pd": dict(override=False, kp=KP, kd=KD, torque_limit=LIMIT),
    "gamepad": dict(enabled=False, device="", index=-1, deadzone=0.1, deadman=False,
                    max_vx=1.0, max_vy=0.5, max_wz=1.0, vx_axis=1, vy_axis=0, wz_axis=3,
                    vx_sign=-1.0, vy_sign=-1.0, wz_sign=-1.0),
    "init_controller": {k: v for k, v in asdict(InitControllerConfig()).items() if k not in ("mode", "timeout")},
    "supervisor": {k: v for k, v in asdict(SupervisorConfig()).items()
                   if k not in ("init_start_max_tilt", "init_abort_tilt")},
}



@dataclass(frozen=True)
class MixedTerrainConfig:
    """综合场地参数，布局沿用 BPX_DreamWaQ 的 mixed 地形。"""

    seed: int = 42
    step_heights: tuple[float, ...] = (0.03, 0.08, 0.15)
    step_count: int = 5
    step_width: float | tuple[float, ...] = DEFAULT_STEP_WIDTHS
    stair_width: float = 2.0
    platform_width: float = 1.20
    complex_sections: tuple[str, ...] = COMPLEX_TERRAIN_KINDS
    complex_scale: float = 1.0

    @property
    def step_widths(self) -> tuple[float, ...]:
        """旧配置只提供一个踏深，每个踏深对应一整组阶高。"""
        if isinstance(self.step_width, (tuple, list)):
            return tuple(self.step_width)
        return (self.step_width,)

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("terrain.seed 必须是非负整数")
        if not isinstance(self.complex_sections, (list, tuple)) or any(
            section not in COMPLEX_TERRAIN_KINDS for section in self.complex_sections
        ):
            raise ValueError(f"terrain.complex_sections 必须为以下路线的列表：{COMPLEX_TERRAIN_KINDS}")
        sections = tuple(self.complex_sections)
        if len(set(sections)) != len(sections):
            raise ValueError("terrain.complex_sections 不能包含重复路线")
        object.__setattr__(self, "complex_sections", sections)
        if not math.isfinite(self.complex_scale) or not 0.25 <= self.complex_scale <= 2.0:
            raise ValueError("terrain.complex_scale 必须在 [0.25, 2.0] 内")
        if type(self.step_count) is not int or not 1 <= self.step_count <= 50:
            raise ValueError("terrain.step_count 必须是 1..50 的整数")
        if not isinstance(self.step_heights, (list, tuple)):
            raise ValueError("terrain.step_heights 必须是数值列表")
        heights = tuple(float(value) for value in self.step_heights)
        if not 1 <= len(heights) <= 10 or any(not math.isfinite(h) or h <= 0 for h in heights):
            raise ValueError("terrain.step_heights 必须包含 1..10 个有限正数（米）")
        if any(a >= b for a, b in zip(heights, heights[1:])):
            raise ValueError("terrain.step_heights 必须按难度递增")
        object.__setattr__(self, "step_heights", heights)
        widths = self.step_widths
        if not widths or any(type(w) not in (float, int) or not math.isfinite(w) or w <= 0 for w in widths):
            raise ValueError("terrain.step_width 必须是正数或非空的有限正数列表（米）")
        if len(set(widths)) != len(widths):
            raise ValueError("terrain.step_width 不能包含重复踏深")
        if isinstance(self.step_width, list):
            object.__setattr__(self, "step_width", widths)
        for name in ("stair_width", "platform_width"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"terrain.{name} 必须是有限正数（米）")
        if (2 * (self.step_count - 1) * max(widths) + self.platform_width > 40
                or 3.5 + len(heights) * len(widths) * (self.stair_width + 1) > 45):
            raise ValueError("楼梯尺寸超出测试场地的 50 m 边界")


def mixed_config(options) -> MixedTerrainConfig:
    """从配置映射或命令行命名空间构造综合场地参数。"""
    values = options if isinstance(options, dict) else vars(options)
    return MixedTerrainConfig(
        seed=values["seed"],
        step_heights=tuple(values["step_heights"]),
        step_count=values["step_count"],
        step_width=values["step_width"],
        stair_width=values["stair_width"],
        platform_width=values["platform_width"],
        complex_sections=tuple(values["complex_sections"]),
        complex_scale=values["complex_scale"],
    )

def _value(name, value, default):
    if isinstance(default, float):
        if type(value) in (float, int) and math.isfinite(value):
            return float(value)
    elif isinstance(default, tuple):
        if isinstance(value, list) and len(value) == 3:
            return tuple(_value(name, item, 0.0) for item in value)
    elif type(value) is type(default) and (not isinstance(value, str) or value.strip()):
        return value
    raise ValueError(f"{name} 的类型或数值无效，默认值为 {default!r}")



_TERRAIN_FLOATS = ("difficulty", "complex_scale", "step_width", "stair_width", "platform_width")
_TERRAIN_INTS = ("seed", "step_count")


def _terrain_value(key, value):
    if key == "step_width" and isinstance(value, list):
        return tuple(value)
    if key == "kind":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("terrain.kind 必须是非空字符串")
        return value
    if key in _TERRAIN_FLOATS:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"terrain.{key} 必须是有限数值")
        return float(value)
    if key in _TERRAIN_INTS:
        if type(value) is not int:
            raise ValueError(f"terrain.{key} 必须是整数")
        return value
    if key == "complex_sections":
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError("terrain.complex_sections 必须是字符串列表")
        return tuple(value)
    if key == "step_heights":
        if not isinstance(value, list) or any(
            type(item) not in (int, float) or not math.isfinite(item) for item in value
        ):
            raise ValueError("terrain.step_heights 必须是数值列表")
        return tuple(float(item) for item in value)
    raise ValueError(f"未知配置项 terrain.{key}")

def _read_sections(path):
    sections = {name: defaults.copy() for name, defaults in _DEFAULTS.items()}
    if path is None:
        return sections
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    for name, table in raw.items():
        if name not in sections or not isinstance(table, dict):
            raise ValueError(f"未知或无效的配置组 [{name}]")
        for key, value in table.items():
            if key not in sections[name]:
                raise ValueError(f"未知配置项 {name}.{key}")
            if name == "terrain":
                sections[name][key] = _terrain_value(key, value)
            else:
                sections[name][key] = _value(f"{name}.{key}", value, sections[name][key])
    pad = raw.get("gamepad", {})
    if "index" in pad and ("device" in pad or pad["index"] < 0):
        raise ValueError("gamepad.index 须非负，且不能与 gamepad.device 同时指定")
    return sections


def _resource(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_config(path=DEFAULT_CONFIG):
    """将 TOML 分组映射到现有运行参数。传 None 表示旧式位置参数启动。"""
    cfg = _read_sections(Path(path).expanduser() if path is not None else None)
    paths, sim, terrain = cfg["paths"], cfg["simulation"], cfg["terrain"]
    pad = cfg["gamepad"]
    pd = cfg["policy_pd"]
    override_pd = pd.pop("override")
    if pd["kp"] <= 0 or pd["kd"] < 0 or not 0 < pd["torque_limit"] <= LIMIT:
        raise ValueError(f"policy_pd 要求 kp > 0，kd ≥ 0，torque_limit 在 (0, {LIMIT:g}] N·m 内")
    init, supervisor = cfg["init_controller"], cfg["supervisor"]
    if min(init.values()) <= 0 or init["support_duration"] >= init["duration"]:
        raise ValueError("init_controller 参数须为正，support_duration 必须小于 duration")
    if init["support_depth"] >= init["standing_depth"]:
        raise ValueError("init_controller.support_depth 必须小于 standing_depth")
    for key, value in supervisor.items():
        if isinstance(value, tuple):
            if min(value) <= 0:
                raise ValueError(f"supervisor.{key} 需要三个正数")
        elif value < 0:
            raise ValueError(f"supervisor.{key} 不能为负")
    if not 0 < supervisor["walk_exit_threshold"] < supervisor["walk_enter_threshold"]:
        raise ValueError("supervisor 行走阈值须满足 0 < walk_exit_threshold < walk_enter_threshold")
    if terrain["kind"] not in TERRAINS:
        raise ValueError(f"terrain.kind 须为 {TERRAINS} 之一")
    if not 0 <= terrain["difficulty"] <= 1:
        raise ValueError("terrain.difficulty 须在 [0, 1] 内")
    if terrain["seed"] < 0:
        raise ValueError("terrain.seed 须非负")
    mixed = mixed_config(terrain)

    device, index = pad.pop("device"), pad.pop("index")
    options = dict(
        policy=_resource(paths["policy"]) if paths["policy"] else None,
        mjcf=_resource(paths["mjcf"]),
        seconds=sim.pop("duration"), **sim, **cfg["visualization"],
        terrain=terrain["kind"], difficulty=terrain["difficulty"], seed=terrain["seed"],
        complex_sections=terrain["complex_sections"], complex_scale=terrain["complex_scale"],
        step_heights=terrain["step_heights"], step_count=terrain["step_count"],
        step_width=terrain["step_width"], stair_width=terrain["stair_width"],
        platform_width=terrain["platform_width"], mixed=mixed, spawn_y=0.0,
        command=[cfg["command"][k] for k in ("linear_x", "linear_y", "angular_z")],
        gamepad=pad.pop("enabled"),
        gamepad_device=Path(device) if device else None,
        gamepad_index=index if index >= 0 else None,
        policy_pd=pd if override_pd else None,
        init_controller=InitControllerConfig(**init),
        supervisor_config=SupervisorConfig(**supervisor),
    )
    options.update({f"gamepad_{k}": v for k, v in pad.items()})
    return options
