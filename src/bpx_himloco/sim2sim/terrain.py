"""按模型的地形尺寸生成独立测试路段，地形随机数与策略互不影响。"""
from dataclasses import dataclass
from itertools import product
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..contract import LEGACY_DEPLOYMENT
from .complex_terrain import add_complex_course, complex_lanes
from .config import DEFAULT_MJCF, TERRAINS, MixedTerrainConfig

GROUND_PREFIX = "terrain_ground_"
PLATFORM_PREFIX = GROUND_PREFIX + "platform_"

# 综合场地的固定布局参数，沿用 BPX_DreamWaQ 的 mixed 地形。
X_MIN, X_MAX = -3.0, 11.0
Y_MIN, Y_MAX = -3.0, 3.0
SPACING = 0.025
MILD_AMPLITUDE = 0.02
MODERATE_AMPLITUDE = 0.04


def _ramp(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def course_heights(seed: int) -> np.ndarray:
    if not (np.isfinite(MILD_AMPLITUDE) and np.isfinite(MODERATE_AMPLITUDE)
            and 0 < MILD_AMPLITUDE <= MODERATE_AMPLITUDE):
        raise ValueError("Terrain amplitudes must satisfy 0 < mild <= moderate and be finite")
    x, y = np.meshgrid(
        np.linspace(X_MIN, X_MAX, round((X_MAX - X_MIN) / SPACING) + 1),
        np.linspace(Y_MIN, Y_MAX, round((Y_MAX - Y_MIN) / SPACING) + 1),
    )
    rng = np.random.default_rng(seed)
    roughness = np.zeros_like(x)
    # Smooth random waves, wavelengths 15–30 cm; identical spatial scales in both levels.
    for _ in range(24):
        angle = rng.uniform(0, 2 * np.pi)
        wavelength = rng.uniform(0.15, 0.30)
        roughness += np.sin(2 * np.pi / wavelength * (x * np.cos(angle) + y * np.sin(angle))
                            + rng.uniform(0, 2 * np.pi))
    roughness /= np.max(np.abs(roughness))
    amplitude = (MILD_AMPLITUDE * _ramp((x - 2.0) / 0.5)
                 + (MODERATE_AMPLITUDE - MILD_AMPLITUDE) * _ramp((x - 6.0) / 0.5))
    amplitude *= _ramp((10.0 - x) / 0.5) * _ramp((2.0 - np.abs(y)) / 0.5)
    return amplitude * roughness


@dataclass(frozen=True)
class StairLane:
    level: int
    y: float
    step_height: float
    step_width: float
    # Adjacent, non-overlapping boxes: (x_start, x_end, top_z).
    segments: tuple[tuple[float, float, float], ...]


def stair_lanes(config: MixedTerrainConfig) -> tuple[StairLane, ...]:
    lanes = []
    dimensions = product(config.step_widths, config.step_heights)
    for level, (depth, height) in enumerate(dimensions, start=1):
        y = -3.5 - config.stair_width / 2 - (level - 1) * (config.stair_width + 1.0)
        x = 2.0
        segments = []
        for step in (*range(1, config.step_count), config.step_count,
                     *range(config.step_count - 1, 0, -1)):
            width = config.platform_width if step == config.step_count else depth
            segments.append((x, x + width, step * height))
            x += width
        lanes.append(StairLane(level, y, height, depth, tuple(segments)))
    return tuple(lanes)


def region_at(x: float, y: float, config: MixedTerrainConfig) -> str:
    """综合场地内按坐标显示当前路段名称。"""
    for lane in complex_lanes(config):
        if abs(y - lane.y) <= lane.width / 2:
            if lane.start <= x <= lane.end:
                return f"COMPLEX / {lane.label}"
            return f"{lane.label} / APPROACH" if x < lane.start else "FLAT / RETURN PATH"
    for lane in stair_lanes(config):
        if abs(y - lane.y) <= config.stair_width / 2:
            start, end = lane.segments[0][0], lane.segments[-1][1]
            if start <= x <= end:
                label = f"STAIRS {lane.level} / {lane.step_height * 100:g} cm"
                if len(config.step_widths) > 1:
                    label += f" / TREAD {lane.step_width * 100:g} cm"
                return label
            return f"STAIRS {lane.level} / APPROACH" if x < start else "FLAT / RETURN PATH"
    if not (-2 <= x <= 10 and abs(y) <= 2):
        return "FLAT / RETURN PATH"
    if x <= 2:
        return "LEVEL 0 / FLAT"
    if x < 2.5 or 6 <= x < 6.5 or x > 9.5 or abs(y) > 1.5:
        return "TRANSITION"
    return "LEVEL 1 / MILD" if x < 6 else "LEVEL 2 / MODERATE"


def _add_rough_course(asset, world, floor, config: MixedTerrainConfig, ground_attributes):
    heights = course_heights(config.seed)
    # Encode metres into [0, 1] without clipping peaks or filling valleys.
    elevation_scale = 2.0 * MODERATE_AMPLITUDE
    elevation_offset = -MODERATE_AMPLITUDE
    normalized = (heights - elevation_offset) / elevation_scale
    if not np.isfinite(normalized).all() or np.any((normalized < 0) | (normalized > 1)):
        raise ValueError("Generated terrain exceeds its declared height range")
    ET.SubElement(asset, "hfield", name="three_level_course", nrow=str(heights.shape[0]),
                  ncol=str(heights.shape[1]), size=f"7 3 {elevation_scale} 0.1")
    # Replace the plane, rather than leaving a plane that would fill the negative valleys.
    floor.attrib.clear()
    floor.attrib.update(name="floor", type="hfield", hfield="three_level_course",
                        pos=f"4 0 {elevation_offset}", group="5", **ground_attributes)
    # Flat surrounding return area (top at z=0), no overlap with the heightfield interior.
    for name, pos, size in (
        ("west", "-26.5 0 -0.1", "23.5 50 0.1"),
        ("east", "30.5 0 -0.1", "19.5 50 0.1"),
        ("south", "4 -26.5 -0.1", "7 23.5 0.1"),
        ("north", "4 26.5 -0.1", "7 23.5 0.1"),
    ):
        ET.SubElement(world, "geom", name=GROUND_PREFIX + name, type="box", pos=pos,
                      size=size, group="5", **ground_attributes)
    # Decorative zone edges are non-colliding and do not affect ground queries.
    for center, color in ((0, "0.65 0.65 0.65 1"), (4, "0.2 0.8 0.3 1"), (8, "1 0.55 0.1 1")):
        for y_edge in (-2.05, 2.05):
            ET.SubElement(world, "geom", type="box", pos=f"{center} {y_edge} 0.003",
                          size="1.98 0.025 0.002", rgba=color, contype="0", conaffinity="0", group="1")
    return heights, normalized


def _add_stairs(world, config: MixedTerrainConfig, ground_attributes):
    attributes = {key: value for key, value in ground_attributes.items() if key != "material"}
    colors = ("0.30 0.62 0.42 1", "0.30 0.48 0.72 1", "0.80 0.46 0.22 1")
    for lane in stair_lanes(config):
        for index, (start, end, height) in enumerate(lane.segments):
            # Box faces preserve vertical risers, unlike heightfield interpolation.
            ET.SubElement(
                world, "geom", name=f"{GROUND_PREFIX}stairs_{lane.level}_{index}", type="box",
                pos=f"{(start + end) / 2} {lane.y} {height / 2}",
                size=f"{(end - start) / 2} {config.stair_width / 2} {height / 2}",
                group="5", rgba=colors[(lane.level - 1) % len(colors)], **attributes,
            )


def _make_mixed_model(xml, config: MixedTerrainConfig, mjcf):
    root = xml.getroot()
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError("BPX MJCF 缺少 compiler")
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str((mjcf.parent / compiler.get(key, ".")).resolve()))
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    world = root.find("worldbody")
    if world is None:
        raise ValueError("MJCF requires a worldbody")
    floor = world.find("geom[@name='floor']")
    if floor is None or floor.get("type") != "plane":
        raise ValueError("综合地形需要名为 floor 的平面 geom")
    ground_attributes = {key: floor.get(key) for key in
                         ("friction", "condim", "solref", "solimp", "material") if floor.get(key) is not None}
    heights, normalized = _add_rough_course(asset, world, floor, config, ground_attributes)
    _add_stairs(world, config, ground_attributes)
    complex_uploads = add_complex_course(asset, world, config, ground_attributes)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    lanes = stair_lanes(config)
    y_min = lanes[-1].y - config.stair_width / 2 if lanes else -3.0
    extra_lanes = complex_lanes(config)
    y_max = extra_lanes[-1].y + extra_lanes[-1].width / 2 + 1 if extra_lanes else 3.0
    x_max = max(11.0, max(lane.segments[-1][1] for lane in lanes) + 2)
    model.stat.center[:] = ((x_max - 3) / 2, (y_min + y_max) / 2, 0.0)
    model.stat.extent = max(x_max + 3, y_max - y_min)
    model.vis.map.shadowclip = 0.75
    model.vis.map.znear = 0.001
    hid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_HFIELD, "three_level_course")
    address = model.hfield_adr[hid]
    model.hfield_data[address:address + heights.size] = normalized.ravel()
    for name, values in complex_uploads:
        hid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_HFIELD, name)
        address = model.hfield_adr[hid]
        model.hfield_data[address:address + values.size] = values.ravel()
    return model


def make_model(terrain, difficulty, seed, settings=LEGACY_DEPLOYMENT, *, mjcf=DEFAULT_MJCF, mixed=None):
    """从本地 MJCF 在内存中构建沿 +X 的测试路段，不修改原模型。

    平台前留 1 m 助跑；下行时抬高起点，避免原始无限地板盖住下坡。
    MJCF 的 box 尺寸是半长。各段均有实体支撑，便于检查足尖碰撞。
    """
    xml = ET.parse(mjcf)
    compiler = xml.find("compiler")
    if compiler is None:
        raise ValueError("BPX MJCF 缺少 compiler")
    compiler.set("meshdir", str(mjcf.parent / compiler.get("meshdir", ".")))
    if terrain == "mixed":
        if mixed is None:
            mixed = MixedTerrainConfig(seed=seed)
        model = _make_mixed_model(xml, mixed, mjcf)
        model.opt.timestep = settings["control"]["dt"]
        # 综合地形沿用 DreamWaQ 的层级：所有地面 geom 都归入视觉组 5，供测高射线查询。
        for gid in range(model.ngeom):
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, gid) or ""
            if name == "floor" or name.startswith(GROUND_PREFIX):
                model.geom_group[gid] = 5
        return model, 0.0
    floor = xml.find(".//geom[@name='floor']")
    if floor is None:
        raise ValueError("BPX MJCF 缺少 floor geom")
    # 足够大的平面，保证长距离行走和测高射线不越界。
    floor.set("size", "50 50 0.1")
    world = xml.find("worldbody")
    rng = np.random.default_rng(seed)

    def box(x, y, z, length, width, height, pitch=0.0, *, platform=False):
        prefix = PLATFORM_PREFIX if platform else GROUND_PREFIX
        ET.SubElement(world, "geom", name=f"{prefix}{len(world)}", type="box",
                      pos=f"{x} {y} {z}",
                      size=f"{length/2} {width/2} {height/2}", euler=f"0 {pitch} 0",
                      rgba="0.32 0.52 0.55 1" if len(world) % 2 else "0.39 0.62 0.63 1")

    # 连续难度线性插值，与训练的几何范围对应。测试道路沿 +X，布局保持独立。
    geometry = settings["terrain"]

    def interpolate(key):
        low, high = geometry[key]
        return low + (high - low) * difficulty

    start = 0.0
    if terrain in ("stairs", "downstairs"):
        rise = interpolate("stair_height")
        width = geometry["stair_width"]
        top = 8 * rise
        for i in range(1, 8):
            h = rise * (i if terrain == "stairs" else 8 - i)
            box(1 + (i - 0.5) * width, 0, h / 2, width, 4, h)
        if terrain == "downstairs":
            start = top
            box(-3, 0, top / 2, 8, 4, top, platform=True)
        else:
            box(5 + 7 * width, 0, top / 2, 8, 4, top, platform=True)
    elif terrain in ("slope", "downhill") and interpolate("slope") > 0:
        # 斜面上表面两端分别落在 x=1 和 x=4，中心沿法线向下偏移半厚度。
        top = 3 * interpolate("slope")
        angle = np.arctan2(top, 3) * (1 if terrain == "downhill" else -1)
        box(2.5 - 0.05 * np.sin(angle), 0, top/2 - 0.05 * np.cos(angle),
            np.hypot(3, top), 4, 0.1, angle)
        if terrain == "downhill":
            start = top
            box(-3, 0, top / 2, 8, 4, top, platform=True)
        else:
            box(8, 0, top / 2, 8, 4, top, platform=True)
    elif terrain in ("rough", "boxes"):
        size = 0.15 if terrain == "rough" else geometry["box_width"]
        peak = interpolate("rough_height" if terrain == "rough" else "box_height")
        for x in np.arange(1, 6, size):
            for y in np.arange(-1.8, 1.8, size):
                h = rng.uniform(0.005, peak)
                box(x + size/2, y + size/2, h/2, size, size, h)
    elif terrain not in TERRAINS:
        raise ValueError(terrain)
    model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    model.opt.timestep = settings["control"]["dt"]
    # 地面集中在视觉组 5，测高射线只用该组，避免命中机器人自身。
    for gid in range(model.ngeom):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, gid) or ""
        if name == "floor" or name.startswith(GROUND_PREFIX):
            model.geom_group[gid] = 5
    return model, start
