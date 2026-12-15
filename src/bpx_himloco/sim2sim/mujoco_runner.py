"""MuJoCo 仿真与 ONNX 验证。使用 python -m bpx_him.sim2sim 启动，不依赖 Kit。

默认启用起身/行走状态机与手柄控制（与 BPX_DreamWaQ sim2sim 逻辑一致）；
传 --direct-policy 可回到站立出生、直接执行策略的旧闭环路径。
"""
import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import onnxruntime as ort

from ..contract import ACTIONS, ASSETS, DEFAULT, FORMAT, FRAME, JOINTS, LEGACY_DEPLOYMENT, LEGS
from .gamepad import (
    BTN_TL,
    BTN_TR,
    GamepadCommandSource,
    GamepadMapping,
    enumerate_gamepads,
    select_gamepad,
)
from .init_controller import FootTrajectoryInit, InitControllerConfig, quintic
from .supervisor import BehaviorMode, BehaviorSupervisor, SupervisorConfig, SupervisorState
from .transition import ActionBlender

TERRAINS = ("flat", "rough", "boxes", "stairs", "downstairs", "slope", "downhill")
# MuJoCo 物理复位姿态：腹部朝地、小腿自然贴地且足端朝前，等待起身指令。
PRONE = (0.0,) * 4 + (0.98,) * 4 + (-2.62,) * 4
PRONE_HEIGHT, STAND_HEIGHT = 0.133, 0.42
GROUND_PREFIX = "terrain_ground_"


def make_model(terrain, difficulty, seed, settings=LEGACY_DEPLOYMENT):
    """从本地 MJCF 在内存中构建沿 +X 的测试路段，不修改原模型。

    平台前留 1 m 助跑；下行时抬高起点，避免原始无限地板盖住下坡。
    MJCF 的 box 尺寸是半长。各段均有实体支撑，便于检查足尖碰撞。
    """
    folder = ASSETS / "mjcf"
    xml = ET.parse(folder / "bpx.xml")
    xml.find("compiler").set("meshdir", str(folder / "meshes"))
    floor = xml.find(".//geom[@name='floor']")
    if floor is None:
        raise ValueError("BPX MJCF 缺少 floor geom")
    # 足够大的平面，保证长距离行走和测高射线不越界。
    floor.set("size", "50 50 0.1")
    world = xml.find("worldbody")
    rng = np.random.default_rng(seed)

    def box(x, y, z, length, width, height, pitch=0.0):
        ET.SubElement(world, "geom", name=f"{GROUND_PREFIX}{len(world)}", type="box",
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
            box(-3, 0, top / 2, 8, 4, top)
        else:
            box(5 + 7 * width, 0, top / 2, 8, 4, top)
    elif terrain in ("slope", "downhill") and interpolate("slope") > 0:
        # 斜面上表面两端分别落在 x=1 和 x=4，中心沿法线向下偏移半厚度。
        top = 3 * interpolate("slope")
        angle = np.arctan2(top, 3) * (1 if terrain == "downhill" else -1)
        box(2.5 - 0.05 * np.sin(angle), 0, top/2 - 0.05 * np.cos(angle),
            np.hypot(3, top), 4, 0.1, angle)
        if terrain == "downhill":
            start = top
            box(-3, 0, top / 2, 8, 4, top)
        else:
            box(8, 0, top / 2, 8, 4, top)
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


class Robot:
    def __init__(self, terrain="flat", difficulty=0.3, seed=42, settings=LEGACY_DEPLOYMENT):
        self.control = settings["control"]
        self.tilt_limit = settings["tilt_limit"]
        self.history_length = settings["history_length"]
        self.model, self.elevation = make_model(terrain, difficulty, seed, settings)
        self.data = mj.MjData(self.model)
        m = self.model
        # 不能直接拿 qpos[7:] 喂策略。它是逐腿顺序，网络要求按关节类型分组。
        self.joint_names = JOINTS
        self.joint_ids = np.array([m.joint(name).id for name in JOINTS], dtype=np.int32)
        joints = list(self.joint_ids)
        self.q = m.jnt_qposadr[self.joint_ids]
        self.dq = m.jnt_dofadr[self.joint_ids]
        self.motors = [m.actuator(name + "_motor").id for name in JOINTS]
        assert np.array_equal(m.actuator_trnid[self.motors, 0], joints)
        assert m.joint("base_freejoint").qposadr[0] == 0
        self.base_body_id = m.body("torso").id
        self.ground_geom_ids = {
            gid for gid in range(m.ngeom)
            if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "") == "floor"
            or (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "").startswith(GROUND_PREFIX)
        }
        self.toe_body_ids = {m.body(f"{leg}_toe_link").id for leg in LEGS}
        self.default_joint_position = np.asarray(DEFAULT, dtype=np.float64)
        self.history = np.zeros((1, FRAME * self.history_length), dtype=np.float32)
        self.previous = np.zeros(ACTIONS, dtype=np.float32)
        self.reset(prone=False)

    def reset(self, prone=False):
        """复位机器人；prone=True 时为腹部朝地等待起身的姿态。"""
        mj.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[0:3] = (0.0, 0.0, (PRONE_HEIGHT if prone else STAND_HEIGHT) + self.elevation)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.q] = PRONE if prone else DEFAULT
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mj.mj_forward(self.model, d)
        self.history[:] = 0.0
        if prone:
            action = (np.asarray(PRONE) - np.asarray(DEFAULT)) / self.control["action_scale"]
            self.previous = np.clip(
                action, -self.control["action_clip"], self.control["action_clip"]
            ).astype(np.float32)
        else:
            self.previous[:] = 0.0

    def rotation(self):
        # 从积分后的自由关节四元数直接计算，避免读取滞后一个物理步的传感器缓存。
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, self.data.qpos[3:7])
        return matrix.reshape(3, 3)

    def joint_position(self):
        return self.data.qpos[self.q].copy()

    def base_velocity_body(self):
        """机体系根 link 质心线速度与角速度，与训练观测定义一致。"""
        d = self.data
        rotation = self.rotation()
        linear_velocity = rotation.T @ d.qvel[:3] + np.cross(
            d.qvel[3:6], self.model.body_ipos[self.base_body_id]
        )
        return linear_velocity, d.qvel[3:6].copy()

    def ground_height(self):
        """机身正下方地面高度；仅用于状态机、评测与相机，不进入策略输入。"""
        position = self.data.xpos[self.base_body_id].copy()
        position[2] = max(100.0, position[2] + 1.0)
        geom_id = np.array([-1], dtype=np.int32)
        distance = mj.mj_ray(
            self.model, self.data, position, np.array([0.0, 0.0, -1.0]),
            np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1, geom_id,
        )
        if distance < 0 or int(geom_id[0]) not in self.ground_geom_ids:
            raise RuntimeError("No ground below robot; outside the supported test area")
        return float(position[2] - distance)

    def base_height(self):
        return float(self.data.xpos[self.base_body_id, 2]) - self.ground_height()

    def tilt_angle(self):
        return math.acos(float(np.clip(self.rotation()[2, 2], -1.0, 1.0)))

    def feet_in_contact(self):
        """返回当前与地面接触的不同足端数量。"""
        contacting = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 not in self.ground_geom_ids and geom2 not in self.ground_geom_ids:
                continue
            other = geom2 if geom1 in self.ground_geom_ids else geom1
            body = int(self.model.geom_bodyid[other])
            if body in self.toe_body_ids:
                contacting.add(body)
        return len(contacting)

    def observe(self, command):
        d = self.data
        # 自由关节前三维速度在世界系，后 3 维角速度已经在机体系。
        # R 的第三行取负就是 R^T [0, 0, -1]，与训练的单位重力相同。
        ctrl = self.control
        frame = np.concatenate((
            np.multiply(command, ctrl["cmd_scale"]), d.qvel[3:6] * ctrl["gyro_scale"], -self.rotation()[2],
            d.qpos[self.q] - DEFAULT, d.qvel[self.dq] * ctrl["dq_scale"], self.previous,
        ))
        self.history[:, FRAME:] = self.history[:, :-FRAME].copy()
        self.history[0, :FRAME] = frame
        return self.history

    def apply_control(self, action, stiffness=None, damping=None, torque_limit=None):
        """在一个物理步上施加显式 PD 力矩，返回关节目标与实际力矩。"""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTIONS,) or not np.isfinite(action).all():
            raise ValueError("策略动作形状或数值异常")
        ctrl = self.control
        self.previous = np.clip(action, -ctrl["action_clip"], ctrl["action_clip"])
        target = DEFAULT + ctrl["action_scale"] * self.previous
        kp = ctrl["kp"] if stiffness is None else stiffness
        kd = ctrl["kd"] if damping is None else damping
        limit = ctrl["torque_limit"] if torque_limit is None else min(torque_limit, ctrl["torque_limit"])
        d = self.data
        torque = kp * (target - d.qpos[self.q]) - kd * d.qvel[self.dq]
        torque = np.clip(torque, -limit, limit)
        d.ctrl[self.motors] = torque
        return target, torque

    def step(self):
        mj.mj_step(self.model, self.data)
        if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or self.data.warning.number.any()):
            raise FloatingPointError("MuJoCo 出现数值异常或仿真警告")

    def advance(self, action):
        for _ in range(self.control["decimation"]):
            self.apply_control(action)
            self.step()


def policy_settings(session):
    """配置跟随导出的权重，避免本机新实验的控制参数影响已有策略。"""
    raw = session.get_modelmeta().custom_metadata_map.get("deployment")
    return json.loads(raw) if raw is not None else LEGACY_DEPLOYMENT


def load_policy(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if session.get_modelmeta().custom_metadata_map.get("contract") != FORMAT:
        raise ValueError("ONNX 缺少匹配的 BPX HIM 接口标记")
    expected = FRAME * policy_settings(session)["history_length"]
    if len(session.get_inputs()) != 1 or session.get_inputs()[0].shape[-1] != expected:
        raise ValueError(f"策略必须只有 {expected} 维历史输入")
    return session


def verify(session, path):
    with np.load(path.with_suffix(".npz")) as sample:
        result = session.run(["action"], {"history": sample["history"]})[0]
        np.testing.assert_allclose(result, sample["action"], rtol=1e-4, atol=1e-5)
        return float(np.max(np.abs(result - sample["action"])))


def _velocity_vector(robot):
    linear, angular = robot.base_velocity_body()
    return np.array([linear[0], linear[1], angular[2]])


def _viewer_overlay(view, robot, command, action, torque, mode, policy_name):
    set_texts = getattr(view, "set_texts", None)
    if set_texts is None:
        return
    linear, _ = robot.base_velocity_body()
    left = "\n".join((
        "BPX HIM MuJoCo", "time", "base position (x/y/z)", "base height / ground z",
        "tilt", "base velocity (body)", "feet contact", "mode", "policy",
        "command (vx/vy/wz)", "|action|max", "|torque|max",
    ))
    position = robot.data.xpos[robot.base_body_id]
    right = "\n".join((
        "",
        f"{robot.data.time:7.2f} s",
        f"{position[0]:+.3f} / {position[1]:+.3f} / {position[2]:+.3f} m",
        f"{robot.base_height():.3f} / {robot.ground_height():+.3f} m",
        f"{robot.tilt_angle():.3f} rad",
        f"{linear[0]:+.2f} / {linear[1]:+.2f} / {linear[2]:+.2f} m/s",
        f"{robot.feet_in_contact()} / 4",
        mode,
        policy_name,
        f"{command[0]:+.2f} / {command[1]:+.2f} / {command[2]:+.2f}",
        f"{np.max(np.abs(action)):.3f}",
        f"{np.max(np.abs(torque)):.3f} Nm",
    ))
    set_texts([
        (mj.mjtFont.mjFONT_BIG, mj.mjtGridPos.mjGRID_TOPLEFT, left, right),
    ])


def _run_direct(args, session, robot, settings):
    """旧版直接策略闭环：站立出生，固定指令，检查倾角限制。"""
    ctrl = settings["control"]
    dt = ctrl["dt"] * ctrl["decimation"]
    if args.viewer:
        from mujoco import viewer
        window = viewer.launch_passive(robot.model, robot.data)
    else:
        window = nullcontext()
    errors = []
    status = "completed"
    with window as view:
        if view:
            view.opt.geomgroup[5] = 1
            view.cam.distance = 2.8
            view.cam.azimuth = 120
        start = time.monotonic()
        for i in range(round(args.seconds / dt)):
            history = robot.observe(args.command)
            action = session.run(["action"], {"history": history})[0][0]
            robot.advance(action)
            # 以下测量只用于评分和相机，不写回策略输入。
            errors.append(_velocity_vector(robot) - args.command)
            if view:
                if not view.is_running():
                    status = "closed"
                    break
                view.cam.lookat[:] = robot.data.qpos[:3]
                view.sync()
                time.sleep(max(0, start + (i + 1) * dt - time.monotonic()))
            if robot.rotation()[2, 2] < np.cos(settings["tilt_limit"]):
                status = "tilt_limit"
                break
    return dict(terrain=args.terrain, status=status, seconds=len(errors) * dt,
                x_m=float(robot.data.qpos[0]), command=args.command,
                rmse=np.sqrt(np.mean(np.square(errors), axis=0)).tolist())


def _run_supervised(args, session, robot, settings, command_source, init_request_source):
    """起身/站立/行走状态机闭环，支持手柄实时指令与 RB 触发起身。"""
    ctrl = settings["control"]
    dt = ctrl["dt"] * ctrl["decimation"]
    timestep = ctrl["dt"]
    robot.reset(prone=True)
    supervisor = BehaviorSupervisor(SupervisorConfig())
    supervisor.init_available = True
    # 与 DreamWaQ MuJoCo 一致：不因跌倒/倾角自动停机，便于继续观察和再次控制。
    supervisor.pose_protection = False
    supervisor.reset()
    init_controller = FootTrajectoryInit(robot)
    init_config = init_controller.config
    waiting_action = (np.asarray(PRONE, dtype=np.float64) - np.asarray(DEFAULT, dtype=np.float64))
    waiting_action = waiting_action / ctrl["action_scale"]
    waiting_action = np.clip(waiting_action, -ctrl["action_clip"], ctrl["action_clip"]).astype(np.float32)
    robot.previous = waiting_action.copy()

    raw_command = np.asarray(args.command, dtype=np.float32).copy()
    command = raw_command.copy()
    action = waiting_action.copy()
    torque = np.zeros(ACTIONS, dtype=np.float64)
    errors = []
    status = "completed"
    behavior_mode = BehaviorMode.WAITING_INIT.value
    behavior_policy = "prone_hold"
    active = None  # None / "waiting" / "init" / "policy"
    transition_alpha = 1.0
    policy_steps = 0
    blender = ActionBlender(ACTIONS, supervisor.config.action_blend_duration)
    normal_gains = np.array([ctrl["kp"], ctrl["kd"]], dtype=np.float64)
    init_gains = np.array([init_config.stiffness, init_config.damping], dtype=np.float64)
    gains = normal_gains.copy()
    gain_start = gains.copy()
    gain_started_at = 0.0
    realtime = not getattr(args, "no_realtime", False)

    def apply_control():
        nonlocal gains
        is_init = active == "init"
        desired = init_gains if is_init else normal_gains
        blend = supervisor.config.action_blend_duration
        elapsed = float(robot.data.time) - gain_started_at
        alpha = quintic(elapsed / blend) if blend else 1.0
        gains = gain_start + alpha * (desired - gain_start)
        return robot.apply_control(
            action, stiffness=float(gains[0]), damping=float(gains[1]),
            torque_limit=init_config.torque_limit if is_init else None,
        )

    if args.viewer:
        from mujoco import viewer
        window = viewer.launch_passive(robot.model, robot.data)
    else:
        window = nullcontext()
    next_print_time = 0.0
    with window as view:
        if view:
            view.opt.geomgroup[5] = 1
            view.cam.distance = 2.8
            view.cam.azimuth = 120
        while robot.data.time < args.seconds - 1.0e-12:
            wall_start = time.monotonic()
            # 策略频率与仿真时间比较，避免墙钟抖动改变 50 Hz 时序。
            if policy_steps == 0 or policy_steps * dt <= robot.data.time + 1.0e-9:
                if command_source is not None:
                    new_command = np.asarray(command_source(), dtype=np.float32)
                    if new_command.shape != (3,):
                        raise ValueError("动态速度指令必须为 [vx, vy, wz]")
                    if not np.all(np.isfinite(new_command)):
                        raise FloatingPointError("动态速度指令中出现 NaN 或 Inf")
                    raw_command[:] = new_command
                init_requested = (
                    bool(init_request_source()) if init_request_source is not None else False
                )
                linear_velocity, angular_velocity = robot.base_velocity_body()
                decision = supervisor.update(
                    raw_command,
                    SupervisorState(
                        base_height=robot.base_height(),
                        tilt=robot.tilt_angle(),
                        planar_speed=float(np.linalg.norm(linear_velocity[:2])),
                        angular_speed=float(np.linalg.norm(angular_velocity)),
                        feet_in_contact=robot.feet_in_contact(),
                        init_trajectory_complete=(active != "init" or init_controller.complete),
                    ),
                    dt,
                    init_requested=init_requested,
                )
                behavior_mode = decision.mode.value
                if decision.mode == BehaviorMode.DISABLED:
                    status = f"supervisor_{decision.reason}"
                    break
                command[:] = decision.command
                if decision.mode in (BehaviorMode.WAITING_INIT, BehaviorMode.INIT):
                    # 等待和 Init 期间速度指令保持为零，与训练侧一致。
                    observation_command = np.zeros(3, dtype=np.float32)
                else:
                    observation_command = command
                if decision.mode == BehaviorMode.INIT:
                    selected = "init"
                    behavior_policy = "init_pd"
                elif decision.mode == BehaviorMode.WAITING_INIT:
                    selected = "waiting"
                    behavior_policy = "prone_hold"
                else:
                    selected = "policy"
                    behavior_policy = "policy"
                if selected != active:
                    # 控制器变化时从上一帧实际动作平滑过渡，并同步混合 PD 增益。
                    blender.start(action)
                    active = selected
                    gain_start = gains.copy()
                    gain_started_at = float(robot.data.time)
                    if active == "init":
                        init_controller.start()
                history = robot.observe(observation_command)
                if active == "policy":
                    policy_action = session.run(["action"], {"history": history})[0][0]
                elif active == "init":
                    policy_action = init_controller()
                else:
                    policy_action = waiting_action
                if active == "init":
                    action = policy_action
                    transition_alpha = 1.0
                else:
                    action = blender.update(policy_action, dt)
                    transition_alpha = blender.alpha
                errors.append(_velocity_vector(robot) - command)
                policy_steps += 1

            # Init 在物理步上采样五次轨迹；RL 动作按策略周期保持。
            if active == "init":
                action = init_controller()
            target, torque = apply_control()
            robot.step()

            if view:
                if not view.is_running():
                    status = "closed"
                    break
                view.cam.lookat[:] = robot.data.qpos[:3]
                _viewer_overlay(view, robot, command, action, torque,
                                behavior_mode, behavior_policy)
                view.sync()

            if robot.data.time >= next_print_time:
                print(
                    f"t={robot.data.time:6.2f}s  "
                    f"height={robot.base_height():.3f}m  "
                    f"tilt={robot.tilt_angle():.3f}rad  "
                    f"command=[{command[0]:+.2f}, {command[1]:+.2f}, {command[2]:+.2f}]  "
                    f"mode={behavior_mode}  "
                    f"alpha={transition_alpha:.2f}  "
                    f"|action|max={np.max(np.abs(action)):.3f}  "
                    f"|torque|max={np.max(np.abs(torque)):.3f}Nm",
                    flush=True,
                )
                next_print_time += 1.0

            if realtime:
                remaining = timestep - (time.perf_counter() - wall_start)
                if remaining > 0.0:
                    time.sleep(remaining)

    rmse = (np.sqrt(np.mean(np.square(errors), axis=0)).tolist()
            if errors else [0.0, 0.0, 0.0])
    return dict(terrain=args.terrain, status=status, seconds=len(errors) * dt,
                x_m=float(robot.data.qpos[0]), command=args.command, rmse=rmse)


def run(args, session, command_source=None, init_request_source=None):
    settings = policy_settings(session)
    ctrl = settings["control"]
    dt = ctrl["dt"] * ctrl["decimation"]
    if args.seconds < dt:
        raise ValueError(f"仿真时长至少为一个策略步 {dt} s")
    robot = Robot(args.terrain, args.difficulty, args.seed, settings)
    if getattr(args, "direct_policy", False):
        return _run_direct(args, session, robot, settings)
    return _run_supervised(args, session, robot, settings, command_source, init_request_source)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BPX HIM 在 MuJoCo 中的闭环测试")
    parser.add_argument("policy", type=Path, nargs="?", help="导出的 ONNX 策略文件")
    parser.add_argument("--verify", action="store_true", help="先对比导出时保存的 PyTorch 输出")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 可视化窗口")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--command", type=float, nargs=3, default=[0.5, 0, 0], metavar=("VX", "VY", "WZ"))
    parser.add_argument("--terrain", choices=TERRAINS, default="flat")
    parser.add_argument("--difficulty", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list-gamepads", action="store_true", help="列出检测到的游戏手柄后退出")
    parser.add_argument("--gamepad", action="store_true", help="用 Linux 游戏手柄实时生成速度指令")
    gamepad_selection = parser.add_mutually_exclusive_group()
    gamepad_selection.add_argument("--gamepad-device", type=Path, help="显式指定 /dev/input/eventN")
    gamepad_selection.add_argument("--gamepad-index", type=int, help="选择 --list-gamepads 输出的设备序号")
    parser.add_argument("--gamepad-deadzone", type=float, default=0.1, help="摇杆死区（默认 0.1）")
    parser.add_argument("--gamepad-max-vx", type=float, default=1.0, help="前后最大速度 m/s")
    parser.add_argument("--gamepad-max-vy", type=float, default=0.5, help="横向最大速度 m/s")
    parser.add_argument("--gamepad-max-wz", type=float, default=1.0, help="最大偏航角速度 rad/s")
    parser.add_argument("--gamepad-vx-axis", type=int, default=1, help="vx 对应的 Linux ABS 轴（默认 1/ABS_Y）")
    parser.add_argument("--gamepad-vy-axis", type=int, default=0, help="vy 对应的 Linux ABS 轴（默认 0/ABS_X）")
    parser.add_argument("--gamepad-wz-axis", type=int, default=3, help="wz 对应的 Linux ABS 轴（默认 3/ABS_RX）")
    parser.add_argument("--gamepad-vx-sign", type=float, choices=(-1.0, 1.0), default=-1.0,
                        help="vx 轴方向（默认 -1）")
    parser.add_argument("--gamepad-vy-sign", type=float, choices=(-1.0, 1.0), default=-1.0,
                        help="vy 轴方向（默认 -1）")
    parser.add_argument("--gamepad-wz-sign", type=float, choices=(-1.0, 1.0), default=-1.0,
                        help="wz 轴方向（默认 -1）")
    parser.add_argument("--gamepad-deadman", action="store_true",
                        help=f"仅按住 LB（Linux 按钮码 {BTN_TL}）时接受非零指令")
    supervision = parser.add_mutually_exclusive_group()
    supervision.add_argument("--supervisor", action="store_true",
                             help="启用起身/行走状态机（默认已启用，保留旧命令兼容）")
    supervision.add_argument("--direct-policy", action="store_true",
                             help="跳过起身，站立出生并直接执行策略；用于旧命令兼容/对拍")
    parser.add_argument("--auto-init", action="store_true",
                        help="自动触发起身（无手柄时默认自动；手柄模式下可跳过 RB 等待）")
    parser.add_argument("--no-realtime", action="store_true", help="关闭实时限速，尽快完成仿真")
    args = parser.parse_args(argv)
    if not args.list_gamepads and args.policy is None:
        parser.error("需要提供 ONNX 策略文件")
    if (not 0 <= args.difficulty <= 1 or not 0.0 <= args.gamepad_deadzone < 1.0
            or not np.isfinite([args.seconds, args.gamepad_deadzone, *args.command]).all()
            or args.seconds <= 0):
        parser.error("难度须在 [0,1]，时长须为正，指令与时长须为有限数，死区须在 [0,1) 内")
    return parser, args


def main(argv=None):
    parser, args = _parse_args(argv)
    if args.list_gamepads:
        devices = enumerate_gamepads()
        if not devices:
            print("没有找到 Linux input 游戏手柄。")
            return 1
        for index, device in enumerate(devices):
            print(f"[{index}] {device.label}")
        return 0
    use_gamepad = args.gamepad or args.gamepad_device is not None or args.gamepad_index is not None
    if args.direct_policy and (use_gamepad or args.auto_init):
        parser.error("--direct-policy 不能与手柄或 --auto-init 同用")
    session = load_policy(args.policy)
    if args.verify:
        print("PyTorch 与 ONNX 最大绝对差", verify(session, args.policy))

    gamepad_context = nullcontext(None)
    if use_gamepad:
        try:
            device = select_gamepad(args.gamepad_device, args.gamepad_index)
        except (RuntimeError, ValueError) as exc:
            print(f"手柄错误：{exc}", file=sys.stderr)
            return 1
        mapping = GamepadMapping(
            vx_axis=args.gamepad_vx_axis,
            vy_axis=args.gamepad_vy_axis,
            wz_axis=args.gamepad_wz_axis,
            vx_sign=args.gamepad_vx_sign,
            vy_sign=args.gamepad_vy_sign,
            wz_sign=args.gamepad_wz_sign,
        )
        gamepad_context = GamepadCommandSource(
            device=device,
            maximum_command=(args.gamepad_max_vx, args.gamepad_max_vy, args.gamepad_max_wz),
            deadzone=args.gamepad_deadzone,
            mapping=mapping,
            deadman_button=BTN_TL if args.gamepad_deadman else None,
            init_button=BTN_TR if not args.direct_policy else None,
        )

    try:
        with gamepad_context as gamepad:
            source_label = f"gamepad ({gamepad.device.label})" if gamepad is not None else "fixed"
            print(
                f"BPX HIM sim2sim: source={source_label}, command={list(args.command)}, "
                f"terrain={args.terrain}, supervisor={'off' if args.direct_policy else 'on'}"
            )
            if gamepad is not None and not args.auto_init:
                print(f"控制流程：机器人以趴姿等待；按下 RB（Linux 按钮码 {BTN_TR}）启动起身。")
            if gamepad is not None:
                print("左摇杆：前后/横移；右摇杆水平：转向；松开摇杆：减速站立。")
            if args.direct_policy:
                command_source = None
                init_request_source = None
            else:
                command_source = gamepad.read if gamepad is not None else None
                init_request_source = (
                    (lambda: True) if (args.auto_init or gamepad is None)
                    else gamepad.consume_init_request
                )
            result = run(args, session, command_source=command_source,
                         init_request_source=init_request_source)
            print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError) as exc:
        if not use_gamepad:
            raise
        print(f"手柄错误：{exc}", file=sys.stderr)
        print("请检查设备节点、轴编号以及 /dev/input/event* 的读取权限。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
