"""HIMLoco 闭环，直接策略按控制步评分，状态机按物理步推进起身轨迹。"""
import time

import numpy as np

from ..contract import ACTIONS, DEFAULT
from ..runtime.init_controller import quintic
from ..runtime.policy import policy_settings
from ..runtime.supervisor import BehaviorMode, BehaviorSupervisor, SupervisorState
from ..runtime.transition import ActionBlender
from .config import DEFAULT_MJCF
from .init_controller import FootTrajectoryInit
from .monitor import open_monitor
from .robot import PRONE, Robot


def _velocity_vector(robot):
    linear, angular = robot.base_velocity_body()
    return np.array([linear[0], linear[1], angular[2]])


def _run_direct(args, session, robot, settings):
    """旧版直接策略闭环：站立出生，固定指令，检查倾角限制。"""
    ctrl = settings["control"]
    dt = ctrl["dt"] * ctrl["decimation"]
    errors = []
    status = "completed"
    with open_monitor(args, robot) as monitor:
        start = time.monotonic()
        for i in range(round(args.seconds / dt)):
            history = robot.observe(args.command)
            action = session.run(["action"], {"history": history})[0][0]
            for _ in range(ctrl["decimation"]):
                with monitor.physics_lock():
                    target, _ = robot.apply_control(action)
                    monitor.apply_force()
                    robot.step()
                monitor.sample(args.command, action, target, "direct", "policy")
            # 以下测量只用于评分和相机，不写回策略输入。
            errors.append(_velocity_vector(robot) - args.command)
            if monitor.viewer:
                if not monitor.render(args.command, action, "direct", "policy"):
                    status = "closed"
                    break
                if not getattr(args, "no_realtime", False):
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
    supervisor = BehaviorSupervisor(getattr(args, "supervisor_config", None))
    supervisor.init_available = True
    # 与 DreamWaQ MuJoCo 一致：不因跌倒/倾角自动停机，便于继续观察和再次控制。
    supervisor.pose_protection = False
    supervisor.reset()
    init_controller = FootTrajectoryInit(robot, getattr(args, "init_controller", None))
    init_config = init_controller.config
    waiting_action = (np.asarray(PRONE, dtype=np.float64) - np.asarray(DEFAULT, dtype=np.float64))
    waiting_action = waiting_action / ctrl["action_scale"]
    waiting_action = np.clip(waiting_action, -ctrl["action_clip"], ctrl["action_clip"]).astype(np.float32)
    robot.previous = waiting_action.copy()

    raw_command = np.asarray(args.command, dtype=np.float32).copy()
    command = raw_command.copy()
    action = waiting_action.copy()
    errors = []
    status = "completed"
    active = None  # None / "waiting" / "init" / "policy"
    policy_steps = 0
    blender = ActionBlender(ACTIONS, supervisor.config.action_blend_duration)
    waiting_gains = np.array([ctrl["kp"], ctrl["kd"]], dtype=np.float64)
    policy_gains = np.array([robot.policy_pd["kp"], robot.policy_pd["kd"]], dtype=np.float64)
    init_gains = np.array([init_config.stiffness, init_config.damping], dtype=np.float64)
    gains = waiting_gains.copy()
    gain_start = gains.copy()
    gain_started_at = 0.0
    realtime = not getattr(args, "no_realtime", False)

    def apply_control():
        nonlocal gains
        if active == "init":
            desired, limit = init_gains, init_config.torque_limit
        elif active == "waiting":
            desired, limit = waiting_gains, ctrl["torque_limit"]
        else:
            desired, limit = policy_gains, None
        blend = supervisor.config.action_blend_duration
        elapsed = float(robot.data.time) - gain_started_at
        alpha = quintic(elapsed / blend) if blend else 1.0
        gains = gain_start + alpha * (desired - gain_start)
        return robot.apply_control(
            action, stiffness=float(gains[0]), damping=float(gains[1]),
            torque_limit=limit,
        )

    next_print_time = 0.0
    with open_monitor(args, robot) as monitor:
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
                    controller_name = "init_pd"
                elif decision.mode == BehaviorMode.WAITING_INIT:
                    selected = "waiting"
                    controller_name = "prone_hold"
                else:
                    selected = "policy"
                    controller_name = "policy"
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
            with monitor.physics_lock():
                target, torque = apply_control()
                monitor.apply_force()
                robot.step()

            monitor.sample(command, action, target, behavior_mode, controller_name)
            if monitor.viewer and not monitor.render(command, action, behavior_mode, controller_name):
                status = "closed"
                break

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
    robot = Robot(
        args.terrain, args.difficulty, args.seed, settings,
        mjcf=getattr(args, "mjcf", DEFAULT_MJCF),
        mixed=getattr(args, "mixed", None),
        spawn_y=getattr(args, "spawn_y", 0.0),
        policy_pd=getattr(args, "policy_pd", None),
    )
    pd = robot.policy_pd
    source = "TOML 覆盖" if getattr(args, "policy_pd", None) is not None else "模型参数"
    print(f"策略 PD（{source}）Kp={pd['kp']:g}  Kd={pd['kd']:g}  力矩上限={pd['torque_limit']:g} N·m")
    if getattr(args, "direct_policy", False):
        return _run_direct(args, session, robot, settings)
    return _run_supervised(args, session, robot, settings, command_source, init_request_source)
