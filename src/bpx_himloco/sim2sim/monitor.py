"""两个控制模式共用的只读监控，曲线采样与 viewer 刷新独立。"""
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
import sys

from .drag_force import MouseForce
from .logger import open_log, write_step
from .viewer import open_viewer, update_overlay


def _open_plot(stack, chart, viewer):
    try:
        return stack.enter_context(chart)
    except RuntimeError as exc:
        # Tk 缺失时仍可使用 MuJoCo 主窗口。仅请求曲线时保留启动错误。
        if not viewer:
            raise
        print(f"{exc}，此次仿真跳过该曲线。", file=sys.stderr)
        return None


@contextmanager
def open_monitor(args, robot):
    """按需加载绘图后端，启动失败或仿真异常时关闭已打开的资源。"""
    with ExitStack() as stack:
        monitor = Monitor(args, robot)
        ctrl = robot.control
        if getattr(args, "torque_plot", False):
            from .torque_plot import TorquePlot
            chart = TorquePlot(robot.joint_names, robot.policy_pd["torque_limit"], ctrl["dt"], args.torque_window)
            monitor.torque = _open_plot(stack, chart, args.viewer)
        if getattr(args, "velocity_plot", False):
            from .velocity_plot import VelocityPlot
            chart = VelocityPlot(ctrl["dt"], args.velocity_window)
            monitor.velocity = _open_plot(stack, chart, args.viewer)
        if args.viewer:
            monitor.viewer = stack.enter_context(open_viewer(robot))
            monitor.mouse_force = MouseForce(robot, monitor.viewer)
        if getattr(args, "log", None):
            monitor.writer = stack.enter_context(open_log(args.log, robot.joint_names))
        yield monitor


class Monitor:
    def __init__(self, args, robot):
        self.robot = robot
        self.policy_name = Path(getattr(args, "policy", None) or "policy").name
        self.follow_camera = getattr(args, "follow_camera", True)
        self.overlay = getattr(args, "overlay", True)
        self.viewer = self.torque = self.velocity = self.writer = None
        self.mouse_force = None

    def physics_lock(self):
        """物理步与窗口自带的扰动力写入互斥，无窗口时为无操作。"""
        if self.viewer is None:
            return nullcontext()
        return self.viewer.lock()

    def apply_force(self):
        """在 physics_lock() 内、robot.step() 前调用。"""
        if self.mouse_force is not None:
            self.mouse_force.apply()

    def sample(self, command, action, target, mode, controller):
        """必须在 mj_step 后读取实际关节力矩，不能用 PD 指令代替。"""
        robot = self.robot
        if self.torque is not None or self.writer is not None:
            torque = robot.actuator_torque()
            if self.torque is not None:
                self.torque.publish(robot.data.time, torque, mode)
        if self.velocity is not None or self.writer is not None:
            linear, angular = robot.base_velocity_body()
            if self.velocity is not None:
                self.velocity.publish(robot.data.time, command, (linear[0], linear[1], angular[2]), mode)
        if self.writer is not None:
            write_step(self.writer, robot, mode, controller, self.policy_name, command,
                       linear, angular, target, action, torque)

    def render(self, command, action, mode, controller):
        if not self.viewer.is_running():
            return False
        if self.follow_camera:
            self.viewer.cam.lookat[:] = self.robot.data.qpos[:3]
        if self.mouse_force is not None:
            self.mouse_force.draw(self.viewer)
        if self.overlay:
            update_overlay(self.viewer, self.robot, command, action, self.robot.actuator_torque(),
                           mode, self.policy_name, controller, force=self.mouse_force)
        self.viewer.sync()
        return True
