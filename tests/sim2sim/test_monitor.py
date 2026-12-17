"""用真实 MuJoCo 物理步和替代窗口检查两种模式，无需桌面或模型文件。"""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from bpx_himloco.contract import JOINTS, LEGS
from bpx_himloco.sim2sim.cli import _parse_args
from bpx_himloco.sim2sim.robot import Robot
from bpx_himloco.sim2sim.runner import run
from bpx_himloco.sim2sim.velocity_plot import VelocityPlot
from bpx_himloco.sim2sim.viewer import update_overlay


def parse(*flags):
    return _parse_args(list(flags))[1]


class MonitorTest(unittest.TestCase):
    def test_cli_precedence(self):
        default = parse()
        self.assertTrue(default.viewer and default.torque_plot and default.overlay and default.follow_camera)
        self.assertFalse(default.velocity_plot)
        legacy = parse("legacy.onnx")
        self.assertFalse(legacy.viewer or legacy.torque_plot or legacy.velocity_plot)
        args = parse("--policy", "new.onnx", "--no-viewer", "--velocity-plot", "--velocity-window", "6")
        self.assertEqual(args.policy, Path("new.onnx"))
        self.assertEqual(args.config, default.config)
        self.assertFalse(args.torque_plot)
        self.assertTrue(args.velocity_plot)
        self.assertEqual(args.velocity_window, 6)
        self.assertFalse(parse("--viewer", "--no-torque-plot").torque_plot)
        for flags in (("--velocity-window", "nan"), ("--torque-window", "31"),
                      ("a.onnx", "--policy", "b.onnx")):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(*flags)
        with self.assertRaises(ValueError):
            VelocityPlot(.005, 0)

    def test_plot_and_log_read_physics_steps(self):
        for direct in (True, False):
            with self.subTest(direct=direct), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "log/run.csv"
                args = parse("example.onnx", "--direct-policy" if direct else "--supervisor",
                             "--seconds", ".04", "--command", ".3", "-.2", ".4", "--no-realtime",
                             "--log", str(path), "--torque-plot", "--velocity-plot")
                robot = Robot()
                session = Mock()
                session.get_modelmeta.return_value.custom_metadata_map = {}
                session.run.return_value = [np.linspace(-.4, .4, 12, dtype=np.float32)[None]]
                original = robot.apply_control

                def wrong_pd_estimate(*args, **kwargs):
                    target, _ = original(*args, **kwargs)
                    return target, np.full(12, 999.)

                def check_torque(t, values, mode):
                    self.assertEqual(t, robot.data.time)
                    self.assertEqual(mode, "direct" if direct else "waiting_init")
                    np.testing.assert_array_equal(values, robot.data.qfrc_actuator[robot.dq])

                def check_velocity(t, command, actual, mode):
                    self.assertEqual(t, robot.data.time)
                    linear, angular = robot.base_velocity_body()
                    np.testing.assert_allclose(actual, (*linear[:2], angular[2]))
                    np.testing.assert_allclose(command, [.3, -.2, .4] if direct else np.zeros(3))

                with (patch("bpx_himloco.sim2sim.runner.Robot", return_value=robot),
                      patch.object(robot, "apply_control", side_effect=wrong_pd_estimate),
                      patch("bpx_himloco.sim2sim.torque_plot.TorquePlot") as torque,
                      patch("bpx_himloco.sim2sim.velocity_plot.VelocityPlot") as velocity,
                      redirect_stdout(io.StringIO())):
                    forces = torque.return_value.__enter__.return_value.publish
                    speeds = velocity.return_value.__enter__.return_value.publish
                    forces.side_effect, speeds.side_effect = check_torque, check_velocity
                    run(args, session)
                self.assertEqual(forces.call_count, 8)
                self.assertEqual(speeds.call_count, 8)
                self.assertEqual(session.run.call_count, 2 if direct else 0)
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                np.testing.assert_allclose([float(row["time"]) for row in rows], np.arange(1, 9) * .005)
                np.testing.assert_allclose(
                    [float(rows[-1][f"{leg}_normal_force_n"]) for leg in LEGS],
                    robot.foot_normal_forces(),
                )
                for row, call in zip(rows, forces.call_args_list):
                    self.assertEqual(row["policy"], "example.onnx")
                    self.assertEqual(row["behavior_mode"], call.args[2])
                    self.assertEqual(row["terrain_region"], "flat")
                    np.testing.assert_allclose([float(row["torque_" + j]) for j in JOINTS], call.args[1])
                args.torque_plot = args.velocity_plot = False
                with self.assertRaises(FileExistsError):
                    run(args, session)

    def test_foot_forces_are_in_leg_order(self):
        robot = Robot()
        for leg in LEGS:
            robot.reset()
            robot.data.qpos[2] = .375
            robot.data.qpos[robot.q[JOINTS.index(f"{leg}_knee_joint")]] = -2.4
            mujoco.mj_forward(robot.model, robot.data)
            self.assertEqual(robot.feet_in_contact(), 3)
            self.assertEqual((robot.foot_normal_forces() > 1).tolist(), [name != leg for name in LEGS])

    def test_overlay_and_ground_region(self):
        robot = Robot("stairs")
        self.assertEqual(robot.ground_surface()[1], "flat")
        robot.data.qpos[0] = 1.08
        mujoco.mj_forward(robot.model, robot.data)
        self.assertEqual(robot.ground_surface()[1], "stairs")
        view = Mock()
        update_overlay(view, robot, [.2, 0, .1], np.ones(12), np.arange(12), "walk", "walk.onnx", "policy")
        _, _, left, right = view.set_texts.call_args.args[0][0]
        info = dict(zip(left.splitlines(), right.splitlines(), strict=True))
        self.assertEqual(info["policy"], "walk.onnx")
        self.assertEqual(info["terrain region"], "stairs")
        self.assertEqual(info["|torque|max"], "11.000 Nm")
        self.assertEqual(Robot("downhill").ground_surface()[1], "platform")
