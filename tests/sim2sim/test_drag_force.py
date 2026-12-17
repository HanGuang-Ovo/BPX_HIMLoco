"""检查鼠标拖动外力的线性弹簧、力矩、限幅、箭头和状态栏。"""
from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock

import mujoco
import numpy as np

from bpx_himloco.sim2sim.drag_force import FORCE_RGBA, MAX_FORCE, STIFFNESS, MouseForce
from bpx_himloco.sim2sim.robot import Robot
from bpx_himloco.sim2sim.viewer import update_overlay


class _Viewer:
    """替代被动窗口，仅提供扰动、场景和锁。"""

    def __init__(self, robot):
        self.perturb = mujoco.MjvPerturb()
        self.user_scn = mujoco.MjvScene(robot.model, 100)

    def lock(self):
        return nullcontext()


def _drag(viewer, robot, body, delta, localpos=(0.0, 0.0, 0.0), active=1):
    viewer.perturb.select = body
    viewer.perturb.active = active
    viewer.perturb.localpos[:] = localpos
    viewer.perturb.refpos[:] = robot.data.xipos[body] + np.asarray(delta)


class DragForceTest(TestCase):
    def test_spring_force_is_proportional_and_clears_on_release(self):
        robot = Robot()
        viewer = _Viewer(robot)
        force = MouseForce(robot, viewer)
        body = robot.base_body_id
        _drag(viewer, robot, body, (0.1, -0.05, 0.0))
        force.apply()
        expected = STIFFNESS * np.array([0.1, -0.05, 0.0])
        np.testing.assert_allclose(robot.data.xfrc_applied[body, :3], expected)
        np.testing.assert_allclose(force.force, expected)
        self.assertAlmostEqual(force.magnitude, np.linalg.norm(expected))
        self.assertEqual(force.body_name, "torso")
        other = np.delete(robot.data.xfrc_applied, body, axis=0)
        self.assertEqual(np.abs(other).max(), 0.0)

        _drag(viewer, robot, body, (0.2, 0.0, 0.0))
        force.apply()
        np.testing.assert_allclose(robot.data.xfrc_applied[body, :3], [2 * STIFFNESS * 0.1, 0, 0])

        viewer.perturb.active = 0
        force.apply()
        np.testing.assert_array_equal(robot.data.xfrc_applied, 0.0)
        self.assertEqual(force.magnitude, 0.0)
        self.assertEqual(force.body_name, "")

    def test_grabbed_point_adds_torque_and_rotation_drag_is_ignored(self):
        robot = Robot()
        viewer = _Viewer(robot)
        force = MouseForce(robot, viewer)
        body = robot.base_body_id
        localpos = np.array([0.0, 0.1, 0.0])
        _drag(viewer, robot, body, (0.1, 0.0, 0.0), localpos=localpos)
        force.apply()
        rotation = robot.data.xmat[body].reshape(3, 3)
        point = robot.data.xpos[body] + rotation @ localpos
        expected_force = np.array([STIFFNESS * 0.1, 0.0, 0.0])
        np.testing.assert_allclose(robot.data.xfrc_applied[body, :3], expected_force)
        np.testing.assert_allclose(
            robot.data.xfrc_applied[body, 3:],
            np.cross(point - robot.data.xipos[body], expected_force),
        )
        np.testing.assert_allclose(force.point, point)

        _drag(viewer, robot, body, (0.1, 0.0, 0.0), active=2)
        force.apply()
        np.testing.assert_array_equal(robot.data.xfrc_applied, 0.0)
        self.assertEqual(force.magnitude, 0.0)

    def test_force_is_capped_without_changing_direction(self):
        robot = Robot()
        viewer = _Viewer(robot)
        force = MouseForce(robot, viewer)
        _drag(viewer, robot, robot.base_body_id, (5.0, 0.0, 0.0))
        force.apply()
        self.assertAlmostEqual(force.magnitude, MAX_FORCE)
        np.testing.assert_allclose(force.force, [MAX_FORCE, 0.0, 0.0])

    def test_arrow_geometry_and_overlay_text(self):
        robot = Robot()
        viewer = _Viewer(robot)
        force = MouseForce(robot, viewer)
        _drag(viewer, robot, robot.base_body_id, (0.1, 0.0, 0.0))
        force.apply()
        force.draw(viewer)
        scene = viewer.user_scn
        self.assertEqual(scene.ngeom, 1)
        self.assertEqual(scene.geoms[0].type, mujoco.mjtGeom.mjGEOM_ARROW)
        np.testing.assert_allclose(scene.geoms[0].rgba, FORCE_RGBA)
        np.testing.assert_allclose(scene.geoms[0].pos, force.point)

        viewer.perturb.active = 0
        force.apply()
        force.draw(viewer)
        self.assertEqual(scene.ngeom, 0)

        _drag(viewer, robot, robot.base_body_id, (0.1, 0.0, 0.0))
        force.apply()
        mock_view = Mock()
        update_overlay(mock_view, robot, [0, 0, 0], np.zeros(12), np.zeros(12),
                       "stand", "stand.onnx", "policy", force=force)
        _, _, left, right = mock_view.set_texts.call_args.args[0][0]
        info = dict(zip(left.splitlines(), right.splitlines(), strict=True))
        self.assertIn("20.00 N", info["drag force"])
        self.assertIn("(+20.0, +0.0, +0.0) N", info["drag force"])
        self.assertIn("torso", info["drag force"])

        idle = Mock()
        update_overlay(idle, robot, [0, 0, 0], np.zeros(12), np.zeros(12),
                       "stand", "stand.onnx", "policy", force=MouseForce(robot, viewer))
        _, _, left, right = idle.set_texts.call_args.args[0][0]
        info = dict(zip(left.splitlines(), right.splitlines(), strict=True))
        self.assertIn("Ctrl + right drag", info["drag force"])
