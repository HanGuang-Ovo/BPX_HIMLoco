"""不需要 PyTorch 或显卡，直接用真实 BPX 模型检查策略两端约定。"""
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import math
import mujoco
import numpy as np

from bpx_him.contract import (
    ACTIONS, DECIMATION, DEFAULT, DT, FORMAT, FRAME, LIMIT, LEGACY_DEPLOYMENT,
)
from bpx_him.sim2sim import Robot, TERRAINS
from bpx_himloco.sim2sim.gamepad import AxisCalibration, GamepadMapping
from bpx_himloco.sim2sim.init_controller import FootTrajectoryInit
from bpx_himloco.sim2sim.mujoco_runner import PRONE, _parse_args, run
from bpx_himloco.sim2sim.supervisor import (
    BehaviorMode, BehaviorSupervisor, SupervisorState,
)


class _FakeMeta:
    custom_metadata_map = {
        "contract": FORMAT,
        "deployment": json.dumps(LEGACY_DEPLOYMENT),
    }


class _ZeroSession:
    """替代 ONNX session，返回零动作，用于离线检查起身与状态机闭环。"""

    def get_modelmeta(self):
        return _FakeMeta()

    def run(self, _names, feeds):
        history = feeds["history"]
        self.assert_shape = history.shape[1]
        return [np.zeros((1, ACTIONS), dtype=np.float32)]


class SimulationTest(unittest.TestCase):
    def test_robot_observation(self):
        r = Robot()
        np.testing.assert_allclose(r.data.qpos[r.q], DEFAULT)
        self.assertEqual(r.motors, [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
        r.data.qvel[3:6] = [1, -2, 3]
        r.data.qvel[r.dq] = np.arange(12)
        a = r.observe([0.25, 0.1, 0.8]).copy()
        np.testing.assert_allclose(a[0, :9], [0.5, 0.2, 0.2, 0.25, -0.5, 0.75, 0, 0, -1])
        np.testing.assert_allclose(a[0, 21:33], 0.05 * np.arange(12))
        self.assertFalse(a[0, FRAME:].any())
        # 改变真线速度不应影响输入。同时检查前一次历史落在第二帧。
        r.data.qvel[:3] = [3, 4, 5]
        b = r.observe([0.25, 0.1, 0.8])
        np.testing.assert_equal(a[0, :FRAME], b[0, :FRAME])
        np.testing.assert_equal(a[0, :FRAME], b[0, FRAME:2*FRAME])

    def test_deployment_settings(self):
        settings = deepcopy(LEGACY_DEPLOYMENT)
        settings["history_length"] = 4
        settings["control"].update(dt=0.002, decimation=5, action_clip=0.75, cmd_scale=[3.0, 2.0, 1.0])
        r = Robot(settings=settings)
        obs = r.observe([1, 0, 0])
        self.assertEqual(obs.shape, (1, 180))
        self.assertEqual(obs[0, 0], 3.0)
        r.advance(np.ones(ACTIONS))
        np.testing.assert_equal(r.previous, 0.75)
        self.assertAlmostEqual(r.data.time, 0.01)

    def test_scenes(self):
        for name in TERRAINS:
            with self.subTest(terrain=name):
                r = Robot(name)
                for _ in range(10):
                    r.advance(np.zeros(ACTIONS))
                self.assertAlmostEqual(r.data.time, 10 * DT * DECIMATION)
                self.assertGreater(r.rotation()[2, 2], 0.98)
                r.advance(np.full(ACTIONS, 10.))
                self.assertLessEqual(abs(r.data.ctrl).max(), LIMIT)
                np.testing.assert_equal(r.observe([0, 0, 0])[0, 33:45], 5.)

    def test_prone_reset_and_ground_queries(self):
        r = Robot()
        r.reset(prone=True)
        np.testing.assert_allclose(r.data.qpos[r.q], PRONE)
        self.assertAlmostEqual(r.ground_height(), 0.0, places=6)
        self.assertAlmostEqual(r.base_height(), 0.133, places=3)
        self.assertAlmostEqual(r.tilt_angle(), 0.0, places=6)
        self.assertEqual(r.feet_in_contact(), 4)
        # 下行地形起点是抬高的平台，地面查询应命中平台而不是 z=0 地板。
        for name in TERRAINS:
            with self.subTest(terrain=name):
                robot = Robot(name, difficulty=0.3)
                robot.reset(prone=True)
                self.assertAlmostEqual(robot.base_height(), 0.133, places=3)
                self.assertEqual(robot.feet_in_contact(), 4)
                self.assertGreaterEqual(robot.ground_height(), 0.0)

    def test_init_fk_ik_against_mujoco(self):
        r = Robot()
        r.reset(prone=True)
        controller = FootTrajectoryInit(r)
        kin = controller.kinematics
        rng = np.random.default_rng(174)
        for _ in range(10):
            q = np.empty(12)
            q[kin.indices] = rng.uniform([-0.2, 0.7, -2.6], [0.2, 1.1, -1.2], (4, 3))
            r.data.qpos[r.q] = q
            mujoco.mj_forward(r.model, r.data)
            rotation = r.data.xmat[r.base_body_id].reshape(3, 3)
            actual = np.array([
                (r.data.xpos[r.model.body(f"{leg}_toe_link").id]
                 - r.data.xpos[r.model.body(f"{leg}_hip_link").id]) @ rotation
                for leg in ("fl", "fr", "hl", "hr")
            ])
            np.testing.assert_allclose(kin.forward(q), actual, atol=1e-12)
            np.testing.assert_allclose(kin.inverse(actual), q, atol=1e-12)

    def test_supervisor_wait_init_stand_walk_stopping(self):
        supervisor = BehaviorSupervisor(init_available=True, pose_protection=False)
        supervisor.reset()
        decision = supervisor.update((0, 0, 0), SupervisorState(0.133, 0, 0, 0), 0.02)
        self.assertEqual(decision.mode, BehaviorMode.WAITING_INIT)
        supervisor.update((0, 0, 0), SupervisorState(0.133, 0, 0, 0), 0.02, init_requested=True)
        self.assertEqual(supervisor.mode, BehaviorMode.INIT)
        # 轨迹未完成时即便高度已恢复也不会确认站立。
        for _ in range(40):
            supervisor.update((0, 0, 0), SupervisorState(0.40, 0, 0, 0, 4, False), 0.02)
        self.assertEqual(supervisor.mode, BehaviorMode.INIT)
        for _ in range(30):
            decision = supervisor.update((0, 0, 0), SupervisorState(0.40, 0, 0, 0, 4, True), 0.02)
        self.assertEqual(decision.mode, BehaviorMode.STAND)
        for _ in range(10):
            decision = supervisor.update((0.5, 0, 0), SupervisorState(0.40, 0, 0, 0), 0.02)
        self.assertEqual(decision.mode, BehaviorMode.WALK)
        self.assertGreater(np.linalg.norm(decision.command), 0.0)
        modes = []
        for _ in range(50):
            decision = supervisor.update((0, 0, 0), SupervisorState(0.40, 0, 0, 0), 0.02)
            modes.append(decision.mode)
            if decision.mode in (BehaviorMode.STOPPING, BehaviorMode.STAND):
                np.testing.assert_allclose(decision.command, 0.0)
        self.assertIn(BehaviorMode.STOPPING, modes)
        self.assertEqual(modes[-1], BehaviorMode.STAND)

    def test_supervised_closed_loop_auto_init(self):
        parser, args = _parse_args([
            "unused.onnx", "--seconds", "6", "--command", "0.4", "0", "0", "--no-realtime",
        ])
        self.assertEqual(args.terrain, "flat")
        output = io.StringIO()
        session = _ZeroSession()
        with redirect_stdout(output):
            result = run(args, session, init_request_source=lambda: True)
        self.assertEqual(result["status"], "completed")
        self.assertAlmostEqual(result["seconds"], 6.0, places=6)
        self.assertEqual(session.assert_shape, FRAME * LEGACY_DEPLOYMENT["history_length"])
        text = output.getvalue()
        self.assertIn("mode=init", text)
        self.assertIn("mode=walk", text)

    def test_gamepad_axis_calibration(self):
        calibration = AxisCalibration(minimum=-32768, maximum=32767, flat=0)
        self.assertEqual(calibration.normalize(0, 0.1), 0.0)
        self.assertEqual(calibration.normalize(-500, 0.1), 0.0)
        self.assertAlmostEqual(calibration.normalize(32767, 0.1), 1.0, places=5)
        self.assertAlmostEqual(calibration.normalize(-32768, 0.1), -1.0, places=5)
        self.assertAlmostEqual(calibration.normalize(16384, 0.1), (16384.5 / 32767.5 - 0.1) / 0.9, places=5)
        mapping = GamepadMapping()
        self.assertEqual(mapping.axes, (1, 0, 3))
        self.assertEqual(mapping.signs, (-1.0, -1.0, -1.0))


if __name__ == "__main__":
    unittest.main()
