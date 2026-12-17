"""不需要 PyTorch 或显卡，直接用真实 BPX 模型检查策略两端约定。"""
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
import mujoco
import numpy as np

from bpx_him.contract import (
    ACTIONS, DECIMATION, DEFAULT, DT, FORMAT, FRAME, LIMIT, LEGACY_DEPLOYMENT,
)
from bpx_him.sim2sim import Robot, TERRAINS
from bpx_himloco.sim2sim.config import (
    COMPLEX_TERRAIN_KINDS, DEFAULT_CONFIG, ROOT, MixedTerrainConfig,
)
from bpx_himloco.sim2sim.terrain import complex_lanes, stair_lanes
from bpx_himloco.runtime.gamepad import AxisCalibration, GamepadMapping
from bpx_himloco.sim2sim.init_controller import FootTrajectoryInit
from bpx_himloco.sim2sim.mujoco_runner import PRONE, _parse_args, main, run
from bpx_himloco.runtime.supervisor import (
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


class SimConfigTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.toml"

    def parse(self, source, *flags):
        self.path.write_text(source, encoding="utf-8")
        return _parse_args(["--config", str(self.path), *flags])[1]

    def test_default_and_legacy(self):
        configured = _parse_args([])[1]
        self.assertEqual(configured.config, DEFAULT_CONFIG)
        self.assertTrue(configured.policy.is_absolute())
        self.assertTrue(configured.mjcf.is_file())
        legacy = _parse_args(["other.onnx"])[1]
        self.assertEqual(legacy.policy, Path("other.onnx"))
        self.assertFalse(legacy.viewer or legacy.gamepad)
        self.assertEqual(legacy.seconds, 10)
        self.assertTrue(_parse_args(["--config", "missing.toml", "--list-gamepads"])[1].list_gamepads)
        self.assertIsNone(legacy.policy_pd)

    def test_policy_pd_override(self):
        source = """
        [paths]
        policy = "test.onnx"
        [policy_pd]
        override = false
        kp = 40
        kd = 1.5
        torque_limit = 22
        """
        self.assertIsNone(self.parse(source).policy_pd)
        args = self.parse(source.replace("false", "true"))
        self.assertEqual(args.policy_pd, dict(kp=40., kd=1.5, torque_limit=22.))
        self.assertEqual(args.init_controller.stiffness, 80.)
        for invalid in ('override = 1', 'kp = 0', 'kd = -1', 'kp = nan',
                        'torque_limit = 0', 'torque_limit = 31'):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse('[paths]\npolicy = "test.onnx"\n[policy_pd]\n' + invalid)

    def test_config_and_overrides(self):
        source = """
        [paths]
        policy = "models/demo.onnx"
        [simulation]
        duration = 42
        viewer = true
        realtime = false
        verify = true
        [terrain]
        kind = "boxes"
        difficulty = 0.25
        seed = 7
        [command]
        linear_x = 0.3
        angular_z = -0.2
        [gamepad]
        enabled = true
        device = "/dev/input/event7"
        [init_controller]
        duration = 5.0
        [supervisor]
        command_scale = [1, 1, 2]
        """
        args = self.parse(source)
        self.assertEqual(args.policy, ROOT / "models/demo.onnx")
        self.assertEqual((args.terrain, args.difficulty, args.seed), ("boxes", .25, 7))
        self.assertEqual(args.command, [.3, 0, -.2])
        self.assertEqual(args.init_controller.duration, 5)
        self.assertEqual(args.supervisor_config.command_scale, (1, 1, 2))
        self.assertTrue(args.gamepad and args.no_realtime and args.viewer and args.verify)
        self.assertEqual(args.gamepad_device, Path("/dev/input/event7"))
        args = self.parse(source, "cli.onnx", "--seconds", "2", "--no-viewer", "--realtime",
                          "--no-verify", "--terrain", "stairs", "--gamepad-index", "0")
        self.assertEqual((args.policy, args.seconds, args.terrain), (Path("cli.onnx"), 2, "stairs"))
        self.assertFalse(args.viewer or args.no_realtime or args.verify)
        self.assertIsNone(args.gamepad_device)
        self.assertEqual(args.gamepad_index, 0)
        self.assertFalse(self.parse(source, "--no-gamepad").gamepad)
        self.assertFalse(self.parse(source, "--command", "0", "0", "0").gamepad)
        self.assertFalse(self.parse(source, "--direct-policy").gamepad)

    def test_gamepad_config_reaches_runner(self):
        self.path.write_text("""
        [paths]
        policy = "fake.onnx"
        [gamepad]
        enabled = true
        index = 2
        deadzone = 0.2
        max_vx = 0.6
        wz_sign = 1
        """, encoding="utf-8")
        module = "bpx_himloco.sim2sim.cli"
        with patch.object(Path, "is_file", return_value=True), patch(module + ".load_policy"), \
                patch(module + ".select_gamepad") as select, patch(module + ".GamepadCommandSource") as source, \
                patch(module + ".run", return_value={}) as simulate, redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--config", str(self.path)]), 0)
        select.assert_called_once_with(None, 2)
        self.assertEqual(source.call_args.kwargs["mapping"].wz_sign, 1)
        self.assertEqual(source.call_args.kwargs["maximum_command"], (.6, .5, 1.))
        self.assertEqual(source.call_args.kwargs["deadzone"], .2)
        self.assertEqual(simulate.call_args.kwargs["command_source"], source.return_value.__enter__().read)

    def test_invalid_toml(self):
        for invalid in ('[simulation]\nviewer = "false"', '[terrain]\nkind = "ice"',
                        '[terrain]\ndifficulty = 2', '[simulation]\nduration = nan',
                        '[init_controller]\nsupport_duration = 5', '[gamepad]\nvx_sign = 0',
                        '[gamepad]\nindex = 1\ndevice = "/dev/input/event1"',
                        '[supervisor]\ncommand_scale = [1, 0, 1]', '[typo]', '[command]\nlinar_x = 1'):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse('[paths]\npolicy = "test.onnx"\n' + invalid)



    def test_mixed_terrain_config_and_spawn(self):
        source = """
        [paths]
        policy = "mixed.onnx"
        [terrain]
        kind = "mixed"
        seed = 9
        complex_sections = ["ramps", "blocks"]
        complex_scale = 0.5
        step_heights = [0.04, 0.10]
        step_count = 3
        step_width = 0.25
        stair_width = 1.5
        platform_width = 1.0
        """
        args = self.parse(source)
        self.assertEqual(args.terrain, "mixed")
        self.assertEqual(args.mixed.complex_sections, ("ramps", "blocks"))
        self.assertEqual(args.mixed.complex_scale, .5)
        self.assertEqual(args.mixed.step_heights, (.04, .10))
        self.assertEqual(args.mixed.step_count, 3)
        self.assertEqual((args.mixed.step_width, args.mixed.stair_width, args.mixed.platform_width),
                         (.25, 1.5, 1.0))
        self.assertEqual(args.spawn_y, 0.0)
        self.assertEqual(self.parse(source, "--terrain-section", "blocks").spawn_y, 7.5)
        self.assertEqual(self.parse(source, "--stair-level", "2").spawn_y, -6.75)
        for invalid in (
            '--terrain-section waves', '--stair-level 3', '--complex-scale 3',
            '--step-heights 0.1 0.05', '--terrain stairs --stair-level 1',
        ):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(source, *invalid.split())

    def test_invalid_mixed_toml(self):
        for invalid in (
            '[terrain]\ncomplex_scale = 3', '[terrain]\ncomplex_scale = nan',
            '[terrain]\ncomplex_sections = ["ramps", "ramps"]',
            '[terrain]\ncomplex_sections = ["unknown"]',
            '[terrain]\nstep_heights = [0.1, 0.05]', '[terrain]\nstep_heights = []',
            '[terrain]\nstep_count = 0', '[terrain]\nstair_width = 0',
            '[terrain]\nstep_width = []', '[terrain]\nstep_width = [0.3, 0]',
            '[terrain]\nstep_width = [0.15, 0.15]', '[terrain]\nstep_width = [0.15, 5.0]',
            '[terrain]\nstep_width = [0.3, 0.15]\nstair_width = 7.0',
        ):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse('[paths]\npolicy = "test.onnx"\n' + invalid)

class SimulationTest(unittest.TestCase):
    def test_policy_pd_torque_and_init_isolation(self):
        settings = deepcopy(LEGACY_DEPLOYMENT)
        settings["control"]["torque_limit"] = 25.
        robot = Robot(settings=settings, policy_pd=dict(kp=40., kd=1.5, torque_limit=12.))
        robot.data.qvel[robot.dq] = 2.
        action = np.array([.25, 1., -1.] * 4)
        _, torque = robot.apply_control(action)
        np.testing.assert_allclose(torque, [2., 12., -12.] * 4)
        _, torque = robot.apply_control(action, stiffness=80., damping=2., torque_limit=30.)
        np.testing.assert_allclose(torque, [6., 25., -25.] * 4)
        self.assertEqual(settings["control"]["kp"], LEGACY_DEPLOYMENT["control"]["kp"])
        self.assertEqual(settings["control"]["torque_limit"], 25.)
        capped = Robot(settings=settings, policy_pd=dict(kp=40., kd=1.5, torque_limit=30.))
        self.assertEqual(capped.policy_pd["torque_limit"], 25.)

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


    def test_mixed_scene_layout_and_regions(self):
        mixed = MixedTerrainConfig(seed=7, step_width=.30, complex_sections=COMPLEX_TERRAIN_KINDS)
        robot = Robot("mixed", mixed=mixed)
        self.assertEqual(robot.ground_surface()[1], "LEVEL 0 / FLAT")
        self.assertAlmostEqual(robot.ground_height(), 0.0, places=6)
        lane = stair_lanes(mixed)[0]
        stairs = Robot("mixed", mixed=mixed, spawn_y=lane.y)
        stairs.reset(prone=True)
        self.assertAlmostEqual(stairs.data.qpos[1], lane.y)
        self.assertAlmostEqual(stairs.base_height(), 0.133, places=3)
        self.assertEqual(stairs.feet_in_contact(), 4)
        self.assertEqual(stairs.ground_surface()[1], "STAIRS 1 / APPROACH")
        stairs.data.qpos[0] = 2.1
        mujoco.mj_forward(stairs.model, stairs.data)
        self.assertEqual(stairs.ground_surface()[1], "STAIRS 1 / 3 cm")
        complex_lane = next(lane for lane in complex_lanes(mixed) if lane.kind == "blocks")
        blocks = Robot("mixed", mixed=mixed, spawn_y=complex_lane.y)
        self.assertEqual(blocks.ground_surface()[1], "BLOCKS / APPROACH")
        blocks.data.qpos[0] = 3.0
        mujoco.mj_forward(blocks.model, blocks.data)
        self.assertEqual(blocks.ground_surface()[1], "COMPLEX / BLOCKS")
        self.assertGreater(blocks.ground_height(), 0.0)

    def test_mixed_tread_groups(self):
        path = DEFAULT_CONFIG.with_name("bpx_mixed.toml")
        _, args = _parse_args(["--config", str(path), "--stair-level", "5"])
        self.assertEqual(args.spawn_y, -16.5)
        lanes = stair_lanes(args.mixed)
        self.assertEqual(lanes, stair_lanes(MixedTerrainConfig()))
        self.assertEqual(len(lanes), 6)
        robot = Robot("mixed", mixed=args.mixed)
        for lane, depth, rise in zip(lanes, [.30] * 3 + [.15] * 3, [.03, .08, .15] * 2):
            with self.subTest(lane=lane.level):
                self.assertEqual(lane.y, -4.5 - (lane.level - 1) * 3)
                x = 2.0
                for step in (1, 2, 3, 4, 5, 4, 3, 2, 1):
                    width = 1.20 if step == 5 else depth
                    robot.data.qpos[:2] = [x + width / 2, lane.y]
                    height, region = robot.ground_surface()
                    self.assertAlmostEqual(height, step * rise)
                    self.assertIn(f"TREAD {depth * 100:g} cm", region)
                    x += width
                robot.data.qpos[0] = x + .01
                self.assertAlmostEqual(robot.ground_surface()[0], 0.)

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
