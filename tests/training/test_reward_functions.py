"""奖励函数的调参入口、断点恢复和原始分值。无需启动 Kit。"""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from bpx_himloco.config import load_config, resolve_config
from bpx_himloco.contract import FORMAT
from bpx_himloco.tasks import himloco_rewards as rewards
from bpx_himloco.tasks.gait import GaitTracker


class RewardFunctionTest(TestCase):
    def test_separate_roll_and_pitch(self):
        data = SimpleNamespace(projected_gravity_b=torch.tensor([[.2, 0., -.98], [0., -.3, -.95]]))
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        torch.testing.assert_close(rewards.roll(env), torch.tensor([0., .09]))
        torch.testing.assert_close(rewards.pitch(env), torch.tensor([.04, 0.]))
        torch.testing.assert_close(rewards.roll(env) + rewards.pitch(env), rewards.tilt(env))

    def test_width_heading_crossing_and_relief(self):
        yaw = torch.tensor([0., torch.pi / 2, 0., 0., 0., 0., 0., 0.])
        lateral = torch.stack((-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)), dim=1)
        offsets = torch.tensor([.15, -.15, .10, -.10]).repeat(8, 1)
        offsets[2, 2:] *= -1  # 后足交叉
        offsets[3] = torch.tensor([.1, -.1, .15, -.15])
        feet = lateral[:, None, :] * offsets[..., None] + 1.
        feet[:, 0, 2] += .15  # 摆动高度不影响横向足距
        data = SimpleNamespace(body_pos_w=feet, heading_w=yaw)
        cmd = torch.tensor([[.5, 0., 0.]] * 8)
        cmd[4] = 0.
        cmd[5, 2] = .2
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, toe_ids=[0, 1, 2, 3],
                              command_manager=SimpleNamespace(get_command=lambda name: cmd),
                              gait=SimpleNamespace(rough=torch.arange(8) == 6),
                              terrain_progress=SimpleNamespace(stairs=torch.arange(8) == 7),
                              cfg=SimpleNamespace(settings=load_config(reward_stage=1)))
        hind = 1.5 * .08**2
        expected = torch.tensor([hind, hind, 1.5 * .48**2, .08**2, 0., hind/4, hind/4, hind/4])
        torch.testing.assert_close(rewards.feet_width(env, hind_width_scale=1.5), expected)

    def test_static_load_and_absolute_power(self):
        data = SimpleNamespace(applied_torque=torch.tensor([[3., -4.], [3., -4.]]),
                               joint_vel=torch.tensor([[0., 0.], [4., 3.]]))
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        torch.testing.assert_close(rewards.effort(env), torch.tensor([25., 25.]))
        torch.testing.assert_close(rewards.power(env), torch.tensor([0., 24.]))

    def test_slide_uses_current_support_and_resets_metrics(self):
        gait = GaitTracker(1, "cpu", load_config(reward_stage=1))
        forces = torch.zeros(1, 4, 4)
        forces[0, 0] = torch.tensor([2., 1., -4., 0.])
        forces[0, 1, 3] = 5.
        speeds = torch.tensor([[[.3, .4], [1., 1.], [2., 2.], [3., 3.]]])
        gait.record(forces, torch.zeros(1, 3), torch.zeros(1, 2), toe_velocity_xy=speeds, heading=torch.zeros(1))
        torch.testing.assert_close(rewards.feet_slide(SimpleNamespace(gait=gait)), torch.tensor([.25]))
        self.assertAlmostEqual(gait.take_metrics()["support_slide_rms_m_s"], .5)
        self.assertEqual(gait.take_metrics(), {})

    def test_heading_wrap_turn_and_partial_reset(self):
        cfg = load_config(reward_stage=1)
        cfg["rewards"]["weights"]["yaw_drift"] = -.1
        cfg["rewards"]["balance_window_s"] = .04
        gait = GaitTracker(3, "cpu", cfg)
        cmd = torch.tensor([[.5, 0., 0.], [-.5, 0., 0.], [.5, 0., .2]])
        env = SimpleNamespace(gait=gait, cfg=SimpleNamespace(settings=cfg),
                              command_manager=SimpleNamespace(get_command=lambda name: cmd))
        for angle in (torch.pi - .1, 0.):
            gait.record(torch.ones(3, 4, 4), cmd, torch.zeros(3, 2), heading=torch.full((3,), angle))
            self.assertFalse(rewards.yaw_drift(env).any())
        gait.reset([1])
        gait.record(torch.ones(3, 4, 4), cmd, torch.zeros(3, 2), heading=torch.full((3,), .1 - torch.pi))
        torch.testing.assert_close(rewards.yaw_drift(env), torch.tensor([.04, 0., 0.]))

    def test_function_defaults_and_checkpoint(self):
        saved = load_config(reward_stage=1)
        state = dict(format=FORMAT, config=saved)
        # 模拟在函数定义处同时修改权重和时间门限，旧断点的快照不能被改写。
        with patch.dict(rewards.long_air_time.__kwdefaults__, weight=-0.7, max_air_time_s=0.2):
            current = load_config(reward_stage=1)
            self.assertEqual(current["rewards"]["weights"]["long_air_time"], -0.7)
            self.assertEqual(current["rewards"]["max_air_time_s"], 0.2)
            self.assertEqual(resolve_config(SimpleNamespace(), state), saved)
            self.assertEqual(resolve_config(SimpleNamespace(resume_rewards=True, reward_stage=1), state), current)
            old = GaitTracker(1, "cpu", saved)
            new = GaitTracker(1, "cpu", current)
            for tracker in (old, new):
                for _ in range(15):
                    tracker.record(torch.zeros(1, 4, 4), torch.tensor([[.5, 0., 0.]]),
                                   torch.zeros(1, 3), heading=torch.zeros(1))
            self.assertEqual(old.long_air_time.item(), 0.)
            # 0.3 s 无支撑，每足原始代价 0.5。权重和步长交给奖励管理器。
            self.assertAlmostEqual(new.long_air_time.item(), 2., places=5)
        self.assertEqual(load_config(reward_stage=1), saved)

    def test_tracking_and_soft_limits(self):
        data = SimpleNamespace(
            root_lin_vel_b=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3),
            joint_pos=torch.tensor([[1., 0.], [1.5, -2.]]),
            soft_joint_pos_limits=torch.tensor([[[-1., 1.], [-1., 1.]]]).expand(2, -1, -1),
        )
        command = torch.tensor([[0., 0., 0.], [.3, .4, -.5]])
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                              command_manager=SimpleNamespace(get_command=lambda name: command))
        expected = torch.tensor([0., -1.]).exp()
        torch.testing.assert_close(rewards.linear(env, linear_std=.5), expected)
        torch.testing.assert_close(rewards.yaw(env, yaw_std=.5), expected)
        torch.testing.assert_close(rewards.limits(env), torch.tensor([0., 1.5]))

    def test_shared_collision_threshold(self):
        cfg = load_config(reward_stage=1)
        cfg["rewards"].update(collision_force_n=20., stumble_ratio=2.)
        from bpx_himloco.tasks.obstacles import ObstacleTracker
        tracker = ObstacleTracker(1, "cpu", cfg)
        force = torch.zeros(1, 4, 8, 3)
        force[0, 0, [0, 4], 0] = 20.
        force[0, 0, [1, 5], 0] = 21.
        force[0, 0, 1, 2] = 10.
        tracker.record(force, torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 4))
        self.assertEqual(tracker.feet_stumble.item(), 1.)
        self.assertEqual(tracker.calf_collision.item(), 1.)
