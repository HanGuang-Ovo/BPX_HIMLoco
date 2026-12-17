"""用机体系指令和合成轨迹检验课程，无需启动 Isaac Sim。"""
from types import SimpleNamespace
import unittest

import torch

from bpx_himloco.tasks.terrain_progress import TerrainProgress


def make_progress(columns, dt=1.0):
    generator = SimpleNamespace(size=(8., 8.), num_cols=10, sub_terrains={
        "rough": SimpleNamespace(proportion=0.2),
        "boxes": SimpleNamespace(proportion=0.2, platform_width=2.0),
        "stairs": SimpleNamespace(proportion=0.4, platform_width=3.0),
        "slope": SimpleNamespace(proportion=0.2, platform_width=2.0),
    })
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=generator),
                              terrain_types=torch.tensor(columns))
    return TerrainProgress(terrain, dt)


def finish(progress, ids, steps, failed=False, timeout=True):
    return progress.finish(torch.tensor(ids), torch.full((len(ids),), steps),
                           torch.full((len(ids),), failed), torch.full((len(ids),), timeout),
                           promotion_ratio=0.5, demotion_ratio=0.5, max_xy_error=0.25, max_yaw_error=0.30)


class CurriculumTest(unittest.TestCase):
    def test_turn_returns_to_center_and_tight_circle_stays_on_platform(self):
        progress = make_progress([4, 4, 2, 0], 0.02)
        speed = torch.tensor([0.6, 0.4, 0.4, 0.4])
        yaw = torch.tensor([1., 2., 2., 2.]) * (2 * torch.pi / 20)
        cmd = torch.stack((speed, torch.zeros_like(speed), yaw), dim=1)
        for step in range(1, 1001):
            angle = step * 0.02 * yaw
            offset = (speed / yaw)[:, None] * torch.stack((angle.sin(), 1 - angle.cos()), dim=1)
            progress.record(cmd, cmd[:, :2], yaw, offset, 0.1)
        self.assertLess(offset.abs().max(), 1e-5)
        up, down = finish(progress, [0, 1, 2, 3], 1000)
        self.assertEqual(up.tolist(), [True, False, True, True])
        self.assertFalse(down.any())
        metrics = progress.take_metrics()
        self.assertAlmostEqual(metrics["terrain_progress_m"], 9., places=3)
        self.assertEqual(metrics["terrain_platform_hold_rate"], 0.25)

    def test_direction_speed_and_tracking(self):
        # 前进、倒走、侧移、反向、横漂、超速、偏航跟踪失败、低速、原地旋转和站立。
        cmd = torch.tensor([[.5, 0., 0.], [-.5, 0., 0.], [0., .5, 0.]] +
                           [[.5, 0., 0.]] * 4 + [[.1, 0., 0.], [0., 0., 1.], [0., 0., 0.]])
        velocity = cmd[:, :2].clone()
        velocity[3:6] = torch.tensor([[-.5, 0.], [.5, .5], [1., 0.]])
        yaw = cmd[:, 2].clone()
        yaw[6] = 0.5
        progress = make_progress([5] * len(cmd))
        for _ in range(20):
            progress.record(cmd, velocity, yaw, torch.full_like(velocity, 2.), 0.1)
        up, down = finish(progress, list(range(len(cmd))), 20)
        self.assertEqual(up.nonzero().flatten().tolist(), [0, 1, 2])
        self.assertEqual(down.nonzero().flatten().tolist(), [3])
        stats = progress.take_metrics()
        self.assertEqual(stats["terrain_eligible"], 7)
        self.assertAlmostEqual(stats["terrain_progress_m"], 50 / 7)
        self.assertEqual(stats["terrain_target_m"], 10.)

    def test_reset_timing_and_episode_weighting(self):
        progress = make_progress([3] * 5)
        cmd = torch.tensor([[.5, 0., 0.]] * 5)
        self.assertFalse(any(x.any() for x in finish(progress, [0, 1], 0, timeout=False)))
        for _ in range(10):
            progress.record(cmd, cmd[:, :2], cmd[:, 2], torch.full((5, 2), 2.), 0.1)
        self.assertEqual(progress.take_metrics(), {"terrain_eligible": 0})
        # 到达升程后摔倒，含与超时同时发生的情况，均不能升级。
        for i in range(2):
            up, down = finish(progress, [i], 10, failed=True, timeout=bool(i))
            self.assertFalse(up.item())
            self.assertTrue(down.item())
        finish(progress, [2], 10, timeout=False)  # 手动复位
        self.assertEqual(progress.target.tolist(), [0., 0., 0., 5., 5.])
        self.assertEqual(progress.extent.tolist(), [0., 0., 0., 2., 2.])
        self.assertTrue(finish(progress, [3, 4], 10)[0].all())
        stats = progress.take_metrics()
        self.assertEqual(stats["terrain_eligible"], 4)
        self.assertEqual(stats["terrain_up_rate"], 0.5)
        self.assertEqual(stats["terrain_down_rate"], 0.5)
        self.assertEqual(progress.take_metrics(), {"terrain_eligible": 0})

    def test_distance_thresholds(self):
        progress = make_progress([1, 1, 1])
        cmd = torch.tensor([[.25, 0., 0.], [.75, 0., 0.], [.5, 0., 0.]])
        for _ in range(16):
            progress.record(cmd, torch.tensor([[.25, 0.], [.3125, 0.], [.25, 0.]]),
                            cmd[:, 2], torch.full((3, 2), 2.), 0.1)
        up, down = finish(progress, [0, 1, 2], 16)
        # 刚好 4 m 或刚好达标 50% 保级。超过 4 m 但不足期望的一半仍降级。
        self.assertFalse(up.any())
        self.assertEqual(down.tolist(), [False, True, False])
