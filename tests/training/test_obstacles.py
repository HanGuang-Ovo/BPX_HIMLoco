"""CPU 合成接触序列，覆盖子步、跨轮去重、复位以及换地形续训。"""
import unittest

import torch

from bpx_himloco.config import load_config
from bpx_himloco.tasks.obstacles import ObstacleTracker, clearance_cost
from bpx_himloco.tasks.terrain_progress import remap_levels


class ObstacleTest(unittest.TestCase):
    def setUp(self):
        self.tracker = ObstacleTracker(2, "cpu", load_config())
        self.forces = torch.zeros(2, 4, 8, 3)
        self.air = torch.zeros(2, 4, dtype=torch.bool)
        self.z = torch.zeros(2, 4)

    def step(self):
        self.tracker.record(self.forces, self.air, self.z)

    def test_swing_clearance(self):
        height = torch.tensor([[-.40, -.30, -.20, -.40]])
        speed = torch.tensor([[1., 2., 1., 0.]])
        air = torch.tensor([[False, True, True, True]])
        self.assertAlmostEqual(clearance_cost(height, speed, -.25, air).item(), .005)
        self.assertAlmostEqual(clearance_cost(height, speed, -.25).item(), .03)

    def test_substep_contacts(self):
        # 索引 3 是最早物理子步，不能用后面正常落脚的竖直力掩盖碰撞。
        self.forces[0, 3, 0, :2] = 8
        self.forces[0, 0, 0, 2] = 100
        self.forces[0, 1, 1, 0] = 10
        self.forces[0, 0, 2, :] = torch.tensor([30., 0., -10.])
        self.forces[0, 0, 3, 1] = -20
        self.forces[1, :, 4, 2] = 11
        self.forces[1, :, 5, 2] = 10
        self.step()
        self.assertEqual(self.tracker.feet_stumble.tolist(), [2, 0])
        self.assertEqual(self.tracker.calf_collision.tolist(), [0, 1])
        self.assertEqual(self.tracker.take_metrics()["calf_collision_per_1k"], 500)
        self.step()
        self.assertEqual(self.tracker.take_metrics()["feet_stumble"], 0)
        self.tracker.reset([1])
        self.step()
        self.assertEqual(self.tracker.feet_stumble.sum(), 0)
        self.assertEqual(self.tracker.calf_collision.sum(), 1)

    def test_fifty_ms_gap(self):
        self.forces[:, 0, 0, 0] = 12
        self.step()
        self.forces.zero_()
        self.step()
        self.step()
        self.forces[0, 2, 0, 0] = 12  # 10 个子步
        self.forces[1, 1, 0, 0] = 12  # 11 个子步
        self.step()
        self.assertEqual(self.tracker.feet_stumble.tolist(), [0, 1])

    def test_lift_requires_complete_swing(self):
        self.air[:] = True
        self.step()
        self.air.zero_()
        self.z.fill_(1.5)
        self.step()
        self.air[:, 0] = True
        self.z[:, 0] += .08
        self.step()
        self.assertNotIn("swing_peak_lift_m", self.tracker.take_metrics())
        self.tracker.reset([1])
        self.air.zero_()
        self.z[:, 0] -= .05
        self.step()
        metrics = self.tracker.take_metrics()
        self.assertEqual(metrics["swing_count"], 1)
        self.assertAlmostEqual(metrics["swing_peak_lift_m"], .08)

    def test_retyped_columns(self):
        new = dict(load_config()["terrain"], proportions=[.1, .2, .2, .3, .1, .1])
        old = dict(new, proportions=[.2, .2, .2, .2, .1, .1])
        levels = torch.full((10,), 4)
        mapped, count = remap_levels(levels, old, new)
        self.assertEqual(count, 3)
        self.assertEqual(mapped.tolist(), [4, 0, 4, 0, 4, 0, 4, 4, 4, 4])
        self.assertTrue((levels == 4).all())
        self.assertEqual(remap_levels(levels, new, dict(new, columns=20))[1], 0)
        # 与 TerrainImporter 完全相同的取整方式，2048 环境时第 1024 项恰在列边界。
        levels = torch.arange(2048) % 10
        col = torch.div(torch.arange(2048), 2048 / 10, rounding_mode="floor").long()
        changed = (col == 1) | (col == 3) | (col == 5)
        mapped, count = remap_levels(levels, old, new)
        self.assertEqual(count, int(changed.sum()))
        torch.testing.assert_close(mapped, levels.masked_fill(changed, 0))
        # 新增平地后仍按实际列类型迁移，保留原有的起伏、方块和部分楼梯列。
        mapped, count = remap_levels(torch.full((10,), 4), new, load_config()["terrain"])
        self.assertEqual(count, 5)
        self.assertEqual(mapped.tolist(), [4, 4, 4, 4, 0, 4, 0, 0, 0, 0])
