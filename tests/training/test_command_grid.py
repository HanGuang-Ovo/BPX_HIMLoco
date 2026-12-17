"""验证已激活网格扩展、低速抽样和断点恢复。"""
from copy import deepcopy
import unittest

import torch

from bpx_himloco.tasks.mdp.command_grid import GridAdaptiveCommandScheduler


class CommandGridTest(unittest.TestCase):
    def test_expansion_and_restore(self):
        grid = GridAdaptiveCommandScheduler(low_speed_vx_range=(0.05, 0.25), low_speed_random_sign=True)
        self.assertEqual(grid.num_activated, 9)
        # vx=0.5、wz=0 的跟踪区间持续达标，随后激活 vx=1 的相邻单元。
        cell = torch.tensor([3 * grid.num_yaw + 2])
        for _ in range(8):
            grid.record_interval(cell, torch.zeros(1), torch.zeros(1))
        self.assertEqual(grid.num_activated, 10)
        restored = GridAdaptiveCommandScheduler(low_speed_vx_range=(0.05, 0.25), low_speed_random_sign=True)
        restored.load_state_dict(deepcopy(grid.state_dict()))
        torch.testing.assert_close(restored.probs, grid.probs)
        torch.testing.assert_close(restored.samples, grid.samples)
        self.assertEqual(restored.expansion_count, 1)

        _, vx, wz, slow = restored.sample_with_low_speed_mask(4096, torch.Generator().manual_seed(42))
        self.assertAlmostEqual(slow.float().mean().item(), 0.3, delta=0.03)
        self.assertTrue(((0.05 <= vx[slow].abs()) & (vx[slow].abs() <= 0.25)).all())
        self.assertTrue((wz[slow].abs() <= 0.25).all())
        self.assertTrue((vx[slow] < 0).any() and (vx[slow] > 0).any())
