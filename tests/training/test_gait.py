"""合成逐足载荷，验证跨策略步计时、滚动窗口、地形和局部复位。"""
import unittest
from types import SimpleNamespace

import torch

from bpx_himloco.config import load_config
from bpx_himloco.tasks.gait import GaitTracker
from bpx_himloco.tasks.himloco_rewards import light_support


class GaitTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config(reward_stage=1)
        cfg["rewards"]["balance_window_s"] = 0.04
        self.gait = GaitTracker(2, "cpu", cfg)
        self.command = torch.tensor([[0.5, 0., 0.], [0., 0., 0.6]])
        self.force = torch.full((2, 4, 4), 40.)
        self.heights = torch.zeros(2, 3)

    def step(self, count=1):
        for _ in range(count):
            self.gait.record(self.force, self.command, self.heights, heading=torch.zeros(2))

    def test_air_limit_and_contact_within_step(self):
        self.force[:, :, 2] = 1.0
        self.force[0, 2, 2] = 10.0
        self.step()
        self.force[:, :, 2] = 0.
        self.step(22)
        # 最初的接触后分别累计 90、92 个子步，只有后者超过 0.45 s。
        torch.testing.assert_close(self.gait.long_air_time, torch.tensor([0., .01 / .45]))
        self.step(24)
        torch.testing.assert_close(self.gait.long_air_time, torch.ones(2))
        self.force[:, 0, 2] = 30.
        self.step()
        self.assertFalse(self.gait.long_air_time.any())

    def test_alternating_support_and_rolling_window(self):
        self.force[:, :, [0, 3]] = 0.
        self.step()
        self.assertFalse(self.gait.contact_balance.any())
        self.force = 40. - self.force
        self.step()
        self.assertFalse(self.gait.contact_balance.any())
        self.step()
        torch.testing.assert_close(self.gait.contact_balance, torch.ones(2))
        self.force.zero_()
        self.step(2)
        self.assertFalse(self.gait.contact_balance.any())

    def test_three_legs_relief_reset_and_metrics(self):
        self.force[:, :, 2] = 0.
        self.heights[1, 0] = .1
        with torch.inference_mode():
            self.step(24)
        torch.testing.assert_close(self.gait.contact_balance, torch.tensor([1 / 3, 1 / 12]))
        metrics = self.gait.take_metrics()
        self.assertEqual(metrics["moving_hl_load_share"], 0.)
        self.assertAlmostEqual(metrics["moving_fl_load_share"], 1 / 3)
        self.assertAlmostEqual(metrics["moving_long_air_rate"], 2 / 24)
        self.assertNotIn("stand_missing_rate", metrics)
        self.assertEqual(self.gait.take_metrics(), {})
        self.gait.reset([0])
        self.step()
        self.assertEqual(self.gait.unloaded[:, 2].tolist(), [4, 100])
        torch.testing.assert_close(self.gait.contact_balance, torch.tensor([0., 1 / 12]))
        self.assertEqual(self.gait.take_metrics()["moving_long_air_rate"], .5)

    def test_idle_missing_and_negative_force(self):
        self.command.zero_()
        self.force[0, :, 1:3] = -10.
        self.step(25)
        self.assertEqual(self.gait.stand_contact.tolist(), [2., 0.])
        self.assertFalse(self.gait.contact_balance.any())
        self.assertFalse(self.gait.long_air_time.any())
        self.assertEqual(self.gait.take_metrics(), {"stand_missing_rate": .5, "stand_min_load_share": .125})

    def test_light_support_on_flat_rough_and_reset(self):
        self.force[:] = torch.tensor([9., 30., 30., 31.])
        self.heights[1, 0] = .1
        self.command[1] = 0
        env = SimpleNamespace(gait=self.gait)
        self.step()
        self.assertFalse(light_support(env).any())
        self.step()
        torch.testing.assert_close(light_support(env), torch.tensor([.25, .0625]))
        self.gait.reset([0])
        self.step()
        torch.testing.assert_close(light_support(env), torch.tensor([0., .0625]))
        self.force.zero_()
        self.step(2)
        self.assertFalse(light_support(env).any())

    def test_distinct_light_feet_do_not_cancel(self):
        self.force[0, :, 0] = 0.
        self.force[1, :, 3] = 0.
        self.step(2)
        self.assertEqual(self.gait.take_metrics()["moving_min_load_share"], 0.)
        torch.testing.assert_close(light_support(SimpleNamespace(gait=self.gait)), torch.ones(2))
