"""机身局部高度、摆动、持续顶阶和稳定落脚的 CPU 合成轨迹。"""
from types import SimpleNamespace
from unittest import TestCase

import torch

from bpx_himloco.config import load_config
from bpx_himloco.tasks.obstacles import StairContacts
from bpx_himloco.tasks.himloco_rewards import foot_blocked, height, stair_landing, stair_lift


class HeightTest(TestCase):
    def setUp(self):
        xy = torch.cartesian_prod(torch.arange(-8, 9), torch.arange(-5, 6)) / 10
        self.hits = torch.zeros(6, 187, 3)
        scanner = SimpleNamespace(ray_starts=xy[None], data=SimpleNamespace(ray_hits_w=self.hits))
        self.pos = torch.zeros(6, 3)
        self.pos[:, 2] = torch.tensor([.40, .37, .43, .46, .35, .30])
        scene = {"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=self.pos))}
        class Scene(dict):
            sensors = {"height_scanner": scanner}
        self.env = SimpleNamespace(scene=Scene(scene))

    def test_window_tolerance_and_low_height(self):
        expected = torch.tensor([0., .015**2, .015**2, .045**2, .035**2 + 3 * .01**2, .085**2 + 3 * .06**2])
        torch.testing.assert_close(height(self.env), expected)
        self.assertEqual(len(self.env._height_ids), 35)
        self.pos[:, 2] += 1.5
        self.hits[..., 2] = 2.
        self.hits[:, self.env._height_ids, 2] = 1.5
        self.hits[:, self.env._height_ids[:3], 2] = torch.tensor([torch.nan, torch.inf, 10.])
        torch.testing.assert_close(height(self.env), expected)
        self.hits[5, :, 2] = -torch.inf
        self.assertEqual(height(self.env)[5], 0.)

    def test_local_average_and_old_formula(self):
        height(self.env)
        self.hits[:, self.env._height_ids[:14], 2] = .1
        expected = ((self.pos[:, 2] - .04 - .4).abs() - .015).clamp_min(0).square()
        torch.testing.assert_close(height(self.env, low_height_scale=0), expected)
        old = (self.pos[:, 2] - (.42 + self.hits[..., 2].mean(1))).square()
        torch.testing.assert_close(height(self.env, local_height=False, target_height=.42), old, atol=0, rtol=0)


class ClimbTest(TestCase):
    def setUp(self):
        self.s = StairContacts(2, "cpu", load_config(reward_stage=1))
        self.env = SimpleNamespace(stair_contacts=self.s)
        self.force = torch.zeros(2, 4, 4, 3)
        self.force[..., 2] = 30.
        self.z = torch.zeros(2, 4)
        self.velocity = torch.zeros(2, 4, 2)
        self.air = torch.zeros(2, 4, dtype=torch.bool)
        self.active = torch.tensor([True, False])
        self.step(2)
        self.assertFalse(self.s.landed.any())

    def step(self, count=1):
        for _ in range(count):
            self.s.record(self.force, self.z, self.velocity, self.air, torch.tensor([[1., 0.]] * 2),
                          self.active, torch.tensor([.09, .09]))

    def swing(self, peak, end):
        self.force.zero_()
        self.air.fill_(True)
        self.z.fill_(peak)
        self.step()
        self.air.zero_()
        self.force[..., 2] = 30.
        self.z.fill_(end)
        self.step()
        self.assertFalse(self.s.landed.any())
        self.step()

    def test_stable_landing_high_water_mark_and_reset(self):
        self.swing(.10, .09)
        torch.testing.assert_close(stair_landing(self.env), torch.tensor([4.5, 0.]))
        self.assertAlmostEqual(stair_lift(self.env)[0].item(), 4 * (1 - .10 / .115)**2, places=5)
        self.step()
        self.assertFalse(stair_landing(self.env).any())
        self.swing(.14, 0.)
        self.swing(.14, .09)
        self.assertFalse(stair_landing(self.env).any())
        self.assertFalse(stair_lift(self.env).any())
        self.s.reset([0])
        self.swing(.4, .18)
        self.assertFalse(self.s.landed.any())
        self.swing(.32, .27)
        self.assertEqual(stair_landing(self.env)[0], 4.5)

    def test_last_hind_foot_lands_outside_stair_boundary(self):
        self.force[:, :, 3] = 0.
        self.air[:, 3] = True
        self.z[:, 3] = .13
        self.step()
        self.active.zero_()
        self.air.zero_()
        self.force[..., 2] = 30.
        self.z[:, 3] = .09
        self.step()
        self.assertFalse(self.s.landed.any())
        self.step()
        torch.testing.assert_close(stair_landing(self.env), torch.tensor([1.25, 0.]))
        self.swing(.23, .18)
        self.assertFalse(self.s.landed.any())
        self.active.fill_(True)
        self.force.zero_()
        self.air.fill_(True)
        self.step()
        self.s.reset([0])
        self.assertFalse(self.s.stair_swing[0].any())
        self.assertTrue(self.s.stair_swing[1].all())

    def test_wall_direction_speed_and_substeps(self):
        self.force[:] = torch.tensor([-30., 0., 1.])
        self.force[:, :, 1, 0] = 30.
        self.velocity[:, 2, 0] = .3
        self.force[:, :, 3, 2] = 55.
        self.step(5)
        self.assertFalse(foot_blocked(self.env).any())
        self.step(5)
        torch.testing.assert_close(foot_blocked(self.env), torch.tensor([1., 0.]))
        self.force[:, 1, 0] = 0.
        self.step()
        self.assertEqual(self.s.blocked_steps[0, 0], 1)
        self.s.reset([0])
        self.assertEqual(self.s.blocked_steps[0, 0], 0)
        self.assertFalse(self.s.new_tread.any())
