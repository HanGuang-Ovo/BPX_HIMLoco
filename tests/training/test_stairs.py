"""用合成轨迹覆盖真实地形列方向、楼梯边界、复位、指令与速度计分。"""
from types import SimpleNamespace
from unittest import TestCase

import torch

from bpx_himloco.config import load_config
from bpx_himloco.tasks.himloco_rewards import linear, stair_progress
from bpx_himloco.tasks.terrain_progress import TerrainProgress, sample_forward, stair_widths


class StairsTest(TestCase):
    def setUp(self):
        cfg = SimpleNamespace(proportion=.4, platform_width=3., step_width=.15, border_width=1.)
        gen = SimpleNamespace(size=(8., 8.), num_cols=10, sub_terrains={
            "rough": SimpleNamespace(proportion=.2), "pyramid_stairs": cfg, "pyramid_stairs_inv": cfg,
        })
        terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen), terrain_types=torch.tensor([0, 2, 6]))
        self.progress = TerrainProgress(terrain, .02)
        self.cmd = torch.tensor([[.5, 0., 0.]] * 3)
        self.data = SimpleNamespace(root_lin_vel_w=torch.zeros(3, 3), root_lin_vel_b=torch.zeros(3, 3))
        self.env = SimpleNamespace(terrain_progress=self.progress, scene={"robot": SimpleNamespace(data=self.data)},
                                   command_manager=SimpleNamespace(get_command=lambda name: self.cmd))

    def step(self, x, vx=.5):
        offset = torch.tensor([[x, 0.]] * 3)
        self.progress.record(self.cmd, torch.tensor([[vx, 0.]] * 3), self.cmd[:, 2], offset, .1)
        return stair_progress(self.env)

    def test_course_geometry_and_partial_reset(self):
        terrain = load_config()["terrain"]
        depths = stair_widths(terrain)
        self.assertEqual(depths, (.3, .3, .3, .25, .25, .2, .2, .2, .15, .15))
        cfg = SimpleNamespace(proportion=.5, platform_width=3., step_width=.15, border_width=1.,
                              widths_by_level=depths)
        gen = SimpleNamespace(size=(8., 8.), num_cols=2, sub_terrains={
            "pyramid_stairs": cfg, "pyramid_stairs_inv": cfg})
        levels = torch.tensor([0, 9])
        p = TerrainProgress(SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen),
                            terrain_types=torch.tensor([0, 1]), terrain_levels=levels), .02)
        torch.testing.assert_close(p.inner, torch.tensor([1.2, 1.35]))
        torch.testing.assert_close(p.riser_count, torch.tensor([7., 12.]))
        levels[:] = 3
        p.update_stairs(torch.tensor([1]), levels)
        torch.testing.assert_close(p.inner, torch.tensor([1.2, 1.25]))
        torch.testing.assert_close(p.riser_count, torch.tensor([7., 8.]))
        terrain["stair_start_width"] = terrain["stair_width"]
        self.assertEqual(stair_widths(terrain), (.15,) * 10)

    def test_one_way_progress_and_descent(self):
        self.assertEqual(self.progress.stairs_up.tolist(), [False, False, True])
        self.assertEqual(self.progress.stairs_down.tolist(), [False, True, False])
        self.assertFalse(self.step(1.).any())
        self.data.root_lin_vel_w[:, 2] = -.9
        torch.testing.assert_close(self.step(1.7), torch.tensor([0., .5, 1.]))
        self.assertFalse(self.step(1.6).any())
        self.assertFalse(self.step(1.7).any())
        self.assertFalse(self.step(1.8, -.5).any())
        self.data.root_lin_vel_w[:, 2] = -1.3
        torch.testing.assert_close(self.step(2., .25), torch.tensor([0., 0., .5]))
        self.cmd.zero_()
        self.assertFalse(self.step(2.5).any())
        self.cmd[:, 0] = .5
        self.step(3.1)
        self.assertFalse(self.step(3.3).any())

    def test_crossing_requires_survival_and_resets_locally(self):
        self.step(3.2)
        self.progress.finish(torch.tensor([1, 2]), torch.tensor([100, 100]), torch.tensor([True, False]),
                             torch.tensor([True, True]), .5, .5, .25, .3)
        stats = self.progress.take_metrics()
        self.assertEqual(stats["stairs_down_cross_rate"], 0.)
        self.assertEqual(stats["stairs_up_cross_rate"], 1.)
        self.assertEqual(stats["stairs_up_episodes"], 1)
        self.assertNotIn("stairs_up_cross_rate", self.progress.take_metrics())
        torch.testing.assert_close(self.step(1.7), torch.tensor([0., 1., 1.]))

    def test_forward_ranges_and_standing(self):
        task = load_config()["task"]
        task.update(slow_forward_probability=1., stair_forward_probability=1., vx=[.2, .5])
        standing = torch.tensor([False, False, True])
        cmd = torch.tensor([[.4, .3, .1], [.4, .3, .1], [0., 0., 0.]])
        sampled = sample_forward(cmd.clone(), standing, self.progress.stairs, task)
        self.assertTrue(.2 <= sampled[0, 0] <= .3)
        self.assertTrue(.35 <= sampled[1, 0] <= .5)
        self.assertFalse(sampled[:, 1:].any())
        self.assertFalse(sampled[2].any())
        task.update(slow_forward_probability=0., stair_forward_probability=0.)
        torch.testing.assert_close(sample_forward(cmd.clone(), standing, self.progress.stairs, task), cmd)

    def test_flat_columns_and_exclusive_sampling(self):
        cfg = SimpleNamespace(proportion=.2)
        gen = SimpleNamespace(size=(8., 8.), num_cols=10, sub_terrains={
            "rough": SimpleNamespace(proportion=.8), "flat": cfg})
        p = TerrainProgress(SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen),
                                           terrain_types=torch.arange(10)), .02)
        self.assertEqual(p.flat.nonzero().flatten().tolist(), [8, 9])
        self.assertFalse(p.stairs.any())
        task = load_config()["task"]
        self.assertEqual(task["flat_forward_probability"], .4)
        task.update(flat_forward_probability=1., slow_forward_probability=1., vx=[-.5, .6],
                    flat_forward_vx=[.6, 1.])
        cmd = torch.full((10, 3), .4)
        standing = torch.arange(10) == 9
        cmd[standing] = 0.
        sampled = sample_forward(cmd.clone(), standing, p.stairs, task, flat=p.flat)
        torch.testing.assert_close(sampled[8], torch.tensor([.6, 0., 0.]))
        self.assertFalse(sampled[9].any())
        self.assertTrue(((sampled[:8, 0] >= .12) & (sampled[:8, 0] <= .3)).all())
        task.update(flat_forward_probability=0.)
        sampled = sample_forward(cmd.clone(), standing, p.stairs, task, flat=p.flat)
        torch.testing.assert_close(sampled[8:], cmd[8:])

    def test_low_speed_only(self):
        self.cmd[:, 0] = torch.tensor([0., .15, .5])
        actual = linear(self.env)
        torch.testing.assert_close(actual, torch.tensor([0., -(.15 / .35)**2, -1.]).exp())
