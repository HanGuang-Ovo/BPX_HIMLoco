"""在 CPU 上执行真正的 OnPolicyRunner.learn，验证断点、日志和非整除分批。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

import torch
from rsl_rl.runners import OnPolicyRunner
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bpx_himloco.tasks.agents.him_runner import HIMRunner
from bpx_himloco.tasks.agents.parameters import runner_parameters
from bpx_himloco.config import load_config, checkpoint_config
from bpx_himloco.tasks.agents.checkpoint import read_checkpoint
from bpx_himloco.contract import ACTIONS, CRITIC, FRAME
from bpx_himloco.tasks.terrain_progress import TerrainProgress
from bpx_himloco.tasks.obstacles import ObstacleTracker
from bpx_himloco.tasks.gait import GaitTracker


class SmallEnv:
    num_envs = 8
    num_actions = ACTIONS
    num_privileged_obs = CRITIC
    num_obs = FRAME * 3
    device = "cpu"

    def __init__(self):
        self.unwrapped = self
        self.scene = SimpleNamespace(terrain=SimpleNamespace(
            terrain_levels=torch.ones(8, dtype=torch.long),
            terrain_types=torch.zeros(8, dtype=torch.long),
            terrain_origins=torch.randn(2, 1, 3), env_origins=torch.zeros(8, 3),
            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(
                size=(8., 8.), num_cols=1, sub_terrains={"rough": SimpleNamespace(proportion=1.)})),
        ))
        self.terrain_progress = TerrainProgress(self.scene.terrain, 0.02)
        self.obstacles = ObstacleTracker(8, "cpu", load_config())
        self.gait = GaitTracker(8, "cpu", load_config())

    def get_observations(self):
        return torch.randn(8, self.num_obs), {"observations": {"critic": torch.randn(8, CRITIC)}}

    def reset(self):
        return self.get_observations()

    def step(self, actions):
        history, infos = self.get_observations()
        done = torch.arange(8) == 0
        forces = torch.zeros(8, 4, 8, 3)
        forces[0, 3, 0, 0] = 20
        self.obstacles.record(forces, torch.zeros(8, 4, dtype=torch.bool), torch.zeros(8, 4))
        self.obstacles.reset([0])
        cmd = torch.tensor([[0.5, 0., 0.]]).expand(8, -1)
        forces[:, :, :3, 2] = 30.
        self.gait.record(forces[:, :, :4, 2], cmd, torch.zeros(8, 2), heading=torch.zeros(8))
        self.gait.reset([0])
        self.terrain_progress.record(cmd, cmd[:, :2], cmd[:, 2], cmd[:, :2], 0.1)
        self.terrain_progress.finish(torch.tensor([0]), torch.tensor([1]), done[:1], ~done[:1],
                                     0.5, 0.5, 0.25, 0.30)
        infos.update(terminal=(torch.tensor([0]), torch.randn(1, CRITIC)), terminated=done,
                     time_outs=torch.zeros_like(done), log={"Episode_Reward/linear": torch.tensor(1.)})
        return history, torch.ones(8), done.long(), infos


class ResumeTest(unittest.TestCase):
    def test_resume(self):
        torch.set_num_threads(1)
        env = SmallEnv()
        self.assertIs(HIMRunner.learn, OnPolicyRunner.learn)
        settings = load_config()
        settings["training"].update(num_envs=8, steps=2, iterations=1)
        settings["him"]["num_prototypes"] = 41
        settings["him"]["history_length"] = 3
        settings["ppo"].update(epochs=2, num_mini_batches=3)
        cfg = dict(runner_parameters(settings), settings=settings)
        with tempfile.TemporaryDirectory() as root:
            buffer = StringIO()
            for index in (1, 2):
                out = Path(root) / str(index)
                runner = HIMRunner(env, cfg, out)
                if index == 2:
                    env.scene.terrain.terrain_levels.zero_()
                    runner.load(Path(root) / "1/model_1.pt")
                with redirect_stdout(buffer):
                    runner.learn(1)
                runner.writer.close()
                state = read_checkpoint(out / f"model_{index}.pt")
                self.assertEqual(state["iteration"], index)
                self.assertEqual(state["model"]["him.prototypes"].shape[0], 41)
                self.assertEqual(checkpoint_config(state), settings)
                self.assertTrue((state["levels"] == 1).all())
                for optimizer in ["ppo", "him"]:
                    self.assertEqual(next(iter(state[optimizer]["state"].values()))["step"], index * 6)
                metrics = json.loads((out / "metrics.jsonl").read_text())
                self.assertEqual(metrics["iteration"], index)
                self.assertAlmostEqual(metrics["fall_rate"], 0.125)
                self.assertEqual(metrics["terrain_eligible"], 2)
                self.assertEqual(metrics["terrain_down_rate"], 1)
                self.assertEqual(metrics["terrain_level_1"], 1)
                self.assertEqual(metrics["terrain_level_9"], 0)
                self.assertEqual(metrics["feet_stumble"], 2)
                self.assertEqual(metrics["feet_stumble_per_1k"], 125)
                self.assertIn("kl", metrics)
                events = EventAccumulator(str(out)).Reload()
                self.assertIn("BPX/obstacle_settings/text_summary", events.Tags()["tensors"])
                self.assertEqual(events.Scalars("BPX/feet_stumble")[0].value, 2)
                self.assertEqual(metrics["moving_hr_load_share"], 0.0)
                self.assertAlmostEqual(events.Scalars("BPX/moving_fl_load_share")[0].value, 1 / 3)
                self.assertEqual(metrics["moving_long_air_rate"], 0.0)
                for key in ("Episode_Reward/linear", "Train/mean_reward", "Loss/swap", "BPX/terrain",
                            "BPX/terrain_up_rate", "BPX/terrain_level_0", "BPX/terrain_progress_m"):
                    self.assertIn(key, events.Tags()["scalars"])
            self.assertIn("Learning iteration 2/2", buffer.getvalue())
            self.assertIn("Mean episode length", buffer.getvalue())
