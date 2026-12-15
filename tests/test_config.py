"""检查参数是否真正进入网络和优化器，以及保存后可否独立复原。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
import yaml

from bpx_himloco.config import checkpoint_config, load_config, resolve_config, reward_profile, validate
from bpx_himloco.contract import FORMAT, FRAME
from bpx_himloco.modules.actor_critic import HIMActorCritic
from bpx_himloco.modules.him_estimator import assignments
from bpx_himloco.algorithms.him_ppo import HIMPPO
from bpx_himloco.algorithms.history import push
from bpx_himloco.algorithms.parameters import policy_parameters, runner_parameters


def build_agent(config):
    return HIMActorCritic(config, **policy_parameters(config))


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_override_and_profile(self):
        self.cfg["profiles"]["bpx"]["num_prototypes"] = 37
        with TemporaryDirectory() as root:
            path = Path(root) / "example.yaml"
            path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
            args = SimpleNamespace(config=path, profile="bpx", num_envs=99, seed=0)
            cfg = resolve_config(args)
        self.assertEqual(cfg["training"]["num_envs"], 99)
        self.assertEqual(cfg["training"]["seed"], 0)
        self.assertEqual(build_agent(cfg).him.prototypes.shape[0], 37)
        self.assertEqual(cfg["profiles"]["paper"], self.cfg["profiles"]["paper"])

    def test_architecture_and_optimizer(self):
        cfg = self.cfg
        cfg["training"]["profile"] = "paper"
        cfg["profiles"]["paper"].update(num_prototypes=64, init_noise_std=0.3)
        cfg["him"].update(history_length=1, latent_dim=11, encoder_hidden=[73], target_hidden=[31])
        cfg["ppo"].update(actor_hidden=[27], critic_hidden=[33], learning_rate=0.0007)
        validate(cfg)
        agent = build_agent(cfg)
        self.assertEqual(agent.him.prototypes.shape, (64, 11))
        self.assertEqual(agent.him.encoder[0].weight.shape, (73, FRAME))
        self.assertEqual(agent.him.target[0].out_features, 31)
        self.assertEqual(agent.actor[0].weight.shape, (27, FRAME + 3 + 11))
        self.assertEqual(agent.critic[0].out_features, 33)
        torch.testing.assert_close(agent.log_std.exp(), torch.full((12,), 0.3))
        params = runner_parameters(cfg)["algorithm"]
        params.pop("class_name")
        algo = HIMPPO(agent, cfg, **params)
        for optimizer in (algo.optimizer, algo.aux):
            self.assertEqual(optimizer.param_groups[0]["lr"], 0.0007)
        frame = torch.randn(2, FRAME)
        torch.testing.assert_close(push(torch.zeros_like(frame), frame), frame)
        self.assertEqual(agent(frame).shape, (2, 12))

    def test_reward_selection(self):
        for name in ("paper", "bpx"):
            args = SimpleNamespace(profile=name, reward_profile="auto")
            self.assertEqual(reward_profile(resolve_config(args)), name)
        args = SimpleNamespace(profile="paper", reward_profile="bpx")
        cfg = resolve_config(args)
        self.assertEqual(reward_profile(cfg), "bpx")
        self.assertTrue(build_agent(cfg).him.paper)
        state = dict(format=FORMAT, config=cfg)
        self.assertEqual(reward_profile(resolve_config(SimpleNamespace(profile=None), state)), "bpx")
        with self.assertRaisesRegex(ValueError, "reward-profile"):
            resolve_config(SimpleNamespace(profile=None, reward_profile="auto"), state)

    def test_reward_fields(self):
        paper, bpx = (self.cfg["rewards"][name] for name in ("paper", "bpx"))
        self.assertEqual(set(paper), set(bpx))
        self.assertEqual(set(paper["weights"]), set(bpx["weights"]))
        self.assertEqual(len(bpx["weights"]), 15)
        paper["weights"]["air_time"] = 0.25
        bpx["weights"]["smoothness"] = -0.1
        validate(self.cfg)
        paper["weights"]["airtime"] = paper["weights"].pop("air_time")
        with self.assertRaisesRegex(ValueError, "airtime"):
            validate(self.cfg)

    def test_reward_clipping(self):
        key = "only_positive_rewards"
        self.cfg["rewards"]["paper"][key] = False
        self.cfg["rewards"]["bpx"][key] = True
        state = dict(format=FORMAT, config=self.cfg)
        self.assertEqual(checkpoint_config(state), self.cfg)
        for invalid in ("false", 0, 1, None):
            self.cfg["rewards"]["paper"][key] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, key):
                validate(self.cfg)

        for group in self.cfg["rewards"].values():
            group.pop(key)
        restored = checkpoint_config(state)
        self.assertTrue(all(group[key] for group in restored["rewards"].values()))
        self.assertNotIn(key, self.cfg["rewards"]["paper"])
        with TemporaryDirectory() as root:
            path = Path(root) / "old.yaml"
            path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
            self.assertEqual(load_config(path), restored)

    def test_legacy_reward_migration(self):
        # 模拟旧版完整 YAML 和旧断点，保留用户改过的权重、核宽度和高度。
        old = deepcopy(self.cfg)
        old["training"].pop("reward_profile")
        rewards = old.pop("rewards")
        for name, disabled in (("paper", ("effort", "limits", "idle", "air_time")),
                               ("bpx", ("power", "height", "clearance", "smoothness"))):
            params = rewards[name]
            weights = params.pop("weights")
            group = old["profiles"][name]
            group["rewards"] = {k: w for k, w in weights.items() if k not in disabled}
            fields = ("target_height", "foot_height") if name == "paper" else ("air_time_s",)
            group.update({k: params[k] for k in ("linear_std", "yaw_std", *fields)})
        old["profiles"]["paper"]["rewards"]["linear"] = 1.23
        old["profiles"]["paper"]["target_height"] = 0.41
        old["profiles"]["bpx"]["yaw_std"] = 0.37
        with TemporaryDirectory() as root:
            path = Path(root) / "legacy.yaml"
            path.write_text(yaml.safe_dump(old), encoding="utf-8")
            cfg = load_config(path)
        self.assertEqual(cfg, checkpoint_config(dict(format=FORMAT, config=old)))
        self.assertNotIn("rewards", old)
        self.assertEqual(cfg["training"]["reward_profile"], "auto")
        self.assertTrue(cfg["rewards"]["paper"]["only_positive_rewards"])
        self.assertEqual(cfg["rewards"]["paper"]["weights"]["linear"], 1.23)
        self.assertEqual(cfg["rewards"]["paper"]["target_height"], 0.41)
        self.assertEqual(cfg["rewards"]["bpx"]["yaw_std"], 0.37)
        self.assertEqual(cfg["rewards"]["paper"]["weights"]["air_time"], 0)
        self.assertEqual(cfg["rewards"]["bpx"]["weights"]["height"], 0)
        old["profiles"]["paper"]["rewards"].pop("linear")
        with self.assertRaisesRegex(ValueError, "linear"):
            checkpoint_config(dict(format=FORMAT, config=old))

    def test_snapshot_and_legacy(self):
        cfg = self.cfg
        cfg["him"].update(history_length=3, latent_dim=10)
        cfg["training"]["profile"] = "paper"
        cfg["profiles"]["paper"]["num_prototypes"] = 48
        state = dict(format=FORMAT, config=cfg, profile="paper", model=build_agent(cfg).state_dict())
        saved = resolve_config(SimpleNamespace(profile=None, iterations=9), state)
        self.assertEqual(saved["training"]["iterations"], 9)
        self.assertEqual(saved["him"]["history_length"], 3)
        with self.assertRaisesRegex(ValueError, "profile"):
            resolve_config(SimpleNamespace(profile="bpx"), state)
        state.pop("config")
        legacy = checkpoint_config(state)
        self.assertTrue(legacy["rewards"]["paper"]["only_positive_rewards"])
        old = build_agent(legacy)
        old.load_state_dict(state["model"])
        self.assertEqual(old.him.prototypes.shape, (48, 10))

    def test_invalid_values(self):
        for section, key, value in [
            ("him", "history_length", 0), ("him", "temperature", float("nan")),
            ("ppo", "num_mini_batches", 0), ("task", "vx", [1, -1]),
            ("task", "max_xy_error", 0), ("task", "max_yaw_error", float("inf")),
            ("task", "demotion_ratio", 1.1),
            ("terrain", "proportions", [0.2] * 6), ("control", "decmation", 4),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                cfg = load_config()
                cfg[section][key] = value
                validate(cfg)
        self.cfg["profiles"]["paper"]["num_prototypes"] = 0
        with self.assertRaisesRegex(ValueError, "num_prototypes"):
            validate(self.cfg)

    def test_legacy_curriculum(self):
        old = deepcopy(self.cfg)
        for name in ("max_xy_error", "max_yaw_error"):
            old["task"].pop(name)
        self.assertEqual(checkpoint_config(dict(format=FORMAT, config=old)), self.cfg)
        self.assertNotIn("max_xy_error", old["task"])
        with TemporaryDirectory() as root:
            path = Path(root) / "old.yaml"
            path.write_text(yaml.safe_dump(old), encoding="utf-8")
            self.assertEqual(load_config(path), self.cfg)
        old["task"]["max_xy_error"] = 0.15
        with self.assertRaisesRegex(ValueError, "max_yaw_error"):
            checkpoint_config(dict(format=FORMAT, config=old))

    def test_duplicate_keys(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "invalid.yaml"
            path.write_text("him:\n  latent_dim: 8\n  latent_dim: 16\n")
            with self.assertRaisesRegex(ValueError, "latent_dim"):
                load_config(path)

    def test_small_epsilon(self):
        labels = assignments(torch.randn(8, 4), epsilon=0.001, rounds=3)
        torch.testing.assert_close(labels.sum(dim=1), torch.ones(8))
