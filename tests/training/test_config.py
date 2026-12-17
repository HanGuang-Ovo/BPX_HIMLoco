"""检查参数是否真正进入网络和优化器，以及保存后可否独立复原。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from bpx_himloco.config import (
    CLIMB_PARAMS, CLIMB_REWARD_KEYS, COMMAND_PARAMS, MOTION_REWARD_KEYS, STAIR_PARAMS, checkpoint_config,
    FLAT_COMMAND_PARAMS, LEGACY_NOISE, POSTURE_REWARD_KEYS, WIDTH_PARAMS, load_config, resolve_config, validate,
)
from bpx_himloco.contract import FORMAT, FRAME
from bpx_himloco.tasks.agents.him_actor_critic import HIMActorCritic
from bpx_himloco.tasks.agents.him_estimator import assignments
from bpx_himloco.tasks.agents.him_ppo import HIMPPO
from bpx_himloco.tasks.agents.history import push
from bpx_himloco.tasks.agents.parameters import policy_parameters, runner_parameters


def build_agent(config):
    return HIMActorCritic(config, **policy_parameters(config))


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(reward_stage=1)

    def test_isolated_defaults_and_overrides(self):
        self.cfg["rewards"]["weights"]["yaw"] = 93
        self.cfg["task"]["vx"][0] = -93
        cfg = resolve_config(SimpleNamespace(num_envs=99, seed=0, reward_stage=1))
        self.assertEqual(cfg["training"]["num_envs"], 99)
        self.assertEqual(cfg["training"]["seed"], 0)
        self.assertNotEqual(cfg["rewards"]["weights"]["yaw"], 93)
        self.assertNotEqual(cfg["task"]["vx"][0], -93)
        self.assertNotIn("profiles", cfg)
        self.assertNotIn("reward_profile", cfg["training"])

    def test_architecture_and_optimizer(self):
        cfg = self.cfg
        cfg["him"]["num_prototypes"] = 64
        cfg["ppo"]["init_noise_std"] = 0.3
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

    def test_next_velocity_default_and_previous_snapshot(self):
        him = self.cfg["him"]
        self.assertEqual((him["num_prototypes"], him["latent_dim"], him["history_length"]), (32, 16, 6))
        self.assertTrue(him["predict_next_velocity"])
        self.assertEqual(build_agent(self.cfg).him.prototypes.shape, (32, 16))
        saved = deepcopy(self.cfg)
        saved["him"].pop("predict_next_velocity")
        saved["him"]["num_prototypes"] = 16
        state = dict(format=FORMAT, config=saved)
        old = resolve_config(SimpleNamespace(), state)
        self.assertFalse(old["him"]["predict_next_velocity"])
        self.assertTrue(old["him"]["target_uses_velocity"] and old["him"]["swap_mean"])
        self.assertEqual(old, resolve_config(SimpleNamespace(), state, play=True))
        updated = resolve_config(SimpleNamespace(resume_him=True), state)
        self.assertTrue(updated["him"]["predict_next_velocity"])
        self.assertEqual(updated["him"]["num_prototypes"], 16)
        self.assertNotIn("predict_next_velocity", saved["him"])
        self.assertEqual(checkpoint_config(dict(format=FORMAT, config=updated)), updated)

    def test_resume_him_and_stairs_are_independent(self):
        saved = deepcopy(self.cfg)
        saved["him"].pop("predict_next_velocity")
        saved["him"].pop("target_uses_velocity")
        saved["him"].pop("swap_mean")
        saved["him"]["num_prototypes"] = 32
        saved["terrain"].pop("stair_start_width")
        saved["terrain"]["stair_width"] = .18
        state = dict(format=FORMAT, config=saved)
        old = resolve_config(SimpleNamespace(), state)
        self.assertFalse(old["him"]["predict_next_velocity"])
        self.assertFalse(old["him"]["target_uses_velocity"])
        self.assertFalse(old["him"]["swap_mean"])
        self.assertEqual(old["terrain"]["stair_start_width"], .18)
        self.assertEqual(resolve_config(SimpleNamespace(), state, play=True), old)
        him = resolve_config(SimpleNamespace(resume_him=True), state)
        self.assertTrue(him["him"]["target_uses_velocity"] and him["him"]["swap_mean"])
        self.assertEqual(him["him"]["num_prototypes"], 32)
        self.assertEqual(him["terrain"], old["terrain"])
        stairs = resolve_config(SimpleNamespace(resume_stairs=True), state)
        self.assertEqual(stairs["terrain"]["stair_start_width"], .30)
        self.assertEqual(stairs["terrain"]["stair_width"], .18)
        self.assertEqual(stairs["him"], old["him"])
        self.assertNotIn("swap_mean", saved["him"])
        for key in ("resume_him", "resume_stairs"):
            with self.assertRaises(ValueError):
                resolve_config(SimpleNamespace(**{key: True}), state, play=True)
            with self.assertRaises(ValueError):
                resolve_config(SimpleNamespace(**{key: True}))

    def test_resume_rewards(self):
        saved = deepcopy(self.cfg)
        saved["training"]["steps"] = 37
        saved["him"]["latent_dim"] += 1
        saved["rewards"]["weights"]["air_time"] = 0.0
        saved["rewards"]["only_positive_rewards"] = True
        saved["rewards"]["linear_std"] = 0.77
        state = dict(format=FORMAT, config=saved)
        expected = deepcopy(saved)
        self.assertEqual(resolve_config(SimpleNamespace(), state), expected)
        expected["rewards"] = load_config()["rewards"]
        expected["training"]["iterations"] = 9
        args = SimpleNamespace(resume_rewards=True, iterations=9)
        self.assertEqual(resolve_config(args, state), expected)
        self.assertEqual(state["config"]["rewards"]["weights"]["air_time"], 0.0)
        with self.assertRaisesRegex(ValueError, "--resume"):
            resolve_config(args)
        with self.assertRaisesRegex(ValueError, "--resume"):
            resolve_config(args, state, play=True)

    def test_reward_fields(self):
        weights = self.cfg["rewards"]["weights"]
        self.assertEqual(len(weights), 30)
        self.assertEqual({k for k, v in weights.items() if not v},
                         {"tilt", "limits", "stair_progress", *CLIMB_REWARD_KEYS, "feet_slide"})
        weights.update(air_time=0.25, effort=-0.0001, limits=-0.2, idle=-1.5)
        validate(self.cfg)
        weights["airtime"] = weights.pop("air_time")
        with self.assertRaisesRegex(ValueError, "airtime"):
            validate(self.cfg)

    def without_posture(self):
        old = deepcopy(self.cfg)
        for key in POSTURE_REWARD_KEYS:
            old["rewards"]["weights"].pop(key)
        for key in WIDTH_PARAMS:
            old["rewards"].pop(key)
        old["rewards"]["weights"]["tilt"] = -.2
        return old

    def test_flat_and_posture_resume(self):
        old = self.without_posture()
        old["terrain"]["proportions"] = [.1, .2, .2, .3, .1, .1]
        for key in FLAT_COMMAND_PARAMS:
            old["task"].pop(key)
        old["ppo"].pop("mirror_loss_coeff")
        state = dict(format=FORMAT, config=old)
        saved = checkpoint_config(state)
        self.assertEqual(saved["terrain"], old["terrain"])
        self.assertEqual(saved["rewards"]["weights"]["tilt"], -.2)
        self.assertFalse(any(saved["rewards"]["weights"][k] for k in POSTURE_REWARD_KEYS))
        self.assertEqual(saved["task"]["flat_forward_probability"], 0.)
        self.assertEqual(saved["ppo"]["mirror_loss_coeff"], 0.)
        self.assertTrue(saved["ppo"]["mirror_augmentation"])
        args = SimpleNamespace(resume_rewards=True, resume_terrain=True, resume_commands=True,
                               mirror_loss_coeff=.02)
        self.assertEqual(resolve_config(args, state), load_config())
        self.assertNotIn("roll", old["rewards"]["weights"])
        with self.assertRaisesRegex(ValueError, "mirror-loss-coeff"):
            resolve_config(SimpleNamespace(mirror_loss_coeff=.01), state, play=True)
        old["rewards"]["weights"]["roll"] = -1.
        with self.assertRaises(ValueError):
            checkpoint_config(state)

    def test_reward_stages_and_legacy_resume(self):
        old = self.without_posture()
        old["ppo"].pop("mirror_augmentation")
        old["ppo"].pop("mirror_loss_coeff")
        for key in MOTION_REWARD_KEYS:
            old["rewards"]["weights"].pop(key)
        old["rewards"]["weights"]["effort"] = 0.
        state = dict(format=FORMAT, config=old)
        restored = resolve_config(SimpleNamespace(), state)
        self.assertFalse(restored["ppo"]["mirror_augmentation"])
        self.assertEqual(restored["rewards"]["weights"]["effort"], 0.)
        self.assertNotIn("feet_slide", old["rewards"]["weights"])
        for stage, expected in [(1, (-5e-5, -1.5e-7, 0., .5)), (2, (-5e-5, -1.5e-7, 0., .5)),
                                (3, (-5e-5, -1.5e-7, -.1, .35))]:
            args = SimpleNamespace(reward_stage=stage, resume_rewards=True, mirror_augmentation=True)
            cfg = resolve_config(args, state)
            r = cfg["rewards"]
            w = r["weights"]
            self.assertEqual(w["effort"], -3e-5)
            self.assertEqual((w["power"], w["acceleration"], w["feet_slide"], r["yaw_std"]), expected)
            self.assertEqual(r, resolve_config(SimpleNamespace(reward_stage=stage))["rewards"])
            self.assertTrue(cfg["ppo"]["mirror_augmentation"])
            self.assertEqual(checkpoint_config(dict(format=FORMAT, config=cfg)), cfg)
        with self.assertRaisesRegex(ValueError, "resume-rewards"):
            resolve_config(SimpleNamespace(reward_stage=3), state)
        with self.assertRaises(ValueError):
            resolve_config(SimpleNamespace(reward_stage=4))
        old["rewards"]["weights"]["feet_slide"] = 0.
        with self.assertRaisesRegex(ValueError, "yaw_drift"):
            checkpoint_config(state)

    def without_climb_changes(self):
        saved = self.without_posture()
        for key in CLIMB_PARAMS:
            saved["rewards"].pop(key)
        for key in CLIMB_REWARD_KEYS + MOTION_REWARD_KEYS:
            saved["rewards"]["weights"].pop(key)
        return saved

    def test_height_snapshot(self):
        saved = self.without_climb_changes()
        saved["rewards"]["target_height"] = .41
        saved["rewards"]["weights"]["height"] = -.7
        state = dict(format=FORMAT, config=saved)
        restored = checkpoint_config(state)["rewards"]
        self.assertFalse(restored["local_height"])
        self.assertEqual(restored["target_height"], .41)
        self.assertEqual(restored["weights"]["height"], -.7)
        self.assertFalse(any(restored["weights"][k] for k in CLIMB_REWARD_KEYS))
        self.assertEqual(resolve_config(SimpleNamespace(resume_rewards=True), state), load_config())
        saved["rewards"]["local_height"] = True
        with self.assertRaises(ValueError):
            checkpoint_config(state)

    def without_stair_changes(self):
        saved = self.without_climb_changes()
        for key in STAIR_PARAMS:
            saved["rewards"].pop(key)
        for key in ("stair_progress", "light_support"):
            saved["rewards"]["weights"].pop(key)
        for key in COMMAND_PARAMS:
            saved["task"].pop(key)
        return saved

    def test_stair_migration_and_independent_switches(self):
        old = self.without_stair_changes()
        old["rewards"]["linear_std"] = 0.61
        old["task"]["vx"] = [-0.7, 0.7]
        state = dict(format=FORMAT, config=old)
        restored = checkpoint_config(state)
        self.assertEqual(restored["rewards"]["slow_linear_std"], .61)
        self.assertEqual(restored["rewards"]["stair_clearance_scale"], 1.)
        self.assertEqual(restored["rewards"]["weights"]["stair_progress"], 0.)
        self.assertEqual(restored["rewards"]["weights"]["light_support"], 0.)
        self.assertEqual(restored["task"]["stair_forward_probability"], 0.)
        self.assertEqual(restored["task"]["slow_forward_probability"], 0.)
        cmd = resolve_config(SimpleNamespace(resume_commands=True), state)
        self.assertEqual(cmd["task"]["vx"], [-.7, .7])
        self.assertEqual(cmd["task"]["stair_forward_probability"], .5)
        self.assertEqual(cmd["rewards"], restored["rewards"])
        self.assertEqual(resolve_config(SimpleNamespace(resume_rewards=True), state)["task"], restored["task"])
        with self.assertRaisesRegex(ValueError, "resume-commands"):
            resolve_config(SimpleNamespace(resume_commands=True), state, play=True)
        old["rewards"]["min_load_share"] = .12
        with self.assertRaises(ValueError):
            checkpoint_config(state)

    def test_grid_only_replaces_regular_commands(self):
        cfg = load_config()
        task, rand = cfg["task"], cfg["randomization"]
        self.assertEqual(task["standing_probability"], .2)
        for group, probability, speed in (
            ("stair", .5, [.35, .65]), ("flat", .4, [.2, 1.]), ("slow", .1, [.12, .3]),
        ):
            self.assertEqual(task[f"{group}_forward_probability"], probability)
            self.assertEqual(task[f"{group}_forward_vx"], speed)
        grid = task["command_grid"]
        self.assertTrue(grid["terrain_forward"])
        self.assertIsNone(grid["resample_s"])
        self.assertEqual(grid["low_speed_sampling_prob"], 0.)
        self.assertEqual(rand["delay_steps"], [0, 2])
        self.assertEqual(rand["joint_friction"], [0., .05])
        self.assertEqual((rand["force_period"], rand["force_n"]), (8, 30.))
        self.assertEqual({key: rand[key] for key in LEGACY_NOISE}, LEGACY_NOISE)

    def test_first_grid_checkpoint_keeps_its_sampling_and_randomization(self):
        cfg = load_config()
        grid = cfg["task"]["command_grid"]
        grid.pop("terrain_forward")
        grid.update(resample_s=10., low_speed_sampling_prob=.3)
        cfg["randomization"].update(delay_steps=[0, 0], joint_friction=[0., 0.],
                                    force_n=0., gyro_noise=0., gravity_noise=0., dq_noise=0.)
        state = dict(format=FORMAT, config=cfg)
        self.assertEqual(checkpoint_config(state), cfg)
        refreshed = resolve_config(SimpleNamespace(resume_commands=True), state)
        self.assertEqual(refreshed["task"], load_config()["task"])
        self.assertEqual(refreshed["randomization"], cfg["randomization"])

    def test_grid_and_randomization_resume_from_legacy_snapshot(self):
        old = load_config()
        old["task"].pop("command_grid")
        for key in LEGACY_NOISE:
            old["randomization"].pop(key)
        old["randomization"].update(delay_steps=[0, 2], joint_friction=[0., .05],
                                    force_n=30., kp_factor=[.8, 1.2])
        state = dict(format=FORMAT, config=old)
        saved = checkpoint_config(state)
        self.assertIsNone(saved["task"]["command_grid"])
        self.assertEqual({key: saved["randomization"][key] for key in LEGACY_NOISE}, LEGACY_NOISE)
        commands = resolve_config(SimpleNamespace(resume_commands=True), state)
        self.assertEqual(commands["task"]["command_grid"], load_config()["task"]["command_grid"])
        self.assertEqual(commands["randomization"], saved["randomization"])
        rand_only = resolve_config(SimpleNamespace(resume_randomization=True), state)
        expected = dict(load_config()["randomization"], kp_factor=[.8, 1.2])
        self.assertEqual(rand_only["randomization"], expected)
        self.assertEqual(rand_only["task"], saved["task"])
        self.assertEqual(rand_only["rewards"], saved["rewards"])

    def without_gait(self):
        saved = self.without_stair_changes()
        rewards = saved["rewards"]
        for key in ("max_air_time_s", "balance_window_s", "support_force_n", "balance_relief_m"):
            rewards.pop(key)
        for key in ("long_air_time", "contact_balance", "stand_contact"):
            rewards["weights"].pop(key)
        rewards["weights"]["idle"] = 0.0
        return saved

    def test_gait_migration_and_overrides(self):
        saved = self.without_gait()
        state = dict(format=FORMAT, config=saved)
        baseline = resolve_config(SimpleNamespace(), state)["rewards"]
        for key in ("long_air_time", "contact_balance", "stand_contact", "idle"):
            self.assertEqual(baseline["weights"][key], 0)
        updated = resolve_config(SimpleNamespace(resume_rewards=True), state)
        self.assertEqual(updated["rewards"], load_config()["rewards"])
        self.assertNotIn("max_air_time_s", saved["rewards"])
        saved["rewards"]["weights"]["stand_contact"] = -0.5
        with self.assertRaises(ValueError):
            checkpoint_config(state)

    def test_obstacle_migration_and_overrides(self):
        saved = self.without_gait()
        saved["terrain"].update(proportions=[.2, .2, .2, .2, .1, .1], stair_width=.21)
        rewards = saved["rewards"]
        rewards["foot_height"] = -.32
        rewards["weights"]["clearance"] = -.05
        for key in ("swing_clearance", "collision_force_n", "stumble_ratio"):
            rewards.pop(key)
        for key in ("feet_stumble", "calf_collision"):
            rewards["weights"].pop(key)
        state = dict(format=FORMAT, config=saved)
        baseline = resolve_config(SimpleNamespace(), state)
        self.assertFalse(baseline["rewards"]["swing_clearance"])
        self.assertEqual(baseline["rewards"]["weights"]["feet_stumble"], 0)
        self.assertEqual(baseline["rewards"]["weights"]["calf_collision"], 0)
        self.assertEqual(baseline["rewards"]["foot_height"], -.32)
        args = SimpleNamespace(resume_terrain=True)
        updated = resolve_config(args, state)
        self.assertEqual(updated["rewards"], baseline["rewards"])
        self.assertEqual(updated["terrain"]["stair_width"], .21)
        self.assertEqual(updated["terrain"]["proportions"], [.1, .2, .1, .2, .1, .1, .2])
        args.resume_rewards = True
        self.assertEqual(resolve_config(args, state)["rewards"], load_config()["rewards"])
        self.assertNotIn("swing_clearance", rewards)
        with self.assertRaises(ValueError):
            resolve_config(SimpleNamespace(resume_terrain=True))
        with self.assertRaises(ValueError):
            resolve_config(SimpleNamespace(resume_terrain=True), state, play=True)
        rewards["weights"]["feet_stumble"] = -.5
        with self.assertRaises(ValueError):
            checkpoint_config(state)

    def test_reward_clipping(self):
        key = "only_positive_rewards"
        for value in (True, False):
            self.cfg["rewards"][key] = value
            self.assertEqual(checkpoint_config(dict(format=FORMAT, config=self.cfg)), self.cfg)
        for invalid in ("false", 0, 1, None):
            self.cfg["rewards"][key] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, key):
                validate(self.cfg)

    def legacy_config(self):
        old = deepcopy(self.cfg)
        old["training"].update(profile="paper", reward_profile="auto")
        old["profiles"] = dict(paper=dict(num_prototypes=old["him"].pop("num_prototypes"),
                                          init_noise_std=old["ppo"].pop("init_noise_std"),
                                          max_grad_norm=old["ppo"].pop("max_grad_norm")),
                               bpx=dict(num_prototypes=32, init_noise_std=1.0, max_grad_norm=1.0))
        rewards = old.pop("rewards")
        old["rewards"] = dict(paper=rewards, bpx=deepcopy(rewards))
        old["rewards"]["bpx"]["weights"]["yaw"] = 0.73
        return old

    def test_dual_preset_migration(self):
        old = self.legacy_config()
        state = dict(format=FORMAT, config=old)
        self.assertEqual(checkpoint_config(state), self.cfg)
        old["training"]["reward_profile"] = "bpx"
        self.assertEqual(checkpoint_config(state)["rewards"]["weights"]["yaw"], 0.73)
        old["training"]["profile"] = "bpx"
        self.assertEqual(resolve_config(SimpleNamespace(), state, play=True)["him"]["num_prototypes"], 32)
        with self.assertRaisesRegex(ValueError, "bpx"):
            resolve_config(SimpleNamespace(), state)
        self.assertIn("profiles", old)

    def test_legacy_reward_migration(self):
        old = self.legacy_config()
        old["training"].pop("reward_profile")
        paper = old.pop("rewards")["paper"]
        weights = paper["weights"]
        for key in ("effort", "limits", "idle", "air_time", "feet_stumble", "calf_collision",
                    "long_air_time", "contact_balance", "stand_contact", "stair_progress", "light_support",
                    *CLIMB_REWARD_KEYS, *MOTION_REWARD_KEYS, *POSTURE_REWARD_KEYS):
            weights.pop(key)
        weights["linear"] = 1.23
        old["profiles"]["paper"].update(rewards=weights, linear_std=0.45, yaw_std=0.5,
                                        target_height=0.41, foot_height=-0.3)
        cfg = checkpoint_config(dict(format=FORMAT, config=old))
        self.assertNotIn("rewards", old)
        self.assertTrue(cfg["rewards"]["only_positive_rewards"])
        self.assertEqual(cfg["rewards"]["weights"]["linear"], 1.23)
        self.assertEqual(cfg["rewards"]["target_height"], 0.41)
        self.assertEqual(cfg["rewards"]["weights"]["air_time"], 0)
        weights.pop("linear")
        with self.assertRaisesRegex(ValueError, "linear"):
            checkpoint_config(dict(format=FORMAT, config=old))

    def test_snapshot_and_legacy(self):
        cfg = self.cfg
        cfg["him"].update(history_length=3, latent_dim=10)
        cfg["him"]["num_prototypes"] = 48
        state = dict(format=FORMAT, config=cfg, profile="paper", model=build_agent(cfg).state_dict())
        saved = resolve_config(SimpleNamespace(iterations=9), state)
        self.assertEqual(saved["training"]["iterations"], 9)
        self.assertEqual(saved["him"]["history_length"], 3)
        state.pop("config")
        legacy = checkpoint_config(state)
        self.assertTrue(legacy["rewards"]["only_positive_rewards"])
        for key in ("long_air_time", "contact_balance", "stand_contact", "idle", "effort", *MOTION_REWARD_KEYS):
            self.assertEqual(legacy["rewards"]["weights"][key], 0.0)
        old = build_agent(legacy)
        old.load_state_dict(state["model"])
        self.assertEqual(old.him.prototypes.shape, (48, 10))

    def test_invalid_values(self):
        for section, key, value in [
            ("ppo", "mirror_loss_coeff", -1.), ("ppo", "mirror_loss_coeff", float("inf")),
            ("task", "flat_forward_probability", 1.1), ("task", "flat_forward_vx", [0., 1.]),
            ("rewards", "min_foot_width", 0.), ("rewards", "hind_width_scale", -1.),
            ("him", "history_length", 0), ("him", "temperature", float("nan")),
            ("him", "predict_next_velocity", 1), ("him", "swap_mean", 1), ("him", "target_uses_velocity", None),
            ("terrain", "stair_start_width", .1),
            ("ppo", "num_mini_batches", 0), ("task", "vx", [1, -1]),
            ("task", "max_xy_error", 0), ("task", "max_yaw_error", float("inf")),
            ("task", "demotion_ratio", 1.1),
            ("task", "slow_forward_probability", 1.1), ("task", "stair_forward_vx", [0., .5]),
            ("rewards", "min_load_share", .26), ("rewards", "rough_min_load_share", .2),
            ("rewards", "descent_speed_limit", 0.), ("rewards", "slow_linear_std", 0.),
            ("rewards", "min_height", .39), ("rewards", "height_tolerance", -.1),
            ("rewards", "height_half_x", 0.), ("rewards", "local_height", 1),
            ("rewards", "height_outlier_m", 0), ("rewards", "landing_hold_s", 0.),
            ("rewards", "blocked_grace_s", 0.), ("rewards", "lift_margin_m", -1.),
            ("rewards", "collision_force_n", 0), ("rewards", "stumble_ratio", -1),
            ("rewards", "swing_clearance", 1),
            ("rewards", "max_air_time_s", 0), ("rewards", "support_force_n", -1),
            ("rewards", "balance_window_s", 0.001), ("rewards", "balance_window_s", 21),
            ("rewards", "balance_relief_m", float("nan")),
            ("terrain", "proportions", [0.2] * 6), ("control", "decmation", 4),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                cfg = load_config(reward_stage=1)
                cfg[section][key] = value
                validate(cfg)
        self.cfg["him"]["num_prototypes"] = 0
        with self.assertRaisesRegex(ValueError, "num_prototypes"):
            validate(self.cfg)

    def test_legacy_curriculum(self):
        old = self.legacy_config()
        for name in ("max_xy_error", "max_yaw_error"):
            old["task"].pop(name)
        restored = checkpoint_config(dict(format=FORMAT, config=old))
        self.assertEqual(restored["task"]["max_xy_error"], 0.25)
        self.assertEqual(restored["task"]["max_yaw_error"], 0.30)
        self.assertNotIn("max_xy_error", old["task"])
        old["task"]["max_xy_error"] = 0.15
        with self.assertRaisesRegex(ValueError, "max_yaw_error"):
            checkpoint_config(dict(format=FORMAT, config=old))

    def test_small_epsilon(self):
        labels = assignments(torch.randn(8, 4), epsilon=0.001, rounds=3)
        torch.testing.assert_close(labels.sum(dim=1), torch.ones(8))
