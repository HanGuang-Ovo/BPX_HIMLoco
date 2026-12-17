"""默认奖励、奖励快照、历史断点和单步总分的离线回归。"""
import json
from types import SimpleNamespace
import unittest

import torch

from bpx_himloco.config import checkpoint_config, load_config, resolve_config, validate
from bpx_himloco.contract import FORMAT
from bpx_himloco.tasks.mdp.reward_guard import QuarantinedRewardTerm, floor_step_reward, invalid_reward_state


class DefaultRewardsTest(unittest.TestCase):
    def test_default_terms_in_reward_manager_order(self):
        rewards = resolve_config(SimpleNamespace())["rewards"]
        self.assertEqual(rewards["scheme"], "default")
        self.assertFalse(rewards["only_positive_rewards"])
        self.assertEqual(rewards["minimum_step_reward"], -10.)
        expected = {
            "track_lin_vel_xy_exp": 2., "track_ang_vel_z_exp": 1.5,
            "track_lin_vel_xy_stand_exp": 2.5, "track_ang_vel_z_stand_exp": 2.,
            "feet_slip_stand": -1., "feet_contact_stand": -1., "joint_pos_stand_l2": -1.5,
            "lin_vel_z_l2": -2., "ang_vel_xy_l2": -.05, "base_height_l2": -.2,
            "joint_power": -1e-5, "power_distribution": -5e-8, "dof_torques_l2": -1e-4,
            "dof_acc_l2": -2.5e-7, "action_rate_l2": -.03, "action_smoothness_l2": -.01,
            "feet_clearance": -.03, "feet_lateral_distance": -1., "feet_longitudinal_distance": -1.,
            "feet_air_time": 1., "feet_air_time_excess": -1., "feet_contact_balance": -3.,
            "undesired_contacts": -1., "flat_orientation_l2": -.75, "joint_pos_limits": -.2,
        }
        self.assertEqual(list(rewards["weights"].items()), list(expected.items()))
        params = rewards["params"]
        self.assertEqual(params["base_height_l2"]["target_height"], .42)
        self.assertEqual(params["base_height_l2"]["height_scale"], .10)
        self.assertEqual(params["feet_clearance"]["target_height"], .10)
        self.assertEqual(params["feet_longitudinal_distance"]["minimum_distance"], .40)
        self.assertEqual(params["feet_contact_balance"]["time_constant"], .7)
        self.assertEqual(params["feet_contact_stand"]["grace_s"], .20)

    def test_standing_grace_preserves_previous_checkpoints(self):
        saved = load_config()
        saved["rewards"]["params"]["feet_contact_stand"].pop("grace_s")
        state = dict(format=FORMAT, config=saved)
        restored = checkpoint_config(state)
        self.assertEqual(restored["rewards"]["params"]["feet_contact_stand"]["grace_s"], 0.)
        self.assertNotIn("grace_s", saved["rewards"]["params"]["feet_contact_stand"])
        updated = resolve_config(SimpleNamespace(resume_rewards=True), state)
        restored["rewards"]["params"]["feet_contact_stand"]["grace_s"] = .20
        self.assertEqual(updated, restored)
        for invalid in (-.01, float("nan"), float("inf"), True):
            updated["rewards"]["params"]["feet_contact_stand"]["grace_s"] = invalid
            with self.assertRaisesRegex(ValueError, "grace_s"):
                validate(updated)

    def test_restore_and_switch_both_directions(self):
        cfg = load_config()
        cfg["rewards"]["params"]["feet_clearance"]["target_height"] = .13
        cfg["rewards"]["weights"]["feet_contact_balance"] = -2.8
        cfg["rewards"]["minimum_step_reward"] = -8.
        state = dict(format=FORMAT, config=json.loads(json.dumps(cfg)))
        self.assertEqual(checkpoint_config(state), cfg)
        self.assertEqual(resolve_config(SimpleNamespace(), state, play=True), cfg)
        legacy = resolve_config(SimpleNamespace(resume_rewards=True, reward_stage=1), state)
        self.assertEqual(legacy, load_config(reward_stage=1))
        self.assertEqual(legacy["rewards"]["hind_width_scale"], 1.)
        self.assertNotIn("feet_contact_balance", legacy["rewards"]["weights"])
        changed = resolve_config(SimpleNamespace(resume_rewards=True), dict(format=FORMAT, config=legacy))
        self.assertEqual(changed, load_config())
        self.assertEqual(changed["rewards"]["params"]["feet_clearance"]["target_height"], .10)
        self.assertEqual(state["config"], cfg)

    def test_previous_scheme_name_preserves_snapshot(self):
        saved = load_config()
        saved["rewards"]["scheme"] = "dreamwaq"
        saved["rewards"]["weights"]["joint_power"] = -0.0003
        saved["rewards"]["params"]["base_height_l2"]["target_height"] = .39
        state = dict(format=FORMAT, config=saved)
        for play in (False, True):
            restored = resolve_config(SimpleNamespace(), state, play=play)
            self.assertEqual(restored["rewards"], dict(saved["rewards"], scheme="default"))
            self.assertEqual(saved["rewards"]["scheme"], "dreamwaq")

    def test_invalid_snapshots(self):
        for key, value in (("minimum_step_reward", float("nan")), ("only_positive_rewards", True),
                           ("scheme", "typo")):
            cfg = load_config()
            cfg["rewards"][key] = value
            with self.assertRaises(ValueError):
                validate(cfg)
        for key, value in (("minimum_distance", .50), ("asset_cfg", "toes"), ("maximum_distance", 0.)):
            cfg = load_config()
            cfg["rewards"]["params"]["feet_lateral_distance"][key] = value
            with self.assertRaises(ValueError):
                validate(cfg)
        cfg = load_config()
        cfg["rewards"]["weights"]["roll"] = -5.
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_total_floor_preserves_nonfinite_values(self):
        raw = torch.tensor([-float("inf"), -20., -10., -.01, 12., float("inf"), float("nan")])
        expected = raw.clone()
        expected[1] = -10.
        torch.testing.assert_close(floor_step_reward(raw, -10.), expected, equal_nan=True)

    def test_invalid_sample_mask(self):
        data = SimpleNamespace(**{key: torch.zeros(5, 3) for key in (
            "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
            "joint_pos", "joint_vel", "applied_torque")})
        data.root_lin_vel_w[:2, 0] = torch.tensor([20., -21.])
        data.root_ang_vel_w[2, 1] = 51.
        data.joint_vel[3, 2] = -101.
        data.applied_torque[4, 0] = float("nan")
        env = SimpleNamespace(_numerical_invalid=invalid_reward_state(data))
        term = QuarantinedRewardTerm(lambda env: torch.ones(5))
        torch.testing.assert_close(term(env), torch.tensor([1., 0., 0., 0., 0.]))
