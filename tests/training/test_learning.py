"""训练端无 Kit 测试。特意构造会跨回合泄漏的相邻样本。"""
import unittest

import torch

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

from bpx_himloco.contract import ACTIONS, CRITIC, FRAME, INPUT
from bpx_himloco.config import load_config
from bpx_himloco.tasks.agents.him_estimator import assignments
from bpx_himloco.tasks.agents.him_actor_critic import HIMActorCritic
from bpx_himloco.tasks.agents.him_ppo import HIMPPO
from bpx_himloco.tasks.agents.history import push
from bpx_himloco.tasks.agents.parameters import policy_parameters, runner_parameters
from bpx_himloco.tasks.agents.symmetry import augment, mirror_critic, mirror_frames, mirror_joints


def build_algorithm(envs=8, steps=3, **ppo):
    cfg = load_config()
    cfg["ppo"].update(ppo)
    policy = HIMActorCritic(cfg, **policy_parameters(cfg))
    params = runner_parameters(cfg)["algorithm"]
    params.pop("class_name")
    algo = HIMPPO(policy, cfg, **params)
    algo.init_storage("rl", envs, steps, [policy.him.input_dim], [CRITIC], [ACTIONS])
    return algo


class LearningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_mirror_history_actions_and_labels(self):
        obs = torch.arange(1., INPUT + 1).view(1, INPUT)
        actions = torch.arange(1., ACTIONS + 1).view(1, ACTIONS)
        batch, targets = augment(obs=obs, actions=actions, env=None, obs_type="policy")
        self.assertEqual(targets[1].tolist(), [-2, -1, -4, -3, 6, 5, 8, 7, 10, 9, 12, 11])
        self.assertEqual(batch[1, :9].tolist(), [1, -2, -3, -4, 5, -6, 7, -8, 9])
        self.assertEqual(batch[1, FRAME + 1], -47)
        torch.testing.assert_close(mirror_frames(batch[1:]), obs)
        torch.testing.assert_close(mirror_joints(targets[1:]), actions)
        critic = torch.arange(1., CRITIC + 1).view(1, CRITIC)
        reflected = mirror_critic(critic)
        self.assertEqual(reflected[0, 45:51].tolist(), [46, -47, 48, 49, -50, 51])
        self.assertEqual(reflected[0, 51], 222)
        torch.testing.assert_close(mirror_critic(critic[:, :48]), reflected[:, :48])
        torch.testing.assert_close(mirror_critic(reflected), critic)

    def test_history(self):
        history = torch.ones(2, INPUT)
        frame = torch.full((2, FRAME), 2.0)
        out = push(history, frame, torch.tensor([True, False]))
        self.assertTrue((out[:, :FRAME] == 2).all())
        self.assertTrue((out[0, FRAME:] == 0).all())
        self.assertTrue((out[1, FRAME:] == 1).all())
        self.assertTrue((history == 1).all())

    def test_balanced_labels(self):
        scores = torch.randn(128, 32, requires_grad=True) * 0.01
        q = assignments(scores, 0.05, 3)
        self.assertFalse(q.requires_grad)
        torch.testing.assert_close(q.sum(1), torch.ones(128))
        torch.testing.assert_close(q.sum(0), torch.full((32,), 4.0), atol=1e-4, rtol=0)

    def test_gae_edges(self):
        # 同时构造超时、摔倒、两者同时发生的环境。新回合的高奖励不能泄漏。
        algo = build_algorithm(envs=3, steps=2)
        history = torch.zeros(3, algo.policy.him.input_dim)
        critic = torch.zeros(3, CRITIC)
        final = torch.full_like(critic, 7)
        with torch.inference_mode():
            algo.act(history, critic)
            info = dict(observations={"critic": critic}, terminal=(torch.arange(3), final),
                        terminated=torch.tensor([False, True, True]), time_outs=torch.tensor([True, False, True]))
            algo.process_env_step(torch.ones(3), torch.ones(3), info)
            algo.act(history, critic)
            info.update(terminal=None, terminated=torch.zeros(3).bool(), time_outs=torch.zeros(3).bool())
            algo.process_env_step(torch.full((3,), 100.), torch.zeros(3), info)
            algo.compute_returns(critic)
            expected = torch.ones(3)
            expected[0] += algo.gamma * algo.policy.evaluate(final)[0, 0]
            torch.testing.assert_close(algo.storage.returns[0, :, 0], expected)
            self.assertTrue((algo.storage.successor[0] == 7).all())
            self.assertTrue((algo.storage.step_rewards[0] == 1).all())

    def test_gradients_and_targets(self):
        agent = build_algorithm().policy
        x = torch.randn(64, agent.him.input_dim)
        agent(x).sum().backward()
        self.assertTrue(all(p.grad is None for p in agent.him.parameters()))
        agent.zero_grad(set_to_none=True)
        future = torch.randn(64, CRITIC)
        mse, swap = agent.him.losses(x, future, future)
        (mse + swap).backward()
        self.assertTrue(all(p.grad is None for p in agent.actor.parameters()))
        for p in agent.him.parameters():
            self.assertGreater(p.grad.abs().sum(), 0)
        # 更换后继外力和地形，相同的状态响应应给出相同的两个损失。
        future[:, 48:] -= 10
        torch.testing.assert_close((mse, swap), agent.him.losses(x, future, future))

    def test_target_input_and_velocity_labels(self):
        algo = build_algorithm()
        agent = algo.policy
        him = agent.him
        self.assertEqual(him.prototypes.shape, (algo.settings["him"]["num_prototypes"],
                                                algo.settings["him"]["latent_dim"]))
        x = torch.randn(64, him.input_dim)
        current, future = torch.randn(2, 64, CRITIC)
        before = him.losses(x, future, current)
        future[:, :3] += 100
        torch.testing.assert_close(before, him.losses(x, future, current))
        inputs = []
        hook = him.target.register_forward_pre_hook(lambda module, args: inputs.append(args[0].clone()))
        self.addCleanup(hook.remove)
        future[:, FRAME:FRAME + 3] += 100
        self.assertGreater(him.losses(x, future, current)[0], before[0])
        torch.testing.assert_close(inputs[-1], future[:, 3:FRAME + 3])
        him.params["predict_next_velocity"] = False
        legacy_mse = him.losses(x, future, current)[0]
        expected = (him(x)[0] - current[:, FRAME:FRAME + 3]).square().mean()
        torch.testing.assert_close(legacy_mse, expected)
        him.params["target_uses_velocity"] = False
        him.losses(x, future, current)
        torch.testing.assert_close(inputs[-1], future[:, :FRAME])
        current[:, 45:48] += 5
        self.assertGreater(him.losses(x, future, current)[0], legacy_mse)

    def test_velocity_target_uses_terminal_successor(self):
        # 第一个环境刚复位。环境返回的是新回合初帧，HIM 必须使用旧回合末帧。
        algo = build_algorithm()
        him = algo.policy.him
        x = torch.randn(8, him.input_dim)
        current = torch.zeros(8, CRITIC)
        future = torch.ones_like(current)
        final = torch.full((1, CRITIC), 3.)
        ids = torch.tensor([0])
        done = torch.zeros(8, dtype=torch.bool)
        done[0] = True
        with torch.inference_mode():
            algo.act(x, current)
            algo.process_env_step(torch.zeros(8), done, {
                "observations": {"critic": future}, "terminal": (ids, final),
                "terminated": done, "time_outs": torch.zeros_like(done),
            })
            successor = algo.storage.successor[0]
            expected = torch.ones(8, 3)
            expected[0] = 3.
            prediction = him(x)[0]
            mse, _ = him.losses(x, successor, current)
            torch.testing.assert_close(mse, (prediction - expected).square().mean())
            him.params["predict_next_velocity"] = False
            legacy, _ = him.losses(x, successor, current)
            torch.testing.assert_close(legacy, prediction.square().mean())

    def test_swap_mean_scales_loss_and_gradient(self):
        him = build_algorithm().policy.him
        x = torch.randn(32, him.input_dim)
        current, future = torch.randn(2, 32, CRITIC)
        mean = him.losses(x, future, current)[1]
        grad = torch.autograd.grad(mean, him.encoder[0].weight)[0]
        him.params["swap_mean"] = False
        legacy = him.losses(x, future, current)[1]
        factor = len(him.prototypes)
        torch.testing.assert_close(mean * factor, legacy)
        torch.testing.assert_close(grad * factor, torch.autograd.grad(legacy, him.encoder[0].weight)[0])

    def test_mirror_loss_and_augmentation_switches(self):
        for augmentation, coeff in ((False, .02), (True, 0.), (False, 0.)):
            algo = build_algorithm(mirror_augmentation=augmentation, mirror_loss_coeff=coeff)
            if not augmentation and not coeff:
                self.assertIsNone(algo.symmetry)
            else:
                self.assertEqual(algo.symmetry["use_data_augmentation"], augmentation)
                self.assertEqual(algo.symmetry["use_mirror_loss"], coeff > 0)
                self.assertEqual(algo.symmetry["mirror_loss_coeff"], coeff)

    def test_rollout_and_update(self):
        algo = build_algorithm()
        agent = algo.policy
        self.assertIsInstance(algo, PPO)
        self.assertIsInstance(agent, ActorCritic)
        self.assertIsInstance(algo.storage, RolloutStorage)
        self.assertIs(HIMPPO.compute_returns, PPO.compute_returns)
        old = {name: p.clone() for name, p in agent.named_parameters()}
        critic = torch.randn(8, CRITIC)
        with torch.inference_mode():
            for _ in range(3):
                algo.act(torch.randn(8, agent.him.input_dim), critic)
                critic = torch.randn(8, CRITIC)
                mask = torch.zeros(8, dtype=torch.bool)
                algo.process_env_step(torch.rand(8), mask, dict(
                    observations={"critic": critic}, terminal=None, terminated=mask, time_outs=mask))
            algo.compute_returns(critic)
        stats = algo.update()
        self.assertTrue(algo.symmetry["use_mirror_loss"])
        self.assertEqual(algo.symmetry["mirror_loss_coeff"], .02)
        self.assertGreater(stats["symmetry"], 0.)
        self.assertIn("surrogate", stats)
        self.assertIn("swap", stats)
        self.assertTrue(torch.isfinite(torch.tensor(list(stats.values()))).all())
        for name, param in agent.named_parameters():
            self.assertFalse(torch.equal(old[name], param), name)
        self.assertTrue(all(p.grad is None for p in agent.him.parameters()))


if __name__ == "__main__":
    unittest.main()
