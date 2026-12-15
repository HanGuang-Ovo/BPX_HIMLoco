"""训练端无 Kit 测试。特意构造会跨回合泄漏的相邻样本。"""
import unittest

import torch

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

from bpx_himloco.contract import ACTIONS, CRITIC, FRAME, INPUT
from bpx_himloco.config import load_config
from bpx_himloco.modules.him_estimator import assignments
from bpx_himloco.modules.actor_critic import HIMActorCritic
from bpx_himloco.algorithms.him_ppo import HIMPPO
from bpx_himloco.algorithms.history import push
from bpx_himloco.algorithms.parameters import policy_parameters, runner_parameters


def build_algorithm(profile="paper", envs=8, steps=3):
    cfg = load_config()
    cfg["training"]["profile"] = profile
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
        agent = build_algorithm("bpx").policy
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
        # 更换后继指令、外力和地形，相同的状态响应应给出相同的两个损失。
        future[:, :3] += 10
        future[:, 48:] -= 10
        torch.testing.assert_close((mse, swap), agent.him.losses(x, future, future))

    def test_paper_labels(self):
        algo = build_algorithm("paper")
        agent = algo.policy
        him = agent.him
        self.assertEqual(him.prototypes.shape, (algo.settings["profiles"]["paper"]["num_prototypes"],
                                                algo.settings["him"]["latent_dim"]))
        x = torch.randn(64, him.input_dim)
        current, future = torch.randn(2, 64, CRITIC)
        before = him.losses(x, future, current)
        future[:, FRAME:] += 100
        torch.testing.assert_close(before, him.losses(x, future, current))
        current[:, 45:48] += 5
        self.assertGreater(him.losses(x, future, current)[0], before[0])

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
        self.assertIn("surrogate", stats)
        self.assertIn("swap", stats)
        self.assertTrue(torch.isfinite(torch.tensor(list(stats.values()))).all())
        for name, param in agent.named_parameters():
            self.assertFalse(torch.equal(old[name], param), name)
        self.assertTrue(all(p.grad is None for p in agent.him.parameters()))


if __name__ == "__main__":
    unittest.main()
