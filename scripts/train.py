"""启动 Kit 后才导入任务。运行方式见 README。"""
import argparse
from pathlib import Path

import warp  # 在 Kit 修改搜索路径之前加载指定的 Warp 1.8.1
from isaaclab.app import AppLauncher


def main(rollout=None):
    play = rollout is not None
    parser = argparse.ArgumentParser(description="BPX 多地形 HIM 盲走训练")
    parser.add_argument("--task", default="BPX-Velocity-Rough-HIMLoco-v0")
    parser.add_argument("--config", type=Path, help="完整 YAML 配置，默认 configs/himloco.yaml")
    parser.add_argument("--profile", choices=("paper", "bpx"), help="选择 HIM 监督目标及算法预设")
    parser.add_argument("--reward-profile", choices=("auto", "paper", "bpx"),
                        help="单独选择奖励方案，auto 跟随 --profile")
    parser.add_argument("--num-envs", "--num_envs", type=int)
    parser.add_argument("--iterations", "--max_iterations", type=int, help="本次新增的迭代数")
    parser.add_argument("--steps", type=int, help="每轮每台机器人采集的策略步数")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--seed", type=int)
    if play:
        parser.add_argument("--checkpoint", dest="resume", type=Path, required=True)
        parser.add_argument("--play-steps", type=int, default=1000, help="回放策略步数")
    else:
        parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, help="新建的日志目录，默认按时间命名")
    parser.add_argument("--check", action="store_true", help="只测试环境、提前超时与末帧捕获")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if play and args.num_envs is None:
        args.num_envs = 16
    from bpx_himloco.config import resolve_config, reward_profile
    import yaml

    # 先检查参数和保存的网络结构，配置有误时不启动昂贵的仿真过程。
    state = None
    try:
        if args.resume:
            from bpx_himloco.checkpoint import read_checkpoint
            state = read_checkpoint(args.resume)
        settings = resolve_config(args, state)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    vars(args).update(settings["training"])
    profile = settings["profiles"][args.profile]
    reward_name = reward_profile(settings)
    only_positive_rewards = settings["rewards"][reward_name]["only_positive_rewards"]
    print(f"算法方案 {args.profile}，奖励方案 {reward_name}，原型数 {profile['num_prototypes']}，"
          f"隐变量 {settings['him']['latent_dim']} 维，历史 {settings['him']['history_length']} 帧")
    print("每步总奖励", "负值截为 0" if only_positive_rewards else "保留负值")
    if args.out and args.out.exists() and not args.check:
        parser.error("--out 请指定未占用的新目录，防止覆盖历史实验")
    launcher = AppLauncher(args)
    try:
        import torch
        import gymnasium as gym
        from bpx_himloco.tasks import TASK_ID
        from bpx_himloco.tasks.agents.rsl_rl_ppo_cfg import BPXHIMRunnerCfg
        from bpx_himloco.tasks.rough_env_cfg import BPXRoughEnvCfg
        from bpx_himloco.tasks.vec_env import HIMVecEnvWrapper
        from bpx_himloco.contract import ACTIONS, CRITIC, FRAME
        if args.task != TASK_ID:
            parser.error(f"本工程注册的任务为 {TASK_ID}")
        cfg = BPXRoughEnvCfg(settings=settings)
        agent_cfg = BPXHIMRunnerCfg(settings=settings)
        cfg.sim.device = agent_cfg.device = args.device
        agent_cfg.validate()
        env = gym.make(args.task, cfg=cfg)
        try:
            if args.check:
                obs, _ = env.reset(seed=args.seed)
                assert obs["policy"].shape == (args.num_envs, FRAME)
                assert obs["critic"].shape == (args.num_envs, CRITIC)
                print("观测顺序", env.unwrapped.observation_manager.active_terms)
                # 检验真正注册到管理器的项目，避免配置里已关闭的项仍参与计算。
                weights = settings["rewards"][reward_name]["weights"]
                expected = {name: w for name, w in weights.items() if w != 0}
                manager = env.unwrapped.reward_manager
                actual = {name: manager.get_term_cfg(name).weight for name in manager.active_terms}
                assert actual == expected, (actual, expected)
                print("生效奖励", actual)
            vec = HIMVecEnvWrapper(env, settings["him"]["history_length"], agent_cfg.clip_actions,
                                   only_positive_rewards=only_positive_rewards)
            if args.check:
                history, _ = vec.get_observations()
                assert history.shape == (args.num_envs, vec.num_obs)
                # 只将第一个环境推到超时边界，同时检验官方包装器和新回合历史清零。
                vec.episode_length_buf[0] = vec.max_episode_length - 1
                velocity = env.unwrapped.command_manager.get_term("base_velocity")
                speed = velocity.command[:, :2].norm(dim=1)
                moving = (speed > settings["task"]["min_speed"]) & ~velocity.is_standing_env
                action = torch.full((args.num_envs, ACTIONS), 0.125, device=vec.device)
                history, _, done, info = vec.step(action)
                ids, last = info["terminal"]
                assert done.sum() == 1 and ids[0] == 0 and info["time_outs"][0]
                assert (last[0, 33:45] == 0.125).all() and (history[0, 33:] == 0).all()
                progress = env.unwrapped.terrain_progress
                assert progress.take_metrics()["terrain_eligible"] == int(moving[0])
                assert progress.target[0] == 0
                torch.testing.assert_close(progress.target[1:], (speed * moving)[1:])
                assert "Episode_Reward/linear" in info["log"] or not weights["linear"]
                for _ in range(12):
                    history, reward, _, info = vec.step(action)
                    raw = env.unwrapped.reward_buf
                    torch.testing.assert_close(reward, raw.clamp_min(0) if only_positive_rewards else raw)
                    assert torch.isfinite(info["observations"]["critic"]).all() and torch.isfinite(reward).all()
                print("BPX_CHECK_OK")
            elif play:
                rollout(vec, launcher.app, state, settings, args.play_steps)
            else:
                train(vec, args, agent_cfg, state)
        finally:
            env.close()
    finally:
        launcher.app.close()


def train(env, args, agent_cfg, state):
    """保存完整配置后，把采样、更新和日志交给 RSL-RL。"""
    import json
    from datetime import datetime
    import yaml
    from isaaclab.utils.io import dump_yaml
    from bpx_himloco.algorithms.him_runner import HIMRunner

    output = args.out or Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    print("实验目录", output.resolve())
    (output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    (output / "config.yaml").write_text(
        yaml.safe_dump(agent_cfg.settings, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    dump_yaml(str(output / "params/env.yaml"), env.cfg)
    dump_yaml(str(output / "params/agent.yaml"), agent_cfg)
    runner = HIMRunner(env, agent_cfg.to_dict(), output, device=agent_cfg.device)
    try:
        if state is not None:
            runner.restore(state)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    finally:
        if runner.writer is not None:
            runner.writer.close()


if __name__ == "__main__":
    main()
