"""启动 Kit 后才导入任务。运行方式见 README。"""
import argparse
from pathlib import Path

import warp  # 在 Kit 修改搜索路径之前加载指定的 Warp 1.8.1
from isaaclab.app import AppLauncher


def main(rollout=None):
    play = rollout is not None
    parser = argparse.ArgumentParser(description="BPX 多地形 HIM 盲走训练")
    parser.add_argument("--task", default="BPX-Velocity-Rough-HIMLoco-v0")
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
        parser.add_argument("--resume-him", action="store_true",
                            help="配合 --resume，仅更新 HIM 速度标签、目标输入和交换损失归约，保留断点原型数")
        parser.add_argument("--resume-stairs", action="store_true",
                            help="配合 --resume，更新起始踏面深度，保留最终踏面深度")
        parser.add_argument("--resume-rewards", action="store_true",
                            help="配合 --resume，换用当前默认奖励。显式指定 --reward-stage 可选原 HIMLoco 奖励")
        parser.add_argument("--reward-stage", type=int, choices=(1, 2, 3),
                            help="选用旧版 HIMLoco 奖励阶段 1/2/3。省略时新训练使用默认奖励，续训切换需 --resume-rewards")
        parser.add_argument("--mirror-augmentation", action=argparse.BooleanOptionalAction, default=None,
                            help="独立开关 PPO 和 HIM 左右镜像增强，省略时沿用配置或断点")
        parser.add_argument("--mirror-loss-coeff", type=float,
                            help="Actor 镜像损失系数，0 关闭，省略时沿用配置或断点")
        parser.add_argument("--resume-commands", action="store_true",
                            help="配合 --resume，应用当前速度指令课程配置")
        parser.add_argument("--resume-randomization", action="store_true",
                            help="配合 --resume，应用执行器延迟、关节摩擦、周期外力和三项观测噪声的当前设置")
        parser.add_argument("--resume-terrain", action="store_true",
                            help="配合 --resume，仅更新地形列数和比例，换类型的环境从 0 级开始")
    parser.add_argument("--out", type=Path, help="新建的日志目录，默认按时间命名")
    parser.add_argument("--check", action="store_true", help="只测试环境、提前超时与末帧捕获")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if play and args.num_envs is None:
        args.num_envs = 16
    from bpx_himloco.config import randomization_summary, resolve_config

    # 先检查参数和保存的网络结构，配置有误时不启动昂贵的仿真过程。
    state = None
    try:
        if args.resume:
            from bpx_himloco.tasks.agents.checkpoint import read_checkpoint
            state = read_checkpoint(args.resume)
        settings = resolve_config(args, state, play=play)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    vars(args).update(settings["training"])
    only_positive_rewards = settings["rewards"]["only_positive_rewards"]
    print(f"原型数 {settings['him']['num_prototypes']}，"
          f"隐变量 {settings['him']['latent_dim']} 维，历史 {settings['him']['history_length']} 帧")
    rewards = settings["rewards"]
    print("奖励方案", rewards.get("scheme", "legacy"), "生效权重", rewards["weights"])
    print("每步总奖励下限", 0 if only_positive_rewards else rewards.get("minimum_step_reward", "无限制"))
    print("HIM 速度监督", "同回合下一帧" if settings["him"]["predict_next_velocity"] else "当前帧")
    print("PPO 与 HIM 左右镜像增强", settings["ppo"]["mirror_augmentation"],
          "Actor 镜像损失系数", settings["ppo"]["mirror_loss_coeff"])
    print("HIM 后继目标包含真实速度", settings["him"]["target_uses_velocity"],
          "交换损失全元素平均", settings["him"]["swap_mean"])
    print("楼梯踏面深度 (m)", settings["terrain"]["stair_start_width"], "→", settings["terrain"]["stair_width"])
    if rewards.get("scheme") == "default":
        print("默认奖励参数", rewards["params"])
    else:
        print("HIMLoco 奖励参数", {k: v for k, v in rewards.items() if k != "weights"})
    terrain_names = ("起伏", "方块", "下台阶", "上台阶", "正坡", "反坡", "平地")
    print("地形比例", dict(zip(terrain_names, settings["terrain"]["proportions"])))
    task = settings["task"]
    if task["command_grid"] is None or task["command_grid"].get("terrain_forward", False):
        print("非站立回合直行抽样", {k: v for k, v in task.items() if "_forward_" in k})
    if task["command_grid"] is not None:
        print("速度指令网格课程", {**task["command_grid"], **{k: task[k] for k in ("vx", "vy", "wz", "standing_probability")}})
    print("本次随机化设置", randomization_summary(settings))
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
                contact = env.unwrapped.scene.sensors["contact_forces"]
                assert contact.data.net_forces_w_history.shape[1] == cfg.decimation
                print("观测顺序", env.unwrapped.observation_manager.active_terms)
                # 即使恢复携带 tilt_limit 的旧断点，Lab 也只允许这两项终止回合。
                terminations = env.unwrapped.termination_manager.active_terms
                assert set(terminations) == {"timeout", "body_hit"}, terminations
                print("生效终止项", terminations)
                # 检验真正注册到管理器的项目，避免配置里已关闭的项仍参与计算。
                weights = settings["rewards"]["weights"]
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
                test_action = min(0.125, agent_cfg.clip_actions)
                action = torch.full((args.num_envs, ACTIONS), test_action, device=vec.device)
                history, _, done, info = vec.step(action)
                ids, last = info["terminal"]
                assert done.sum() == 1 and ids[0] == 0 and info["time_outs"][0]
                assert (last[0, 33:45] == test_action).all() and (history[0, 33:] == 0).all()
                robot = env.unwrapped.scene["robot"].data
                expected_targets = robot.default_joint_pos.clone()
                expected_targets[1:] += test_action * settings["control"]["action_scale"]
                torch.testing.assert_close(robot.joint_pos_target, expected_targets)
                progress = env.unwrapped.terrain_progress
                assert progress.take_metrics()["terrain_eligible"] == int(moving[0])
                assert progress.target[0] == 0
                torch.testing.assert_close(progress.target[1:], (speed * moving)[1:])
                assert all(f"Episode_Reward/{name}" in info["log"] for name in expected)
                for _ in range(12):
                    history, reward, _, info = vec.step(action)
                    raw = env.unwrapped.reward_buf
                    floor = 0 if only_positive_rewards else rewards.get("minimum_step_reward")
                    torch.testing.assert_close(reward, raw if floor is None else raw.clamp_min(floor))
                    assert torch.isfinite(info["observations"]["critic"]).all() and torch.isfinite(reward).all()
                check_standing_episode(vec, action)
                if env.unwrapped.grid_command is not None:
                    check_command_grid(vec)
                print("BPX_CHECK_OK")
            elif play:
                rollout(vec, launcher.app, state, settings, args.play_steps)
            else:
                train(vec, args, agent_cfg, state)
        finally:
            env.close()
    finally:
        launcher.app.close()


def check_standing_episode(vec, action):
    """检查手动复位的首帧，以及自动复位后直到超时仍只有一条指令。"""
    velocity = vec.unwrapped.command_manager.get_term("base_velocity")
    progress = vec.unwrapped.terrain_progress
    probability = velocity.cfg.rel_standing_envs
    try:
        velocity.cfg.rel_standing_envs = 1.0
        history, info = vec.reset()
        assert (velocity.command == 0).all() and (history[:, :3] == 0).all()
        assert (info["observations"]["critic"][:, :3] == 0).all()
        vec.episode_length_buf[:] = vec.max_episode_length - 1
        _, _, _, info = vec.step(action)
        assert info["time_outs"].all() and velocity.is_standing_env.all()
    finally:
        velocity.cfg.rel_standing_envs = probability

    # 自动复位当步已扣一次；只快进剩余时钟，再由真实的超时步结算课程。
    progress.take_metrics()
    for _ in range(vec.max_episode_length - 1):
        velocity.compute(vec.unwrapped.step_dt)
    assert (velocity.command_counter == 1).all(), "超时前不应重新采样指令"
    vec.episode_length_buf[:] = vec.max_episode_length - 1
    _, _, _, info = vec.step(action)
    assert info["time_outs"].all() and progress.take_metrics()["terrain_eligible"] == 0


def check_command_grid(vec):
    """强制普通指令换段，检查专项直行保持不变且不计入网格。"""
    import torch

    env = vec.unwrapped
    velocity = env.grid_command
    probability = velocity.cfg.rel_standing_envs
    try:
        velocity.cfg.rel_standing_envs = 0.0
        vec.reset()
        assert not velocity.is_standing_env.any()
        assert torch.isfinite(velocity.command).all()
        grid = velocity.cell >= 0
        fixed = ~grid
        before = velocity.command.clone()
        assert (before[fixed, 0] > 0).all() and (before[fixed, 1:] == 0).all()
        assert torch.isinf(velocity.time_left[fixed]).all()
        samples = velocity.grid.samples.clone()
        expected = torch.unique(velocity.cell[grid])
        velocity.time_left[grid] = env.step_dt
        action = torch.zeros((vec.num_envs, vec.num_actions), device=vec.device)
        vec.step(action)
        assert (velocity.command_counter[grid] == 2).all()
        assert (velocity.command_counter[fixed] == 1).all()
        torch.testing.assert_close(velocity.command[fixed], before[fixed])
        assert (velocity.steps == 0).all()
        samples[expected] += 1
        torch.testing.assert_close(velocity.grid.samples, samples)
    finally:
        velocity.cfg.rel_standing_envs = probability


def train(env, args, agent_cfg, state):
    """保存完整配置后，把采样、更新和日志交给 RSL-RL。"""
    import json
    from datetime import datetime
    from bpx_himloco.tasks.agents.him_runner import HIMRunner

    output = args.out or Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    print("实验目录", output.resolve())
    (output / "params").mkdir()
    for filename, data in (
        ("args.json", vars(args)),
        ("config.json", agent_cfg.settings),
        ("params/env.json", env.cfg.to_dict()),
        ("params/agent.json", agent_cfg.to_dict()),
    ):
        (output / filename).write_text(
            json.dumps(data, default=str, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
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
