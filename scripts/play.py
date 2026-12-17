"""在 Isaac Lab 内回放确定性策略。共享训练入口的任务、历史帧与动作限幅。"""


def rollout(env, app, state, settings, steps):
    import torch
    from bpx_himloco.tasks.agents.parameters import policy_parameters
    from bpx_himloco.tasks.agents.him_actor_critic import HIMActorCritic

    policy = HIMActorCritic(settings, **policy_parameters(settings)).to(env.device).eval()
    policy.load_state_dict(state["model"])
    history, _ = env.get_observations()
    with torch.inference_mode():
        for index in range(steps):
            if not app.is_running():
                break
            action = policy.act_inference(history)
            history, reward, done, _ = env.step(action)
            if index % 100 == 0 or index + 1 == steps:
                print(f"回放 {index + 1}/{steps}，平均步奖励 {reward.mean().item():.5f}，结束环境 {done.sum().item()}")


if __name__ == "__main__":
    from train import main
    main(rollout)
