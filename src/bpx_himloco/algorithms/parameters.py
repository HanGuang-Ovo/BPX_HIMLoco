"""把工程 YAML 映射到 RSL-RL 2.3.3 参数。训练、测试与导出使用同一组网络尺寸。"""


def policy_parameters(settings):
    ppo = settings["ppo"]
    profile = settings["profiles"][settings["training"]["profile"]]
    return dict(actor_hidden_dims=ppo["actor_hidden"], critic_hidden_dims=ppo["critic_hidden"],
                activation="elu", init_noise_std=profile["init_noise_std"], noise_std_type="log")


def runner_parameters(settings):
    run, ppo = settings["training"], settings["ppo"]
    profile = settings["profiles"][run["profile"]]
    return dict(
        seed=run["seed"], num_steps_per_env=run["steps"], max_iterations=run["iterations"],
        save_interval=run["save_every"], clip_actions=settings["control"]["action_clip"],
        empirical_normalization=False, experiment_name="bpx_himloco", logger="tensorboard",
        policy=dict(class_name="HIMActorCritic", **policy_parameters(settings)),
        algorithm=dict(
            class_name="HIMPPO", num_learning_epochs=ppo["epochs"], num_mini_batches=ppo["num_mini_batches"],
            gamma=ppo["gamma"], lam=ppo["lam"], clip_param=ppo["clip_param"], value_loss_coef=1.0,
            use_clipped_value_loss=True, entropy_coef=ppo["entropy_coef"], learning_rate=ppo["learning_rate"],
            desired_kl=ppo["desired_kl"], schedule="adaptive", max_grad_norm=profile["max_grad_norm"],
        ),
    )
