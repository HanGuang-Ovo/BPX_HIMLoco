"""在终止检查时采样，在自动复位前调整下一回合的地形难度。"""
import isaaclab.envs.mdp as mdp


def record_progress_and_time_out(env, min_speed):
    """Lab 每策略步在物理更新后、复位和重采样指令前调用一次，保留官方超时语义。"""
    data = env.scene["robot"].data
    command = env.command_manager.get_command("base_velocity")
    env.terrain_progress.record(
        command, data.root_lin_vel_b[:, :2],
        data.root_ang_vel_b[:, 2], data.root_pos_w[:, :2] - env.scene.env_origins[:, :2], min_speed,
    )
    # 逐足上楼奖励使用当前帧的位置和指令掩码，需先更新课程统计。
    env.record_contacts(command)
    if env.grid_command is not None:
        env.grid_command.record_step()
    return mdp.time_out(env)


def adjust_level(env, env_ids, promotion_ratio, demotion_ratio, max_xy_error, max_yaw_error):
    terrain = env.scene.terrain
    up, down = env.terrain_progress.finish(
        env_ids, env.episode_length_buf[env_ids], env.termination_manager.terminated[env_ids],
        env.termination_manager.time_outs[env_ids], promotion_ratio, demotion_ratio, max_xy_error, max_yaw_error,
    )
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()
