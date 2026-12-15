"""在终止检查时采样，在自动复位前调整下一回合的地形难度。"""
import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass


def record_progress_and_time_out(env, min_speed):
    """Lab 每策略步在物理更新后、复位和重采样指令前调用一次，保留官方超时语义。"""
    data = env.scene["robot"].data
    velocity = env.command_manager.get_term("base_velocity")
    # 首次手动 reset 会先采样再由下次 compute 清零站立指令。不能把这一帧算成移动回合。
    command = velocity.command.masked_fill(velocity.is_standing_env[:, None], 0.0)
    env.terrain_progress.record(
        command, data.root_lin_vel_b[:, :2],
        data.root_ang_vel_b[:, 2], data.root_pos_w[:, :2] - env.scene.env_origins[:, :2], min_speed,
    )
    return mdp.time_out(env)


def adjust_level(env, env_ids, promotion_ratio, demotion_ratio, max_xy_error, max_yaw_error):
    terrain = env.scene.terrain
    up, down = env.terrain_progress.finish(
        env_ids, env.episode_length_buf[env_ids], env.termination_manager.terminated[env_ids],
        env.termination_manager.time_outs[env_ids], promotion_ratio, demotion_ratio, max_xy_error, max_yaw_error,
    )
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()


@configclass
class CurriculumCfg:
    terrain = CurrTerm(func=adjust_level)
