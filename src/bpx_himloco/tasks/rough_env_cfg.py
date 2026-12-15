"""BPX 的 Isaac Lab 2.2.1 Manager-Based 任务。必须在 AppLauncher 启动后导入。

场景、地形尺寸和域随机化取自本机 BPX_DreamWaQ 的 rough_env_cfg.py。
HIM 的历史由 HIMVecEnvWrapper 统一管理，避免 ObservationManager 按观测项分别堆叠。
"""
import isaaclab.envs.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from ..config import load_config, reward_profile
from ..contract import JOINTS
from .mdp.events import EventCfg, configure_events
from .mdp.observations import ObservationsCfg, configure_observations
from .mdp.rewards import make_rewards
from .scene import BPXSceneCfg, configure_scene
from .mdp.curriculum import CurriculumCfg, record_progress_and_time_out


@configclass
class CommandsCfg:
    """速度指令：每回合均匀采样一次，便于将行程和指令比较。"""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(),
    )


@configclass
class ActionsCfg:
    """关节位置目标动作：q = q_default + action_scale × a（与部署一致）。"""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=list(JOINTS), preserve_order=True,
        use_default_offset=True,
    )


@configclass
class TerminationsCfg:
    timeout = DoneTerm(func=record_progress_and_time_out, time_out=True)
    body_hit = DoneTerm(func=mdp.illegal_contact, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso")})
    fallen = DoneTerm(func=mdp.bad_orientation)


@configclass
class BPXRoughEnvCfg(ManagerBasedRLEnvCfg):
    settings: dict | None = None
    scene: BPXSceneCfg = BPXSceneCfg(num_envs=1, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        # 实例化后再赋值，允许同一进程构建多份互不影响的实验配置。
        config = self.settings if self.settings is not None else load_config()
        run, control, task = config["training"], config["control"], config["task"]
        self.seed = run["seed"]
        self.decimation = control["decimation"]
        self.episode_length_s = task["episode_s"]
        self.sim.dt = control["dt"]
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        configure_scene(self.scene, config)
        configure_observations(self.observations, control)
        configure_events(self.events, config["randomization"], self.sim.dt * self.decimation)
        self.rewards = make_rewards(config["rewards"][reward_profile(config)])
        self.actions.joint_pos.scale = float(control["action_scale"])

        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (self.episode_length_s,) * 2
        cmd.rel_standing_envs = task["standing_probability"]
        cmd.ranges.lin_vel_x = tuple(task["vx"])
        cmd.ranges.lin_vel_y = tuple(task["vy"])
        cmd.ranges.ang_vel_z = tuple(task["wz"])
        self.terminations.timeout.params = {"min_speed": task["min_speed"]}
        self.terminations.body_hit.params["threshold"] = task["contact_threshold"]
        self.terminations.fallen.params["limit_angle"] = task["tilt_limit"]
        self.curriculum.terrain.params = {
            key: task[key] for key in ("promotion_ratio", "demotion_ratio", "max_xy_error", "max_yaw_error")
        }
