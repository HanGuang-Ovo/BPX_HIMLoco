"""BPX 粗糙地形训练。直接修改本文件中的默认值，新实验启动时生效。

整体布局与 BPX_DreamWaQ 的 ``tasks/rough_env_cfg.py`` 对齐：场景、观测、
事件、奖励、终止和课程配置都集中在本文件；奖励计算函数见
``tasks/mdp/rewards.py``，网络和优化器见 ``tasks/agents/rsl_rl_ppo_cfg.py``。

模块顶层只依赖标准库。Isaac Lab 的 ``@configclass`` 配置类在首次访问时
再装配（必须在 AppLauncher 启动之后），便于在启动 Kit 之前检查参数。
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrainingCfg:
    num_envs: int = 2048
    steps: int = 24               # 每轮每个环境采集的策略步数
    iterations: int = 3000        # 新实验轮数，续训默认沿用检查点，可用 --iterations 覆盖
    save_every: int = 50
    seed: int = 42


# ── 新训练默认奖励 ───────────────────────────────────────────────────
# 按奖励管理器注册顺序定义权重与函数参数，与 BPX_DreamWaQ 的 RewardsCfg 一致。
# 奖励公式见 mdp/rewards.py；实体选择器由 mdp/reward_registry.py 解析。
# 全部权重仅由 Isaac Lab 乘一次策略步长，步总分只设下限。
@dataclass(frozen=True)
class RewardTerm:
    """单个默认奖励项的权重与参数；对应 DreamWaQ RewardsCfg 中的 RewTerm。"""

    weight: float
    params: dict = field(default_factory=dict)


class RewardsCfg:
    """新训练默认奖励。修改权重或参数只改这里，下次启动生效。"""

    # -- 任务
    "速度跟踪奖励"
    track_lin_vel_xy_exp = RewardTerm(2.0, dict(command_name="base_velocity", std=0.4))
    "角速度跟踪奖励"
    track_ang_vel_z_exp = RewardTerm(1.5, dict(command_name="base_velocity", std=0.4))
    "零指令站立：只在三轴指令近零时生效的窄核速度跟踪"
    track_lin_vel_xy_stand_exp = RewardTerm(
        2.5, dict(command_name="base_velocity", std=0.1, command_threshold=0.1)
    )
    "零指令站立：只在三轴指令近零时生效的窄核偏航跟踪"
    track_ang_vel_z_stand_exp = RewardTerm(
        2.0, dict(command_name="base_velocity", std=0.1, command_threshold=0.1)
    )
    "全零指令时惩罚触地足端水平滑动"
    feet_slip_stand = RewardTerm(
        -1.0, dict(command_name="base_velocity", asset_cfg="ordered_toes", sensor_cfg="ordered_contacts")
    )
    "近零指令下，每只脚连续离地超过 grace_s 秒才扣分。设为 0 恢复首步扣分。"
    feet_contact_stand = RewardTerm(
        -1.0, dict(command_name="base_velocity", sensor_cfg="ordered_contacts",
                   command_threshold=0.1, grace_s=0.20)
    )
    "精确全零指令时软约束默认站姿"
    joint_pos_stand_l2 = RewardTerm(
        -1.5, dict(command_name="base_velocity", asset_cfg="policy_joints")
    )

    # -- 正则
    "z 轴抖动惩罚"
    lin_vel_z_l2 = RewardTerm(-2.0, {})
    "roll/pitch 抖动惩罚"
    ang_vel_xy_l2 = RewardTerm(-0.05, {})
    "高度偏离目标惩罚"
    base_height_l2 = RewardTerm(
        -0.2, dict(asset_cfg="robot", sensor_cfg="height_scanner", target_height=0.42, height_scale=0.10)
    )
    # 机械功率总量与电机功率分布（DreamWaQ Table I）。
    joint_power = RewardTerm(-1.0e-5, dict(asset_cfg="policy_joints"))
    power_distribution = RewardTerm(
        -5.0e-8, dict(asset_cfg="policy_joints", penalty_cap=1.0e8)
    )
    # 保留原有力矩平方正则。
    dof_torques_l2 = RewardTerm(-1.0e-4, {})
    "关节加速度惩罚"
    dof_acc_l2 = RewardTerm(-2.5e-7, dict(asset_cfg="robot", penalty_cap=1.0e8))
    "动作变化率惩罚"
    action_rate_l2 = RewardTerm(-0.03, {})
    "二阶动作差分；与一阶项一样使用未乘 scale 的策略动作"
    action_smoothness_l2 = RewardTerm(-0.01, {})
    "toe_link 原点相对脚下局部地形的目标高度，按足端水平速度加权"
    feet_clearance = RewardTerm(
        -0.03, dict(asset_cfg="toes", sensor_cfg="height_scanner", target_height=0.10, max_ray_distance=0.15)
    )
    "脚间距惩罚：横向 0.26–0.42 m，同侧前后纵向不小于 0.40 m"
    feet_lateral_distance = RewardTerm(
        -1.0, dict(asset_cfg="ordered_toes", minimum_distance=0.26, maximum_distance=0.42)
    )
    feet_longitudinal_distance = RewardTerm(
        -1.0, dict(asset_cfg="ordered_toes", minimum_distance=0.40)
    )
    "移动/转向时在落脚瞬间评价腾空时间"
    feet_air_time = RewardTerm(
        1.0, dict(sensor_cfg="contacts", command_name="base_velocity", threshold=0.3,
                  command_threshold=0.1, yaw_command_threshold=0.1)
    )
    "脚离地时间惩罚"
    feet_air_time_excess = RewardTerm(
        -1.0, dict(sensor_cfg="contacts", maximum_air_time=0.6, penalty_cap=1.0)
    )
    "四脚触地占空比失衡惩罚"
    feet_contact_balance = RewardTerm(
        -3.0, dict(sensor_cfg="contacts", time_constant=0.7)
    )
    "不希望的接触惩罚"
    undesired_contacts = RewardTerm(
        -1.0, dict(sensor_cfg="torso_contacts", threshold=1.0)
    )
    "姿态水平惩罚（基于投影重力）"
    flat_orientation_l2 = RewardTerm(-0.75, {})
    "关节位置越界惩罚"
    joint_pos_limits = RewardTerm(-0.2, {})


REWARD_TERMS = {
    name: (term.weight, term.params)
    for name, term in vars(RewardsCfg).items()
    if isinstance(term, RewardTerm)
}
MINIMUM_STEP_REWARD = -10.0


def reward_defaults(stage=None):
    """新训练使用默认奖励。显式指定阶段可复现历史实验。"""
    if stage is not None:
        from .himloco_rewards import reward_defaults as himloco_defaults
        return himloco_defaults(stage)
    return {
        "scheme": "default",
        "minimum_step_reward": MINIMUM_STEP_REWARD,
        "only_positive_rewards": False,
        "weights": {name: weight for name, (weight, _) in REWARD_TERMS.items()},
        "params": {name: params.copy() for name, (_, params) in REWARD_TERMS.items()},
    }


@dataclass(frozen=True)
class ControlCfg:
    """训练和 MuJoCo 共用。导出时写入 ONNX 元数据。"""

    dt: float = 0.005      # 物理步长，s
    decimation: int = 4    # 每多少物理步更新一次动作
    kp: float = 50.0
    kd: float = 1.2
    torque_limit: float = 30.0  # N·m
    action_scale: float = 0.5   # 目标角 = 默认角 + 缩放系数 × 限幅后动作
    action_clip: float = 5.0
    cmd_scale: tuple[float, float, float] = (2.0, 2.0, 0.25)
    gyro_scale: float = 0.25
    dq_scale: float = 0.05


@dataclass(frozen=True)
class CommandGridCfg:
    """运动指令在 vx / wz 联合网格内采样，同一区间内保持固定。"""

    terrain_forward: bool = True  # 保留出生地形的专项直行，其余运动指令才从网格采样
    resample_s: float | None = None  # 默认整回合一条指令
    vx_resolution: float = 0.5
    yaw_resolution: float = 0.5
    initial_vx_range: tuple[float, float] = (-0.5, 0.5)
    initial_yaw_range: tuple[float, float] = (-0.5, 0.5)
    success_threshold_vx: float = 0.25
    success_threshold_yaw: float = 0.5
    success_ratio_threshold: float = 0.9
    min_samples: int = 5
    ema_alpha: float = 0.7
    exploration_prob: float = 0.1
    low_speed_sampling_prob: float = 0.0  # 保留旧版分地形慢速直行，不额外加采低速
    low_speed_vx_range: tuple[float, float] = (0.05, 0.25)  # 幅值，正负随机
    low_speed_vy_range: tuple[float, float] = (-0.10, 0.10)
    low_speed_yaw_range: tuple[float, float] = (-0.25, 0.25)


@dataclass(frozen=True)
class TaskCfg:
    """速度指令、回合终止和地形升降级。"""

    episode_s: float = 20.0
    vx: tuple[float, float] = (-1.0, 1.0)  # m/s
    vy: tuple[float, float] = (-0.5, 0.5)
    wz: tuple[float, float] = (-1.0, 1.0)  # rad/s
    standing_probability: float = 0.2
    command_grid: CommandGridCfg | None = field(default_factory=CommandGridCfg)
    # command_grid=None 时，专项直行以外的运动指令沿用均匀抽样。
    flat_forward_probability: float = 0.4
    flat_forward_vx: tuple[float, float] = (0.20, 1.00)
    stair_forward_probability: float = 0.5
    stair_forward_vx: tuple[float, float] = (0.35, 0.65)  # 覆盖低速顶阶区间和已有的成功速度
    slow_forward_probability: float = 0.1
    slow_forward_vx: tuple[float, float] = (0.12, 0.30)
    tilt_limit: float = 0.5         # 仅供 MuJoCo --direct-policy 使用，单位 rad。训练不按倾角终止。
    contact_threshold: float = 1.0  # 躯干触地阈值，N
    min_speed: float = 0.1          # 平移指令参与课程的门限，m/s
    promotion_ratio: float = 0.5    # 升级所需有效行程占地块边长的比例
    demotion_ratio: float = 0.5     # 有效行程不足指令期望行程的该比例时降级
    max_xy_error: float = 0.25      # 升级允许的回合平均平面速度误差，m/s
    max_yaw_error: float = 0.30     # 升级允许的回合平均偏航角速度误差，rad/s


@dataclass(frozen=True)
class TerrainCfg:
    levels: int = 10
    columns: int = 10
    # 在原六类后追加平地，保持旧断点的地形编号。最后两列构成连续平地。
    # 依次为随机起伏、方块、下台阶、上台阶、正坡、反坡、平地。
    proportions: tuple[float, ...] = (0.1, 0.2, 0.1, 0.2, 0.1, 0.1, 0.2)
    rough_height: tuple[float, float] = (0.01, 0.06)  # 长度单位为 m
    box_height: tuple[float, float] = (0.03, 0.12)
    box_width: float = 0.45
    stair_height: tuple[float, float] = (0.03, 0.15)
    stair_width: float = 0.15  # 最终目标踏面深度，MuJoCo 评估保持此值
    # 训练时从宽到窄分四段。设为与 stair_width 相同的值可关闭宽度课程。
    stair_start_width: float = 0.30
    slope: tuple[float, float] = (0.0, 0.4)  # 高度变化 / 水平距离


@dataclass(frozen=True)
class RandomizationCfg:
    delay_steps: tuple[int, int] = (0, 2)  # 物理步
    static_friction: tuple[float, float] = (0.5, 1.4)
    dynamic_friction: tuple[float, float] = (0.4, 1.0)
    restitution: tuple[float, float] = (0.0, 0.0)
    kp_factor: tuple[float, float] = (0.9, 1.1)  # 乘以名义增益
    kd_factor: tuple[float, float] = (0.9, 1.1)
    joint_friction: tuple[float, float] = (0.0, 0.05)  # 全零关闭事件
    gyro_noise: float = 0.2     # rad/s
    gravity_noise: float = 0.05  # 单位重力方向
    dq_noise: float = 1.5       # rad/s
    reset_xy: tuple[float, float] = (-0.1, 0.1)
    reset_yaw: tuple[float, float] = (-3.14, 3.14)
    joint_position: tuple[float, float] = (-0.2, 0.2)
    joint_velocity: tuple[float, float] = (-0.1, 0.1)
    push_interval_s: tuple[float, float] = (10.0, 15.0)
    push_velocity: tuple[float, float] = (-0.5, 0.5)
    force_period: int = 8  # 每隔多少策略步施加一次持续 1 步的外力
    force_n: float = 30.0  # 三轴分别在 ±该数值内采样


# ── Isaac Lab 配置类（首次访问时装配） ──────────────────────────────
_LAB_CONFIG_NAMES = frozenset((
    "BPXSceneCfg", "CommandsCfg", "ActionsCfg", "ObservationsCfg", "EventCfg",
    "TerminationsCfg", "CurriculumCfg", "BPXRoughEnvCfg",
))


def _load_lab_config():
    """装配 DreamWaQ 风格的 Isaac Lab 配置类；只能在 AppLauncher 启动后调用。"""
    if "_LAB_CONFIG" in globals():
        return globals()["_LAB_CONFIG"]

    import math

    import isaaclab.envs.mdp as mdp
    import isaaclab.sim as sim_utils
    import isaaclab.terrains as terrain_gen
    from isaaclab.actuators import DelayedPDActuatorCfg, IdealPDActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.managers import (
        CurriculumTermCfg as CurrTerm,
        EventTermCfg as EventTerm,
        ObservationGroupCfg as ObsGroup,
        ObservationTermCfg as ObsTerm,
        SceneEntityCfg,
        TerminationTermCfg as DoneTerm,
    )
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
    from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
    from isaaclab.terrains.trimesh import mesh_terrains
    from isaaclab.utils import configclass
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Noise

    from ..assets import BPX_USD
    from ..contract import JOINTS, VEL_SCALE
    from ..runtime.joints import DEFAULT
    from .mdp.commands import GridVelocityCommandCfg
    from .mdp.curriculums import adjust_level, record_progress_and_time_out
    from .mdp.events import disturbance, pulse
    from .mdp.reward_registry import make_rewards
    from .terrain_progress import stair_widths

    ##
    # 机器人：URDF → USD 转换 + 关节驱动配置
    ##

    ROBOT = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(BPX_USD), activate_contact_sensors=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.42), joint_pos=dict(zip(JOINTS, DEFAULT))),
        actuators={
            "legs": IdealPDActuatorCfg(
                joint_names_expr=list(JOINTS),
                velocity_limit=20.0,
                # 只在显式 PD 中限力矩，避免 PhysX 额外硬制动。延迟单位为物理步。
                velocity_limit_sim=1.0e9,
            ),
        },
    )

    ##
    # 地形
    ##

    @configclass
    class StairCourseCfg(terrain_gen.MeshPyramidStairsTerrainCfg):
        widths_by_level: tuple[float, ...] = ()
        inverted: bool = False

    def _course_stairs(difficulty: float, cfg: StairCourseCfg):
        """Lab 默认把第 i 行的难度抽在 [i/N, (i+1)/N)，用同一行号选择踏面深度。"""
        depths = cfg.widths_by_level
        row = min(int(difficulty * len(depths)), len(depths) - 1)
        # 保留 Lab 的阶高插值、边缘及出生点计算，避免污染其他行的配置。
        generate = (mesh_terrains.inverted_pyramid_stairs_terrain if cfg.inverted
                    else mesh_terrains.pyramid_stairs_terrain)
        return generate(difficulty, cfg.replace(step_width=depths[row]))

    def make_terrain_generator(terrain):
        """DreamWaQ 风格的地形生成器（按 BPX 尺寸缩放）。

        包含崎岖（random_rough）、离散方块（boxes）、上下台阶（pyramid stairs）
        与坡面（slope，默认最大约 22°），行数为课程难度等级数。
        """
        ratios = terrain["proportions"]
        stair_params = dict(function=_course_stairs, widths_by_level=stair_widths(terrain),
                            step_height_range=tuple(terrain["stair_height"]), step_width=terrain["stair_width"],
                            platform_width=3.0, border_width=1.0, holes=False)
        generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=terrain["levels"],
            num_cols=terrain["columns"],
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            curriculum=True,
            use_cache=False,
            sub_terrains={
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=ratios[0], noise_range=tuple(terrain["rough_height"]),
                    noise_step=0.01, border_width=0.25,
                ),
                "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                    proportion=ratios[1], grid_width=terrain["box_width"],
                    grid_height_range=tuple(terrain["box_height"]), platform_width=2.0,
                ),
                "pyramid_stairs": StairCourseCfg(proportion=ratios[2], **stair_params),
                "pyramid_stairs_inv": StairCourseCfg(proportion=ratios[3], inverted=True, **stair_params),
                "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                    proportion=ratios[4], slope_range=tuple(terrain["slope"]),
                    platform_width=2.0, border_width=0.25,
                ),
                "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                    proportion=ratios[5], slope_range=tuple(terrain["slope"]),
                    platform_width=2.0, border_width=0.25,
                ),
            },
        )
        if len(ratios) == 7:
            generator.sub_terrains["flat"] = terrain_gen.MeshPlaneTerrainCfg(proportion=ratios[6])
        return generator

    ##
    # 场景
    ##

    @configclass
    class BPXSceneCfg(InteractiveSceneCfg):
        """崎岖地形 + BPX 四足机器人场景。"""

        terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=None,  # 由 configure_scene 填入
            max_init_terrain_level=0,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            debug_vis=False,
        )
        robot: ArticulationCfg = ROBOT
        height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*", track_air_time=True
        )
        sky_light: AssetBaseCfg = AssetBaseCfg(
            prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0)
        )

    def configure_scene(scene, config):
        """测高按策略步采样，足端接触按物理步采样，避免遗漏短暂触地。"""
        control = config["control"]
        scene.num_envs = config["training"]["num_envs"]
        scene.height_scanner.update_period = control["dt"] * control["decimation"]
        scene.contact_forces.update_period = control["dt"]
        # illegal_contact 在策略步末尾检查历史，须覆盖本步的所有物理子步。
        scene.contact_forces.history_length = control["decimation"]
        scene.terrain.terrain_generator = make_terrain_generator(config["terrain"])

        delay = config["randomization"]["delay_steps"]
        motor = scene.robot.actuators["legs"]
        if any(delay):
            params = motor.to_dict()
            params.pop("class_type")
            motor = DelayedPDActuatorCfg(**params, min_delay=delay[0], max_delay=delay[1])
            scene.robot.actuators["legs"] = motor
        motor.stiffness, motor.damping = control["kp"], control["kd"]
        motor.effort_limit = motor.effort_limit_sim = control["torque_limit"]

    ##
    # MDP 配置
    ##

    @configclass
    class CommandsCfg:
        """历史检查点使用均匀指令，新实验装配联合网格。"""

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
    class Frame(ObsGroup):
        """前 3 维指令刻意放在最前。噪声在乘尺度之前添加，幅值用物理单位。"""

        cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gyro = ObsTerm(func=mdp.base_ang_vel)
        gravity = ObsTerm(func=mdp.projected_gravity)
        q = ObsTerm(func=mdp.joint_pos_rel, noise=Noise(n_min=-0.01, n_max=0.01),
                    params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)})
        dq = ObsTerm(func=mdp.joint_vel_rel,
                     params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS), preserve_order=True)})
        previous = ObsTerm(func=mdp.last_action)

    @configclass
    class Privileged(Frame):
        """干净的 45 维 + 线速度 3 + 外力 3 + 高程 187。仅 Critic 能读完整向量。"""

        velocity = ObsTerm(func=mdp.base_lin_vel, scale=VEL_SCALE)
        force = ObsTerm(func=disturbance)
        heights = ObsTerm(func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                          clip=(-1.0, 1.0), scale=5.0)

    @configclass
    class ObservationsCfg:
        policy = Frame(enable_corruption=True)
        critic = Privileged(enable_corruption=False)

    def configure_observations(observations, control, rand):
        """两组观测采用相同的缩放。部署端从 ONNX 元数据读取同一套参数。"""
        for frame in (observations.policy, observations.critic):
            frame.cmd.scale = tuple(control["cmd_scale"])
            frame.gyro.scale = float(control["gyro_scale"])
            frame.dq.scale = float(control["dq_scale"])
        for name in ("gyro", "gravity", "dq"):
            amplitude = rand[name + "_noise"]
            if amplitude:
                getattr(observations.policy, name).noise = Noise(n_min=-amplitude, n_max=amplitude)

    @configclass
    class EventCfg:
        """域随机化与重置事件。"""

        physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "num_buckets": 64,
            },
        )
        actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
        joint_friction = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                # 使用模式保留显式关节索引，避开本机 Lab 2.2.1 全关节 slice 的赋值维度问题。
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=[".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"]
                ),
                "operation": "abs",
                "distribution": "uniform",
            },
        )
        reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "velocity_range": {
                    "x": (0.0, 0.0),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
            },
        )
        reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
        )
        push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
        )
        external = EventTerm(
            func=pulse, mode="interval", is_global_time=True,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="torso")},
        )

    def configure_events(events, rand, step_dt):
        """快照中的区间是列表，交给 Isaac Lab 的事件函数前统一转成二元组。"""
        material = events.physics_material.params
        for name in ("static_friction", "dynamic_friction", "restitution"):
            material[name + "_range"] = tuple(rand[name])
        events.actuator_gains.params.update(
            stiffness_distribution_params=tuple(rand["kp_factor"]),
            damping_distribution_params=tuple(rand["kd_factor"]),
        )
        if any(rand["joint_friction"]):
            events.joint_friction.params["friction_distribution_params"] = tuple(rand["joint_friction"])
        else:
            events.joint_friction = None
        xy = tuple(rand["reset_xy"])
        events.reset_base.params["pose_range"] = {"x": xy, "y": xy, "yaw": tuple(rand["reset_yaw"])}
        events.reset_robot_joints.params.update(
            position_range=tuple(rand["joint_position"]), velocity_range=tuple(rand["joint_velocity"])
        )
        events.push_robot.interval_range_s = tuple(rand["push_interval_s"])
        push = tuple(rand["push_velocity"])
        events.push_robot.params["velocity_range"] = {"x": push, "y": push}
        if rand["force_n"]:
            events.external.interval_range_s = (step_dt, step_dt)
            events.external.params.update(period=rand["force_period"], magnitude=rand["force_n"])
        else:
            events.external = None

    @configclass
    class TerminationsCfg:
        """允许跨阶时短暂大幅倾斜。姿态由奖励约束，仅超时或躯干接触结束回合。"""

        timeout = DoneTerm(func=record_progress_and_time_out, time_out=True)
        body_hit = DoneTerm(func=mdp.illegal_contact, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso")})

    @configclass
    class CurriculumCfg:
        terrain = CurrTerm(func=adjust_level)

    ##
    # 环境
    ##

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
            if self.settings is None:
                from ..config import load_config
                self.settings = load_config()
            config = self.settings
            run, control, task = config["training"], config["control"], config["task"]
            self.seed = run["seed"]
            self.decimation = control["decimation"]
            self.episode_length_s = task["episode_s"]
            self.sim.dt = control["dt"]
            self.sim.render_interval = self.decimation
            self.sim.physics_material = self.scene.terrain.physics_material
            self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

            configure_scene(self.scene, config)
            configure_observations(self.observations, control, config["randomization"])
            step_dt = self.sim.dt * self.decimation
            configure_events(self.events, config["randomization"], step_dt)
            self.rewards = make_rewards(config["rewards"])
            self.actions.joint_pos.scale = float(control["action_scale"])

            # 自动复位所在步就会扣一次计时，留一步余量。
            duration = (math.ceil(self.episode_length_s / step_dt) + 1) * step_dt
            if task["command_grid"] is None:
                cmd = self.commands.base_velocity
                cmd.resampling_time_range = (duration, duration)
                cmd.rel_standing_envs = task["standing_probability"]
                cmd.ranges.lin_vel_x = tuple(task["vx"])
                cmd.ranges.lin_vel_y = tuple(task["vy"])
                cmd.ranges.ang_vel_z = tuple(task["wz"])
            else:
                params = dict(task["command_grid"])
                duration = params.pop("resample_s") or duration
                low_vy = params.pop("low_speed_vy_range")
                vy = task["vy"]
                self.commands.base_velocity = GridVelocityCommandCfg(
                    terrain_forward=params.pop("terrain_forward", False),
                    resampling_time_range=(duration, duration),
                    rel_standing_envs=task["standing_probability"],
                    vy_range=tuple(vy),
                    low_speed_vy_range=(max(vy[0], low_vy[0]), min(vy[1], low_vy[1]))
                    if params["low_speed_sampling_prob"] else tuple(vy),
                    grid_params=dict(params, max_vx_range=task["vx"], max_yaw_range=task["wz"],
                                     low_speed_random_sign=True),
                )
            self.terminations.timeout.params = {"min_speed": task["min_speed"]}
            self.terminations.body_hit.params["threshold"] = task["contact_threshold"]
            self.curriculum.terrain.params = {
                key: task[key] for key in ("promotion_ratio", "demotion_ratio", "max_xy_error", "max_yaw_error")
            }

    lab_config = {
        "BPXSceneCfg": BPXSceneCfg,
        "CommandsCfg": CommandsCfg,
        "ActionsCfg": ActionsCfg,
        "ObservationsCfg": ObservationsCfg,
        "EventCfg": EventCfg,
        "TerminationsCfg": TerminationsCfg,
        "CurriculumCfg": CurriculumCfg,
        "BPXRoughEnvCfg": BPXRoughEnvCfg,
        # 地形配置序列化时按模块名解析函数，暴露到模块命名空间。
        "_course_stairs": _course_stairs,
        "make_terrain_generator": make_terrain_generator,
    }
    globals().update(lab_config)
    globals()["_LAB_CONFIG"] = lab_config
    return lab_config


def __getattr__(name):
    """保留原有任务注册入口，仿真模块必须在 AppLauncher 启动后导入。"""
    if name in _LAB_CONFIG_NAMES:
        return _load_lab_config()[name]
    raise AttributeError(name)
