"""机器人、执行器、传感器与场景。这里只定义 Isaac Lab 侧的物理对象。"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from ..contract import ASSETS, DEFAULT, JOINTS
from .terrain import make_terrain_generator


ROBOT = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "usd/bpx.usd"), activate_contact_sensors=True),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.42), joint_pos=dict(zip(JOINTS, DEFAULT))),
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=list(JOINTS),
            velocity_limit=20.0,
            # 只在显式 PD 中限力矩，避免 PhysX 额外硬制动。延迟单位为物理步。
            velocity_limit_sim=1.0e9,
        ),
    },
)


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
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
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
    scene.terrain.terrain_generator = make_terrain_generator(config["terrain"])

    motor = scene.robot.actuators["legs"]
    motor.stiffness, motor.damping = control["kp"], control["kd"]
    motor.effort_limit = motor.effort_limit_sim = control["torque_limit"]
    motor.min_delay, motor.max_delay = config["randomization"]["delay_steps"]
