"""MuJoCo 状态读写、关节地址映射和显式 PD 控制。"""
import math

import mujoco as mj
import numpy as np

from ..contract import ACTIONS, FRAME, LEGACY_DEPLOYMENT
from ..runtime.history import push
from ..runtime.joints import DEFAULT, JOINTS, LEGS
from ..runtime.math import body_linear_velocity
from ..runtime.observation import build_frame
from .config import DEFAULT_MJCF, MixedTerrainConfig
from .terrain import GROUND_PREFIX, PLATFORM_PREFIX, make_model

# MuJoCo 物理复位姿态：腹部朝地、小腿自然贴地且足端朝前，等待起身指令。
PRONE = (0.0,) * 4 + (0.98,) * 4 + (-2.62,) * 4
PRONE_HEIGHT, STAND_HEIGHT = 0.133, 0.42


class Robot:
    def __init__(self, terrain="flat", difficulty=0.3, seed=42, settings=LEGACY_DEPLOYMENT, *,
                 mjcf=DEFAULT_MJCF, mixed=None, spawn_y=0.0, policy_pd=None):
        self.terrain = terrain
        self.control = settings["control"]
        # 策略增益与等待、起身分开，避免改写模型元数据或共享的旧版默认值。
        self.policy_pd = {key: self.control[key] for key in ("kp", "kd", "torque_limit")}
        if policy_pd is not None:
            self.policy_pd.update(policy_pd)
            self.policy_pd["torque_limit"] = min(self.policy_pd["torque_limit"], self.control["torque_limit"])
        self.tilt_limit = settings["tilt_limit"]
        self.history_length = settings["history_length"]
        if mixed is None and terrain == "mixed":
            mixed = MixedTerrainConfig(seed=seed)
        if not math.isfinite(spawn_y):
            raise ValueError("初始 y 坐标必须是有限数")
        self.mixed = mixed if terrain == "mixed" else None
        self.spawn_y = float(spawn_y)
        self.model, self.elevation = make_model(
            terrain, difficulty, seed, settings, mjcf=mjcf, mixed=self.mixed,
        )
        self.data = mj.MjData(self.model)
        m = self.model
        # 不能直接拿 qpos[7:] 喂策略。它是逐腿顺序，网络要求按关节类型分组。
        self.joint_names = JOINTS
        self.joint_ids = np.array([m.joint(name).id for name in JOINTS], dtype=np.int32)
        joints = list(self.joint_ids)
        self.q = m.jnt_qposadr[self.joint_ids]
        self.dq = m.jnt_dofadr[self.joint_ids]
        self.motors = [m.actuator(name + "_motor").id for name in JOINTS]
        assert np.array_equal(m.actuator_trnid[self.motors, 0], joints)
        assert m.joint("base_freejoint").qposadr[0] == 0
        self.base_body_id = m.body("torso").id
        self.ground_geom_ids = {
            gid for gid in range(m.ngeom)
            if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "") == "floor"
            or (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or "").startswith(GROUND_PREFIX)
        }
        self.toe_indices = {m.body(f"{leg}_toe_link").id: i for i, leg in enumerate(LEGS)}
        self.default_joint_position = np.asarray(DEFAULT, dtype=np.float64)
        self.history = np.zeros((1, FRAME * self.history_length), dtype=np.float32)
        self.previous = np.zeros(ACTIONS, dtype=np.float32)
        self.reset(prone=False)

    def reset(self, prone=False):
        """复位机器人；prone=True 时为腹部朝地等待起身的姿态。"""
        mj.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[0:3] = (0.0, self.spawn_y, (PRONE_HEIGHT if prone else STAND_HEIGHT) + self.elevation)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.q] = PRONE if prone else DEFAULT
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mj.mj_forward(self.model, d)
        self.history[:] = 0.0
        if prone:
            action = (np.asarray(PRONE) - np.asarray(DEFAULT)) / self.control["action_scale"]
            self.previous = np.clip(
                action, -self.control["action_clip"], self.control["action_clip"]
            ).astype(np.float32)
        else:
            self.previous[:] = 0.0

    def rotation(self):
        # 从积分后的自由关节四元数直接计算，避免读取滞后一个物理步的传感器缓存。
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, self.data.qpos[3:7])
        return matrix.reshape(3, 3)

    def joint_position(self):
        return self.data.qpos[self.q].copy()

    def base_velocity_body(self):
        """机体系根 link 质心线速度与角速度，与训练观测定义一致。"""
        d = self.data
        rotation = self.rotation()
        linear_velocity = body_linear_velocity(
            rotation, d.qvel[:3], d.qvel[3:6], self.model.body_ipos[self.base_body_id]
        )
        return linear_velocity, d.qvel[3:6].copy()

    def _ground_hit(self, origin):
        """机身正下方地面高度；仅用于状态机、评测与相机，不进入策略输入。"""
        position = origin.copy()
        position[2] = max(100.0, position[2] + 1.0)
        geom_id = np.array([-1], dtype=np.int32)
        distance = mj.mj_ray(
            self.model, self.data, position, np.array([0.0, 0.0, -1.0]),
            np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1, geom_id,
        )
        if distance < 0 or int(geom_id[0]) not in self.ground_geom_ids:
            raise RuntimeError("No ground below robot; outside the supported test area")
        return float(position[2] - distance), int(geom_id[0])

    def ground_height(self):
        return self._ground_hit(self.data.xpos[self.base_body_id])[0]

    def ground_surface(self):
        """显示命中的地面，区分测试路段、水平平台和周围平地。"""
        # 监控读取积分后的自由关节位置，保留控制器原有的 xpos 采样时机。
        height, gid = self._ground_hit(self.data.qpos[:3])
        name = self.model.geom(gid).name
        if self.terrain == "mixed" and self.mixed is not None:
            from .terrain import region_at
            return height, region_at(float(self.data.qpos[0]), float(self.data.qpos[1]), self.mixed)
        if name == "floor":
            return height, "flat"
        if name.startswith(PLATFORM_PREFIX):
            return height, "platform"
        return height, self.terrain

    def base_height(self):
        return float(self.data.xpos[self.base_body_id, 2]) - self.ground_height()

    def tilt_angle(self):
        return math.acos(float(np.clip(self.rotation()[2, 2], -1.0, 1.0)))

    def _foot_contacts(self):
        """逐个返回足地接触点编号和对应的策略腿序号。"""
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 not in self.ground_geom_ids and geom2 not in self.ground_geom_ids:
                continue
            other = geom2 if geom1 in self.ground_geom_ids else geom1
            body = int(self.model.geom_bodyid[other])
            if body in self.toe_indices:
                yield index, self.toe_indices[body]

    def feet_in_contact(self):
        """状态机仍按接触足数判断，不对接触力设门限。"""
        return len({leg for _, leg in self._foot_contacts()})

    def foot_normal_forces(self):
        """按 LEGS 顺序合计每足所有地面接触点的法向力，单位 N。"""
        forces = np.zeros(len(LEGS))
        wrench = np.empty(6)
        for index, leg in self._foot_contacts():
            mj.mj_contactForce(self.model, self.data, index, wrench)
            forces[leg] += wrench[0]
        return forces

    def observe(self, command):
        d = self.data
        # 自由关节前三维速度在世界系，后 3 维角速度已经在机体系。
        # R 的第三行取负就是 R^T [0, 0, -1]，与训练的单位重力相同。
        frame = build_frame(command, d.qvel[3:6], -self.rotation()[2],
                            d.qpos[self.q], d.qvel[self.dq], self.previous, self.control)
        return push(self.history, frame)

    def actuator_torque(self):
        """物理步结束后的执行器广义力，按策略关节名重新排列。"""
        return self.data.qfrc_actuator[self.dq]

    def apply_control(self, action, stiffness=None, damping=None, torque_limit=None):
        """在一个物理步上施加显式 PD 力矩，返回关节目标与限幅后的指令力矩。"""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTIONS,) or not np.isfinite(action).all():
            raise ValueError("策略动作形状或数值异常")
        ctrl = self.control
        self.previous = np.clip(action, -ctrl["action_clip"], ctrl["action_clip"])
        target = DEFAULT + ctrl["action_scale"] * self.previous
        kp = self.policy_pd["kp"] if stiffness is None else stiffness
        kd = self.policy_pd["kd"] if damping is None else damping
        limit = self.policy_pd["torque_limit"] if torque_limit is None else min(torque_limit, ctrl["torque_limit"])
        d = self.data
        torque = kp * (target - d.qpos[self.q]) - kd * d.qvel[self.dq]
        torque = np.clip(torque, -limit, limit)
        d.ctrl[self.motors] = torque
        return target, torque

    def step(self):
        mj.mj_step(self.model, self.data)
        if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or self.data.warning.number.any()):
            raise FloatingPointError("MuJoCo 出现数值异常或仿真警告")

    def advance(self, action):
        for _ in range(self.control["decimation"]):
            self.apply_control(action)
            self.step()
