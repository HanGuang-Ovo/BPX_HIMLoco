"""MuJoCo 鼠标拖动外力：固定刚度弹簧力、三维箭头与状态栏显示。"""
import mujoco as mj
import numpy as np

# 拖动距离每增加 1 m，外力增加 STIFFNESS N；限幅避免极端拖动破坏数值稳定性。
STIFFNESS = 200.0
MAX_FORCE = 200.0
ARROW_LENGTH_PER_NEWTON = 0.01
MIN_ARROW_LENGTH = 0.15
MAX_ARROW_LENGTH = 1.2
ARROW_WIDTH = 0.02
FORCE_RGBA = np.array([1.0, 0.45, 0.05, 1.0], dtype=np.float32)


class MouseForce:
    """把 view.perturb 的平移拖动转换为外力并记录用于显示的状态。"""

    def __init__(self, robot, viewer):
        self.robot = robot
        self.viewer = viewer
        scene = getattr(viewer, "user_scn", None)
        ngeom = getattr(scene, "ngeom", 0)
        # 保留打开窗口时已添加的标签几何，箭头每次重画前回到这个数量。
        self.base_geoms = ngeom if isinstance(ngeom, int) else 0
        self.force = np.zeros(3)
        self.magnitude = 0.0
        self.point = np.zeros(3)
        self.body_name = ""

    def apply(self):
        """在 view.lock() 内、mj_step 前调用；先清除上一步的全部外力。"""
        data = self.robot.data
        model = self.robot.model
        data.xfrc_applied[:] = 0.0
        self.force[:] = 0.0
        self.magnitude = 0.0
        self.body_name = ""
        pert = getattr(self.viewer, "perturb", None)
        if pert is None:
            return
        active = int(pert.active)
        body = int(pert.select)
        if not (active & int(mj.mjtPertBit.mjPERT_TRANSLATE)):
            return
        if not 1 <= body < model.nbody or int(model.body_dofnum[body]) == 0:
            return
        # refpos 是鼠标拖动目标，xipos 是当前质心；两者差即拖动位移。
        displacement = np.asarray(pert.refpos, dtype=np.float64) - data.xipos[body]
        force = STIFFNESS * displacement
        magnitude = float(np.linalg.norm(force))
        if not np.isfinite(magnitude):
            return
        if magnitude > MAX_FORCE:
            force *= MAX_FORCE / magnitude
            magnitude = MAX_FORCE
        rotation = data.xmat[body].reshape(3, 3)
        localpos = np.asarray(pert.localpos, dtype=np.float64)
        point = data.xpos[body] + rotation @ localpos
        torque = np.cross(point - data.xipos[body], force)
        data.xfrc_applied[body, :3] = force
        data.xfrc_applied[body, 3:] = torque
        self.force[:] = force
        self.magnitude = magnitude
        self.point[:] = point
        self.body_name = model.body(body).name

    def draw(self, view):
        """在 user_scn 中画外力箭头；无外力时清除上一帧箭头。"""
        scene = getattr(view, "user_scn", None)
        if not isinstance(scene, mj.MjvScene):
            return
        with view.lock():
            if scene.ngeom > self.base_geoms:
                scene.ngeom = self.base_geoms
            if self.magnitude <= 0.0 or scene.ngeom >= scene.maxgeom:
                return
            direction = self.force / self.magnitude
            length = float(np.clip(
                self.magnitude * ARROW_LENGTH_PER_NEWTON,
                MIN_ARROW_LENGTH,
                MAX_ARROW_LENGTH,
            ))
            start = self.point
            end = start + direction * length
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), start,
                np.eye(3).ravel(), FORCE_RGBA,
            )
            mj.mjv_connector(
                geom, mj.mjtGeom.mjGEOM_ARROW, ARROW_WIDTH, start, end,
            )
            scene.ngeom += 1
