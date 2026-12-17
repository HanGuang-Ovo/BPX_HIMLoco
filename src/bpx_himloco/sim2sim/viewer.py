"""MuJoCo 被动窗口与只读状态栏。"""
from contextlib import contextmanager
import threading

import mujoco as mj
import numpy as np


def _add_mixed_labels(view, robot):
    """综合场地内的路段标签；与 DreamWaQ 的 mixed 场地保持一致。"""
    if getattr(robot, "terrain", None) != "mixed" or getattr(robot, "mixed", None) is None:
        return
    from .terrain import MILD_AMPLITUDE, MODERATE_AMPLITUDE, complex_lanes, stair_lanes

    config = robot.mixed
    labels = [
        (0, 2.3, "LEVEL 0 | FLAT"),
        (4, 2.3, f"LEVEL 1 | MILD | +/-{100 * MILD_AMPLITUDE:g} cm"),
        (8, 2.3, f"LEVEL 2 | MODERATE | +/-{100 * MODERATE_AMPLITUDE:g} cm"),
    ]
    for lane in stair_lanes(config):
        labels.append((2.5, lane.y - config.stair_width / 2 - 0.25,
                       f"STAIRS {lane.level} | RISE {lane.step_height * 100:g} cm"
                       f" | TREAD {lane.step_width * 100:g} cm | UP / DOWN"))
    for lane in complex_lanes(config):
        labels.append((3.0, lane.y + lane.width / 2 + 0.25,
                       f"{lane.label} | SCALE {config.complex_scale:g}"))
    with view.lock():
        scene = view.user_scn
        for x, y, text in labels:
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom, mj.mjtGeom.mjGEOM_LABEL, np.zeros(3),
                np.array([x, y, 0.45]), np.eye(3).ravel(),
                np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            )
            geom.label = text
            scene.ngeom += 1


@contextmanager
def open_viewer(robot):
    from mujoco import viewer

    before = set(threading.enumerate())
    view = viewer.launch_passive(robot.model, robot.data)
    threads = set(threading.enumerate()) - before
    try:
        view.opt.geomgroup[5] = 1
        view.cam.distance = 2.8
        view.cam.azimuth = 120
        _add_mixed_labels(view, robot)
        # 默认选中机身，按住 Ctrl 右键拖动窗口即可施加外力；双击其他部件可改选。
        view.perturb.select = robot.base_body_id
        yield view
    finally:
        view.close()
        # Linux 下 close 仅请求关闭，等 OpenGL 线程完成资源清理后再退出。
        for thread in threads:
            if "_launch_internal" in thread.name:
                thread.join(timeout=5)


def update_overlay(view, robot, command, action, torque, mode, policy_name, controller=None,
                   force=None):
    set_texts = getattr(view, "set_texts", None)
    if set_texts is None:
        return
    linear, _ = robot.base_velocity_body()
    position = robot.data.qpos[:3]
    ground, region = robot.ground_surface()
    rows = (
        ("BPX HIMLoco MuJoCo", ""),
        ("time", f"{robot.data.time:7.2f} s"),
        ("base position (x/y/z)", " / ".join(f"{x:+.3f}" for x in position) + " m"),
        ("base height (world)", f"{position[2]:.3f} m"),
        ("clearance / ground z", f"{position[2] - ground:.3f} / {ground:+.3f} m"),
        ("terrain region", region),
        ("tilt", f"{robot.tilt_angle():.3f} rad"),
        ("base velocity (body)", " / ".join(f"{v:+.2f}" for v in linear) + " m/s"),
        ("feet contact", f"{robot.feet_in_contact()} / 4"),
        ("mode", mode),
        ("controller", controller or mode),
        ("policy", policy_name),
        ("command (vx/vy/wz)", " / ".join(f"{v:+.2f}" for v in command)),
        ("|action|max", f"{np.max(np.abs(action)):.3f}"),
        ("|torque|max", f"{np.max(np.abs(torque)):.3f} Nm"),
    )
    if force is not None:
        if force.magnitude > 0.0:
            fx, fy, fz = force.force
            value = (f"{force.magnitude:.2f} N  "
                     f"({fx:+.1f}, {fy:+.1f}, {fz:+.1f}) N  [{force.body_name}]")
        else:
            value = "0.00 N  (Ctrl + right drag on robot)"
        rows += (("drag force", value),)
    left, right = ("\n".join(column) for column in zip(*rows))
    set_texts([(mj.mjtFont.mjFONT_BIG, mj.mjtGridPos.mjGRID_TOPLEFT, left, right)])
