"""从实际 MJCF 生成教程配图。只绘制初始姿态，不把它当成策略测试结果。"""
from pathlib import Path
from struct import pack
import zlib

import mujoco as mj

from bpx_him.sim2sim import Robot, TERRAINS


def png(pixels):
    """用标准库写 RGB，避免额外引入图像依赖。"""
    def chunk(name, data):
        return pack(">I", len(data)) + name + data + pack(">I", zlib.crc32(name + data))

    height, width, _ = pixels.shape
    header = pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def draw(name):
    robot = Robot(name, difficulty=0.65)
    model = robot.model
    hero = name == "flat"
    width, height = (960, 640) if hero else (560, 320)
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    camera = mj.MjvCamera()
    camera.lookat[:] = (0 if hero else 1.1, 0, robot.data.qpos[2] - 0.15)
    camera.distance = 1.32 if hero else 3.15
    camera.azimuth = 130 if hero else 64
    camera.elevation = -19 if hero else -31
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    # 地面在视觉组 5（仅供测高射线与显示），需显式打开。
    options.geomgroup[5] = 1
    with mj.Renderer(model, height, width) as render:
        render.update_scene(robot.data, camera, scene_option=options)
        path = Path(__file__).resolve().parents[1] / "docs" / (name + ".png")
        path.write_bytes(png(render.render()))


if __name__ == "__main__":
    for terrain in TERRAINS:
        draw(terrain)
