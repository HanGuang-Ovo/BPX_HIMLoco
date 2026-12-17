"""HIM 训练标签在 Critic 特权观测中的位置。部署只读取完整本体帧。"""
from ..contract import FRAME

# Critic 顺序为本体帧、机体系线速度、外力和地形高度。
VELOCITY = slice(FRAME, FRAME + 3)
SUCCESSOR_DIM = VELOCITY.stop
