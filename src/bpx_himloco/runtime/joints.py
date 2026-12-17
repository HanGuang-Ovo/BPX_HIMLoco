"""训练与推理一致的策略关节顺序、动作零位。"""
LEGS = ("fl", "fr", "hl", "hr")
KINDS = ("hip_roll", "hip_pitch", "knee")
# 模型文件按腿排列，策略按关节类型排列。两端都必须显式按名字查找。
JOINTS = tuple(f"{leg}_{kind}_joint" for kind in KINDS for leg in LEGS)
DEFAULT = (0.0,) * 4 + (0.7,) * 4 + (-1.4,) * 4
