"""策略历史以完整帧为单位滑动，首帧及复位处补零。"""
import torch
from ...contract import FRAME


def push(history, frame, done=None):
    # 必须返回新张量。官方 PPO 在 env.step 之后才将旧观测写进 RolloutStorage。
    past = history[:, :-FRAME]
    if done is not None:
        past = past.masked_fill(done.bool()[:, None], 0)
    return torch.cat((frame, past), dim=1)
