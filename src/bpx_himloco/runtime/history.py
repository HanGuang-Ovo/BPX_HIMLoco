"""部署端完整帧滑窗，与训练端 tasks.agents.history.push 顺序一致。"""
from ..contract import FRAME


def push(history, frame):
    """原地更新单个机器人的历史，最新帧排在最前，复位由调用者清零。"""
    history[:, FRAME:] = history[:, :-FRAME].copy()
    history[0, :FRAME] = frame
    return history
