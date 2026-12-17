"""把官方格式和旧版 BPX 检查点转换为相同的内存结构，不改写已有文件。"""
import torch

from ...contract import FORMAT


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        info = state.get("infos") or {}
        if info.get("format") != FORMAT:
            raise ValueError("检查点缺少 BPX HIMLoco 策略接口，请核对模型来源")
        return dict(info, model=state["model_state_dict"], ppo=state["optimizer_state_dict"],
                    iteration=state["iter"])
    if state.get("format") != FORMAT:
        raise ValueError("不兼容的检查点格式")
    return state
