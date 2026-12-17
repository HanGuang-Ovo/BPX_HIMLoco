"""读取 HIM 策略的部署参数并用导出时的对照向量验证推理。"""
import json

import numpy as np

from ..contract import FORMAT, FRAME, LEGACY_DEPLOYMENT


def policy_settings(session):
    """配置跟随导出的权重，避免本机新实验的控制参数影响已有策略。"""
    raw = session.get_modelmeta().custom_metadata_map.get("deployment")
    return json.loads(raw) if raw is not None else LEGACY_DEPLOYMENT


def load_policy(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if session.get_modelmeta().custom_metadata_map.get("contract") != FORMAT:
        raise ValueError("ONNX 缺少匹配的 BPX HIM 接口标记")
    expected = FRAME * policy_settings(session)["history_length"]
    if len(session.get_inputs()) != 1 or session.get_inputs()[0].shape[-1] != expected:
        raise ValueError(f"策略必须只有 {expected} 维历史输入")
    return session


def verify(session, path):
    with np.load(path.with_suffix(".npz")) as sample:
        result = session.run(["action"], {"history": sample["history"]})[0]
        np.testing.assert_allclose(result, sample["action"], rtol=1e-4, atol=1e-5)
        return float(np.max(np.abs(result - sample["action"])))
