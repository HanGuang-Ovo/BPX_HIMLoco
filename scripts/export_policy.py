"""导出无状态盲走策略，并附上可在另一个 Conda 环境重算的测试向量。"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from bpx_himloco.config import checkpoint_config
from bpx_himloco.contract import FORMAT, deployment
from bpx_himloco.tasks.agents.him_actor_critic import HIMActorCritic
from bpx_himloco.tasks.agents.parameters import policy_parameters
from bpx_himloco.tasks.agents.checkpoint import read_checkpoint


@torch.no_grad()
def export(checkpoint, output):
    state = read_checkpoint(checkpoint)
    config = checkpoint_config(state)
    agent = HIMActorCritic(config, **policy_parameters(config)).eval()
    agent.load_state_dict(state["model"])
    example = torch.randn(8, agent.him.input_dim, generator=torch.Generator().manual_seed(42))
    output.parent.mkdir(parents=True, exist_ok=True)
    vectors = output.with_suffix(".npz")
    if output.suffix != ".onnx" or output.exists() or vectors.exists():
        raise ValueError("请指定新的 .onnx 文件名，同时保留同名 .npz 的位置")
    torch.onnx.export(
        agent, example[:1], str(output), opset_version=17, dynamo=False,
        input_names=["history"], output_names=["action"],
        dynamic_axes={"history": {0: "batch"}, "action": {0: "batch"}},
    )
    graph = onnx.load(output)
    onnx.helper.set_model_props(graph, {
        "contract": FORMAT, "iteration": str(state["iteration"]),
        "deployment": json.dumps(deployment(config), allow_nan=False),
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    np.savez(vectors, history=example.numpy(), action=agent(example).numpy())
    print(f"第 {state['iteration']} 轮，策略 {output}，对照向量 {vectors}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.out or args.checkpoint.with_suffix(".onnx"))


if __name__ == "__main__":
    main()
