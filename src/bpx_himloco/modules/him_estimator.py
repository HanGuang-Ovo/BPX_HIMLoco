"""HIM 的两条学习路径。训练期才需要目标编码器、原型和价值网络。"""
import torch
from torch import nn
from torch.nn import functional as F

from ..config import load_config
from ..contract import FRAME


def mlp(*sizes):
    """末层需要输出有符号的速度或动作，不加激活函数。"""
    layers = []
    for index, (source, dest) in enumerate(zip(sizes, sizes[1:])):
        if index:
            layers.append(nn.ELU())
        layers.append(nn.Linear(source, dest))
    return nn.Sequential(*layers)


@torch.no_grad()
def assignments(scores, epsilon, rounds):
    """Sinkhorn-Knopp。行是样本，列是原型。软标签不参与反向传播。

    每轮先让各原型分得接近相同的总质量，再让每个样本概率之和为 1。
    因为最后只保留行归一化的结果，均匀目标边际的公因子可约掉。
    """
    # 很小的 epsilon 可能使 exp 溢出。此时在对数域进行相同的行列归一化。
    if epsilon < 0.03:
        log_weights = scores / epsilon
        for _ in range(rounds):
            log_weights -= log_weights.logsumexp(dim=0, keepdim=True)
            log_weights -= log_weights.logsumexp(dim=1, keepdim=True)
        return log_weights.exp()
    weights = (scores / epsilon).exp()
    for _ in range(rounds):
        weights /= weights.sum(dim=0, keepdim=True).clamp_min(1e-30)
        weights /= weights.sum(dim=1, keepdim=True).clamp_min(1e-30)
    return weights


class HIM(nn.Module):
    def __init__(self, profile=None, config=None):
        super().__init__()
        if config is None:
            config = load_config()
        profile = profile or config["training"]["profile"]
        self.paper = profile == "paper"
        self.params = params = config["him"]
        # 原型数量决定分类数，隐向量维度决定每个原型的宽度，两者相互独立。
        count = config["profiles"][profile]["num_prototypes"]
        latent = params["latent_dim"]
        self.input_dim = FRAME * params["history_length"]
        self.encoder = mlp(self.input_dim, *params["encoder_hidden"], 3 + latent)
        self.target = mlp(FRAME, *params["target_hidden"], latent)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(count, latent), dim=1))

    def forward(self, history):
        raw = self.encoder(history)
        return raw[:, :3], F.normalize(raw[:, 3:], dim=1)

    def losses(self, history, successor, current):
        """successor 是同一回合 t+1 的 Critic 前 48 项。

        paper 预测当前速度并对齐下一帧本体，bpx 沿用作者代码切片。
        目标分支可学习，只有交叉使用的软标签停止梯度。
        """
        velocity, source = self(history)
        if self.paper:
            truth = current[:, FRAME:FRAME + 3]
            response = successor[:, :FRAME]
        else:
            truth = successor[:, FRAME:FRAME + 3]
            response = successor[:, 3:FRAME + 3]
        target = F.normalize(self.target(response), dim=1)
        with torch.no_grad():
            self.prototypes.copy_(F.normalize(self.prototypes, dim=1))
        left, right = source @ self.prototypes.T, target @ self.prototypes.T
        # 式 (2) 在原型维做内积。作者代码在原型维也取平均。
        epsilon = self.params["sinkhorn_epsilon"]
        rounds = self.params["sinkhorn_iterations"]
        temperature = self.params["temperature"]
        swap = -0.5 * (
            assignments(left, epsilon, rounds) * F.log_softmax(right / temperature, dim=1)
            + assignments(right, epsilon, rounds) * F.log_softmax(left / temperature, dim=1)
        )
        swap = swap.sum(1).mean() if self.paper else swap.mean()
        return F.mse_loss(velocity, truth), swap
