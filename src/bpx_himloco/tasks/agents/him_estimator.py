"""HIM 的两条学习路径。训练期才需要目标编码器、原型和价值网络。"""
import torch
from torch import nn
from torch.nn import functional as F

from ...config import load_config
from ...contract import FRAME
from ..obs_contract import VELOCITY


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
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = load_config()
        self.params = params = config["him"]
        # 原型数量决定分类数，隐向量维度决定每个原型的宽度，两者相互独立。
        count = params["num_prototypes"]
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

        新实验用历史帧预测下一策略步的速度，旧实验保留当前速度监督。
        发生复位时，HIMPPO 已把 successor 替换为旧回合末帧，避免跨回合取标签。
        目标分支可学习，只有交叉使用的软标签停止梯度。
        """
        velocity, source = self(history)
        # 两帧的线速度使用相同缩放。监督信号仅用于训练，不进入部署策略的输入。
        velocity_frame = successor if self.params["predict_next_velocity"] else current
        truth = velocity_frame[:, VELOCITY]
        # Critic 前 48 维依次是指令 3、其余本体 42、真实线速度 3。
        # 旧实验保留含指令的目标。两种模式均不读取外力和地形高度。
        response = successor[:, 3:VELOCITY.stop] if self.params["target_uses_velocity"] else successor[:, :FRAME]
        target = F.normalize(self.target(response), dim=1)
        with torch.no_grad():
            self.prototypes.copy_(F.normalize(self.prototypes, dim=1))
        left, right = source @ self.prototypes.T, target @ self.prototypes.T
        # 软标签沿原型维归一化。先保留每个样本、每个原型的损失，最后统一归约。
        epsilon = self.params["sinkhorn_epsilon"]
        rounds = self.params["sinkhorn_iterations"]
        temperature = self.params["temperature"]
        swap = -0.5 * (
            assignments(left, epsilon, rounds) * F.log_softmax(right / temperature, dim=1)
            + assignments(right, epsilon, rounds) * F.log_softmax(left / temperature, dim=1)
        )
        # K 个原型时，全元素平均等效于旧损失乘 1/K，不能再把 swap_weight 除以 K。
        swap = swap.mean() if self.params["swap_mean"] else swap.sum(1).mean()
        return F.mse_loss(velocity, truth), swap
