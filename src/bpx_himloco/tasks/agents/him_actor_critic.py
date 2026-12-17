"""在官方 ActorCritic 前接入 HIM。Critic 始终只接收当前帧的特权观测。"""
import torch
from torch.distributions import Normal
from rsl_rl.modules import ActorCritic

from ...contract import ACTIONS, CRITIC, FRAME
from .him_estimator import HIM


class HIMActorCritic(ActorCritic):
    def __init__(self, config, **policy_cfg):
        # 传给官方 MLP 的是特征宽度，历史序列本身只输入估计器。
        width = FRAME + 3 + config["him"]["latent_dim"]
        super().__init__(width, CRITIC, ACTIONS, **policy_cfg)
        self.him = HIM(config=config)

    def forward(self, history):
        """训练和 ONNX 导出共用同一条确定性推理路径。"""
        with torch.no_grad():
            velocity, latent = self.him(history)
        return self.actor(torch.cat((history[:, :FRAME], velocity, latent), dim=1))

    def act_inference(self, observations):
        return self(observations)

    def update_distribution(self, observations):
        # 保留旧策略的对数标准差及限幅。采样、对数概率和熵由父类处理。
        mean = self(observations)
        std = self.log_std.clamp(-5, 1).exp().expand_as(mean)
        self.distribution = Normal(mean, std)
