"""HIM、Actor/Critic 和 PPO 的训练参数。环境参数见 ../rough_env_cfg.py。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class HIMCfg:
    num_prototypes: int = 32  # 仅训练使用，旧断点按原型矩阵的实际尺寸恢复
    history_length: int = 6  # 输入维度为 45 × 历史帧数
    latent_dim: int = 16     # 隐向量宽度，与原型数量独立
    encoder_hidden: tuple[int, ...] = (128, 64)
    target_hidden: tuple[int, ...] = (128, 64)
    temperature: float = 3.0
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iterations: int = 3
    max_grad_norm: float = 10.0
    velocity_weight: float = 1.0
    swap_weight: float = 1.0
    # 三项只影响辅助训练。显式速度标签和隐式目标编码器输入可独立切换。
    predict_next_velocity: bool = True  # 用同回合 t+1 的机体系速度监督，旧断点默认为 t
    target_uses_velocity: bool = True  # 用后继真实速度替代后继指令，仍为 45 维
    swap_mean: bool = True            # 在样本和原型两个维度上取平均


@dataclass(frozen=True)
class PPOCfg:
    mirror_augmentation: bool = True  # 同时镜像 PPO 样本和 HIM 标签
    mirror_loss_coeff: float = 0.02   # Actor 镜像动作均方误差系数，0 关闭，可独立于增强设置
    init_noise_std: float = 0.45
    max_grad_norm: float = 10.0
    actor_hidden: tuple[int, ...] = (512, 256, 128)
    critic_hidden: tuple[int, ...] = (512, 256, 128)
    learning_rate: float = 0.001  # 两个独立 Adam 共用初始值和 KL 调度
    min_lr: float = 1.0e-5
    max_lr: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.01
    desired_kl: float = 0.01
    epochs: int = 5
    num_mini_batches: int = 4


def _load_runner_cfg():
    """装配 RSL-RL 的 OnPolicyRunnerCfg；必须在 AppLauncher 启动后访问。"""
    if "BPXHIMRunnerCfg" in globals():
        return globals()["BPXHIMRunnerCfg"]
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

    from .parameters import runner_parameters

    @configclass
    class BPXHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
        settings: dict | None = None

        def __post_init__(self):
            if self.settings is None:
                from ...config import load_config
                self.settings = load_config()
            params = runner_parameters(self.settings)
            self.policy = RslRlPpoActorCriticCfg(**params.pop("policy"))
            self.algorithm = RslRlPpoAlgorithmCfg(**params.pop("algorithm"))
            for name, value in params.items():
                setattr(self, name, value)

    globals()["BPXHIMRunnerCfg"] = BPXHIMRunnerCfg
    return BPXHIMRunnerCfg


def __getattr__(name):
    """保留原有 Runner 注册入口，延迟加载 Isaac Lab。"""
    if name == "BPXHIMRunnerCfg":
        return _load_runner_cfg()
    raise AttributeError(name)
