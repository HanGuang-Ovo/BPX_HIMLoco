"""可由 Isaac Lab 的任务注册表加载，也可从训练入口传入已解析的配置。"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from ...algorithms.parameters import runner_parameters
from ...config import load_config


@configclass
class BPXHIMRunnerCfg(RslRlOnPolicyRunnerCfg):
    settings: dict | None = None

    def __post_init__(self):
        if self.settings is None:
            self.settings = load_config()
        params = runner_parameters(self.settings)
        self.policy = RslRlPpoActorCriticCfg(**params.pop("policy"))
        self.algorithm = RslRlPpoAlgorithmCfg(**params.pop("algorithm"))
        for name, value in params.items():
            setattr(self, name, value)
