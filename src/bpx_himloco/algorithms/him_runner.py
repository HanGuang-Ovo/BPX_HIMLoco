"""HIM 训练器。采样循环、训练面板、TensorBoard、保存时机均由 OnPolicyRunner 驱动。"""
import json
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from ..checkpoint import read_checkpoint
from ..contract import ACTIONS, CRITIC, FORMAT
from ..modules.actor_critic import HIMActorCritic
from .him_ppo import HIMPPO


class HIMRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir, device="cpu"):
        # 2.3.3 的基类构造器只接受 PPO / Distillation 类名，并用 eval 查找网络。
        # 在本项目显式装配子类，避免修改第三方包或注入全局符号。
        self.env, self.cfg, self.device = env, train_cfg, device
        self.settings = train_cfg["settings"]
        self._configure_multi_gpu()
        if self.is_distributed:
            raise ValueError("当前 HIM 估计器仅支持单进程训练")
        self.training_type = "rl"
        self.privileged_obs_type = "critic"
        self.policy_cfg = dict(train_cfg["policy"])
        self.alg_cfg = dict(train_cfg["algorithm"])
        if self.policy_cfg.pop("class_name") != "HIMActorCritic" or self.alg_cfg.pop("class_name") != "HIMPPO":
            raise ValueError("此任务需要 HIMActorCritic 和 HIMPPO")
        policy = HIMActorCritic(self.settings, **self.policy_cfg)
        if (env.num_obs, env.num_privileged_obs, env.num_actions) != (policy.him.input_dim, CRITIC, ACTIONS):
            raise ValueError("向量环境的历史帧、特权观测或动作维度和策略不一致")
        self.alg = HIMPPO(policy, self.settings, device=device, **self.alg_cfg)
        self.num_steps_per_env = train_cfg["num_steps_per_env"]
        self.save_interval = train_cfg["save_interval"]
        self.alg.init_storage("rl", env.num_envs, self.num_steps_per_env,
                              [env.num_obs], [env.num_privileged_obs], [env.num_actions])
        # 物理量缩放已在 Lab 观测配置中完成，部署时使用相同尺度。
        self.empirical_normalization = False
        self.obs_normalizer = torch.nn.Identity()
        self.privileged_obs_normalizer = torch.nn.Identity()
        self.log_dir = str(log_dir)
        self.disable_logs = False
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.git_status_repos = []
        # 延续项目从 1 开始的文件编号，保存间隔和最终轮次均表示已完成的更新数。
        self.current_learning_iteration = 1
        self.terrain = env.unwrapped.scene.terrain

    def log(self, locs, width=80, pad=35):
        # 官方循环使用左闭右开区间。仅校正面板上的最终轮号。
        super().log(dict(locs, tot_iter=locs["tot_iter"] - 1), width, pad)
        index = locs["it"]
        metrics = self.alg.diagnostics()
        levels = self.terrain.terrain_levels
        metrics["terrain"] = levels.float().mean().item()
        metrics.update(self.env.unwrapped.terrain_progress.take_metrics())
        counts = levels.bincount(minlength=self.settings["terrain"]["levels"])
        metrics.update({f"terrain_level_{i}": n / levels.numel() for i, n in enumerate(counts.tolist())})
        for key, value in metrics.items():
            self.writer.add_scalar("BPX/" + key, value, index)
        # 保留易于脚本读取的每轮 JSONL，终端只打印官方面板。
        losses = locs["loss_dict"]
        metrics.update(losses, iteration=index, lr=self.alg.learning_rate,
                       samples_per_s=self.env.num_envs * self.num_steps_per_env /
                       (locs["collection_time"] + locs["learn_time"]),
                       actor=losses["surrogate"], critic=losses["value_function"])
        with (Path(self.log_dir) / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(metrics, allow_nan=False), file=stream)

    def save(self, path, infos=None):
        # 官方字段 model_state_dict / optimizer_state_dict / iter 保持原样。
        info = dict(infos or {}, format=FORMAT, config=self.settings, him=self.alg.aux.state_dict(),
                    levels=self.terrain.terrain_levels, profile=self.settings["training"]["profile"])
        super().save(path, info)
        if self.writer is not None:
            self.writer.flush()

    def load(self, path, load_optimizer=True):
        return self.restore(read_checkpoint(path), load_optimizer)

    def restore(self, state, load_optimizer=True):
        """兼容旧检查点。只恢复课程进度，机器人和历史缓冲从新回合开始。"""
        self.alg.policy.load_state_dict(state["model"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(state["ppo"])
            self.alg.aux.load_state_dict(state["him"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        self.current_learning_iteration = state["iteration"] + 1
        levels = state["levels"].to(self.device)
        if levels.shape == self.terrain.terrain_levels.shape:
            self.terrain.terrain_levels.copy_(levels)
            self.terrain.env_origins[:] = self.terrain.terrain_origins[levels, self.terrain.terrain_types]
            self.env.reset()
        else:
            print("并行环境数改变，地形课程从第 0 级开始")
