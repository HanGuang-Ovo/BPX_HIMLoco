"""导入任务包时注册 Gymnasium 环境，避免在 Kit 启动前导入仿真模块。"""
import gymnasium as gym

TASK_ID = "BPX-Velocity-Rough-HIMLoco-v0"
gym.register(
    id=TASK_ID,
    entry_point="bpx_himloco.tasks.rough_env:BPXEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "bpx_himloco.tasks.rough_env_cfg:BPXRoughEnvCfg",
        "rsl_rl_cfg_entry_point": "bpx_himloco.tasks.agents.rsl_rl_ppo_cfg:BPXHIMRunnerCfg",
    },
)
