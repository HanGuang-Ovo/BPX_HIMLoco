"""安装 Gymnasium 时自动注册任务。单独查看 Python 参数无需仿真依赖。"""
from importlib.util import find_spec

TASK_ID = "BPX-Velocity-Rough-HIMLoco-v0"

if find_spec("gymnasium") is not None:
    import gymnasium as gym

    gym.register(
        id=TASK_ID,
        entry_point="bpx_himloco.tasks.rough_env:BPXEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "bpx_himloco.tasks.rough_env_cfg:BPXRoughEnvCfg",
            "rsl_rl_cfg_entry_point": "bpx_himloco.tasks.agents.rsl_rl_ppo_cfg:BPXHIMRunnerCfg",
        },
    )
