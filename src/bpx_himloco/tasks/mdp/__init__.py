"""BPX 任务 MDP 扩展。

- ``rewards.py``: 奖励函数（与 BPX_DreamWaQ 的 ``tasks/mdp/rewards.py`` 对齐）。
- ``reward_registry.py``: 将 ``rough_env_cfg.py`` 的奖励配置注册到 Isaac Lab。
- ``curriculums.py``: 地形课程与超时进度采集。
- ``events.py``: 回合外力记录与施加。
- ``reward_guard.py``: 奖励计算时屏蔽异常样本。
"""
