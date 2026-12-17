"""兼容旧的 MuJoCo 模块入口。新代码请分别导入 cli、robot、terrain 和 runner。"""
from ..runtime.policy import load_policy, policy_settings, verify
from .cli import _parse_args, main
from .config import DEFAULT_CONFIG, DEFAULT_MJCF, TERRAINS, load_config
from .robot import PRONE, PRONE_HEIGHT, STAND_HEIGHT, Robot
from .runner import _run_direct, _run_supervised, _velocity_vector, run
from .terrain import GROUND_PREFIX, make_model
from .viewer import update_overlay as _viewer_overlay

if __name__ == "__main__":
    raise SystemExit(main())
