"""兼容 python -m bpx_him.sim2sim。"""
from bpx_himloco.sim2sim.mujoco_runner import Robot, TERRAINS, main, make_model

if __name__ == "__main__":
    raise SystemExit(main())
