#!/usr/bin/env bash
# 独立子进程运行，不把 Kit 的库路径带回终端或 MuJoCo 环境。
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH=""
train_env="${BPX_TRAIN_ENV:-isaaclab}"
# 子 Bash 不继承交互终端的别名。重复激活会触发退出钩子，其中的 unalias
# 可能在 set -e 下使脚本静默退出。目标环境已激活时直接复用，兼容名称和路径。
if [[ -z "${CONDA_PREFIX:-}" || ( "${CONDA_DEFAULT_ENV:-}" != "$train_env" && "$CONDA_PREFIX" != "$train_env" ) ]]; then
    source "${BPX_CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate "$train_env"
fi
export ISAACLAB_PATH="${BPX_ISAACLAB_ROOT:-$HOME/IsaacLab-2.2.1}"
export ISAACSIM_PATH="${BPX_ISAACSIM_ROOT:-$HOME/Isaac_Sim}"
# R580 + Sim 5.0 需要兼容的 Warp。优先使用项目本地包，其次只读复用已有安装。
deps="${BPX_WARP_DIR:-$root/.training-deps}"
if [[ ! -d "$deps/warp" && -z "$BPX_WARP_DIR" ]]; then
    deps="$root/../BPX_DreamWaQ/.training-deps"
fi
if [[ ! -d "$deps/warp" ]]; then
    echo "未找到 Warp 1.8.1，请参考 README 配置 BPX_WARP_DIR" >&2
    exit 1
fi
export PYTHONPATH="$root/src:$root:$deps"
source "$ISAACSIM_PATH/setup_conda_env.sh"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$CONDA_PREFIX/bin/python" -u "$@"
