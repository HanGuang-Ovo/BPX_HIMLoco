#!/usr/bin/env bash
# 保留已有训练、回放和导出命令。
exec bash "$(dirname "$0")/training_python.sh" "$@"
