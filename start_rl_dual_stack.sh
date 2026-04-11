#!/usr/bin/env bash
# 单环境启动：Freqtrade + RL 控制台 + 网页训练 使用同一 Conda 环境（默认 vn_freq）。
# 训练子进程默认使用当前环境中的 Python（与 Dashboard 一致）。
#
# 用法:
#   bash start_rl_dual_stack.sh
# 后台守护:
#   bash start_rl_dual_daemon.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV=vn_freq
# 若仍需指定其它解释器训练（不推荐）:
#   export VN_FREQ_RL_TRAIN_PYTHON=/path/to/python

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export VN_FREQ_CONDA_ENV="${VN_FREQ_CONDA_ENV:-vn_freq}"
# 未显式设置时由 Dashboard 使用 sys.executable，不在此写死第二套环境
if [ -z "${VN_FREQ_RL_TRAIN_PYTHON:-}" ]; then
  unset VN_FREQ_RL_TRAIN_PYTHON 2>/dev/null || true
fi

echo "VN-Freq 单环境模式:"
echo "  Conda 环境: ${VN_FREQ_CONDA_ENV}"
echo "  网页训练: 默认使用 Dashboard 所在 Python（未设置 VN_FREQ_RL_TRAIN_PYTHON）"
echo

exec "${ROOT}/start_rl_stack.sh" "$@"
