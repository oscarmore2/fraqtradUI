#!/usr/bin/env bash
# 双环境启动：
# - 交易 + Dashboard 运行在 vn_freq
# - 网页训练子进程运行在 vn_freq_rl
#
# 用法:
#   bash start_rl_dual_stack.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV=vn_freq
#   VN_FREQ_RL_TRAIN_ENV=vn_freq_rl

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

BOT_ENV="${VN_FREQ_CONDA_ENV:-vn_freq}"
TRAIN_ENV="${VN_FREQ_RL_TRAIN_ENV:-vn_freq_rl}"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"
if ! load_conda_if_needed; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
TRAIN_PY="${CONDA_BASE}/envs/${TRAIN_ENV}/bin/python"
if [ ! -x "${TRAIN_PY}" ]; then
  echo "错误: 训练环境 Python 不存在: ${TRAIN_PY}" >&2
  echo "请先执行: bash scripts/setup_dual_env.sh" >&2
  exit 1
fi

export VN_FREQ_CONDA_ENV="${BOT_ENV}"
export VN_FREQ_RL_TRAIN_PYTHON="${TRAIN_PY}"

echo "VN-Freq 双环境模式:"
echo "  交易环境: ${VN_FREQ_CONDA_ENV}"
echo "  训练解释器: ${VN_FREQ_RL_TRAIN_PYTHON}"
echo

exec "${ROOT}/start_rl_stack.sh" "$@"
