#!/usr/bin/env bash
# 创建/校验双环境：
# - 交易环境: vn_freq（已有）
# - 训练环境: vn_freq_rl（新建）
#
# 用法:
#   bash scripts/setup_dual_env.sh
# 可选环境变量:
#   VN_FREQ_TRADE_ENV=vn_freq
#   VN_FREQ_TRAIN_ENV=vn_freq_rl
#   VN_FREQ_TRAIN_PY=3.11

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

if ! load_conda_if_needed; then
  echo "错误: 找不到 conda，请先安装 Miniconda/Anaconda。" >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "错误: conda 命令不可用。" >&2
  exit 1
fi

TRADE_ENV="${VN_FREQ_TRADE_ENV:-vn_freq}"
TRAIN_ENV="${VN_FREQ_TRAIN_ENV:-vn_freq_rl}"
TRAIN_PY="${VN_FREQ_TRAIN_PY:-3.11}"

echo "== 双环境初始化 =="
echo "交易环境: ${TRADE_ENV}"
echo "训练环境: ${TRAIN_ENV}"
echo "训练 Python: ${TRAIN_PY}"
echo

if conda env list | awk '{print $1}' | awk 'NR>2' | grep -qx "${TRAIN_ENV}"; then
  echo "[1/4] 训练环境已存在: ${TRAIN_ENV}"
else
  echo "[1/4] 创建训练环境: ${TRAIN_ENV}"
  conda create -y -n "${TRAIN_ENV}" "python=${TRAIN_PY}" pip
fi

echo "[2/4] 安装训练依赖到 ${TRAIN_ENV}"
conda run -n "${TRAIN_ENV}" python -m pip install --upgrade pip setuptools wheel
conda run -n "${TRAIN_ENV}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r rl_agent/requirements-rl.txt

echo "[3/4] 安装控制台依赖到 ${TRADE_ENV}（若已安装会跳过）"
conda run -n "${TRADE_ENV}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r rl_agent/requirements-dashboard.txt

echo "[4/4] 基本验证"
conda run -n "${TRADE_ENV}" python -c "import numpy; print('trade_env numpy=', numpy.__version__)"
conda run -n "${TRAIN_ENV}" python -c "import numpy, gymnasium, stable_baselines3; print('train_env ok numpy=', numpy.__version__)"

CONDA_BASE="$(conda info --base)"
TRAIN_PY_BIN="${CONDA_BASE}/envs/${TRAIN_ENV}/bin/python"
echo
echo "完成。训练解释器路径:"
echo "  ${TRAIN_PY_BIN}"
echo
echo "下一步:"
echo "  1) 如需修复旧环境: bash scripts/restore_trade_env.sh"
echo "  2) 双环境启动: bash start_rl_dual_stack.sh"
