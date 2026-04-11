#!/usr/bin/env bash
# 单环境初始化：在 **一个** Conda 环境中安装 Freqtrade（可编辑）+ RL + 控制台依赖。
#
# 用法:
#   bash scripts/setup_dual_env.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV=vn_freq
#   VN_FREQ_PYTHON=3.11

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

if ! load_conda_if_needed || ! command -v conda >/dev/null 2>&1; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
PY_VER="${VN_FREQ_PYTHON:-3.11}"

echo "== VN-Freq 单环境初始化 =="
echo "环境名: ${ENV_NAME}"
echo "Python: ${PY_VER}"
echo "  当前 shell: uname -m -> $(uname -m)"
if [ "$(uname -m)" = "arm64" ]; then
  echo "  提示: Apple Silicon 请使用 arm64 版 Miniforge，避免 Rosetta 下 torch>=2.3 无法安装。"
fi
echo

if conda env list | awk '{print $1}' | awk 'NR>2' | grep -qx "${ENV_NAME}"; then
  echo "[1/3] 环境已存在: ${ENV_NAME}"
else
  echo "[1/3] 创建环境: ${ENV_NAME}"
  conda create -y -n "${ENV_NAME}" "python=${PY_VER}" pip
fi

PY_ARCH="$(conda run -n "${ENV_NAME}" python -c "import platform; print(platform.machine())" 2>/dev/null || echo "unknown")"
echo "  Python platform.machine() -> ${PY_ARCH}"

echo "[2/3] 安装项目依赖（requirements.txt + rl_agent/requirements-rl.txt）"
conda run -n "${ENV_NAME}" python -m pip install --upgrade pip setuptools wheel
conda run -n "${ENV_NAME}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r "${ROOT}/requirements.txt"
conda run -n "${ENV_NAME}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r "${ROOT}/rl_agent/requirements-rl.txt"

echo "[3/3] 验证"
conda run -n "${ENV_NAME}" python -c "import numpy, freqtrade, fastapi, stable_baselines3, gymnasium; print('ok numpy=', numpy.__version__)"

echo ""
echo "完成。启动:"
echo "  bash start_rl_stack.sh"
echo "  或后台: bash start_rl_dual_daemon.sh"
echo "修复与 freqtrade 钉选漂移时可: bash scripts/restore_trade_env.sh"
