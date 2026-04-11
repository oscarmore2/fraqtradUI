#!/usr/bin/env bash
# Apple Silicon：删除并重建 **单一** Conda 环境（默认 vn_freq），并安装 Freqtrade + RL。
#
# 用法:
#   VN_FREQ_CONFIRM=1 bash scripts/recreate_conda_envs_arm64.sh
#
# 环境变量:
#   VN_FREQ_CONDA_ENV   默认 vn_freq
#   VN_FREQ_PYTHON      默认 3.11

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

if [ "$(uname -m)" != "arm64" ]; then
  echo "本脚本仅适用于 Apple Silicon（uname -m 应为 arm64）。" >&2
  exit 1
fi

if ! load_conda_if_needed || ! command -v conda >/dev/null 2>&1; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
BASE_PY="${CONDA_BASE}/bin/python"
BASE_ARCH="$("${BASE_PY}" -c "import platform; print(platform.machine())")"
echo "Conda 根: ${CONDA_BASE}  根 Python arch: ${BASE_ARCH}"

if [ "${BASE_ARCH}" != "arm64" ]; then
  echo "错误: 请安装 Miniforge **MacOSX-arm64**。" >&2
  exit 1
fi

if [ "${VN_FREQ_CONFIRM:-}" != "1" ]; then
  echo "将删除并重建环境 ${VN_FREQ_CONDA_ENV:-vn_freq}。确认请执行:"
  echo "  VN_FREQ_CONFIRM=1 bash scripts/recreate_conda_envs_arm64.sh"
  exit 1
fi

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
PY_VER="${VN_FREQ_PYTHON:-3.11}"

echo "== 重建 ${ENV_NAME} =="
conda env remove -n "${ENV_NAME}" -y || true
conda create -y -n "${ENV_NAME}" "python=${PY_VER}" pip

arch_check="$(conda run -n "${ENV_NAME}" python -c "import platform; print(platform.machine())")"
echo "  platform.machine() -> ${arch_check}"
if [ "${arch_check}" != "arm64" ]; then
  echo "错误: 环境非 arm64。" >&2
  exit 1
fi

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip setuptools wheel
conda run -n "${ENV_NAME}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r "${ROOT}/requirements.txt"
conda run -n "${ENV_NAME}" python -m pip install --upgrade --upgrade-strategy only-if-needed -r "${ROOT}/rl_agent/requirements-rl.txt"

echo ""
echo "完成。启动: bash start_rl_stack.sh 或 bash start_rl_dual_daemon.sh"
