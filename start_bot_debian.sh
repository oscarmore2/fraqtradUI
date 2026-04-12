#!/usr/bin/env bash
# Debian 一键启动脚本（无需手动 conda activate）
# 用法:
#   chmod +x start_bot_debian.sh
#   ./start_bot_debian.sh
#
# 可选环境变量:
#   VN_FREQ_CONDA_ENV  默认 vn_freq
#   VN_FREQ_CONFIG     默认 user_data/config.json

# 允许用户误用 `sh start_bot_debian.sh` 时自动切换到 bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
CONFIG="${VN_FREQ_CONFIG:-user_data/config.json}"

if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/miniforge3/etc/profile.d/conda.sh"
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "错误: 找不到 conda。请先执行 ./setup_debian.sh" >&2
  exit 1
fi

echo "VN-Freq(Debian): 启动机器人"
echo "  目录: $ROOT"
echo "  环境: $ENV_NAME"
echo "  配置: $CONFIG"
echo "  PYTHONPATH: $ROOT（RlSarStrategy / rl_agent）"
echo ""

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if conda run --help 2>/dev/null | grep -q no-capture-output; then
  exec conda run --no-capture-output -n "$ENV_NAME" freqtrade trade -c "$CONFIG"
else
  exec conda run -n "$ENV_NAME" freqtrade trade -c "$CONFIG"
fi
