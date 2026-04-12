#!/bin/sh
# 本地启动 Freqtrade（无需事先 conda activate；依赖本机已安装 Conda 且存在环境 vn_freq）
# 推荐: ./start_bot.sh  或  bash start_bot.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV  默认 vn_freq
#   VN_FREQ_CONFIG     默认 user_data/config.json

set -eu

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CONFIG="${VN_FREQ_CONFIG:-user_data/config.json}"
ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

echo "VN-Freq: 正在启动机器人..."
echo "  目录: ${ROOT}"
echo "  Conda 环境: ${ENV_NAME}"
echo "  配置文件: ${CONFIG}"
echo "  （首次运行 conda 可能需几秒；机器人启动后会持续输出日志，按 Ctrl+C 停止）"
echo "  PYTHONPATH: ${ROOT}（使用 RlSarStrategy / rl_agent 时需要）"
echo ""

if ! load_conda_if_needed; then
  echo "错误: 找不到 conda。请安装 Miniconda/Anaconda，或把 conda 加入 PATH，或执行 conda init 后重开终端。" >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "错误: 已尝试加载 conda.sh，但仍无法使用 conda 命令。" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if conda run --help 2>/dev/null | grep -q no-capture-output; then
  exec conda run --no-capture-output -n "${ENV_NAME}" freqtrade trade -c "${CONFIG}"
else
  exec conda run -n "${ENV_NAME}" freqtrade trade -c "${CONFIG}"
fi
