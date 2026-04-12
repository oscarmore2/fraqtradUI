#!/usr/bin/env bash
# 统一启动「三件套」：
#   1) RL 网页控制台（后台，默认 http://127.0.0.1:8765/）— 改 control.json、编辑 train YAML、网页触发 train_ppo
#   2) Freqtrade trade（前台）— 模拟/实盘撮合；已 export PYTHONPATH=仓库根，RlSarStrategy 可 import rl_agent
#   3) 训练由网页发起，与 1) 共用同一 conda 环境与 user_data
# 用法: ./start_rl_stack.sh  或  bash start_rl_stack.sh
# 环境变量（可选）:
#   VN_FREQ_CONDA_ENV     默认 vn_freq
#   VN_FREQ_CONFIG        默认 user_data/config.json
#   VN_FREQ_DASH_HOST     默认 127.0.0.1
#   VN_FREQ_DASH_PORT     默认 8765
#   VN_FREQ_RL_TRAIN_PYTHON  指定网页训练子进程 python（默认与 Dashboard 相同：当前环境 python）
#   VN_FREQ_SKIP_DASHBOARD=1  仅启动 Freqtrade，不启 RL 网页
#   VN_FREQ_RL_PRESERVE_CONTROL=1  不重置 RL 开关（默认每次启动 agent_enabled=false，须网页点「启动」）
#   VN_FREQ_FREE_PORTS=1  若 8765 / Freqtrade API 端口被占用，先尝试结束占用进程再启动（慎用）

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CONFIG="${VN_FREQ_CONFIG:-user_data/config.json}"
ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
DASH_HOST="${VN_FREQ_DASH_HOST:-127.0.0.1}"
DASH_PORT="${VN_FREQ_DASH_PORT:-8765}"

# shellcheck disable=SC1091
. "${ROOT}/scripts/vn_freq_ports.sh"
# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

CONFIG_ABS="${CONFIG}"
[[ "${CONFIG_ABS}" = /* ]] || CONFIG_ABS="${ROOT}/${CONFIG_ABS}"
FT_API_PORT="$(vn_freq_read_ft_api_port "${CONFIG_ABS}")"

if ! load_conda_if_needed; then
  echo "错误: 找不到 conda。请安装 Miniconda/Anaconda，或 conda init 后重开终端。" >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "错误: 已尝试加载 conda.sh，但仍无法使用 conda 命令。" >&2
  exit 1
fi

CRUN=(conda run)
if conda run --help 2>/dev/null | grep -q no-capture-output; then
  CRUN+=(--no-capture-output)
fi
CRUN+=(-n "${ENV_NAME}")

USER_DATA_DIR="${ROOT}/user_data"
if [ "${VN_FREQ_RL_PRESERVE_CONTROL:-0}" != "1" ]; then
  echo "VN-Freq: 重置 RL 开关为关闭（网页点「启动 RL 代理」后才会开启）"
  "${CRUN[@]}" python "${ROOT}/scripts/rl_disable_agent_on_start.py" --user-data "${USER_DATA_DIR}" || true
fi

DASH_PID=""

cleanup() {
  local s=$?
  if [ -n "${DASH_PID}" ] && kill -0 "${DASH_PID}" 2>/dev/null; then
    kill "${DASH_PID}" 2>/dev/null || true
    wait "${DASH_PID}" 2>/dev/null || true
  fi
  exit "${s}"
}

trap cleanup INT TERM HUP

if [ "${VN_FREQ_SKIP_DASHBOARD:-0}" != "1" ]; then
  vn_freq_ensure_port_free "RL 控制台" "${DASH_PORT}" || exit 1
fi
vn_freq_ensure_port_free "Freqtrade api_server（${CONFIG}）" "${FT_API_PORT}" || exit 1

if [ "${VN_FREQ_SKIP_DASHBOARD:-0}" != "1" ]; then
  echo "VN-Freq: 启动 RL 控制台  http://${DASH_HOST}:${DASH_PORT}/"
  echo "  （需已安装: pip install -r rl_agent/requirements-rl.txt）"
  (
    cd "$ROOT"
    export PYTHONPATH=.
    "${CRUN[@]}" python -m rl_agent.dashboard \
      --user-data user_data \
      --host "${DASH_HOST}" \
      --port "${DASH_PORT}"
  ) &
  DASH_PID=$!
  sleep 1
else
  echo "VN-Freq: 已跳过 RL 控制台 (VN_FREQ_SKIP_DASHBOARD=1)"
fi

echo "VN-Freq: 启动 Freqtrade（配置: ${CONFIG}，API 端口: ${FT_API_PORT}）"
echo "  仓库: ${ROOT}"
echo "  环境: ${ENV_NAME}"
echo "  PYTHONPATH: ${ROOT}（供 RlSarStrategy 加载 rl_agent）"
echo "  按 Ctrl+C 将结束交易进程${DASH_PID:+ 并关闭 RL 控制台}"
echo ""

trap cleanup EXIT
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
"${CRUN[@]}" freqtrade trade -c "${CONFIG}"
