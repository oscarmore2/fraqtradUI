#!/usr/bin/env bash
# 后台守护启动（daemon）：Freqtrade + RL 控制台 + 网页训练，共用 VN_FREQ_CONDA_ENV
# 实际子进程执行 start_rl_dual_stack.sh → start_rl_stack.sh
#
# 用法:
#   bash start_rl_daemon.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV=vn_freq
#   VN_FREQ_CONFIG=user_data/config.json
#   VN_FREQ_DASH_PORT=8765
#   VN_FREQ_SKIP_DASHBOARD=1  仅检查/启动 Freqtrade 侧端口（与前台栈一致）
#   VN_FREQ_FREE_PORTS=1  端口被占用时先尝试结束监听进程（慎用）
#   VN_FREQ_DAEMON_LOG=.runtime/dual_stack.log
#   VN_FREQ_DAEMON_PID=.runtime/dual_stack.pid
#   VN_FREQ_DAEMON_PGID=.runtime/dual_stack.pgid
#   （默认同 dual_stack.*，便于与既有 stop 脚本、日志路径兼容）

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

CONFIG="${VN_FREQ_CONFIG:-user_data/config.json}"
DASH_PORT="${VN_FREQ_DASH_PORT:-8765}"

# shellcheck disable=SC1091
. "${ROOT}/scripts/vn_freq_ports.sh"

CONFIG_ABS="${CONFIG}"
[[ "${CONFIG_ABS}" = /* ]] || CONFIG_ABS="${ROOT}/${CONFIG_ABS}"
FT_API_PORT="$(vn_freq_read_ft_api_port "${CONFIG_ABS}")"

RUNTIME_DIR="${ROOT}/.runtime"
LOG_FILE="${VN_FREQ_DAEMON_LOG:-${RUNTIME_DIR}/dual_stack.log}"
PID_FILE="${VN_FREQ_DAEMON_PID:-${RUNTIME_DIR}/dual_stack.pid}"
PGID_FILE="${VN_FREQ_DAEMON_PGID:-${RUNTIME_DIR}/dual_stack.pgid}"

mkdir -p "$(dirname "${LOG_FILE}")" "$(dirname "${PID_FILE}")"

if [ -f "${PID_FILE}" ]; then
  old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [ -n "${old_pid}" ] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "已在运行 (pid=${old_pid})。如需重启请先执行: bash stop_rl_daemon.sh"
    exit 0
  fi
  rm -f "${PID_FILE}" "${PGID_FILE}"
fi

if [ "${VN_FREQ_SKIP_DASHBOARD:-0}" != "1" ]; then
  vn_freq_ensure_port_free "RL 控制台" "${DASH_PORT}" || exit 1
fi
vn_freq_ensure_port_free "Freqtrade api_server（${CONFIG}）" "${FT_API_PORT}" || exit 1

# 子 shell 内开启 job control，使整条启动链尽量处于同一进程组，便于 stop 时 kill -PGID
nohup bash -c 'set -m; exec bash "'"${ROOT}/start_rl_dual_stack.sh"'"' >> "${LOG_FILE}" 2>&1 &
new_pid=$!
echo "${new_pid}" > "${PID_FILE}"

# 稍等片刻再读进程组（macOS / Linux 的 ps 均支持 -o pgid=）
sleep 0.4
pgid="$(ps -o pgid= -p "${new_pid}" 2>/dev/null | tr -d ' ' || true)"
if [ -n "${pgid}" ] && [ "${pgid}" != "0" ]; then
  echo "${pgid}" > "${PGID_FILE}"
else
  rm -f "${PGID_FILE}"
fi

echo "VN-Freq 已后台启动"
echo "  pid: ${new_pid}"
echo "  pgid: ${pgid:-（未写入，停止时将仅用递归杀子树）}"
echo "  log: ${LOG_FILE}"
echo "  stop: bash stop_rl_daemon.sh"
echo "  若仍有残留: VN_FREQ_KILL_ORPHANS=1 bash stop_rl_daemon.sh"
