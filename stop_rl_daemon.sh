#!/usr/bin/env bash
# 停止由 start_rl_daemon.sh 启动的后台进程（含 conda run / freqtrade / dashboard）
#
# 无 .runtime/dual_stack.pid 时（例如手动删了、或进程是前台起的），默认只提示；
# 要强杀本机残留的 VN-Freq 相关进程，请必加：
#   VN_FREQ_KILL_ORPHANS=1 bash stop_rl_daemon.sh
#
# 也可在「有 pid 文件」时同时加该变量，在按组/树杀完后再扫一遍残留。

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

RUNTIME_DIR="${ROOT}/.runtime"
PID_FILE="${VN_FREQ_DAEMON_PID:-${RUNTIME_DIR}/dual_stack.pid}"
PGID_FILE="${VN_FREQ_DAEMON_PGID:-${RUNTIME_DIR}/dual_stack.pgid}"

_kill_tree() {
  local p=$1
  local sig=${2:-TERM}
  local c
  c=$(pgrep -P "$p" 2>/dev/null || true)
  for x in $c; do
    _kill_tree "$x" "$sig"
  done
  kill -"${sig}" "$p" 2>/dev/null || true
}

# --- 按 pid / pgid 停止（有追踪文件才做）---
had_tracker=0
if [ -f "${PID_FILE}" ] || [ -f "${PGID_FILE}" ]; then
  had_tracker=1
  pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  pgid="$(cat "${PGID_FILE}" 2>/dev/null || true)"

  if [ -n "${pgid}" ]; then
    if kill -0 -"${pgid}" 2>/dev/null; then
      echo "向进程组 ${pgid} 发送 TERM…"
      kill -TERM -"${pgid}" 2>/dev/null || true
      sleep 2
      if kill -0 -"${pgid}" 2>/dev/null; then
        echo "向进程组 ${pgid} 发送 KILL…"
        kill -KILL -"${pgid}" 2>/dev/null || true
      fi
    fi
  fi

  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    echo "递归停止进程树: ${pid}"
    _kill_tree "${pid}" TERM
    sleep 1
    if kill -0 "${pid}" 2>/dev/null; then
      _kill_tree "${pid}" KILL
    fi
  fi

  rm -f "${PID_FILE}" "${PGID_FILE}"
fi

if [ "${had_tracker}" -eq 0 ]; then
  echo "提示: 未找到 ${PID_FILE} / ${PGID_FILE}（可能未用 daemon 启动或文件已删）。"
fi

# --- 按命令行清扫残留（macOS pkill -f 使用正则；无匹配时 pkill 返回 1，勿让 set -e 退出）---
_orphan_sweep() {
  local sig=$1
  echo "孤儿/残留清扫 (${sig})…"
  # dashboard：与 start_rl_stack 一致的关键片段
  pkill "-${sig}" -f "conda run.*-n vn_freq.*rl_agent\\.dashboard" 2>/dev/null || true
  pkill "-${sig}" -f "python -m rl_agent\\.dashboard" 2>/dev/null || true
  # freqtrade：相对 config 路径（在仓库根启动时）
  pkill "-${sig}" -f "conda run.*-n vn_freq.*freqtrade trade -c user_data/config\\.json" 2>/dev/null || true
  pkill "-${sig}" -f "freqtrade trade -c user_data/config\\.json" 2>/dev/null || true
  true
}

if [ "${VN_FREQ_KILL_ORPHANS:-0}" = "1" ]; then
  _orphan_sweep TERM
  sleep 2
  _orphan_sweep KILL
  echo "清扫完成。"
elif [ "${had_tracker}" -eq 0 ]; then
  echo "若 ps 里仍有 rl_agent.dashboard / freqtrade，请执行:"
  echo "  VN_FREQ_KILL_ORPHANS=1 bash stop_rl_daemon.sh"
fi

echo "可用以下命令核对:"
echo "  ps -ax -o pid=,ppid=,command= | grep -E 'rl_agent\\.dashboard|freqtrade trade' | grep -v grep"
