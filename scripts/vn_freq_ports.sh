# shellcheck shell=bash
# 由 start_rl_stack.sh / start_rl_daemon.sh source；需已设置 ROOT、CONFIG（可选）
#
# 环境变量:
#   VN_FREQ_FREE_PORTS=1  占用时先 TERM/KILL 监听该端口的进程（慎用）

# 返回监听 TCP port 的 PID 列表（每行一个），macOS/Linux 需有 lsof
_vn_freq_listen_pids() {
  local port=$1
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"${port}" -sTCP:LISTEN -t 2>/dev/null || true
  fi
}

_vn_freq_port_busy() {
  [ -n "$(_vn_freq_listen_pids "$1" | head -1)" ]
}

_vn_freq_free_port() {
  local port=$1
  local sig=${2:-TERM}
  local p
  for p in $(_vn_freq_listen_pids "$port"); do
    echo "  结束占用端口 ${port} 的进程 pid=${p} (${sig})" >&2
    kill "-${sig}" "$p" 2>/dev/null || true
  done
}

# 从 Freqtrade 配置（绝对或相对路径）读取 api_server.listen_port，失败则 8080
vn_freq_read_ft_api_port() {
  local cfg="${1:-user_data/config.json}"
  _VN_FREQ_CFG_JSON="${cfg}"
  export _VN_FREQ_CFG_JSON
  python3 -c "
import json, os, sys
from pathlib import Path
p = Path(os.environ['_VN_FREQ_CFG_JSON'])
if not p.is_file():
    print(8080)
    sys.exit(0)
d = json.loads(p.read_text(encoding='utf-8'))
print(int((d.get('api_server') or {}).get('listen_port', 8080)))
" 2>/dev/null || echo 8080
  unset _VN_FREQ_CFG_JSON
}

# 检查并可选释放；失败时打印说明并返回 1
vn_freq_ensure_port_free() {
  local label=$1
  local port=$2
  if ! _vn_freq_port_busy "${port}"; then
    return 0
  fi
  if [ "${VN_FREQ_FREE_PORTS:-0}" = "1" ]; then
    echo "VN-Freq: 端口 ${port}（${label}）被占用，尝试释放 (VN_FREQ_FREE_PORTS=1)…" >&2
    _vn_freq_free_port "${port}" TERM
    sleep 1
    _vn_freq_free_port "${port}" KILL
    sleep 0.5
  fi
  if _vn_freq_port_busy "${port}"; then
    echo "" >&2
    echo "错误: 端口 ${port}（${label}）仍被占用，无法绑定。" >&2
    echo "  请先停止旧进程，例如: bash stop_rl_daemon.sh" >&2
    echo "  或强制释放端口: VN_FREQ_FREE_PORTS=1 bash start_rl_stack.sh" >&2
    echo "    或: VN_FREQ_FREE_PORTS=1 bash start_rl_daemon.sh" >&2
    echo "  当前占用该端口的 PID:" >&2
    for q in $(_vn_freq_listen_pids "${port}"); do
      echo "    ${q}" >&2
    done
    return 1
  fi
  return 0
}
