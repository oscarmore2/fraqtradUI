#!/usr/bin/env bash
# 兼容入口：请优先使用 stop_rl_daemon.sh
exec "$(cd "$(dirname "$0")" && pwd)/stop_rl_daemon.sh" "$@"
