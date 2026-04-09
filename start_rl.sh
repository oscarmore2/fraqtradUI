#!/usr/bin/env sh
# 与 start_rl_stack.sh 相同：统一启动 RL 控制台 + Freqtrade
exec "$(dirname "$0")/start_rl_stack.sh" "$@"
