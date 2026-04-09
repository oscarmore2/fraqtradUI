#!/usr/bin/env bash
# 修复交易环境 vn_freq：
# - 卸载不应放在交易环境里的 RL 训练包
# - 恢复 freqtrade + numpy(2.x) 兼容状态
#
# 用法:
#   bash scripts/restore_trade_env.sh
# 可选环境变量:
#   VN_FREQ_TRADE_ENV=vn_freq

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

if ! load_conda_if_needed; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

TRADE_ENV="${VN_FREQ_TRADE_ENV:-vn_freq}"

echo "== 修复交易环境 ${TRADE_ENV} =="
echo "[1/3] 卸载 RL 训练相关包（忽略不存在项）"
conda run -n "${TRADE_ENV}" python -m pip uninstall -y \
  stable-baselines3 sb3-contrib gymnasium shimmy \
  torch torchvision torchaudio tensorboard || true

echo "[2/3] 恢复 freqtrade 依赖约束"
conda run -n "${TRADE_ENV}" python -m pip install --upgrade --upgrade-strategy only-if-needed \
  "numpy>=2,<3" "freqtrade==2026.2"

echo "[3/3] 验证"
conda run -n "${TRADE_ENV}" python -c "import numpy; import freqtrade; assert int(numpy.__version__.split('.')[0]) >= 2; print('ok numpy=', numpy.__version__)"

echo "完成：交易环境已恢复。"
