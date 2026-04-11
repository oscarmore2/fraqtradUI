#!/usr/bin/env bash
# 单环境下「纠偏」Freqtrade / FastAPI / numpy，不卸载 SB3（与 RL 共用同一环境）。
#
# 用法:
#   bash scripts/restore_trade_env.sh
# 可选:
#   VN_FREQ_CONDA_ENV=vn_freq

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"

if ! load_conda_if_needed; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"

echo "== 纠偏 ${ENV_NAME}（保留 RL 包）=="
conda run -n "${ENV_NAME}" python -m pip install --upgrade --upgrade-strategy only-if-needed \
  "numpy>=2,<3" \
  "freqtrade==2026.2" \
  "fastapi==0.129.0" \
  "uvicorn[standard]==0.40.0"

conda run -n "${ENV_NAME}" python -c "import numpy, freqtrade, fastapi; assert int(numpy.__version__.split('.')[0]) >= 2; print('ok numpy=', numpy.__version__, 'fastapi=', fastapi.__version__)"

echo "完成。若 RL 导入异常可再执行: pip install -r rl_agent/requirements-rl.txt"
