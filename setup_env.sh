#!/usr/bin/env bash
# 自动化：创建 Conda 环境、安装依赖、初始化 user_data、同步 FreqUI 到 Freqtrade
# 用法: ./setup_env.sh
# 可选环境变量:
#   VN_FREQ_CONDA_ENV   默认 vn_freq
#   VN_FREQ_PYTHON      默认 3.11
#   VN_FREQ_SKIP_UI     若设为 1 则跳过复制 FreqUI
#   VN_FREQ_INSTALL_RL  若设为 1 且存在 rl_agent/requirements-rl.txt 则额外安装 RL 依赖（同一环境）

# 允许用户误用 `sh setup_env.sh` 时自动切换到 bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "${ROOT}/scripts/load_conda.sh"

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
PY_VER="${VN_FREQ_PYTHON:-3.11}"
REQ="$ROOT/requirements.txt"
UI_SRC="$ROOT/freqUI"
UI_DST="$ROOT/freqtrade-2026.2/freqtrade/rpc/api_server/ui/installed"
USERDIR="$ROOT/user_data"

echo "==> VN-Freq 环境配置（$ENV_NAME, Python $PY_VER）"

if ! load_conda_if_needed; then
  echo "错误: 未找到 conda。请先安装 Miniconda/Anaconda，或把 conda 加入 PATH，或执行 conda init 后重开终端（见 readme）。" >&2
  exit 1
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "错误: 已尝试加载 conda.sh，但仍无法使用 conda 命令。" >&2
  exit 1
fi

if [[ ! -f "$REQ" ]]; then
  echo "错误: 未找到 requirements.txt：$REQ" >&2
  exit 1
fi

if conda run -n "$ENV_NAME" python -c "pass" 2>/dev/null; then
  echo "==> Conda 环境已存在: $ENV_NAME"
else
  echo "==> 创建 Conda 环境: $ENV_NAME"
  conda create -n "$ENV_NAME" "python=$PY_VER" -y
fi

echo "==> 安装 / 更新 pip 依赖"
conda run -n "$ENV_NAME" pip install -r "$REQ"

RL_REQ="$ROOT/rl_agent/requirements-rl.txt"
if [[ "${VN_FREQ_INSTALL_RL:-0}" == "1" ]] && [[ -f "$RL_REQ" ]]; then
  echo "==> 安装 RL 依赖（VN_FREQ_INSTALL_RL=1）: $RL_REQ"
  conda run -n "$ENV_NAME" pip install -r "$RL_REQ"
elif [[ "${VN_FREQ_INSTALL_RL:-0}" == "1" ]]; then
  echo "警告: 已设置 VN_FREQ_INSTALL_RL=1 但未找到 $RL_REQ，跳过。" >&2
fi

echo "==> 初始化 user_data 目录结构"
conda run -n "$ENV_NAME" freqtrade create-userdir --userdir "$USERDIR"

if [[ "${VN_FREQ_SKIP_UI:-0}" == "1" ]]; then
  echo "==> 已跳过 FreqUI 同步（VN_FREQ_SKIP_UI=1）"
elif [[ ! -d "$UI_SRC" ]] || [[ ! -f "$UI_SRC/index.html" ]]; then
  echo "警告: 未找到 freqUI 构建目录或 index.html，跳过 UI 同步: $UI_SRC" >&2
else
  echo "==> 同步 FreqUI -> freqtrade .../ui/installed"
  mkdir -p "$UI_DST"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete "$UI_SRC/" "$UI_DST/"
  else
    rm -rf "${UI_DST:?}/"*
    cp -a "$UI_SRC/." "$UI_DST/"
  fi
fi

echo "==> 验证 freqtrade"
conda run -n "$ENV_NAME" freqtrade --version

echo ""
echo "完成。启动机器人可执行: ./start_bot.sh"
echo "（若尚未配置交易所密钥，请保持 user_data/config.json 中 dry_run 为 true）"
