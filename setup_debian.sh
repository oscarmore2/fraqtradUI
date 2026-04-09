#!/usr/bin/env bash
# Debian 自动化安装与环境配置：
# - 安装系统依赖（apt）
# - 如未安装 conda，自动安装 Miniconda 到 ~/miniconda3
# - 创建/复用 vn_freq 环境并安装 requirements
# - 初始化 user_data，同步 freqUI 到 Freqtrade 内置 ui/installed
#
# 用法:
#   chmod +x setup_debian.sh
#   ./setup_debian.sh
#
# 可选环境变量:
#   VN_FREQ_CONDA_ENV   默认 vn_freq
#   VN_FREQ_PYTHON      默认 3.11
#   VN_FREQ_SKIP_APT    设为 1 跳过 apt 安装
#   VN_FREQ_SKIP_UI     设为 1 跳过 freqUI 同步
#   VN_FREQ_INSTALL_RL  若设为 1 且存在 rl_agent/requirements-rl.txt 则额外安装 RL 依赖（同一环境）

# 允许用户误用 `sh setup_debian.sh` 时自动切换到 bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ENV_NAME="${VN_FREQ_CONDA_ENV:-vn_freq}"
PY_VER="${VN_FREQ_PYTHON:-3.11}"
REQ="$ROOT/requirements.txt"
UI_SRC="$ROOT/freqUI"
UI_DST="$ROOT/freqtrade-2026.2/freqtrade/rpc/api_server/ui/installed"
USERDIR="$ROOT/user_data"

install_apt_deps() {
  if [[ "${VN_FREQ_SKIP_APT:-0}" == "1" ]]; then
    echo "==> 跳过 apt 系统依赖安装（VN_FREQ_SKIP_APT=1）"
    return 0
  fi
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "错误: 当前系统未发现 apt-get，setup_debian.sh 仅用于 Debian/Ubuntu。" >&2
    exit 1
  fi
  echo "==> 安装 Debian 系统依赖（需要 sudo 权限）"
  sudo apt-get update
  sudo apt-get install -y \
    curl \
    wget \
    ca-certificates \
    bzip2 \
    git \
    rsync \
    build-essential \
    libssl-dev \
    libffi-dev
}

ensure_conda() {
  # shellcheck disable=SC1091
  if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "${HOME}/miniforge3/etc/profile.d/conda.sh"
  fi

  if command -v conda >/dev/null 2>&1; then
    echo "==> 已检测到 conda: $(command -v conda)"
    return 0
  fi

  echo "==> 未检测到 conda，安装 Miniconda 到 ${HOME}/miniconda3"
  local installer="/tmp/miniconda.sh"
  wget -O "$installer" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  bash "$installer" -b -p "${HOME}/miniconda3"
  rm -f "$installer"

  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
}

echo "==> Debian 环境配置开始（env=${ENV_NAME}, python=${PY_VER}）"

if [[ ! -f "$REQ" ]]; then
  echo "错误: 未找到 requirements.txt: $REQ" >&2
  exit 1
fi

install_apt_deps
ensure_conda

if conda run -n "$ENV_NAME" python -c "pass" 2>/dev/null; then
  echo "==> Conda 环境已存在: $ENV_NAME"
else
  echo "==> 创建 Conda 环境: $ENV_NAME"
  conda create -n "$ENV_NAME" "python=${PY_VER}" -y
fi

echo "==> 安装 / 更新 Python 依赖"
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
  echo "==> 跳过 FreqUI 同步（VN_FREQ_SKIP_UI=1）"
elif [[ ! -f "$UI_SRC/index.html" ]]; then
  echo "警告: 未找到 $UI_SRC/index.html，跳过 UI 同步" >&2
else
  echo "==> 同步 FreqUI 到 $UI_DST"
  mkdir -p "$UI_DST"
  rsync -a --delete "$UI_SRC/" "$UI_DST/"
fi

echo "==> 验证 freqtrade 版本"
conda run -n "$ENV_NAME" freqtrade --version

cat <<EOF

完成。
Debian 启动机器人:
  ./start_bot_debian.sh

可选环境变量:
  VN_FREQ_CONDA_ENV=${ENV_NAME}
  VN_FREQ_CONFIG=user_data/config.json
EOF
