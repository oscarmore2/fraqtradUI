#!/usr/bin/env bash
# 删除**整个** Conda 安装目录（例如旧的 x86_64 Miniforge）。
# 仅在你已经装好并验证可用的 **arm64** Conda，且不再需要旧安装时使用。
#
# 使用前请：
#   1) 关闭所有已 activate conda 的终端 / IDE 集成终端
#   2) 在新终端用 **arm64** conda 能正常 `conda activate`
#   3) 从 ~/.zshrc（或 ~/.bash_profile）里删掉旧 conda 的 `conda initialize` 代码块，或改为指向新 conda
#
# 用法（必须显式传入要删的根目录）:
#   VN_FREQ_I_AM_SURE=1 CONDA_ROOT="$HOME/miniforge3" bash scripts/remove_conda_installation.sh
#
# 可选：只打印将要删除的路径而不删除:
#   DRY_RUN=1 CONDA_ROOT="$HOME/miniforge3" bash scripts/remove_conda_installation.sh

set -euo pipefail

ROOT="${CONDA_ROOT:-}"
if [ -z "${ROOT}" ]; then
  echo "错误: 请设置 CONDA_ROOT，例如:" >&2
  echo "  VN_FREQ_I_AM_SURE=1 CONDA_ROOT=\"\$HOME/miniforge3\" bash scripts/remove_conda_installation.sh" >&2
  exit 1
fi

case "${ROOT}" in
  "~"|"~"/*) ROOT="${ROOT/#\~/${HOME}}" ;;
esac
if [ ! -d "${ROOT}" ]; then
  echo "错误: 目录不存在: ${ROOT}" >&2
  exit 1
fi
ROOT="$(cd "${ROOT}" && pwd -P)"

if [ ! -x "${ROOT}/bin/conda" ] && [ ! -f "${ROOT}/condabin/conda" ]; then
  echo "警告: ${ROOT} 下未找到典型 conda 布局（bin/conda），请确认路径是否正确。" >&2
  if [ "${VN_FREQ_I_AM_SURE:-}" != "1" ]; then
    exit 1
  fi
fi

echo "将处理目录: ${ROOT}"
if [ -x "${ROOT}/bin/python" ]; then
  echo -n "  bin/python: "
  file "${ROOT}/bin/python" || true
fi

if [ "${DRY_RUN:-}" = "1" ]; then
  echo "DRY_RUN=1：未删除。若确认无误，去掉 DRY_RUN 并设置 VN_FREQ_I_AM_SURE=1 再执行。"
  exit 0
fi

if [ "${VN_FREQ_I_AM_SURE:-}" != "1" ]; then
  echo "" >&2
  echo "拒绝执行：未设置 VN_FREQ_I_AM_SURE=1（防止误删）。" >&2
  echo "若确认要永久删除上述目录，请执行:" >&2
  echo "  VN_FREQ_I_AM_SURE=1 CONDA_ROOT=\"${ROOT}\" bash scripts/remove_conda_installation.sh" >&2
  exit 1
fi

# 若当前 shell 仍把该目录当作 CONDA_PREFIX，避免误伤提示
case "${CONDA_PREFIX:-}" in
  "${ROOT}"*)
    echo "错误: 当前 CONDA_PREFIX 指向待删目录，请先 conda deactivate 并开新终端。" >&2
    exit 1
    ;;
esac

echo "正在删除: ${ROOT}"
rm -rf "${ROOT}"
echo "已删除。请检查并编辑 ~/.zshrc / ~/.bash_profile，移除旧 conda 的 initialize 块后执行: source ~/.zshrc"
