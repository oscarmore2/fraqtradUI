#!/usr/bin/env bash
# 在更换 Conda 安装（例如 x86_64 -> arm64）前，导出各环境的「显式安装包」列表，便于之后重建。
#
# 使用 --from-history：只记录你曾 conda install 的包，跨架构/新版本 Conda 时通常比完整 export 更少踩坑。
#
# 用法:
#   bash scripts/backup_conda_envs.sh
#
# 环境变量:
#   VN_FREQ_BACKUP_ROOT   备份根目录，默认 ~/conda_env_backups/<时间戳>
#
# 说明:
# - 只会备份「当前 PATH 里这个 conda」能列出的环境（与 `conda env list` 一致）。
# - 若你还有 /opt/miniconda3 等第二套安装，请分别在该 conda 的 shell 下各运行一次本脚本，
#   或临时把对应 bin 放到 PATH 最前再执行。

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# shellcheck disable=SC1091
. "${ROOT}/scripts/load_conda.sh"
if ! load_conda_if_needed || ! command -v conda >/dev/null 2>&1; then
  echo "错误: 找不到 conda。" >&2
  exit 1
fi

TS="$(date +%Y%m%d_%H%M%S)"
BACKUP="${VN_FREQ_BACKUP_ROOT:-${HOME}/conda_env_backups/${TS}}"
mkdir -p "${BACKUP}"

CONDA_BASE="$(conda info --base)"
echo "当前 conda: $(command -v conda)"
echo "conda base: ${CONDA_BASE}"
echo "备份目录: ${BACKUP}"
echo ""

meta="${BACKUP}/META.txt"
{
  echo "timestamp=${TS}"
  echo "conda_base=${CONDA_BASE}"
  echo "which_conda=$(command -v conda)"
  conda --version
  uname -m
  "$(conda info --base)/bin/python" -c "import platform; print('base_python_machine=', platform.machine())" 2>/dev/null || true
} > "${meta}"

# 解析 conda env list：第一列为名，最后一列为路径（中间可能有 * 表示当前激活）
while read -r name path; do
  [ -n "${name}" ] || continue
  [ -n "${path}" ] || continue
  case "${path}" in
    /*) ;;
    *) continue ;;
  esac
  if [ ! -d "${path}" ]; then
    continue
  fi

  safe_name="${name//\//_}"
  echo "备份: ${name} -> ${path}"

  # 完整导出（仅供参考，跨架构可能无法直接 conda env create）
  if conda env export -p "${path}" > "${BACKUP}/${safe_name}.full.yml" 2>/dev/null; then
    :
  else
    echo "  警告: env export (full) 失败: ${name}" >&2
  fi

  # 推荐用于重建：仅显式安装的 conda 包
  if conda env export -p "${path}" --from-history > "${BACKUP}/${safe_name}.from-history.yml" 2>/dev/null; then
    :
  else
    echo "  警告: env export --from-history 失败: ${name}" >&2
  fi

  # pip 包列表（若环境内有 pip）
  if [ -x "${path}/bin/pip" ]; then
    "${path}/bin/pip" freeze > "${BACKUP}/${safe_name}.pip.freeze.txt" 2>/dev/null || true
  fi
done < <(conda env list | tail -n +3 | awk '$1!="" && $1!~/^#/ && $NF ~ /^\// { print $1, $NF }')

echo ""
echo "完成。请把目录整个保存好后再卸载旧 Conda:"
echo "  ${BACKUP}"
echo ""
echo "换新 arm64 Conda 后，单环境重建（示例）:"
echo "  VN_FREQ_CONFIRM=1 bash scripts/recreate_conda_envs_arm64.sh"
echo "  或按备份逐个: conda env update -n vn_freq -f ${BACKUP}/vn_freq.from-history.yml"
echo "  # 再按需: pip install -r ... 或对照 *.pip.freeze.txt 补装"
echo ""
echo "删除旧安装前请先: conda deactivate"
