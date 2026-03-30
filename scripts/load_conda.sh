# POSIX shell：在未激活 conda 时，尝试 source 常见安装路径下的 conda.sh
# 用法: . "/path/to/repo/scripts/load_conda.sh" && load_conda_if_needed

load_conda_if_needed() {
  if command -v conda >/dev/null 2>&1; then
    return 0
  fi
  for _conda_sh in \
    "${HOME}/miniforge3/etc/profile.d/conda.sh" \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "${HOME}/mambaforge/etc/profile.d/conda.sh" \
    "/opt/homebrew/Caskroom/miniconda/base/etc/profile.d/conda.sh" \
    "/opt/homebrew/anaconda3/etc/profile.d/conda.sh" \
    "/usr/local/Caskroom/miniconda/base/etc/profile.d/conda.sh"
  do
    if [ -f "${_conda_sh}" ]; then
      # shellcheck disable=SC1090
      . "${_conda_sh}"
      return 0
    fi
  done
  return 1
}
