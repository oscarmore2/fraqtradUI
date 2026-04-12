@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem 本地启动 Freqtrade 交易进程（默认使用 Conda 环境 vn_freq）
rem 用法: 双击或在 cmd 中运行 start_bot.cmd
rem 可选环境变量:
rem   VN_FREQ_CONDA_ENV  默认 vn_freq
rem   VN_FREQ_CONFIG     默认 user_data\config.json

set "CONFIG=user_data\config.json"
if not "%VN_FREQ_CONFIG%"=="" set "CONFIG=%VN_FREQ_CONFIG%"

set "ENV_NAME=vn_freq"
if not "%VN_FREQ_CONDA_ENV%"=="" set "ENV_NAME=%VN_FREQ_CONDA_ENV%"

where conda >nul 2>&1
if errorlevel 1 (
  echo 错误: 未找到 conda，请先安装 Miniconda/Anaconda 并加入 PATH。
  exit /b 1
)

rem RlSarStrategy 需从仓库根导入 rl_agent
set "PYTHONPATH=%CD%"
conda run -n "%ENV_NAME%" freqtrade trade -c "%CONFIG%"
exit /b %ERRORLEVEL%
