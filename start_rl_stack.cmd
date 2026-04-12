@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem 统一启动：RL 控制台（后台）+ Freqtrade trade（前台）
rem 用法: 双击或在 cmd 中运行 start_rl_stack.cmd
rem 需已: pip install -r rl_agent\requirements-dashboard.txt
rem 环境变量:
rem   VN_FREQ_CONDA_ENV  默认 vn_freq
rem   VN_FREQ_CONFIG     默认 user_data\config.json
rem   VN_FREQ_DASH_PORT  默认 8765
rem   VN_FREQ_SKIP_DASHBOARD=1  仅启动 Freqtrade
rem   VN_FREQ_RL_PRESERVE_CONTROL=1  不重置 RL 开关

set "CONFIG=user_data\config.json"
if not "%VN_FREQ_CONFIG%"=="" set "CONFIG=%VN_FREQ_CONFIG%"

set "ENV_NAME=vn_freq"
if not "%VN_FREQ_CONDA_ENV%"=="" set "ENV_NAME=%VN_FREQ_CONDA_ENV%"

set "DASH_PORT=8765"
if not "%VN_FREQ_DASH_PORT%"=="" set "DASH_PORT=%VN_FREQ_DASH_PORT%"

where conda >nul 2>&1
if errorlevel 1 (
  echo 错误: 未找到 conda。
  exit /b 1
)

if not "%VN_FREQ_RL_PRESERVE_CONTROL%"=="1" (
  echo VN-Freq: 重置 RL 开关为关闭（网页点「启动」后才会开启）
  conda run -n "%ENV_NAME%" python "%~dp0scripts\rl_disable_agent_on_start.py" --user-data "%~dp0user_data"
)

if "%VN_FREQ_SKIP_DASHBOARD%"=="1" goto :bot_only

echo VN-Freq: 启动 RL 控制台 http://127.0.0.1:%DASH_PORT%/
rem 子进程继承当前目录（已在仓库根）；PYTHONPATH=. 以便导入 rl_agent
start "VN-Freq RL Dashboard" /MIN cmd /C "set PYTHONPATH=. && conda run -n %ENV_NAME% python -m rl_agent.dashboard --user-data user_data --port %DASH_PORT%"
timeout /t 2 /nobreak >nul

:bot_only
echo VN-Freq: 启动 Freqtrade  配置: %CONFIG%
set "PYTHONPATH=%CD%"
conda run -n "%ENV_NAME%" freqtrade trade -c "%CONFIG%"
set "EC=%ERRORLEVEL%"
echo.
echo Freqtrade 已退出。若曾启动 RL 控制台，请在任务管理器中结束相关 python 进程或关闭对应窗口。
exit /b %EC%
