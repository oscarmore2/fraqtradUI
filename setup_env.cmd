@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem 自动化：创建 Conda 环境、安装依赖、初始化 user_data、同步 FreqUI 到 Freqtrade
rem 用法: 在 cmd 或 Anaconda Prompt 中运行 setup_env.cmd
rem 可选环境变量:
rem   VN_FREQ_CONDA_ENV   默认 vn_freq
rem   VN_FREQ_PYTHON      默认 3.11
rem   VN_FREQ_SKIP_UI     若设为 1 则跳过复制 FreqUI
rem   VN_FREQ_INSTALL_RL 若设为 1 且存在 rl_agent\requirements-rl.txt 则额外安装 RL 训练依赖（同一环境）

set "ENV_NAME=vn_freq"
if not "%VN_FREQ_CONDA_ENV%"=="" set "ENV_NAME=%VN_FREQ_CONDA_ENV%"

set "PY_VER=3.11"
if not "%VN_FREQ_PYTHON%"=="" set "PY_VER=%VN_FREQ_PYTHON%"

set "ROOT=%CD%"
set "REQ=%ROOT%\requirements.txt"
set "UI_SRC=%ROOT%\freqUI"
set "UI_DST=%ROOT%\freqtrade-2026.2\freqtrade\rpc\api_server\ui\installed"
set "USERDIR=%ROOT%\user_data"

echo ==^> VN-Freq 环境配置（%ENV_NAME%, Python %PY_VER%）

where conda >nul 2>&1
if errorlevel 1 (
  echo 错误: 未找到 conda。请先安装 Miniconda/Anaconda，并使用「Anaconda Prompt」或把 conda 加入 PATH。
  exit /b 1
)

if not exist "%REQ%" (
  echo 错误: 未找到 requirements.txt：%REQ%
  exit /b 1
)

conda run -n "%ENV_NAME%" python -c "pass" 2>nul
if errorlevel 1 (
  echo ==^> 创建 Conda 环境: %ENV_NAME%
  call conda create -n "%ENV_NAME%" python=%PY_VER% -y
  if errorlevel 1 exit /b 1
) else (
  echo ==^> Conda 环境已存在: %ENV_NAME%
)

echo ==^> 安装 / 更新 pip 依赖
call conda run -n "%ENV_NAME%" pip install -r "%REQ%"
if errorlevel 1 exit /b 1

set "RL_REQ=%ROOT%\rl_agent\requirements-rl.txt"
if "%VN_FREQ_INSTALL_RL%"=="1" (
  if exist "%RL_REQ%" (
    echo ==^> 安装 RL 依赖（VN_FREQ_INSTALL_RL=1）
    call conda run -n "%ENV_NAME%" pip install -r "%RL_REQ%"
    if errorlevel 1 exit /b 1
  ) else (
    echo 警告: VN_FREQ_INSTALL_RL=1 但未找到 %RL_REQ%，跳过。
  )
)

echo ==^> 初始化 user_data 目录结构
call conda run -n "%ENV_NAME%" freqtrade create-userdir --userdir "%USERDIR%"
if errorlevel 1 exit /b 1

if "%VN_FREQ_SKIP_UI%"=="1" (
  echo ==^> 已跳过 FreqUI 同步（VN_FREQ_SKIP_UI=1）
  goto step_verify
)

if not exist "%UI_SRC%\index.html" (
  echo 警告: 未找到 freqUI\index.html，跳过 UI 同步。
  goto step_verify
)

echo ==^> 同步 FreqUI -^> freqtrade ...\ui\installed
if not exist "%UI_DST%" mkdir "%UI_DST%"
rem /E 含子目录 /MIR 镜像（与 rsync --delete 类似，使 installed 与 freqUI 一致）
robocopy "%UI_SRC%" "%UI_DST%" /E /MIR /NFL /NDL /NJH /NJS /NP
rem robocopy 退出码 0-7 均视为成功
if errorlevel 8 (
  echo robocopy 失败，退出码 %ERRORLEVEL%
  exit /b 1
)

:step_verify
echo ==^> 验证 freqtrade
call conda run -n "%ENV_NAME%" freqtrade --version
if errorlevel 1 exit /b 1

echo.
echo 完成。启动机器人可运行: start_bot.cmd
echo （若尚未配置交易所密钥，请保持 user_data\config.json 中 dry_run 为 true）
exit /b 0
