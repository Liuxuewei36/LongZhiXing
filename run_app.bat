
@echo off
setlocal
chcp 65001 >nul

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

cd /d "%~dp0"

REM 使用指定的 Conda py311 环境
set "PYTHON=%USERPROFILE%\.conda\envs\py311\python.exe"

REM 检查 Python 是否存在
if not exist "%PYTHON%" goto failed

REM 检查 Python 版本
"%PYTHON%" --version
"%PYTHON%" -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Python version must be 3.10-3.12'"
if errorlevel 1 goto failed

REM 安装项目依赖
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

REM 启动 Streamlit
"%PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless true %*
if errorlevel 1 goto failed

exit /b 0

:failed
echo Startup failed. Check Python path and dependencies.
pause
exit /b 1
