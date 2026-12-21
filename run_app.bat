@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
where py >nul 2>&1
if errorlevel 1 goto use_python
py -3.11 -m venv .venv
if errorlevel 1 py -3 -m venv .venv
if errorlevel 1 goto failed
goto ready
:use_python
python -m venv .venv
if errorlevel 1 goto failed
:ready
".venv\Scripts\python.exe" -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Use Python 3.10-3.12 (3.11 recommended)'"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 ".venv\Scripts\python.exe" -m ensurepip --upgrade
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless true %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Install 64-bit Python 3.11 and check the message above.
pause
exit /b 1
