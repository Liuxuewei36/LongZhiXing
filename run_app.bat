@echo off
setlocal
chcp 65001 >nul

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

cd /d "%~dp0"

set "FORCE_INSTALL=0"
set "APP_ARGS="
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--install" (
    set "FORCE_INSTALL=1"
) else if /i "%~1"=="--install-deps" (
    set "FORCE_INSTALL=1"
) else (
    set "APP_ARGS=%APP_ARGS% %1"
)
shift
goto parse_args
:args_done

set "PYTHON="

REM 1. Honor explicit TRAFFIC_PYTHON override if provided
if defined TRAFFIC_PYTHON call :try_python "%TRAFFIC_PYTHON%"
if defined PYTHON goto python_ready

REM 2. Prefer project-local virtual environment
if exist ".venv\Scripts\python.exe" call :try_python "%~dp0.venv\Scripts\python.exe"
if defined PYTHON goto python_ready

REM 3. Prefer currently activated Conda environment
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" call :try_python "%CONDA_PREFIX%\python.exe"
if defined PYTHON goto python_ready

REM 4. Probe python on PATH
for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PYTHON call :try_python "%%P"
)
if defined PYTHON goto python_ready

REM 5. Probe Windows Python Launcher (py -3.11 / py -3)
where py >nul 2>&1
if errorlevel 1 goto probe_conda
for /f "delims=" %%P in ('py -3.11 -c "import sys; print(sys.executable)" 2^>nul') do (
    if not defined PYTHON call :try_python "%%P"
)
if defined PYTHON goto python_ready
for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
    if not defined PYTHON call :try_python "%%P"
)
if defined PYTHON goto python_ready

:probe_conda
REM 6. Fallback to common Conda py311 locations
for %%C in (
    "%USERPROFILE%\.conda\envs\py311\python.exe"
    "%USERPROFILE%\miniconda3\envs\py311\python.exe"
    "%USERPROFILE%\anaconda3\envs\py311\python.exe"
) do (
    if not defined PYTHON if exist "%%~C" call :try_python "%%~C"
)

if not defined PYTHON (
    echo [ERROR] No usable Python 3.10-3.12 interpreter found.
    echo Activate a Python 3.10-3.12 / Conda environment or set TRAFFIC_PYTHON.
    goto failed
)

:python_ready
echo Using Python: "%PYTHON%"
"%PYTHON%" --version
if errorlevel 1 goto failed

if "%FORCE_INSTALL%"=="1" goto do_install
"%PYTHON%" -c "import streamlit, cv2, torch, ultralytics, pandas, plotly" >nul 2>&1
if errorlevel 1 goto do_install
goto start_app

:do_install
echo Installing dependencies from requirements.txt ...
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

:start_app
REM Start Streamlit
"%PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless true %APP_ARGS%
if errorlevel 1 goto failed

exit /b 0

:try_python
if "%~1"=="" exit /b 1
if not exist "%~1" exit /b 1
"%~1" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
set "PYTHON=%~1"
exit /b 0

:failed
echo Startup failed. Check Python path and dependencies.
pause
exit /b 1
