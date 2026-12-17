@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHON=C:\Users\Ghana\AppData\Local\Programs\Python\Python314\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

"%PYTHON%" -c "import socket; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1',8501)); s.close(); raise SystemExit(r)"
if %ERRORLEVEL% EQU 0 (
    echo Dashboard is already running at http://localhost:8501
    pause
    exit /b 0
)

echo Starting Cyclone dashboard at http://localhost:8501
echo Startup output is being written to dashboard-startup.log
start "Cyclone Dashboard" /b cmd /c ""%PYTHON%" -m streamlit run app.py --server.headless true --server.port 8501 > dashboard-startup.log 2^>^&1"

set "READY=0"
for /l %%N in (1,1,30) do (
    if "!READY!"=="0" (
        "%PYTHON%" -c "import socket; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1',8501)); s.close(); raise SystemExit(r)" >nul 2>&1
        if !ERRORLEVEL! EQU 0 set "READY=1"
        if "!READY!"=="0" timeout /t 1 /nobreak >nul
    )
)

if "!READY!"=="1" (
    echo Dashboard is ready at http://localhost:8501
    pause
    exit /b 0
)

echo.
echo Dashboard did not start within 30 seconds.
if exist dashboard-startup.log type dashboard-startup.log
if not "!READY!"=="1" (
    echo.
    echo Review dashboard-startup.log for the complete startup error.
    pause
)
