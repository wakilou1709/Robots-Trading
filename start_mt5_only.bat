@echo off
title ProTrendEA - MT5 Servers Only
echo ============================================================
echo          ProTrendEA - MT5 Trading Servers
echo ============================================================
echo.
echo Starting MT5 servers only...
echo.
echo Servers:
echo   - Dashboard (Port 5000)
echo   - Forex Smart ML (Port 5556)
echo   - Gold ML (Port 5557)
echo   - Indices ML (Port 5559)
echo.
echo ============================================================

cd /d "%~dp0ML"

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python run_all_servers.py --mt5

pause
