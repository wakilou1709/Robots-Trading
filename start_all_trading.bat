@echo off
title ProTrendEA - All Trading Systems
echo ============================================================
echo          ProTrendEA - Multi-Market Trading System
echo ============================================================
echo.
echo Starting all trading servers...
echo.
echo Servers:
echo   - Dashboard (Port 5000)
echo   - Forex Smart ML (Port 5556) - MT5
echo   - Gold ML (Port 5557) - MT5
echo   - Indices ML (Port 5559) - MT5
echo   - Crypto Bridge - Binance
echo   - Binary Bridge - IQ Option
echo.
echo ============================================================

cd /d "%~dp0ML"

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python run_all_servers.py

pause
