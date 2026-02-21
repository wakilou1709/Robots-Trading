@echo off
title ProTrendEA - Crypto Trading (Binance)
echo ============================================================
echo          ProTrendEA - Crypto Trading (Binance)
echo ============================================================
echo.
echo Starting Crypto/Binance bridge...
echo.
echo IMPORTANT: Make sure you have configured your Binance API keys
echo in ML\.env file!
echo.
echo ============================================================

cd /d "%~dp0ML"

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python run_all_servers.py --crypto

pause
