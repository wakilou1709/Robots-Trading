@echo off
title ProTrendEA - Binary Trading (IQ Option)
echo ============================================================
echo          ProTrendEA - Binary Trading (IQ Option)
echo ============================================================
echo.
echo Starting IQ Option bridge...
echo.
echo WARNING: Binary options trading is HIGH RISK!
echo Use PRACTICE mode first!
echo.
echo Make sure you have configured your IQ Option credentials
echo in ML\config\iqoption_config.yaml
echo.
echo ============================================================

cd /d "%~dp0ML"

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python run_all_servers.py --binary

pause
