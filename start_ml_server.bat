@echo off
chcp 65001 > nul
title ProTrendEA - Serveur IA/ML
echo ============================================
echo    ProTrendEA - Serveur ML
echo ============================================
echo.
echo Demarrage du serveur d'Intelligence Artificielle...
echo.
cd /d "C:\Users\Surface Laptop\Documents\Idea projects\Robot trading MT5\ML"
python run_server.py
pause
