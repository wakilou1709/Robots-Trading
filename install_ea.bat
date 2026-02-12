@echo off
chcp 65001 >nul
title Installation ProTrendEA pour MetaTrader 5
color 0A

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║                                                              ║
echo ║          INSTALLATION DE ProTrendEA POUR MT5                 ║
echo ║                                                              ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

:: Chemin du projet actuel
set "SOURCE_DIR=%~dp0"

:: Demande le chemin MT5
echo Ce script va copier les fichiers du robot vers votre MT5.
echo.
echo Pour trouver le dossier MQL5 :
echo   1. Ouvrez MetaTrader 5
echo   2. Cliquez sur Fichier → Ouvrir le dossier des donnees
echo   3. Copiez le chemin du dossier MQL5
echo.
echo Exemple: C:\Users\VotreNom\AppData\Roaming\MetaQuotes\Terminal\ABC123\MQL5
echo.

set /p "MQL5_PATH=Collez le chemin du dossier MQL5 : "

:: Vérifie que le chemin existe
if not exist "%MQL5_PATH%" (
    echo.
    echo ERREUR: Le dossier n'existe pas: %MQL5_PATH%
    echo Verifiez le chemin et reessayez.
    pause
    exit /b 1
)

:: Vérifie que c'est bien un dossier MQL5
if not exist "%MQL5_PATH%\Experts" (
    echo.
    echo ERREUR: Ce ne semble pas etre un dossier MQL5 valide.
    echo Le dossier MQL5 doit contenir un sous-dossier "Experts".
    pause
    exit /b 1
)

echo.
echo Dossier MQL5 trouve : %MQL5_PATH%
echo.
echo Installation en cours...
echo.

:: Crée les dossiers nécessaires
echo [1/8] Creation des dossiers...
mkdir "%MQL5_PATH%\Include\ProTrendEA" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Core" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Signal" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Risk" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Trade" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\MTF" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Utils" 2>nul
echo     OK

:: Copie l'EA principal
echo [2/8] Copie de l'Expert Advisor...
copy /Y "%SOURCE_DIR%Experts\ProTrendEA.mq5" "%MQL5_PATH%\Experts\" >nul
if errorlevel 1 (
    echo     ERREUR lors de la copie de ProTrendEA.mq5
) else (
    echo     OK - ProTrendEA.mq5
)

:: Copie Core
echo [3/8] Copie des fichiers Core...
copy /Y "%SOURCE_DIR%Include\Core\Defines.mqh" "%MQL5_PATH%\Include\ProTrendEA\Core\" >nul
copy /Y "%SOURCE_DIR%Include\Core\Structures.mqh" "%MQL5_PATH%\Include\ProTrendEA\Core\" >nul
echo     OK - Defines.mqh, Structures.mqh

:: Copie Signal
echo [4/8] Copie des fichiers Signal...
copy /Y "%SOURCE_DIR%Include\Signal\SignalEngine.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\" >nul
copy /Y "%SOURCE_DIR%Include\Signal\TrendAnalyzer.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\" >nul
copy /Y "%SOURCE_DIR%Include\Signal\Confluence.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\" >nul
echo     OK - SignalEngine.mqh, TrendAnalyzer.mqh, Confluence.mqh

:: Copie Risk
echo [5/8] Copie des fichiers Risk...
copy /Y "%SOURCE_DIR%Include\Risk\RiskManager.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\" >nul
copy /Y "%SOURCE_DIR%Include\Risk\PositionSizer.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\" >nul
copy /Y "%SOURCE_DIR%Include\Risk\DrawdownControl.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\" >nul
echo     OK - RiskManager.mqh, PositionSizer.mqh, DrawdownControl.mqh

:: Copie Trade
echo [6/8] Copie des fichiers Trade...
copy /Y "%SOURCE_DIR%Include\Trade\TradeExecutor.mqh" "%MQL5_PATH%\Include\ProTrendEA\Trade\" >nul
copy /Y "%SOURCE_DIR%Include\Trade\TradeFilter.mqh" "%MQL5_PATH%\Include\ProTrendEA\Trade\" >nul
echo     OK - TradeExecutor.mqh, TradeFilter.mqh

:: Copie MTF
echo [7/8] Copie des fichiers MTF...
copy /Y "%SOURCE_DIR%Include\MTF\MultiTimeframe.mqh" "%MQL5_PATH%\Include\ProTrendEA\MTF\" >nul
echo     OK - MultiTimeframe.mqh

:: Copie Utils
echo [8/8] Copie des fichiers Utils...
copy /Y "%SOURCE_DIR%Include\Utils\Logger.mqh" "%MQL5_PATH%\Include\ProTrendEA\Utils\" >nul
copy /Y "%SOURCE_DIR%Include\Utils\Statistics.mqh" "%MQL5_PATH%\Include\ProTrendEA\Utils\" >nul
echo     OK - Logger.mqh, Statistics.mqh

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║                                                              ║
echo ║                 INSTALLATION TERMINEE !                      ║
echo ║                                                              ║
echo ╠══════════════════════════════════════════════════════════════╣
echo ║                                                              ║
echo ║  Prochaines etapes :                                         ║
echo ║                                                              ║
echo ║  1. Ouvrez MetaTrader 5                                      ║
echo ║                                                              ║
echo ║  2. Ouvrez MetaEditor (F4 ou icone crayon)                   ║
echo ║                                                              ║
echo ║  3. Dans MetaEditor :                                        ║
echo ║     - Fichier → Ouvrir                                       ║
echo ║     - Selectionnez Experts\ProTrendEA.mq5                    ║
echo ║     - Cliquez sur Compiler (F7)                              ║
echo ║                                                              ║
echo ║  4. Si "0 error" → Le robot est pret !                       ║
echo ║                                                              ║
echo ║  5. Retournez dans MT5                                       ║
echo ║     - Navigateur → Expert Advisors → ProTrendEA              ║
echo ║     - Glissez-le sur un graphique EURUSD H1                  ║
echo ║                                                              ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

pause
