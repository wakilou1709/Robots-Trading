@echo off
chcp 1252 >nul
title Installation ProTrendEA

echo.
echo ========================================
echo   INSTALLATION ProTrendEA pour MT5
echo ========================================
echo.

set "SOURCE_DIR=%~dp0"

echo Pour trouver le dossier MQL5 :
echo   1. Dans MT5 : Fichier - Ouvrir le dossier des donnees
echo   2. Copiez le chemin du dossier MQL5
echo.

set /p "MQL5_PATH=Collez le chemin du dossier MQL5 : "

if not exist "%MQL5_PATH%" (
    echo.
    echo ERREUR: Le dossier n existe pas
    pause
    exit /b 1
)

echo.
echo Installation en cours...
echo.

mkdir "%MQL5_PATH%\Include\ProTrendEA" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Core" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Signal" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Risk" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Trade" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\MTF" 2>nul
mkdir "%MQL5_PATH%\Include\ProTrendEA\Utils" 2>nul

echo Copie EA principal...
copy /Y "%SOURCE_DIR%Experts\ProTrendEA.mq5" "%MQL5_PATH%\Experts\"

echo Copie Core...
copy /Y "%SOURCE_DIR%Include\Core\Defines.mqh" "%MQL5_PATH%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE_DIR%Include\Core\Structures.mqh" "%MQL5_PATH%\Include\ProTrendEA\Core\"

echo Copie Signal...
copy /Y "%SOURCE_DIR%Include\Signal\SignalEngine.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE_DIR%Include\Signal\TrendAnalyzer.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE_DIR%Include\Signal\Confluence.mqh" "%MQL5_PATH%\Include\ProTrendEA\Signal\"

echo Copie Risk...
copy /Y "%SOURCE_DIR%Include\Risk\RiskManager.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE_DIR%Include\Risk\PositionSizer.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE_DIR%Include\Risk\DrawdownControl.mqh" "%MQL5_PATH%\Include\ProTrendEA\Risk\"

echo Copie Trade...
copy /Y "%SOURCE_DIR%Include\Trade\TradeExecutor.mqh" "%MQL5_PATH%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE_DIR%Include\Trade\TradeFilter.mqh" "%MQL5_PATH%\Include\ProTrendEA\Trade\"

echo Copie MTF...
copy /Y "%SOURCE_DIR%Include\MTF\MultiTimeframe.mqh" "%MQL5_PATH%\Include\ProTrendEA\MTF\"

echo Copie Utils...
copy /Y "%SOURCE_DIR%Include\Utils\Logger.mqh" "%MQL5_PATH%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE_DIR%Include\Utils\Statistics.mqh" "%MQL5_PATH%\Include\ProTrendEA\Utils\"

echo.
echo ========================================
echo   INSTALLATION TERMINEE !
echo ========================================
echo.
echo Prochaines etapes :
echo   1. Dans MT5, appuyez sur F4 (MetaEditor)
echo   2. Fichier - Ouvrir - Experts - ProTrendEA.mq5
echo   3. Appuyez sur F7 pour compiler
echo   4. Verifiez : 0 error
echo.

pause
