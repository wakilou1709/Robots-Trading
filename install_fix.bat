@echo off
title Installation ProTrendEA - Correction

set "SOURCE=C:\Users\Surface Laptop\Documents\Idea projects\Robot trading MT5"
set "DEST=C:\Users\Surface Laptop\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"

echo.
echo Installation ProTrendEA...
echo.

mkdir "%DEST%\Include\ProTrendEA\Core" 2>nul
mkdir "%DEST%\Include\ProTrendEA\Signal" 2>nul
mkdir "%DEST%\Include\ProTrendEA\Risk" 2>nul
mkdir "%DEST%\Include\ProTrendEA\Trade" 2>nul
mkdir "%DEST%\Include\ProTrendEA\MTF" 2>nul
mkdir "%DEST%\Include\ProTrendEA\Utils" 2>nul

echo Copie EA...
copy /Y "%SOURCE%\Experts\ProTrendEA.mq5" "%DEST%\Experts\"

echo Copie Core...
copy /Y "%SOURCE%\Include\Core\Defines.mqh" "%DEST%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE%\Include\Core\Structures.mqh" "%DEST%\Include\ProTrendEA\Core\"

echo Copie Signal...
copy /Y "%SOURCE%\Include\Signal\SignalEngine.mqh" "%DEST%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\TrendAnalyzer.mqh" "%DEST%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\Confluence.mqh" "%DEST%\Include\ProTrendEA\Signal\"

echo Copie Risk...
copy /Y "%SOURCE%\Include\Risk\RiskManager.mqh" "%DEST%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\PositionSizer.mqh" "%DEST%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\DrawdownControl.mqh" "%DEST%\Include\ProTrendEA\Risk\"

echo Copie Trade...
copy /Y "%SOURCE%\Include\Trade\TradeExecutor.mqh" "%DEST%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE%\Include\Trade\TradeFilter.mqh" "%DEST%\Include\ProTrendEA\Trade\"

echo Copie MTF...
copy /Y "%SOURCE%\Include\MTF\MultiTimeframe.mqh" "%DEST%\Include\ProTrendEA\MTF\"

echo Copie Utils...
copy /Y "%SOURCE%\Include\Utils\Logger.mqh" "%DEST%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE%\Include\Utils\Statistics.mqh" "%DEST%\Include\ProTrendEA\Utils\"

echo.
echo ========================================
echo   TERMINE ! Retournez dans MetaEditor
echo   et recompilez (menu Compiler)
echo ========================================
echo.

pause
