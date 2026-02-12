@echo off
title Installation ProTrendEA - Final

set "SOURCE=C:\Users\Surface Laptop\Documents\Idea projects\Robot trading MT5"
set "DEST=C:\Users\Surface Laptop\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"

echo.
echo Copie de tous les fichiers...
echo.

copy /Y "%SOURCE%\Experts\ProTrendEA.mq5" "%DEST%\Experts\"
copy /Y "%SOURCE%\Include\Core\Defines.mqh" "%DEST%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE%\Include\Core\Structures.mqh" "%DEST%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE%\Include\Signal\SignalEngine.mqh" "%DEST%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\TrendAnalyzer.mqh" "%DEST%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\Confluence.mqh" "%DEST%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Risk\RiskManager.mqh" "%DEST%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\PositionSizer.mqh" "%DEST%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\DrawdownControl.mqh" "%DEST%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Trade\TradeExecutor.mqh" "%DEST%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE%\Include\Trade\TradeFilter.mqh" "%DEST%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE%\Include\MTF\MultiTimeframe.mqh" "%DEST%\Include\ProTrendEA\MTF\"
copy /Y "%SOURCE%\Include\Utils\Logger.mqh" "%DEST%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE%\Include\Utils\Statistics.mqh" "%DEST%\Include\ProTrendEA\Utils\"

echo.
echo Termine ! Recompilez dans MetaEditor.
echo.
pause
