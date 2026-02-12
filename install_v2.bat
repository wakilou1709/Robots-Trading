@echo off
chcp 65001 > nul
echo ============================================
echo    ProTrendEA v2 - Installation
echo    (Version plus active)
echo ============================================
echo.

set "SOURCE=C:\Users\Surface Laptop\Documents\Idea projects\Robot trading MT5"
set "MQL5=C:\Users\Surface Laptop\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"

echo Source: %SOURCE%
echo Destination: %MQL5%
echo.

echo Creation des dossiers...
if not exist "%MQL5%\Include\ProTrendEA" mkdir "%MQL5%\Include\ProTrendEA"
if not exist "%MQL5%\Include\ProTrendEA\Core" mkdir "%MQL5%\Include\ProTrendEA\Core"
if not exist "%MQL5%\Include\ProTrendEA\Signal" mkdir "%MQL5%\Include\ProTrendEA\Signal"
if not exist "%MQL5%\Include\ProTrendEA\Risk" mkdir "%MQL5%\Include\ProTrendEA\Risk"
if not exist "%MQL5%\Include\ProTrendEA\Trade" mkdir "%MQL5%\Include\ProTrendEA\Trade"
if not exist "%MQL5%\Include\ProTrendEA\MTF" mkdir "%MQL5%\Include\ProTrendEA\MTF"
if not exist "%MQL5%\Include\ProTrendEA\Utils" mkdir "%MQL5%\Include\ProTrendEA\Utils"
echo Dossiers OK
echo.

echo Copie Core...
copy /Y "%SOURCE%\Include\Core\Defines.mqh" "%MQL5%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE%\Include\Core\Structures.mqh" "%MQL5%\Include\ProTrendEA\Core\"

echo Copie Utils...
copy /Y "%SOURCE%\Include\Utils\Logger.mqh" "%MQL5%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE%\Include\Utils\Statistics.mqh" "%MQL5%\Include\ProTrendEA\Utils\"

echo Copie Risk...
copy /Y "%SOURCE%\Include\Risk\PositionSizer.mqh" "%MQL5%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\DrawdownControl.mqh" "%MQL5%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\RiskManager.mqh" "%MQL5%\Include\ProTrendEA\Risk\"

echo Copie Signal...
copy /Y "%SOURCE%\Include\Signal\TrendAnalyzer.mqh" "%MQL5%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\Confluence.mqh" "%MQL5%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\SignalEngine.mqh" "%MQL5%\Include\ProTrendEA\Signal\"

echo Copie MTF...
copy /Y "%SOURCE%\Include\MTF\MultiTimeframe.mqh" "%MQL5%\Include\ProTrendEA\MTF\"

echo Copie Trade...
copy /Y "%SOURCE%\Include\Trade\TradeFilter.mqh" "%MQL5%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE%\Include\Trade\TradeExecutor.mqh" "%MQL5%\Include\ProTrendEA\Trade\"

echo Copie EA principal...
copy /Y "%SOURCE%\Experts\ProTrendEA.mq5" "%MQL5%\Experts\"

echo.
echo ============================================
echo    Installation terminee!
echo ============================================
echo.
echo Modifications v2:
echo - EMAs plus rapides (9/21/50)
echo - Score minimum reduit a 50
echo - ADX threshold reduit a 20
echo - Filtres session/news desactives
echo - Detection tendance plus souple
echo - Zones RSI elargies
echo - MTF donne points meme si neutre
echo.
echo PROCHAINES ETAPES:
echo 1. Ouvrir MetaTrader 5
echo 2. Menu Affichage ^> Navigateur
echo 3. Dans Navigateur, clic droit sur ProTrendEA
echo 4. Cliquer "Modifier" (F4)
echo 5. Dans MetaEditor, cliquer "Compiler" (F7)
echo 6. Fermer MetaEditor
echo 7. Glisser ProTrendEA sur un graphique
echo.
pause
