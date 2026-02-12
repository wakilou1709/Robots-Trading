@echo off
chcp 65001 > nul
echo ============================================
echo    ProTrendEA + IA - Installation Complete
echo ============================================
echo.

set "SOURCE=C:\Users\Surface Laptop\Documents\Idea projects\Robot trading MT5"
set "MQL5=C:\Users\Surface Laptop\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"

echo Source: %SOURCE%
echo Destination: %MQL5%
echo.

echo [1/5] Creation des dossiers...
if not exist "%MQL5%\Include\ProTrendEA" mkdir "%MQL5%\Include\ProTrendEA"
if not exist "%MQL5%\Include\ProTrendEA\Core" mkdir "%MQL5%\Include\ProTrendEA\Core"
if not exist "%MQL5%\Include\ProTrendEA\Signal" mkdir "%MQL5%\Include\ProTrendEA\Signal"
if not exist "%MQL5%\Include\ProTrendEA\Risk" mkdir "%MQL5%\Include\ProTrendEA\Risk"
if not exist "%MQL5%\Include\ProTrendEA\Trade" mkdir "%MQL5%\Include\ProTrendEA\Trade"
if not exist "%MQL5%\Include\ProTrendEA\MTF" mkdir "%MQL5%\Include\ProTrendEA\MTF"
if not exist "%MQL5%\Include\ProTrendEA\Utils" mkdir "%MQL5%\Include\ProTrendEA\Utils"
if not exist "%MQL5%\Include\ProTrendEA\ML" mkdir "%MQL5%\Include\ProTrendEA\ML"
echo OK

echo [2/5] Copie des modules Core...
copy /Y "%SOURCE%\Include\Core\Defines.mqh" "%MQL5%\Include\ProTrendEA\Core\"
copy /Y "%SOURCE%\Include\Core\Structures.mqh" "%MQL5%\Include\ProTrendEA\Core\"

echo [3/5] Copie des modules...
copy /Y "%SOURCE%\Include\Utils\Logger.mqh" "%MQL5%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE%\Include\Utils\Statistics.mqh" "%MQL5%\Include\ProTrendEA\Utils\"
copy /Y "%SOURCE%\Include\Risk\PositionSizer.mqh" "%MQL5%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\DrawdownControl.mqh" "%MQL5%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Risk\RiskManager.mqh" "%MQL5%\Include\ProTrendEA\Risk\"
copy /Y "%SOURCE%\Include\Signal\TrendAnalyzer.mqh" "%MQL5%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\Confluence.mqh" "%MQL5%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\Signal\SignalEngine.mqh" "%MQL5%\Include\ProTrendEA\Signal\"
copy /Y "%SOURCE%\Include\MTF\MultiTimeframe.mqh" "%MQL5%\Include\ProTrendEA\MTF\"
copy /Y "%SOURCE%\Include\Trade\TradeFilter.mqh" "%MQL5%\Include\ProTrendEA\Trade\"
copy /Y "%SOURCE%\Include\Trade\TradeExecutor.mqh" "%MQL5%\Include\ProTrendEA\Trade\"

echo [4/5] Copie du module ML...
copy /Y "%SOURCE%\Include\ML\MLBridge.mqh" "%MQL5%\Include\ProTrendEA\ML\"

echo [5/5] Copie de l'EA principal...
copy /Y "%SOURCE%\Experts\ProTrendEA.mq5" "%MQL5%\Experts\"

echo.
echo ============================================
echo    Installation MQL5 terminee!
echo ============================================
echo.
echo PROCHAINES ETAPES:
echo.
echo 1. INSTALLER LES DEPENDANCES PYTHON:
echo    cd "%SOURCE%\ML"
echo    pip install -r requirements.txt
echo.
echo 2. ENTRAINER LES MODELES (optionnel):
echo    python train_models.py
echo.
echo 3. DEMARRER LE SERVEUR ML:
echo    python run_server.py
echo.
echo 4. COMPILER LE ROBOT DANS MT5:
echo    - Ouvrir MetaTrader 5
echo    - Menu Affichage ^> Navigateur
echo    - Clic droit sur ProTrendEA ^> Modifier
echo    - Cliquer Compiler (F7)
echo.
echo 5. ACTIVER LE ROBOT:
echo    - Glisser ProTrendEA sur un graphique
echo    - S'assurer que "IA/ML" est active dans les parametres
echo.
pause
