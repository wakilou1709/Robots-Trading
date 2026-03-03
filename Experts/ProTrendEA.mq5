//+------------------------------------------------------------------+
//|                                                   ProTrendEA.mq5 |
//|                                    ProTrendEA - Trading Robot    |
//|                Robot de trading professionnel multi-paires       |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property link      ""
#property version   "1.00"
#property strict
#property description "Robot de trading professionnel basé sur le suivi de tendance"
#property description "avec système de confluence multi-indicateurs"

//+------------------------------------------------------------------+
//| Includes                                                          |
//+------------------------------------------------------------------+
#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>
#include <ProTrendEA/Utils/Logger.mqh>
#include <ProTrendEA/Utils/Statistics.mqh>
#include <ProTrendEA/Risk/RiskManager.mqh>
#include <Risk/ProfessionalRisk.mqh>
#include <ProTrendEA/Signal/SignalEngine.mqh>
#include <ProTrendEA/MTF/MultiTimeframe.mqh>
#include <ProTrendEA/Trade/TradeFilter.mqh>
#include <ProTrendEA/Trade/TradeExecutor.mqh>
#include <ProTrendEA/ML/MLBridge.mqh>
#include <ML/SmartMLBridge.mqh>

//+------------------------------------------------------------------+
//| Inputs - Stratégie                                                |
//+------------------------------------------------------------------+
input group "=== STRATÉGIE ==="
input int      InpEMA_Fast = 9;                // EMA rapide
input int      InpEMA_Medium = 21;             // EMA moyenne
input int      InpEMA_Slow = 50;               // EMA lente (tendance)
input int      InpADX_Period = 14;             // Période ADX
input int      InpADX_Threshold = 20;          // Seuil ADX minimum
input int      InpRSI_Period = 14;             // Période RSI
input int      InpATR_Period = 14;             // Période ATR
input int      InpMinConfluenceScore = 50;     // Score minimum pour entrer

//+------------------------------------------------------------------+
//| Inputs - Gestion du risque                                        |
//+------------------------------------------------------------------+
input group "=== RISQUE ==="
input double   InpRiskPercent = 1.0;           // % du capital par trade (pros: 0.5-1%)
input double   InpSL_ATR_Mult = 1.25;          // Multiplicateur SL (ATR) (backtest-optimized)
input double   InpTP_ATR_Mult = 2.0;           // Multiplicateur TP (ATR) (backtest-optimized)
input bool     InpUseTrailingStop = true;      // Activer trailing stop
input int      InpMaxOpenTrades = 2;           // Positions max simultanées (aligned with server)
input double   InpMaxDailyLoss = 3.0;          // Perte max journalière (%) (pros: 2-3%)
input double   InpMaxDrawdown = 10.0;          // Drawdown max (%) (pros: 10%)

input group "=== GESTION PRO (Méthodes des traders millionnaires) ==="
input int      InpMaxTradesPerDay = 3;         // Max trades/jour (anti-overtrading)
input int      InpMaxTradesPerWeek = 10;       // Max trades/semaine
input int      InpMinMinutesBetweenTrades = 60; // Minutes min entre trades (patience)
input int      InpMaxConsecutiveLosses = 3;   // Max pertes consécutives avant pause
input int      InpCooldownMinutes = 240;       // Minutes de pause après pertes max
input double   InpMinRRRatio = 2.0;            // Ratio Risk/Reward minimum (1:2)
input double   InpDailyProfitTarget = 2.0;    // Objectif profit journalier (%)
input bool     InpStopOnDailyTarget = true;   // Arrêter si objectif atteint
input bool     InpProSessionFilter = true;    // Trader sessions Londres/NY seulement

//+------------------------------------------------------------------+
//| Inputs - Multi-timeframe                                          |
//+------------------------------------------------------------------+
input group "=== MULTI-TIMEFRAME ==="
input ENUM_TIMEFRAMES InpTF_Entry = PERIOD_H1;    // TF d'entrée
input ENUM_TIMEFRAMES InpTF_Trend = PERIOD_H4;    // TF de tendance
input bool     InpUseLowerTF = false;             // Utiliser TF inférieur

//+------------------------------------------------------------------+
//| Inputs - Filtres                                                  |
//+------------------------------------------------------------------+
input group "=== FILTRES ==="
input bool     InpFilterBySession = false;        // Filtrer par session
input bool     InpFilterBySpread = true;          // Filtrer par spread
input int      InpMaxSpreadPoints = 50;           // Spread max (points)
input bool     InpAvoidHighNews = false;          // Éviter news majeures

//+------------------------------------------------------------------+
//| Inputs - Paires                                                   |
//+------------------------------------------------------------------+
input group "=== PAIRES ==="
input bool     InpTradeEURUSD = true;             // Trader EURUSD
input bool     InpTradeGBPUSD = true;             // Trader GBPUSD
input bool     InpTradeUSDJPY = true;             // Trader USDJPY
input bool     InpTradeUSDCHF = false;            // Trader USDCHF (no WF model trained)
input bool     InpTradeAUDUSD = true;             // Trader AUDUSD
input bool     InpTradeUSDCAD = true;             // Trader USDCAD
input bool     InpTradeNZDUSD = false;            // Trader NZDUSD (no WF model trained)

//+------------------------------------------------------------------+
//| Inputs - Intelligence Artificielle                                |
//+------------------------------------------------------------------+
input group "=== INTELLIGENCE ARTIFICIELLE ==="
input bool     InpEnableML = true;                // Activer IA/ML
input string   InpMLServerHost = "127.0.0.1";     // Serveur ML (IP)
input int      InpMLServerPort = 5555;            // Serveur ML (Port)
input int      InpMLScoreBoost = 15;              // Boost max score ML

input group "=== SMART AI (Expert Trading) ==="
input bool     InpEnableSmartAI = true;           // Activer Smart AI
input int      InpSmartAIPort = 5556;             // Port Smart AI Server
input bool     InpUseRegimeFilter = true;         // Filtrer par regime
input bool     InpUseNoTradeSignal = true;        // Respecter signal NoTrade
input int      InpMinQualityScore = 50;           // Score qualite minimum
input bool     InpAdjustSizeByRegime = true;      // Ajuster taille par regime

//+------------------------------------------------------------------+
//| Inputs - Logging                                                  |
//+------------------------------------------------------------------+
input group "=== LOGGING ==="
input bool     InpEnableLogging = true;           // Activer logs
input bool     InpExportCSV = true;               // Exporter en CSV
input bool     InpSendAlerts = false;             // Envoyer alertes

//+------------------------------------------------------------------+
//| Variables globales                                                |
//+------------------------------------------------------------------+
CLogger           g_logger;                       // Logger
CStatistics       g_stats;                        // Statistiques
CRiskManager      g_risk;                         // Gestionnaire de risque
CProfessionalRisk g_pro_risk;                     // Gestion PRO (méthodes millionnaires)
CTradeFilter      g_filter;                       // Filtres
CTradeExecutor    g_executor;                     // Exécuteur de trades
CMLBridge         g_ml_bridge;                    // Pont vers IA Python
CSmartMLBridge    g_smart_bridge;                 // Pont vers Smart AI

//--- Moteurs de signaux par paire
CSignalEngine*    g_signals[];                    // Tableau de moteurs de signaux
CMultiTimeframe*  g_mtf[];                        // Tableau MTF
SymbolConfig      g_symbols[];                    // Configuration des symboles

int               g_symbol_count = 0;             // Nombre de symboles actifs
bool              g_initialized = false;          // État d'initialisation
string            g_last_ml_prediction[];         // Dernière prédiction ML par symbole

//+------------------------------------------------------------------+
//| Expert initialization function                                    |
//+------------------------------------------------------------------+
int OnInit()
{
   Print("=================================================================");
   Print(EA_NAME, " v", EA_VERSION, " - Initialisation");
   Print("=================================================================");

   //--- Initialise le logger
   if(InpEnableLogging)
   {
      if(!g_logger.Init(LOG_FILENAME, true, true))
         Print("Avertissement: Impossible d'initialiser le logger");
   }

   //--- Initialise les statistiques
   if(InpExportCSV)
   {
      if(!g_stats.Init(true, TRADES_FILENAME))
         g_logger.Warning("Impossible d'initialiser l'export CSV");
   }

   //--- Initialise le gestionnaire de risque
   g_risk.Init(InpRiskPercent, InpMaxOpenTrades, InpMaxDailyLoss, InpMaxDrawdown);

   //--- Initialise la gestion PRO (méthodes des traders millionnaires)
   g_pro_risk.Init(InpRiskPercent, InpMaxTradesPerDay, InpMaxTradesPerWeek,
                   InpMinRRRatio, InpMaxConsecutiveLosses, InpProSessionFilter);
   g_pro_risk.SetMinMinutesBetweenTrades(InpMinMinutesBetweenTrades);
   g_pro_risk.SetCooldownMinutes(InpCooldownMinutes);
   g_pro_risk.SetDailyProfitTarget(InpDailyProfitTarget);
   g_pro_risk.SetStopOnDailyTarget(InpStopOnDailyTarget);
   g_logger.Info("Gestion PRO initialisée: " + g_pro_risk.GetProStatusReport());

   //--- Initialise les filtres
   g_filter.Init(InpFilterBySession, InpFilterBySpread, InpMaxSpreadPoints, InpAvoidHighNews);

   //--- Initialise le pont ML
   if(InpEnableML)
   {
      if(g_ml_bridge.Init(InpMLServerHost, InpMLServerPort, true))
      {
         g_logger.Info("Pont ML initialisé: " + InpMLServerHost + ":" + IntegerToString(InpMLServerPort));
         if(g_ml_bridge.Ping())
            g_logger.Info("Serveur ML: Connecté");
         else
            g_logger.Warning("Serveur ML: Non disponible (le robot fonctionnera sans IA)");
      }
      else
      {
         g_logger.Warning("Impossible d'initialiser le pont ML");
      }
   }
   else
   {
      g_ml_bridge.SetEnabled(false);
      g_logger.Info("IA/ML désactivé");
   }

   //--- Initialise le pont Smart AI
   if(InpEnableSmartAI)
   {
      if(g_smart_bridge.Init(InpMLServerHost, InpSmartAIPort, true))
      {
         g_logger.Info("Smart AI initialisé: " + InpMLServerHost + ":" + IntegerToString(InpSmartAIPort));
         if(g_smart_bridge.Ping())
            g_logger.Info("Smart AI Server: Connecté (Regime + Quality + NoTrade)");
         else
            g_logger.Warning("Smart AI Server: Non disponible (utilise ML standard)");
      }
      else
      {
         g_logger.Warning("Impossible d'initialiser Smart AI");
      }
   }
   else
   {
      g_smart_bridge.SetEnabled(false);
      g_logger.Info("Smart AI désactivé");
   }

   //--- Compte les symboles actifs
   bool enabled_pairs[PAIR_COUNT];
   enabled_pairs[PAIR_EURUSD] = InpTradeEURUSD;
   enabled_pairs[PAIR_GBPUSD] = InpTradeGBPUSD;
   enabled_pairs[PAIR_USDJPY] = InpTradeUSDJPY;
   enabled_pairs[PAIR_USDCHF] = InpTradeUSDCHF;
   enabled_pairs[PAIR_AUDUSD] = InpTradeAUDUSD;
   enabled_pairs[PAIR_USDCAD] = InpTradeUSDCAD;
   enabled_pairs[PAIR_NZDUSD] = InpTradeNZDUSD;

   g_symbol_count = 0;
   for(int i = 0; i < PAIR_COUNT; i++)
   {
      if(enabled_pairs[i])
         g_symbol_count++;
   }

   if(g_symbol_count == 0)
   {
      g_logger.Error("Aucune paire activée!");
      return INIT_FAILED;
   }

   //--- Redimensionne les tableaux
   ArrayResize(g_signals, g_symbol_count);
   ArrayResize(g_mtf, g_symbol_count);
   ArrayResize(g_symbols, g_symbol_count);
   ArrayResize(g_last_ml_prediction, g_symbol_count);
   for(int j = 0; j < g_symbol_count; j++)
      g_last_ml_prediction[j] = "";

   //--- Initialise chaque symbole
   int idx = 0;
   for(int i = 0; i < PAIR_COUNT; i++)
   {
      if(!enabled_pairs[i])
         continue;

      string symbol = SYMBOL_NAMES[i];

      //--- Vérifie que le symbole existe
      if(!SymbolSelect(symbol, true))
      {
         // Essaie avec le suffixe du broker
         string broker_symbol = symbol + StringSubstr(Symbol(), 6);
         if(!SymbolSelect(broker_symbol, true))
         {
            g_logger.Warning("Symbole non trouvé: " + symbol);
            continue;
         }
         symbol = broker_symbol;
      }

      //--- Configure le symbole
      g_symbols[idx].Reset();
      if(!g_symbols[idx].LoadSymbolInfo(symbol, EA_MAGIC_BASE, idx))
      {
         g_logger.Warning("Impossible de charger les infos de " + symbol);
         continue;
      }

      //--- Crée le module MTF
      g_mtf[idx] = new CMultiTimeframe();
      if(!g_mtf[idx].Init(symbol, InpTF_Entry, InpTF_Trend, InpUseLowerTF,
                          InpEMA_Fast, InpEMA_Medium, InpEMA_Slow,
                          InpADX_Period, InpADX_Threshold))
      {
         g_logger.Warning("Erreur init MTF pour " + symbol);
         delete g_mtf[idx];
         g_mtf[idx] = NULL;
      }

      //--- Crée le moteur de signaux
      g_signals[idx] = new CSignalEngine();
      if(!g_signals[idx].Init(symbol, InpTF_Entry,
                              InpEMA_Fast, InpEMA_Medium, InpEMA_Slow,
                              InpADX_Period, InpRSI_Period, InpATR_Period,
                              InpADX_Threshold, InpMinConfluenceScore,
                              InpSL_ATR_Mult, InpTP_ATR_Mult))
      {
         g_logger.Error("Erreur init SignalEngine pour " + symbol);
         delete g_signals[idx];
         g_signals[idx] = NULL;
         continue;
      }

      //--- Lie le MTF au moteur de signaux
      if(g_mtf[idx] != NULL)
         g_signals[idx].SetMTFModule(g_mtf[idx]);

      //--- Initialise l'exécuteur pour ce symbole
      g_executor.Init(g_symbols[idx].magic_number, 10, InpUseTrailingStop);
      g_executor.SetTrailingConfig(TRAIL_PHASE1_ATR_MULT, TRAIL_PHASE2_ATR_MULT);

      g_logger.Info("Symbole initialisé: " + symbol + " (Magic: " +
                    IntegerToString(g_symbols[idx].magic_number) + ")");
      idx++;
   }

   //--- Met à jour le nombre de symboles réellement initialisés
   g_symbol_count = idx;

   if(g_symbol_count == 0)
   {
      g_logger.Error("Aucun symbole n'a pu être initialisé!");
      return INIT_FAILED;
   }

   g_initialized = true;

   g_logger.Info(StringFormat("Initialisation terminée: %d symboles actifs", g_symbol_count));
   g_logger.Separator();

   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                  |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   g_logger.Info("Désinitialisation...");

   //--- Exporte les statistiques finales
   if(InpExportCSV)
   {
      g_stats.ExportStats();
      g_logger.LogStats(g_stats.GetStats());
   }

   //--- Libère la mémoire
   for(int i = 0; i < ArraySize(g_signals); i++)
   {
      if(g_signals[i] != NULL)
      {
         delete g_signals[i];
         g_signals[i] = NULL;
      }
      if(g_mtf[i] != NULL)
      {
         delete g_mtf[i];
         g_mtf[i] = NULL;
      }
   }

   ArrayFree(g_signals);
   ArrayFree(g_mtf);
   ArrayFree(g_symbols);
   ArrayFree(g_last_ml_prediction);

   //--- Déconnecte le pont ML
   g_ml_bridge.Disconnect();
   g_smart_bridge.Disconnect();

   g_logger.Info("Désinitialisation terminée");
   g_initialized = false;
}

//+------------------------------------------------------------------+
//| Expert tick function                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   if(!g_initialized)
      return;

   //--- Vérifie si le trading est autorisé
   if(!g_risk.IsTradingAllowed())
   {
      // Log occasionnel du status
      static datetime last_risk_log = 0;
      if(TimeCurrent() - last_risk_log > 300) // Toutes les 5 minutes
      {
         g_logger.Warning("Trading stoppé: " + g_risk.GetStatusReport());
         last_risk_log = TimeCurrent();
      }
      return;
   }

   //--- Traite chaque symbole
   for(int i = 0; i < g_symbol_count; i++)
   {
      if(g_signals[i] == NULL)
         continue;

      ProcessSymbol(i);
   }

   //--- Met à jour les statistiques de drawdown
   AccountState account;
   account.Update();
   g_stats.UpdateDrawdown(account.equity, account.peak_equity);
}

//+------------------------------------------------------------------+
//| Traite un symbole                                                 |
//+------------------------------------------------------------------+
void ProcessSymbol(int symbol_idx)
{
   CSignalEngine* signal_engine = g_signals[symbol_idx];
   string symbol = g_symbols[symbol_idx].name;
   ulong magic = g_symbols[symbol_idx].magic_number;

   //--- Met à jour l'exécuteur avec le bon magic number
   g_executor.Init(magic, 10, InpUseTrailingStop);

   //--- Gère les positions existantes
   ManageExistingPositions(symbol, magic, signal_engine);

   //--- Vérifie si c'est une nouvelle barre
   if(!signal_engine.IsNewBar())
      return;

   //--- Vérifie les filtres
   g_filter.SetSymbol(symbol);
   double current_atr = signal_engine.GetCurrentATR();

   if(!g_filter.CanTrade(symbol, current_atr))
   {
      // Log la raison du blocage (debug uniquement)
      // g_logger.Debug(symbol + ": " + g_filter.GetBlockReason(symbol, current_atr));
      return;
   }

   //--- Vérifie si on peut ouvrir un nouveau trade (gestion classique)
   if(!g_risk.CanOpenNewTrade(symbol, magic))
      return;

   //--- Vérifie les règles PRO (méthodes des traders millionnaires)
   string pro_reason;
   if(!g_pro_risk.CanTrade(pro_reason))
   {
      // Log occasionnel (pas à chaque tick)
      static datetime last_pro_log = 0;
      if(TimeCurrent() - last_pro_log > 300) // Toutes les 5 minutes
      {
         g_logger.Info("PRO RISK: " + pro_reason);
         last_pro_log = TimeCurrent();
      }
      return;
   }

   //--- Génère un signal
   TradeSignal signal;
   if(!signal_engine.GenerateSignal(signal))
      return;

   //--- Obtient la prédiction Smart AI (si activé)
   int ml_score_adjustment = 0;
   double lot_size_multiplier = 1.0;
   bool smart_no_trade = false;

   if(InpEnableSmartAI && g_smart_bridge.IsEnabled())
   {
      IndicatorData ind_data;
      if(signal_engine.GetCurrentData(ind_data))
      {
         double spread = (double)SymbolInfoInteger(symbol, SYMBOL_SPREAD);
         SmartPrediction smart_pred;

         if(g_smart_bridge.GetSmartPrediction(symbol, ind_data, spread, smart_pred))
         {
            if(smart_pred.is_valid)
            {
               // Vérifie le signal No-Trade
               if(InpUseNoTradeSignal && smart_pred.no_trade)
               {
                  smart_no_trade = true;
                  g_logger.Debug(StringFormat("%s: Smart AI dit NO_TRADE: %s",
                     symbol, smart_pred.no_trade_reason));
               }

               // Vérifie le régime de marché
               if(InpUseRegimeFilter && smart_pred.market_regime == REGIME_CHOPPY)
               {
                  smart_no_trade = true;
                  g_logger.Debug(StringFormat("%s: Régime CHOPPY détecté - évite le trade", symbol));
               }

               // Vérifie le score de qualité
               if(smart_pred.trade_quality < InpMinQualityScore)
               {
                  g_logger.Debug(StringFormat("%s: Qualité insuffisante: %d < %d",
                     symbol, smart_pred.trade_quality, InpMinQualityScore));
                  return;
               }

               // Applique l'ajustement de score suggéré
               ml_score_adjustment = smart_pred.suggested_score_adj;

               // Ajuste la taille selon le régime
               if(InpAdjustSizeByRegime)
               {
                  lot_size_multiplier = smart_pred.GetSizeMultiplier();
               }

               // Log la prédiction complète
               g_logger.Debug(StringFormat("%s: Smart AI - Dir: %s (%.1f%%) | Regime: %s | Quality: %d | Risk: %s | Adj: %d",
                  symbol,
                  smart_pred.direction, smart_pred.direction_confidence * 100,
                  smart_pred.regime_name, smart_pred.trade_quality,
                  smart_pred.risk_level_name, ml_score_adjustment));

               // Stocke la prédiction
               g_last_ml_prediction[symbol_idx] = smart_pred.direction;
            }
         }
      }
   }
   else if(InpEnableML && g_ml_bridge.IsEnabled())
   {
      // Fallback: utilise le ML standard si Smart AI non disponible
      IndicatorData ind_data;
      if(signal_engine.GetCurrentData(ind_data))
      {
         MLPrediction ml_pred;
         if(g_ml_bridge.GetPrediction(symbol, ind_data, ml_pred))
         {
            if(ml_pred.is_valid)
            {
               // Vérifie si la prédiction ML est alignée avec le signal
               bool ml_aligned = false;
               if(signal.direction == SIGNAL_BUY && ml_pred.prediction == "BUY")
                  ml_aligned = true;
               else if(signal.direction == SIGNAL_SELL && ml_pred.prediction == "SELL")
                  ml_aligned = true;

               if(ml_aligned)
               {
                  ml_score_adjustment = (int)(ml_pred.confidence * InpMLScoreBoost);
                  g_logger.Debug(StringFormat("%s: ML confirme %s (confiance: %.1f%%, boost: +%d)",
                     symbol, ml_pred.prediction, ml_pred.confidence * 100, ml_score_adjustment));
               }
               else if(ml_pred.prediction == "HOLD" || ml_pred.confidence > 0.7)
               {
                  ml_score_adjustment = -InpMLScoreBoost / 2;
                  g_logger.Debug(StringFormat("%s: ML suggère prudence (%s, confiance: %.1f%%)",
                     symbol, ml_pred.prediction, ml_pred.confidence * 100));
               }

               g_last_ml_prediction[symbol_idx] = ml_pred.prediction;
            }
         }
      }
   }

   // Si Smart AI dit de ne pas trader, on respecte
   if(smart_no_trade)
   {
      return;
   }

   // Applique l'ajustement au score
   signal.confluence_score += ml_score_adjustment;
   signal.confluence_score = MathMax(0, MathMin(100, signal.confluence_score));

   //--- Vérifie si le score ajusté est suffisant
   if(signal.confluence_score < InpMinConfluenceScore)
   {
      g_logger.Debug(StringFormat("%s: Score insuffisant après ML: %d < %d",
         symbol, signal.confluence_score, InpMinConfluenceScore));
      return;
   }

   //--- Vérifie le ratio Risk/Reward minimum (RÈGLE PRO)
   string rr_reason;
   if(!g_pro_risk.CheckRiskReward(signal.entry_price, signal.stop_loss,
                                   signal.take_profit, rr_reason))
   {
      g_logger.Debug(symbol + ": " + rr_reason);
      return;
   }

   //--- Vérifie la corrélation avec les positions existantes
   if(!g_risk.CheckCorrelation(symbol, signal.direction))
   {
      g_logger.Debug(symbol + ": Signal rejeté - corrélation");
      return;
   }

   //--- Calcule la taille de lot
   double lot_size = g_risk.CalculateLotSize(symbol, signal.entry_price, signal.stop_loss);

   // Applique le multiplicateur de taille basé sur le régime (Smart AI)
   if(InpAdjustSizeByRegime && lot_size_multiplier < 1.0)
   {
      lot_size = NormalizeDouble(lot_size * lot_size_multiplier, 2);
      g_logger.Debug(StringFormat("%s: Taille ajustée par régime: x%.1f", symbol, lot_size_multiplier));
   }

   signal.lot_size = lot_size;

   //--- Log le signal
   g_logger.LogSignal(signal);

   //--- Exécute le trade
   PositionInfo pos_info;
   if(g_executor.OpenPosition(signal, lot_size, pos_info))
   {
      g_logger.LogPositionOpen(pos_info);

      //--- Notifie la gestion PRO qu'un trade a été ouvert
      g_pro_risk.OnTradeOpened();
      g_logger.Info("PRO STATUS: " + g_pro_risk.GetProStatusReport());

      if(InpSendAlerts)
      {
         string msg = StringFormat("%s: %s %s @ %.5f | SL: %.5f | TP: %.5f | Score: %d",
            EA_NAME,
            (signal.direction == SIGNAL_BUY) ? "BUY" : "SELL",
            symbol, signal.entry_price, signal.stop_loss, signal.take_profit,
            signal.confluence_score);

         Alert(msg);
      }
   }
   else
   {
      g_logger.Error("Échec ouverture position sur " + symbol);
   }
}

//+------------------------------------------------------------------+
//| Gère les positions existantes                                     |
//+------------------------------------------------------------------+
void ManageExistingPositions(string symbol, ulong magic, CSignalEngine* signal_engine)
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket))
         continue;

      if(PositionGetString(POSITION_SYMBOL) != symbol)
         continue;

      if(PositionGetInteger(POSITION_MAGIC) != magic)
         continue;

      //--- Récupère les infos de la position
      PositionInfo pos;
      if(!g_executor.GetPositionInfo(ticket, pos))
         continue;

      //--- Calcule l'ATR actuel pour le trailing
      double current_atr = signal_engine.GetCurrentATR();

      //--- Gère le trailing stop
      if(InpUseTrailingStop && current_atr > 0)
      {
         g_executor.ManageTrailingStop(pos, current_atr);
      }

      //--- Vérifie les signaux de sortie
      ENUM_EXIT_REASON exit_reason = signal_engine.CheckExitSignal(pos.type);

      if(exit_reason == EXIT_DIVERGENCE)
      {
         // Fermeture partielle sur divergence
         if(g_executor.ClosePartial(ticket, 0.5))
         {
            g_logger.Info("Fermeture partielle (50%) sur divergence: " + symbol);
         }
      }
      else if(exit_reason == EXIT_SIGNAL)
      {
         // Signal de sortie complet
         if(g_executor.ClosePosition(ticket, exit_reason))
         {
            RecordClosedTrade(pos, exit_reason);
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Enregistre un trade fermé                                         |
//+------------------------------------------------------------------+
void RecordClosedTrade(const PositionInfo &pos, ENUM_EXIT_REASON reason)
{
   TradeRecord record;
   record.Reset();

   record.ticket = pos.ticket;
   record.symbol = pos.symbol;
   record.type = pos.type;
   record.volume = pos.volume;
   record.open_price = pos.open_price;
   record.close_price = pos.current_price;
   record.stop_loss = pos.stop_loss;
   record.take_profit = pos.take_profit;
   record.open_time = pos.open_time;
   record.close_time = TimeCurrent();
   record.profit = pos.profit;
   record.exit_reason = reason;

   g_stats.RecordTrade(record);
   g_logger.LogPositionClose(record);

   //--- Notifie la gestion PRO du résultat
   g_pro_risk.OnTradeClosed(pos.profit);
   g_logger.Info("PRO STATUS après trade: " + g_pro_risk.GetProStatusReport());
}

//+------------------------------------------------------------------+
//| Événement OnTrade - Détecte les fermetures de position           |
//+------------------------------------------------------------------+
void OnTrade()
{
   if(!g_initialized)
      return;

   // Vérifie les positions fermées dans l'historique récent
   static datetime last_check = 0;
   datetime now = TimeCurrent();

   if(now - last_check < 1) // Évite les appels trop fréquents
      return;

   last_check = now;

   // Sélectionne l'historique des dernières 24h
   if(!HistorySelect(now - 86400, now))
      return;

   // Parcourt les deals récents
   int deals_total = HistoryDealsTotal();
   static ulong last_deal = 0;

   for(int i = deals_total - 1; i >= 0; i--)
   {
      ulong deal_ticket = HistoryDealGetTicket(i);
      if(deal_ticket <= last_deal)
         break;

      // Vérifie si c'est une fermeture de notre EA
      ENUM_DEAL_ENTRY entry = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(deal_ticket, DEAL_ENTRY);
      if(entry != DEAL_ENTRY_OUT)
         continue;

      ulong magic = HistoryDealGetInteger(deal_ticket, DEAL_MAGIC);

      // Vérifie si c'est un de nos magic numbers
      bool is_our_trade = false;
      for(int j = 0; j < g_symbol_count; j++)
      {
         if(magic == g_symbols[j].magic_number)
         {
            is_our_trade = true;
            break;
         }
      }

      if(!is_our_trade)
         continue;

      // Enregistre le trade
      TradeRecord record;
      record.Reset();

      record.ticket = HistoryDealGetInteger(deal_ticket, DEAL_POSITION_ID);
      record.symbol = HistoryDealGetString(deal_ticket, DEAL_SYMBOL);
      record.type = (ENUM_POSITION_TYPE)HistoryDealGetInteger(deal_ticket, DEAL_TYPE);
      record.volume = HistoryDealGetDouble(deal_ticket, DEAL_VOLUME);
      record.close_price = HistoryDealGetDouble(deal_ticket, DEAL_PRICE);
      record.profit = HistoryDealGetDouble(deal_ticket, DEAL_PROFIT);
      record.commission = HistoryDealGetDouble(deal_ticket, DEAL_COMMISSION);
      record.swap = HistoryDealGetDouble(deal_ticket, DEAL_SWAP);
      record.close_time = (datetime)HistoryDealGetInteger(deal_ticket, DEAL_TIME);
      record.comment = HistoryDealGetString(deal_ticket, DEAL_COMMENT);

      // Détermine la raison de sortie
      ENUM_DEAL_REASON deal_reason = (ENUM_DEAL_REASON)HistoryDealGetInteger(deal_ticket, DEAL_REASON);
      if(deal_reason == DEAL_REASON_SL)
         record.exit_reason = EXIT_SL;
      else if(deal_reason == DEAL_REASON_TP)
         record.exit_reason = EXIT_TP;
      else
         record.exit_reason = EXIT_MANUAL;

      g_stats.RecordTrade(record);
      g_logger.LogPositionClose(record);

      if(deal_ticket > last_deal)
         last_deal = deal_ticket;
   }
}

//+------------------------------------------------------------------+
//| Timer event (optionnel)                                           |
//+------------------------------------------------------------------+
void OnTimer()
{
   // Peut être utilisé pour des tâches périodiques
}

//+------------------------------------------------------------------+
//| Tester event                                                      |
//+------------------------------------------------------------------+
double OnTester()
{
   // Retourne le critère d'optimisation personnalisé
   TradeStats stats = g_stats.GetStats();

   // Critère: Profit Factor * Sqrt(Nombre de trades) / (1 + Max Drawdown)
   double criterion = 0;

   if(stats.total_trades > 0 && stats.max_drawdown < 100)
   {
      criterion = stats.profit_factor * MathSqrt(stats.total_trades) /
                  (1 + stats.max_drawdown / 100);
   }

   return criterion;
}

//+------------------------------------------------------------------+
