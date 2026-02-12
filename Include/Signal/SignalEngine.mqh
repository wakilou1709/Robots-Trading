//+------------------------------------------------------------------+
//|                                                 SignalEngine.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                         Moteur de signaux        |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __SIGNALENGINE_MQH__
#define __SIGNALENGINE_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>
#include <ProTrendEA/Signal/TrendAnalyzer.mqh>
#include <ProTrendEA/Signal/Confluence.mqh>
#include <ProTrendEA/MTF/MultiTimeframe.mqh>

//+------------------------------------------------------------------+
//| Classe CSignalEngine - Génération des signaux de trading         |
//+------------------------------------------------------------------+
class CSignalEngine
{
private:
   CTrendAnalyzer      m_analyzer;           // Analyseur de tendance
   CConfluence         m_confluence;         // Calculateur de confluence
   CMultiTimeframe*    m_mtf;                // Pointeur vers analyse MTF

   //--- Configuration
   string              m_symbol;             // Symbole
   ENUM_TIMEFRAMES     m_timeframe;          // Timeframe principal
   int                 m_adx_threshold;      // Seuil ADX
   int                 m_min_score;          // Score minimum
   double              m_sl_atr_mult;        // Multiplicateur SL
   double              m_tp_atr_mult;        // Multiplicateur TP

   //--- État
   datetime            m_last_signal_time;   // Heure du dernier signal
   int                 m_last_signal_bar;    // Barre du dernier signal

public:
   //--- Constructeur
   CSignalEngine()
   {
      m_mtf = NULL;
      m_symbol = "";
      m_timeframe = PERIOD_H1;
      m_adx_threshold = 25;
      m_min_score = 70;
      m_sl_atr_mult = 1.5;
      m_tp_atr_mult = 3.0;
      m_last_signal_time = 0;
      m_last_signal_bar = -1;
   }

   //--- Destructeur
   ~CSignalEngine()
   {
   }

   //--- Initialisation
   bool Init(string symbol, ENUM_TIMEFRAMES timeframe,
             int ema_fast, int ema_medium, int ema_slow,
             int adx_period, int rsi_period, int atr_period,
             int adx_threshold, int min_score,
             double sl_mult, double tp_mult)
   {
      m_symbol = symbol;
      m_timeframe = timeframe;
      m_adx_threshold = adx_threshold;
      m_min_score = min_score;
      m_sl_atr_mult = sl_mult;
      m_tp_atr_mult = tp_mult;

      // Initialise l'analyseur de tendance
      if(!m_analyzer.Init(symbol, timeframe, ema_fast, ema_medium, ema_slow,
                          adx_period, rsi_period, atr_period))
         return false;

      // Initialise le système de confluence
      m_confluence.Init(adx_threshold, min_score);

      return true;
   }

   //--- Définit le module MTF externe
   void SetMTFModule(CMultiTimeframe* mtf)
   {
      m_mtf = mtf;
   }

   //--- Vérifie si une nouvelle barre s'est formée
   bool IsNewBar()
   {
      static datetime last_bar_time = 0;
      datetime current_bar_time = iTime(m_symbol, m_timeframe, 0);

      if(current_bar_time != last_bar_time)
      {
         last_bar_time = current_bar_time;
         return true;
      }
      return false;
   }

   //--- Génère un signal de trading
   bool GenerateSignal(TradeSignal &signal)
   {
      signal.Reset();
      signal.symbol = m_symbol;
      signal.timeframe = m_timeframe;
      signal.signal_time = TimeCurrent();

      // Obtient les données des indicateurs (barre 1 = dernière barre fermée)
      IndicatorData data;
      if(!m_analyzer.GetIndicatorData(data, 1))
      {
         Print("SignalEngine: Impossible d'obtenir les données pour ", m_symbol);
         return false;
      }

      // Analyse la tendance principale
      ENUM_TREND_STATE trend = m_analyzer.AnalyzeTrend(data, m_adx_threshold);

      // Analyse la structure de marché
      ENUM_SIGNAL_DIRECTION market_structure = m_analyzer.AnalyzeMarketStructure(50);

      // Obtient la tendance du timeframe supérieur
      ENUM_TREND_STATE higher_tf_trend = TREND_NONE;
      if(m_mtf != NULL)
         higher_tf_trend = m_mtf.GetHigherTFTrend();

      // Détermine la direction potentielle basée sur la tendance
      ENUM_SIGNAL_DIRECTION potential_direction = SIGNAL_NONE;

      if(IS_UPTREND(trend))
         potential_direction = SIGNAL_BUY;
      else if(IS_DOWNTREND(trend))
         potential_direction = SIGNAL_SELL;
      else
         return false; // Pas de tendance claire

      // Vérifie la cohérence avec le MTF
      if(m_mtf != NULL)
      {
         if(!m_mtf.IsTrendAligned(potential_direction))
         {
            // Tendance non alignée avec TF supérieur
            // On peut continuer mais le score MTF sera bas
         }
      }

      // Calcule le score de confluence
      int score = m_confluence.CalculateTotalScore(data, potential_direction,
                                                    higher_tf_trend, market_structure, signal);

      // Vérifie si le score est suffisant
      if(!m_confluence.IsScoreValid(score))
         return false;

      // Remplit les détails du signal
      signal.direction = potential_direction;
      signal.strength = m_confluence.GetSignalStrength(score);
      signal.entry_price = SymbolInfoDouble(m_symbol, SYMBOL_ASK);
      if(potential_direction == SIGNAL_SELL)
         signal.entry_price = SymbolInfoDouble(m_symbol, SYMBOL_BID);

      // Calcule SL et TP basés sur ATR
      int digits = (int)SymbolInfoInteger(m_symbol, SYMBOL_DIGITS);
      double sl_distance = data.atr_value * m_sl_atr_mult;
      double tp_distance = data.atr_value * m_tp_atr_mult;

      if(potential_direction == SIGNAL_BUY)
      {
         signal.stop_loss = NormalizeDouble(signal.entry_price - sl_distance, digits);
         signal.take_profit = NormalizeDouble(signal.entry_price + tp_distance, digits);
      }
      else
      {
         signal.stop_loss = NormalizeDouble(signal.entry_price + sl_distance, digits);
         signal.take_profit = NormalizeDouble(signal.entry_price - tp_distance, digits);
      }

      // Enregistre le moment du signal
      m_last_signal_time = TimeCurrent();
      m_last_signal_bar = iBars(m_symbol, m_timeframe);

      return true;
   }

   //--- Vérifie si un signal de sortie est présent
   ENUM_EXIT_REASON CheckExitSignal(ENUM_POSITION_TYPE position_type)
   {
      IndicatorData data;
      if(!m_analyzer.GetIndicatorData(data, 1))
         return EXIT_NONE;

      // Vérifie les divergences RSI
      if(m_analyzer.DetectRSIDivergence(20))
         return EXIT_DIVERGENCE;

      // Vérifie le RSI extrême
      if(position_type == POSITION_TYPE_BUY && data.rsi_value > 80)
         return EXIT_SIGNAL; // RSI en surachat

      if(position_type == POSITION_TYPE_SELL && data.rsi_value < 20)
         return EXIT_SIGNAL; // RSI en survente

      // Vérifie le croisement MACD inverse
      if(position_type == POSITION_TYPE_BUY)
      {
         if(data.macd_histogram < 0 && data.macd_hist_prev > 0)
            return EXIT_SIGNAL; // Croisement baissier
      }
      else
      {
         if(data.macd_histogram > 0 && data.macd_hist_prev < 0)
            return EXIT_SIGNAL; // Croisement haussier
      }

      return EXIT_NONE;
   }

   //--- Obtient l'ATR actuel
   double GetCurrentATR()
   {
      IndicatorData data;
      if(m_analyzer.GetIndicatorData(data, 1))
         return data.atr_value;
      return 0;
   }

   //--- Obtient les données actuelles des indicateurs
   bool GetCurrentData(IndicatorData &data)
   {
      return m_analyzer.GetIndicatorData(data, 1);
   }

   //--- Accesseurs
   string GetSymbol() const { return m_symbol; }
   ENUM_TIMEFRAMES GetTimeframe() const { return m_timeframe; }
   datetime GetLastSignalTime() const { return m_last_signal_time; }

   //--- Génère un rapport de l'état actuel
   string GetStateReport()
   {
      IndicatorData data;
      if(!m_analyzer.GetIndicatorData(data, 1))
         return "Données non disponibles";

      ENUM_TREND_STATE trend = m_analyzer.AnalyzeTrend(data, m_adx_threshold);
      string trend_str;
      switch(trend)
      {
         case TREND_UP_STRONG:   trend_str = "UP STRONG";   break;
         case TREND_UP_WEAK:     trend_str = "UP WEAK";     break;
         case TREND_DOWN_STRONG: trend_str = "DOWN STRONG"; break;
         case TREND_DOWN_WEAK:   trend_str = "DOWN WEAK";   break;
         default:                trend_str = "NONE";        break;
      }

      return StringFormat("%s | Trend: %s | ADX: %.1f | RSI: %.1f | ATR: %.5f",
         m_symbol, trend_str, data.adx_value, data.rsi_value, data.atr_value);
   }
};

#endif // __SIGNALENGINE_MQH__
//+------------------------------------------------------------------+
