//+------------------------------------------------------------------+
//|                                              MultiTimeframe.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                    Analyse Multi-Timeframe       |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __MULTITIMEFRAME_MQH__
#define __MULTITIMEFRAME_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CMultiTimeframe - Analyse multi-timeframe                 |
//+------------------------------------------------------------------+
class CMultiTimeframe
{
private:
   string              m_symbol;             // Symbole
   ENUM_TIMEFRAMES     m_tf_entry;           // Timeframe d'entrée
   ENUM_TIMEFRAMES     m_tf_trend;           // Timeframe de tendance (supérieur)
   ENUM_TIMEFRAMES     m_tf_lower;           // Timeframe inférieur (timing)
   bool                m_use_lower_tf;       // Utiliser TF inférieur

   //--- Handles des indicateurs TF supérieur
   int      m_handle_ema_fast_htf;
   int      m_handle_ema_medium_htf;
   int      m_handle_ema_slow_htf;
   int      m_handle_adx_htf;

   //--- Handles des indicateurs TF inférieur
   int      m_handle_ema_fast_ltf;
   int      m_handle_rsi_ltf;

   //--- Paramètres
   int      m_ema_fast_period;
   int      m_ema_medium_period;
   int      m_ema_slow_period;
   int      m_adx_period;
   int      m_adx_threshold;

   //--- Cache des données
   ENUM_TREND_STATE    m_higher_tf_trend;    // Tendance TF supérieur
   datetime            m_last_htf_update;    // Dernière mise à jour HTF
   datetime            m_last_ltf_update;    // Dernière mise à jour LTF

public:
   //--- Constructeur
   CMultiTimeframe()
   {
      m_symbol = "";
      m_tf_entry = PERIOD_H1;
      m_tf_trend = PERIOD_H4;
      m_tf_lower = PERIOD_M15;
      m_use_lower_tf = false;

      m_handle_ema_fast_htf = INVALID_HANDLE;
      m_handle_ema_medium_htf = INVALID_HANDLE;
      m_handle_ema_slow_htf = INVALID_HANDLE;
      m_handle_adx_htf = INVALID_HANDLE;
      m_handle_ema_fast_ltf = INVALID_HANDLE;
      m_handle_rsi_ltf = INVALID_HANDLE;

      m_ema_fast_period = 21;
      m_ema_medium_period = 55;
      m_ema_slow_period = 200;
      m_adx_period = 14;
      m_adx_threshold = 25;

      m_higher_tf_trend = TREND_NONE;
      m_last_htf_update = 0;
      m_last_ltf_update = 0;
   }

   //--- Destructeur
   ~CMultiTimeframe()
   {
      ReleaseHandles();
   }

   //--- Libère les handles
   void ReleaseHandles()
   {
      if(m_handle_ema_fast_htf != INVALID_HANDLE) IndicatorRelease(m_handle_ema_fast_htf);
      if(m_handle_ema_medium_htf != INVALID_HANDLE) IndicatorRelease(m_handle_ema_medium_htf);
      if(m_handle_ema_slow_htf != INVALID_HANDLE) IndicatorRelease(m_handle_ema_slow_htf);
      if(m_handle_adx_htf != INVALID_HANDLE) IndicatorRelease(m_handle_adx_htf);
      if(m_handle_ema_fast_ltf != INVALID_HANDLE) IndicatorRelease(m_handle_ema_fast_ltf);
      if(m_handle_rsi_ltf != INVALID_HANDLE) IndicatorRelease(m_handle_rsi_ltf);

      m_handle_ema_fast_htf = INVALID_HANDLE;
      m_handle_ema_medium_htf = INVALID_HANDLE;
      m_handle_ema_slow_htf = INVALID_HANDLE;
      m_handle_adx_htf = INVALID_HANDLE;
      m_handle_ema_fast_ltf = INVALID_HANDLE;
      m_handle_rsi_ltf = INVALID_HANDLE;
   }

   //--- Initialisation
   bool Init(string symbol, ENUM_TIMEFRAMES tf_entry, ENUM_TIMEFRAMES tf_trend,
             bool use_lower_tf = false,
             int ema_fast = 21, int ema_medium = 55, int ema_slow = 200,
             int adx_period = 14, int adx_threshold = 25)
   {
      m_symbol = symbol;
      m_tf_entry = tf_entry;
      m_tf_trend = tf_trend;
      m_use_lower_tf = use_lower_tf;

      m_ema_fast_period = ema_fast;
      m_ema_medium_period = ema_medium;
      m_ema_slow_period = ema_slow;
      m_adx_period = adx_period;
      m_adx_threshold = adx_threshold;

      // Détermine le TF inférieur
      m_tf_lower = GetLowerTimeframe(tf_entry);

      ReleaseHandles();

      // Crée les indicateurs pour le TF supérieur
      m_handle_ema_fast_htf = iMA(m_symbol, m_tf_trend, m_ema_fast_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_ema_medium_htf = iMA(m_symbol, m_tf_trend, m_ema_medium_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_ema_slow_htf = iMA(m_symbol, m_tf_trend, m_ema_slow_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_adx_htf = iADX(m_symbol, m_tf_trend, m_adx_period);

      if(m_handle_ema_fast_htf == INVALID_HANDLE ||
         m_handle_ema_medium_htf == INVALID_HANDLE ||
         m_handle_ema_slow_htf == INVALID_HANDLE ||
         m_handle_adx_htf == INVALID_HANDLE)
      {
         Print("MTF: Erreur création indicateurs HTF pour ", m_symbol);
         return false;
      }

      // Crée les indicateurs pour le TF inférieur si activé
      if(m_use_lower_tf)
      {
         m_handle_ema_fast_ltf = iMA(m_symbol, m_tf_lower, m_ema_fast_period, 0, MODE_EMA, PRICE_CLOSE);
         m_handle_rsi_ltf = iRSI(m_symbol, m_tf_lower, 14, PRICE_CLOSE);

         if(m_handle_ema_fast_ltf == INVALID_HANDLE || m_handle_rsi_ltf == INVALID_HANDLE)
         {
            Print("MTF: Erreur création indicateurs LTF pour ", m_symbol);
            // Continue sans LTF
            m_use_lower_tf = false;
         }
      }

      return true;
   }

   //--- Détermine le timeframe inférieur
   ENUM_TIMEFRAMES GetLowerTimeframe(ENUM_TIMEFRAMES tf)
   {
      switch(tf)
      {
         case PERIOD_D1:  return PERIOD_H4;
         case PERIOD_H4:  return PERIOD_H1;
         case PERIOD_H1:  return PERIOD_M15;
         case PERIOD_M30: return PERIOD_M5;
         case PERIOD_M15: return PERIOD_M5;
         case PERIOD_M5:  return PERIOD_M1;
         default:         return PERIOD_M15;
      }
   }

   //--- Analyse la tendance du TF supérieur
   ENUM_TREND_STATE AnalyzeHigherTF()
   {
      double buffer[];
      ArraySetAsSeries(buffer, true);

      double ema_fast, ema_medium, ema_slow;
      double adx, plus_di, minus_di;

      // EMA Fast
      if(CopyBuffer(m_handle_ema_fast_htf, 0, 1, 1, buffer) < 1) return TREND_NONE;
      ema_fast = buffer[0];

      // EMA Medium
      if(CopyBuffer(m_handle_ema_medium_htf, 0, 1, 1, buffer) < 1) return TREND_NONE;
      ema_medium = buffer[0];

      // EMA Slow
      if(CopyBuffer(m_handle_ema_slow_htf, 0, 1, 1, buffer) < 1) return TREND_NONE;
      ema_slow = buffer[0];

      // ADX
      if(CopyBuffer(m_handle_adx_htf, 0, 1, 1, buffer) < 1) return TREND_NONE;
      adx = buffer[0];

      // +DI
      if(CopyBuffer(m_handle_adx_htf, 1, 1, 1, buffer) < 1) return TREND_NONE;
      plus_di = buffer[0];

      // -DI
      if(CopyBuffer(m_handle_adx_htf, 2, 1, 1, buffer) < 1) return TREND_NONE;
      minus_di = buffer[0];

      // Analyse
      bool ema_bullish = (ema_fast > ema_medium && ema_medium > ema_slow);
      bool ema_bearish = (ema_fast < ema_medium && ema_medium < ema_slow);
      bool strong_trend = (adx > m_adx_threshold);
      bool di_bullish = (plus_di > minus_di);
      bool di_bearish = (minus_di > plus_di);

      if(ema_bullish && di_bullish)
         m_higher_tf_trend = strong_trend ? TREND_UP_STRONG : TREND_UP_WEAK;
      else if(ema_bearish && di_bearish)
         m_higher_tf_trend = strong_trend ? TREND_DOWN_STRONG : TREND_DOWN_WEAK;
      else
         m_higher_tf_trend = TREND_NONE;

      m_last_htf_update = TimeCurrent();

      return m_higher_tf_trend;
   }

   //--- Obtient la tendance du TF supérieur (avec cache)
   ENUM_TREND_STATE GetHigherTFTrend()
   {
      // Vérifie si une mise à jour est nécessaire
      datetime htf_bar_time = iTime(m_symbol, m_tf_trend, 0);

      if(htf_bar_time > m_last_htf_update)
         AnalyzeHigherTF();

      return m_higher_tf_trend;
   }

   //--- Vérifie si la tendance est alignée
   bool IsTrendAligned(ENUM_SIGNAL_DIRECTION direction)
   {
      ENUM_TREND_STATE htf_trend = GetHigherTFTrend();

      if(direction == SIGNAL_BUY)
         return IS_UPTREND(htf_trend);
      else if(direction == SIGNAL_SELL)
         return IS_DOWNTREND(htf_trend);

      return false;
   }

   //--- Vérifie le timing sur TF inférieur
   bool CheckLowerTFTiming(ENUM_SIGNAL_DIRECTION direction)
   {
      if(!m_use_lower_tf)
         return true; // Pas de vérification LTF

      double buffer[];
      ArraySetAsSeries(buffer, true);

      double ema_fast, price;
      double rsi;

      // EMA Fast sur LTF
      if(CopyBuffer(m_handle_ema_fast_ltf, 0, 1, 1, buffer) < 1) return true;
      ema_fast = buffer[0];

      // RSI sur LTF
      if(CopyBuffer(m_handle_rsi_ltf, 0, 1, 1, buffer) < 1) return true;
      rsi = buffer[0];

      // Prix actuel
      price = SymbolInfoDouble(m_symbol, SYMBOL_BID);

      if(direction == SIGNAL_BUY)
      {
         // Pour BUY: prix au-dessus de EMA fast LTF, RSI pas en surachat
         return (price > ema_fast && rsi < 70);
      }
      else
      {
         // Pour SELL: prix en-dessous de EMA fast LTF, RSI pas en survente
         return (price < ema_fast && rsi > 30);
      }
   }

   //--- Obtient un rapport multi-timeframe
   string GetMTFReport()
   {
      string htf_str;
      switch(m_higher_tf_trend)
      {
         case TREND_UP_STRONG:   htf_str = "UP STRONG";   break;
         case TREND_UP_WEAK:     htf_str = "UP WEAK";     break;
         case TREND_DOWN_STRONG: htf_str = "DOWN STRONG"; break;
         case TREND_DOWN_WEAK:   htf_str = "DOWN WEAK";   break;
         default:                htf_str = "NONE";        break;
      }

      return StringFormat("MTF | %s %s: %s",
         m_symbol, EnumToString(m_tf_trend), htf_str);
   }

   //--- Accesseurs
   ENUM_TIMEFRAMES GetTFEntry() const { return m_tf_entry; }
   ENUM_TIMEFRAMES GetTFTrend() const { return m_tf_trend; }
   ENUM_TIMEFRAMES GetTFLower() const { return m_tf_lower; }
   bool IsLowerTFEnabled() const { return m_use_lower_tf; }
};

#endif // __MULTITIMEFRAME_MQH__
//+------------------------------------------------------------------+
