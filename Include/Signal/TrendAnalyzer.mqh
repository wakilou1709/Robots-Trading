//+------------------------------------------------------------------+
//|                                                TrendAnalyzer.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                           Analyse de tendance    |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __TRENDANALYZER_MQH__
#define __TRENDANALYZER_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CTrendAnalyzer - Analyse technique de tendance            |
//+------------------------------------------------------------------+
class CTrendAnalyzer
{
private:
   //--- Paramètres des indicateurs
   int      m_ema_fast_period;        // Période EMA rapide
   int      m_ema_medium_period;      // Période EMA moyenne
   int      m_ema_slow_period;        // Période EMA lente
   int      m_adx_period;             // Période ADX
   int      m_rsi_period;             // Période RSI
   int      m_atr_period;             // Période ATR
   int      m_macd_fast;              // MACD période rapide
   int      m_macd_slow;              // MACD période lente
   int      m_macd_signal;            // MACD signal
   int      m_bb_period;              // Période Bollinger
   double   m_bb_deviation;           // Déviation Bollinger

   //--- Handles des indicateurs
   int      m_handle_ema_fast;
   int      m_handle_ema_medium;
   int      m_handle_ema_slow;
   int      m_handle_adx;
   int      m_handle_rsi;
   int      m_handle_atr;
   int      m_handle_macd;
   int      m_handle_bb;

   //--- Symbole et timeframe actuels
   string   m_symbol;
   ENUM_TIMEFRAMES m_timeframe;

public:
   //--- Constructeur
   CTrendAnalyzer()
   {
      m_ema_fast_period = 21;
      m_ema_medium_period = 55;
      m_ema_slow_period = 200;
      m_adx_period = 14;
      m_rsi_period = 14;
      m_atr_period = 14;
      m_macd_fast = 12;
      m_macd_slow = 26;
      m_macd_signal = 9;
      m_bb_period = 20;
      m_bb_deviation = 2.0;

      m_handle_ema_fast = INVALID_HANDLE;
      m_handle_ema_medium = INVALID_HANDLE;
      m_handle_ema_slow = INVALID_HANDLE;
      m_handle_adx = INVALID_HANDLE;
      m_handle_rsi = INVALID_HANDLE;
      m_handle_atr = INVALID_HANDLE;
      m_handle_macd = INVALID_HANDLE;
      m_handle_bb = INVALID_HANDLE;

      m_symbol = "";
      m_timeframe = PERIOD_CURRENT;
   }

   //--- Destructeur
   ~CTrendAnalyzer()
   {
      ReleaseHandles();
   }

   //--- Libère les handles
   void ReleaseHandles()
   {
      if(m_handle_ema_fast != INVALID_HANDLE) IndicatorRelease(m_handle_ema_fast);
      if(m_handle_ema_medium != INVALID_HANDLE) IndicatorRelease(m_handle_ema_medium);
      if(m_handle_ema_slow != INVALID_HANDLE) IndicatorRelease(m_handle_ema_slow);
      if(m_handle_adx != INVALID_HANDLE) IndicatorRelease(m_handle_adx);
      if(m_handle_rsi != INVALID_HANDLE) IndicatorRelease(m_handle_rsi);
      if(m_handle_atr != INVALID_HANDLE) IndicatorRelease(m_handle_atr);
      if(m_handle_macd != INVALID_HANDLE) IndicatorRelease(m_handle_macd);
      if(m_handle_bb != INVALID_HANDLE) IndicatorRelease(m_handle_bb);

      m_handle_ema_fast = INVALID_HANDLE;
      m_handle_ema_medium = INVALID_HANDLE;
      m_handle_ema_slow = INVALID_HANDLE;
      m_handle_adx = INVALID_HANDLE;
      m_handle_rsi = INVALID_HANDLE;
      m_handle_atr = INVALID_HANDLE;
      m_handle_macd = INVALID_HANDLE;
      m_handle_bb = INVALID_HANDLE;
   }

   //--- Initialisation
   bool Init(string symbol, ENUM_TIMEFRAMES timeframe,
             int ema_fast = 21, int ema_medium = 55, int ema_slow = 200,
             int adx_period = 14, int rsi_period = 14, int atr_period = 14)
   {
      m_symbol = symbol;
      m_timeframe = timeframe;
      m_ema_fast_period = ema_fast;
      m_ema_medium_period = ema_medium;
      m_ema_slow_period = ema_slow;
      m_adx_period = adx_period;
      m_rsi_period = rsi_period;
      m_atr_period = atr_period;

      // Libère les handles existants
      ReleaseHandles();

      // Crée les indicateurs
      m_handle_ema_fast = iMA(m_symbol, m_timeframe, m_ema_fast_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_ema_medium = iMA(m_symbol, m_timeframe, m_ema_medium_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_ema_slow = iMA(m_symbol, m_timeframe, m_ema_slow_period, 0, MODE_EMA, PRICE_CLOSE);
      m_handle_adx = iADX(m_symbol, m_timeframe, m_adx_period);
      m_handle_rsi = iRSI(m_symbol, m_timeframe, m_rsi_period, PRICE_CLOSE);
      m_handle_atr = iATR(m_symbol, m_timeframe, m_atr_period);
      m_handle_macd = iMACD(m_symbol, m_timeframe, m_macd_fast, m_macd_slow, m_macd_signal, PRICE_CLOSE);
      m_handle_bb = iBands(m_symbol, m_timeframe, m_bb_period, 0, m_bb_deviation, PRICE_CLOSE);

      // Vérifie que tous les handles sont valides
      if(m_handle_ema_fast == INVALID_HANDLE ||
         m_handle_ema_medium == INVALID_HANDLE ||
         m_handle_ema_slow == INVALID_HANDLE ||
         m_handle_adx == INVALID_HANDLE ||
         m_handle_rsi == INVALID_HANDLE ||
         m_handle_atr == INVALID_HANDLE ||
         m_handle_macd == INVALID_HANDLE ||
         m_handle_bb == INVALID_HANDLE)
      {
         Print("TrendAnalyzer: Erreur création indicateurs pour ", m_symbol);
         return false;
      }

      return true;
   }

   //--- Obtient toutes les données des indicateurs
   bool GetIndicatorData(IndicatorData &data, int shift = 1)
   {
      data.Reset();

      double buffer[];
      ArraySetAsSeries(buffer, true);

      // EMA Fast
      if(CopyBuffer(m_handle_ema_fast, 0, shift, 2, buffer) < 2) return false;
      data.ema_fast = buffer[0];
      data.ema_fast_prev = buffer[1];

      // EMA Medium
      if(CopyBuffer(m_handle_ema_medium, 0, shift, 2, buffer) < 2) return false;
      data.ema_medium = buffer[0];
      data.ema_medium_prev = buffer[1];

      // EMA Slow
      if(CopyBuffer(m_handle_ema_slow, 0, shift, 1, buffer) < 1) return false;
      data.ema_slow = buffer[0];

      // ADX
      if(CopyBuffer(m_handle_adx, 0, shift, 1, buffer) < 1) return false;
      data.adx_value = buffer[0];

      // +DI
      if(CopyBuffer(m_handle_adx, 1, shift, 1, buffer) < 1) return false;
      data.adx_plus_di = buffer[0];

      // -DI
      if(CopyBuffer(m_handle_adx, 2, shift, 1, buffer) < 1) return false;
      data.adx_minus_di = buffer[0];

      // RSI
      if(CopyBuffer(m_handle_rsi, 0, shift, 2, buffer) < 2) return false;
      data.rsi_value = buffer[0];
      data.rsi_prev = buffer[1];

      // ATR
      if(CopyBuffer(m_handle_atr, 0, shift, 1, buffer) < 1) return false;
      data.atr_value = buffer[0];

      // MACD Main
      if(CopyBuffer(m_handle_macd, 0, shift, 1, buffer) < 1) return false;
      data.macd_main = buffer[0];

      // MACD Signal
      if(CopyBuffer(m_handle_macd, 1, shift, 1, buffer) < 1) return false;
      data.macd_signal = buffer[0];

      // MACD Histogram
      if(CopyBuffer(m_handle_macd, 0, shift, 2, buffer) < 2) return false;
      double signal_buf[];
      ArraySetAsSeries(signal_buf, true);
      if(CopyBuffer(m_handle_macd, 1, shift, 2, signal_buf) < 2) return false;
      data.macd_histogram = buffer[0] - signal_buf[0];
      data.macd_hist_prev = buffer[1] - signal_buf[1];

      // Bollinger Bands
      if(CopyBuffer(m_handle_bb, 0, shift, 1, buffer) < 1) return false;
      data.bb_middle = buffer[0];
      if(CopyBuffer(m_handle_bb, 1, shift, 1, buffer) < 1) return false;
      data.bb_upper = buffer[0];
      if(CopyBuffer(m_handle_bb, 2, shift, 1, buffer) < 1) return false;
      data.bb_lower = buffer[0];

      // Prix
      double close[], high[], low[];
      ArraySetAsSeries(close, true);
      ArraySetAsSeries(high, true);
      ArraySetAsSeries(low, true);

      if(CopyClose(m_symbol, m_timeframe, shift, 1, close) < 1) return false;
      if(CopyHigh(m_symbol, m_timeframe, shift, 1, high) < 1) return false;
      if(CopyLow(m_symbol, m_timeframe, shift, 1, low) < 1) return false;

      data.price_close = close[0];
      data.price_high = high[0];
      data.price_low = low[0];

      return true;
   }

   //--- Analyse l'état de la tendance
   ENUM_TREND_STATE AnalyzeTrend(const IndicatorData &data, int adx_threshold = 25)
   {
      // Vérifie l'alignement des EMAs (complet ou partiel)
      bool ema_bullish_full = (data.ema_fast > data.ema_medium && data.ema_medium > data.ema_slow);
      bool ema_bearish_full = (data.ema_fast < data.ema_medium && data.ema_medium < data.ema_slow);
      bool ema_bullish_partial = (data.ema_fast > data.ema_medium);  // Au moins fast > medium
      bool ema_bearish_partial = (data.ema_fast < data.ema_medium);  // Au moins fast < medium

      // Vérifie la force de la tendance avec ADX
      bool strong_trend = (data.adx_value > adx_threshold);
      bool moderate_trend = (data.adx_value > adx_threshold * 0.75);  // 75% du seuil = tendance modérée

      // Vérifie la direction avec DI
      bool di_bullish = (data.adx_plus_di > data.adx_minus_di);
      bool di_bearish = (data.adx_minus_di > data.adx_plus_di);

      // Détermine l'état - conditions plus souples
      // Tendance haussière forte: EMA complet aligné ET ADX fort
      if(ema_bullish_full && di_bullish && strong_trend)
      {
         return TREND_UP_STRONG;
      }
      // Tendance haussière faible: EMA partiel aligné OU ADX modéré
      else if((ema_bullish_full || ema_bullish_partial) && di_bullish && moderate_trend)
      {
         return TREND_UP_WEAK;
      }
      // Tendance baissière forte: EMA complet aligné ET ADX fort
      else if(ema_bearish_full && di_bearish && strong_trend)
      {
         return TREND_DOWN_STRONG;
      }
      // Tendance baissière faible: EMA partiel aligné OU ADX modéré
      else if((ema_bearish_full || ema_bearish_partial) && di_bearish && moderate_trend)
      {
         return TREND_DOWN_WEAK;
      }

      return TREND_NONE;
   }

   //--- Détecte un croisement EMA
   ENUM_SIGNAL_DIRECTION DetectEMACross(const IndicatorData &data)
   {
      // Croisement haussier: EMA fast croise au-dessus de EMA medium
      if(data.ema_fast > data.ema_medium && data.ema_fast_prev <= data.ema_medium_prev)
         return SIGNAL_BUY;

      // Croisement baissier: EMA fast croise en-dessous de EMA medium
      if(data.ema_fast < data.ema_medium && data.ema_fast_prev >= data.ema_medium_prev)
         return SIGNAL_SELL;

      return SIGNAL_NONE;
   }

   //--- Détecte une divergence RSI
   bool DetectRSIDivergence(int lookback = 20)
   {
      double rsi_buf[], close_buf[];
      ArraySetAsSeries(rsi_buf, true);
      ArraySetAsSeries(close_buf, true);

      if(CopyBuffer(m_handle_rsi, 0, 1, lookback, rsi_buf) < lookback) return false;
      if(CopyClose(m_symbol, m_timeframe, 1, lookback, close_buf) < lookback) return false;

      // Cherche les plus hauts/bas locaux
      int price_high_idx = 0, price_low_idx = 0;
      int rsi_high_idx = 0, rsi_low_idx = 0;

      for(int i = 1; i < lookback - 1; i++)
      {
         // Plus haut prix
         if(close_buf[i] > close_buf[price_high_idx])
            price_high_idx = i;
         // Plus bas prix
         if(close_buf[i] < close_buf[price_low_idx])
            price_low_idx = i;
         // Plus haut RSI
         if(rsi_buf[i] > rsi_buf[rsi_high_idx])
            rsi_high_idx = i;
         // Plus bas RSI
         if(rsi_buf[i] < rsi_buf[rsi_low_idx])
            rsi_low_idx = i;
      }

      // Divergence baissière: prix fait higher high, RSI fait lower high
      if(price_high_idx < rsi_high_idx &&
         close_buf[0] > close_buf[price_high_idx] &&
         rsi_buf[0] < rsi_buf[rsi_high_idx])
         return true;

      // Divergence haussière: prix fait lower low, RSI fait higher low
      if(price_low_idx < rsi_low_idx &&
         close_buf[0] < close_buf[price_low_idx] &&
         rsi_buf[0] > rsi_buf[rsi_low_idx])
         return true;

      return false;
   }

   //--- Détecte la structure de marché (Higher Highs / Lower Lows)
   ENUM_SIGNAL_DIRECTION AnalyzeMarketStructure(int lookback = 50)
   {
      double high_buf[], low_buf[];
      ArraySetAsSeries(high_buf, true);
      ArraySetAsSeries(low_buf, true);

      if(CopyHigh(m_symbol, m_timeframe, 1, lookback, high_buf) < lookback) return SIGNAL_NONE;
      if(CopyLow(m_symbol, m_timeframe, 1, lookback, low_buf) < lookback) return SIGNAL_NONE;

      // Trouve les swing highs et swing lows
      double swing_highs[4], swing_lows[4];
      int hh_count = 0, ll_count = 0;

      for(int i = 2; i < lookback - 2 && (hh_count < 4 || ll_count < 4); i++)
      {
         // Swing High
         if(hh_count < 4 &&
            high_buf[i] > high_buf[i-1] && high_buf[i] > high_buf[i-2] &&
            high_buf[i] > high_buf[i+1] && high_buf[i] > high_buf[i+2])
         {
            swing_highs[hh_count++] = high_buf[i];
         }

         // Swing Low
         if(ll_count < 4 &&
            low_buf[i] < low_buf[i-1] && low_buf[i] < low_buf[i-2] &&
            low_buf[i] < low_buf[i+1] && low_buf[i] < low_buf[i+2])
         {
            swing_lows[ll_count++] = low_buf[i];
         }
      }

      if(hh_count < 2 || ll_count < 2)
         return SIGNAL_NONE;

      // Higher Highs and Higher Lows = Uptrend
      bool higher_highs = swing_highs[0] > swing_highs[1];
      bool higher_lows = swing_lows[0] > swing_lows[1];

      if(higher_highs && higher_lows)
         return SIGNAL_BUY;

      // Lower Highs and Lower Lows = Downtrend
      bool lower_highs = swing_highs[0] < swing_highs[1];
      bool lower_lows = swing_lows[0] < swing_lows[1];

      if(lower_highs && lower_lows)
         return SIGNAL_SELL;

      return SIGNAL_NONE;
   }

   //--- Accesseurs
   string GetSymbol() const { return m_symbol; }
   ENUM_TIMEFRAMES GetTimeframe() const { return m_timeframe; }
};

#endif // __TRENDANALYZER_MQH__
//+------------------------------------------------------------------+
