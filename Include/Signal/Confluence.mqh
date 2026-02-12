//+------------------------------------------------------------------+
//|                                                   Confluence.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                       Système de confluence      |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __CONFLUENCE_MQH__
#define __CONFLUENCE_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CConfluence - Calcul du score de confluence               |
//+------------------------------------------------------------------+
class CConfluence
{
private:
   //--- Poids des composants du score
   int      m_weight_ema;             // Poids EMA alignment
   int      m_weight_adx;             // Poids ADX
   int      m_weight_rsi;             // Poids RSI
   int      m_weight_macd;            // Poids MACD
   int      m_weight_mtf;             // Poids Multi-TF
   int      m_weight_structure;       // Poids structure

   //--- Seuils
   int      m_adx_threshold;          // Seuil ADX
   int      m_rsi_low;                // RSI bas
   int      m_rsi_high;               // RSI haut
   int      m_min_score;              // Score minimum

public:
   //--- Constructeur
   CConfluence()
   {
      m_weight_ema = SCORE_EMA_ALIGNMENT;        // 20
      m_weight_adx = SCORE_ADX_STRONG;           // 15
      m_weight_rsi = SCORE_RSI_FAVORABLE;        // 10
      m_weight_macd = SCORE_MACD_CONFIRM;        // 15
      m_weight_mtf = SCORE_MTF_CONFIRM;          // 25
      m_weight_structure = SCORE_MARKET_STRUCTURE; // 15
      m_adx_threshold = 25;
      m_rsi_low = 30;
      m_rsi_high = 70;
      m_min_score = SCORE_MINIMUM_ENTRY;         // 70
   }

   //--- Initialisation avec paramètres personnalisés
   void Init(int adx_threshold = 25, int min_score = 70)
   {
      m_adx_threshold = adx_threshold;
      m_min_score = min_score;
   }

   //--- Calcule le score EMA
   int ScoreEMA(const IndicatorData &data, ENUM_SIGNAL_DIRECTION direction)
   {
      bool aligned = false;
      int score = 0;

      if(direction == SIGNAL_BUY)
      {
         // Pour BUY: EMA fast > EMA medium > EMA slow (alignement parfait)
         aligned = (data.ema_fast > data.ema_medium && data.ema_medium > data.ema_slow);

         if(aligned)
            return m_weight_ema;

         // Score partiel: EMA fast > EMA medium
         if(data.ema_fast > data.ema_medium)
            score += m_weight_ema * 2 / 3;  // 66%
         // Score partiel: prix au-dessus EMA slow
         else if(data.price_close > data.ema_slow)
            score += m_weight_ema / 3;      // 33%
      }
      else if(direction == SIGNAL_SELL)
      {
         // Pour SELL: EMA fast < EMA medium < EMA slow (alignement parfait)
         aligned = (data.ema_fast < data.ema_medium && data.ema_medium < data.ema_slow);

         if(aligned)
            return m_weight_ema;

         // Score partiel: EMA fast < EMA medium
         if(data.ema_fast < data.ema_medium)
            score += m_weight_ema * 2 / 3;  // 66%
         // Score partiel: prix en-dessous EMA slow
         else if(data.price_close < data.ema_slow)
            score += m_weight_ema / 3;      // 33%
      }

      return score;
   }

   //--- Calcule le score ADX
   int ScoreADX(const IndicatorData &data, ENUM_SIGNAL_DIRECTION direction)
   {
      // ADX doit être au-dessus du seuil
      if(data.adx_value < m_adx_threshold)
         return 0;

      // DI doit confirmer la direction
      if(direction == SIGNAL_BUY && data.adx_plus_di > data.adx_minus_di)
         return m_weight_adx;

      if(direction == SIGNAL_SELL && data.adx_minus_di > data.adx_plus_di)
         return m_weight_adx;

      // ADX fort mais DI ne confirme pas
      if(data.adx_value > m_adx_threshold)
         return m_weight_adx / 3;

      return 0;
   }

   //--- Calcule le score RSI
   int ScoreRSI(const IndicatorData &data, ENUM_SIGNAL_DIRECTION direction)
   {
      double rsi = data.rsi_value;

      if(direction == SIGNAL_BUY)
      {
         // Pour BUY: RSI entre 30 et 75 (zone élargie)
         if(rsi >= 30 && rsi <= 75)
            return m_weight_rsi;
         // Score partiel si entre 25-30 ou 75-80
         if((rsi >= 25 && rsi < 30) || (rsi > 75 && rsi <= 80))
            return m_weight_rsi / 2;
      }
      else if(direction == SIGNAL_SELL)
      {
         // Pour SELL: RSI entre 25 et 70 (zone élargie)
         if(rsi >= 25 && rsi <= 70)
            return m_weight_rsi;
         // Score partiel si entre 20-25 ou 70-75
         if((rsi >= 20 && rsi < 25) || (rsi > 70 && rsi <= 75))
            return m_weight_rsi / 2;
      }

      return 0;
   }

   //--- Calcule le score MACD
   int ScoreMACD(const IndicatorData &data, ENUM_SIGNAL_DIRECTION direction)
   {
      int score = 0;

      if(direction == SIGNAL_BUY)
      {
         // MACD au-dessus de la ligne signal
         if(data.macd_main > data.macd_signal)
            score += m_weight_macd / 2;

         // Histogramme en expansion (momentum croissant)
         if(data.macd_histogram > data.macd_hist_prev && data.macd_histogram > 0)
            score += m_weight_macd / 2;

         // Croisement récent (bonus)
         if(data.macd_histogram > 0 && data.macd_hist_prev <= 0)
            score += m_weight_macd / 4;
      }
      else if(direction == SIGNAL_SELL)
      {
         // MACD en-dessous de la ligne signal
         if(data.macd_main < data.macd_signal)
            score += m_weight_macd / 2;

         // Histogramme en expansion négative
         if(data.macd_histogram < data.macd_hist_prev && data.macd_histogram < 0)
            score += m_weight_macd / 2;

         // Croisement récent (bonus)
         if(data.macd_histogram < 0 && data.macd_hist_prev >= 0)
            score += m_weight_macd / 4;
      }

      return MathMin(score, m_weight_macd);
   }

   //--- Calcule le score Multi-Timeframe
   int ScoreMTF(ENUM_TREND_STATE higher_tf_trend, ENUM_SIGNAL_DIRECTION direction)
   {
      if(direction == SIGNAL_BUY)
      {
         if(higher_tf_trend == TREND_UP_STRONG)
            return m_weight_mtf;
         if(higher_tf_trend == TREND_UP_WEAK)
            return m_weight_mtf * 3 / 4;  // 75% au lieu de 66%
         if(higher_tf_trend == TREND_NONE)
            return m_weight_mtf / 2;      // 50% si neutre (pas contre)
      }
      else if(direction == SIGNAL_SELL)
      {
         if(higher_tf_trend == TREND_DOWN_STRONG)
            return m_weight_mtf;
         if(higher_tf_trend == TREND_DOWN_WEAK)
            return m_weight_mtf * 3 / 4;  // 75% au lieu de 66%
         if(higher_tf_trend == TREND_NONE)
            return m_weight_mtf / 2;      // 50% si neutre (pas contre)
      }

      return 0;
   }

   //--- Calcule le score de structure de marché
   int ScoreMarketStructure(ENUM_SIGNAL_DIRECTION structure, ENUM_SIGNAL_DIRECTION direction)
   {
      if(structure == direction)
         return m_weight_structure;

      return 0;
   }

   //--- Calcule le score Bollinger (bonus)
   int ScoreBollinger(const IndicatorData &data, ENUM_SIGNAL_DIRECTION direction)
   {
      double price = data.price_close;
      double bb_width = (data.bb_upper - data.bb_lower) / data.bb_middle;

      // Bonus si volatilité normale (ni trop serrée ni trop large)
      if(bb_width < 0.01 || bb_width > 0.05)
         return 0;

      if(direction == SIGNAL_BUY)
      {
         // Prix au-dessus de la bande médiane mais pas en surachat
         if(price > data.bb_middle && price < data.bb_upper)
            return 5;
      }
      else if(direction == SIGNAL_SELL)
      {
         // Prix en-dessous de la bande médiane mais pas en survente
         if(price < data.bb_middle && price > data.bb_lower)
            return 5;
      }

      return 0;
   }

   //--- Calcule le score total
   int CalculateTotalScore(const IndicatorData &data,
                           ENUM_SIGNAL_DIRECTION direction,
                           ENUM_TREND_STATE higher_tf_trend,
                           ENUM_SIGNAL_DIRECTION market_structure,
                           TradeSignal &signal)
   {
      signal.score_ema = ScoreEMA(data, direction);
      signal.score_adx = ScoreADX(data, direction);
      signal.score_rsi = ScoreRSI(data, direction);
      signal.score_macd = ScoreMACD(data, direction);
      signal.score_mtf = ScoreMTF(higher_tf_trend, direction);
      signal.score_structure = ScoreMarketStructure(market_structure, direction);

      int bonus_bb = ScoreBollinger(data, direction);

      int total = signal.score_ema + signal.score_adx + signal.score_rsi +
                  signal.score_macd + signal.score_mtf + signal.score_structure + bonus_bb;

      // Limite à 100
      total = MathMin(total, 100);

      signal.confluence_score = total;

      return total;
   }

   //--- Détermine la force du signal
   ENUM_SIGNAL_STRENGTH GetSignalStrength(int score)
   {
      if(score >= 85)
         return STRENGTH_STRONG;
      else if(score >= m_min_score)
         return STRENGTH_MEDIUM;
      else if(score >= 50)
         return STRENGTH_WEAK;
      else
         return STRENGTH_NONE;
   }

   //--- Vérifie si le score est suffisant pour trader
   bool IsScoreValid(int score)
   {
      return score >= m_min_score;
   }

   //--- Génère un rapport du scoring
   string GetScoreReport(const TradeSignal &signal)
   {
      return StringFormat(
         "Score: %d/100 | EMA: %d | ADX: %d | RSI: %d | MACD: %d | MTF: %d | Struct: %d",
         signal.confluence_score,
         signal.score_ema, signal.score_adx, signal.score_rsi,
         signal.score_macd, signal.score_mtf, signal.score_structure);
   }

   //--- Accesseurs
   int GetMinScore() const { return m_min_score; }
   void SetMinScore(int score) { m_min_score = score; }
   void SetADXThreshold(int threshold) { m_adx_threshold = threshold; }

   //--- Configure les poids personnalisés
   void SetWeights(int ema, int adx, int rsi, int macd, int mtf, int structure)
   {
      m_weight_ema = ema;
      m_weight_adx = adx;
      m_weight_rsi = rsi;
      m_weight_macd = macd;
      m_weight_mtf = mtf;
      m_weight_structure = structure;
   }
};

#endif // __CONFLUENCE_MQH__
//+------------------------------------------------------------------+
