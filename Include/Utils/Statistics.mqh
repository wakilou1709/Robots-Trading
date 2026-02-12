//+------------------------------------------------------------------+
//|                                                   Statistics.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                               Statistiques de performance        |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __STATISTICS_MQH__
#define __STATISTICS_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CStatistics - Calcul des statistiques de trading          |
//+------------------------------------------------------------------+
class CStatistics
{
private:
   TradeStats     m_stats;              // Statistiques actuelles
   TradeRecord    m_trades[];           // Historique des trades
   double         m_returns[];          // Rendements pour Sharpe
   int            m_trade_count;        // Nombre de trades enregistrés
   string         m_csv_filename;       // Fichier CSV export
   int            m_csv_handle;         // Handle fichier CSV
   bool           m_csv_enabled;        // Export CSV activé
   datetime       m_session_start;      // Début de session

public:
   //--- Constructeur
   CStatistics()
   {
      m_stats.Reset();
      m_trade_count = 0;
      m_csv_filename = TRADES_FILENAME;
      m_csv_handle = INVALID_HANDLE;
      m_csv_enabled = false;
      m_session_start = TimeCurrent();
      ArrayResize(m_trades, 0);
      ArrayResize(m_returns, 0);
   }

   //--- Destructeur
   ~CStatistics()
   {
      if(m_csv_handle != INVALID_HANDLE)
         FileClose(m_csv_handle);
   }

   //--- Initialisation
   bool Init(bool enable_csv = true, string csv_file = "")
   {
      m_csv_enabled = enable_csv;
      if(csv_file != "")
         m_csv_filename = csv_file;

      if(m_csv_enabled)
      {
         m_csv_handle = FileOpen(m_csv_filename, FILE_WRITE|FILE_CSV|FILE_ANSI, ',');
         if(m_csv_handle == INVALID_HANDLE)
         {
            Print("Statistics: Impossible d'ouvrir le fichier CSV ", m_csv_filename);
            m_csv_enabled = false;
            return false;
         }

         // En-tête CSV
         FileWriteString(m_csv_handle,
            "Ticket,Symbol,Type,Volume,OpenPrice,ClosePrice,SL,TP,OpenTime,CloseTime,"
            "Profit,Commission,Swap,ConfluenceScore,ExitReason,Comment\n");
      }

      m_session_start = TimeCurrent();
      return true;
   }

   //--- Enregistre un trade
   void RecordTrade(const TradeRecord &trade)
   {
      // Ajoute au tableau
      int size = ArraySize(m_trades);
      ArrayResize(m_trades, size + 1);
      m_trades[size] = trade;
      m_trade_count++;

      // Met à jour les statistiques
      UpdateStats(trade);

      // Exporte en CSV
      if(m_csv_enabled && m_csv_handle != INVALID_HANDLE)
      {
         FileWriteString(m_csv_handle, trade.ToCSV() + "\n");
         FileFlush(m_csv_handle);
      }

      // Stocke le rendement pour Sharpe
      int ret_size = ArraySize(m_returns);
      ArrayResize(m_returns, ret_size + 1);
      m_returns[ret_size] = trade.profit;
   }

   //--- Met à jour les statistiques
   void UpdateStats(const TradeRecord &trade)
   {
      m_stats.total_trades++;
      m_stats.last_trade_time = trade.close_time;

      if(trade.profit > 0)
      {
         // Trade gagnant
         m_stats.winning_trades++;
         m_stats.gross_profit += trade.profit;

         if(trade.profit > m_stats.largest_win)
            m_stats.largest_win = trade.profit;

         // Séquence gagnante
         if(m_stats.current_streak >= 0)
            m_stats.current_streak++;
         else
            m_stats.current_streak = 1;

         if(m_stats.current_streak > m_stats.max_win_streak)
            m_stats.max_win_streak = m_stats.current_streak;

         // Journalier
         m_stats.daily_profit += trade.profit;
      }
      else if(trade.profit < 0)
      {
         // Trade perdant
         m_stats.losing_trades++;
         m_stats.gross_loss += trade.profit; // Négatif

         if(trade.profit < m_stats.largest_loss)
            m_stats.largest_loss = trade.profit;

         // Séquence perdante
         if(m_stats.current_streak <= 0)
            m_stats.current_streak--;
         else
            m_stats.current_streak = -1;

         if(MathAbs(m_stats.current_streak) > m_stats.max_loss_streak)
            m_stats.max_loss_streak = MathAbs(m_stats.current_streak);

         // Journalier
         m_stats.daily_loss += MathAbs(trade.profit);
      }
      else
      {
         m_stats.breakeven_trades++;
         m_stats.current_streak = 0;
      }

      // Recalcule toutes les métriques
      m_stats.Calculate();
      CalculateSharpeRatio();
   }

   //--- Calcule le ratio de Sharpe
   void CalculateSharpeRatio()
   {
      int count = ArraySize(m_returns);
      if(count < 2)
      {
         m_stats.sharpe_ratio = 0;
         return;
      }

      // Calcule la moyenne des rendements
      double sum = 0;
      for(int i = 0; i < count; i++)
         sum += m_returns[i];
      double avg = sum / count;

      // Calcule l'écart-type
      double sum_sq = 0;
      for(int i = 0; i < count; i++)
         sum_sq += MathPow(m_returns[i] - avg, 2);
      double std_dev = MathSqrt(sum_sq / count);

      // Ratio de Sharpe (annualisé approximatif)
      if(std_dev > 0)
         m_stats.sharpe_ratio = (avg / std_dev) * MathSqrt(252); // 252 jours de trading/an
      else
         m_stats.sharpe_ratio = 0;
   }

   //--- Met à jour le drawdown
   void UpdateDrawdown(double current_equity, double peak_equity)
   {
      if(peak_equity <= 0) return;

      double dd = (peak_equity - current_equity) / peak_equity * 100.0;
      double dd_amount = peak_equity - current_equity;

      if(dd > m_stats.max_drawdown)
      {
         m_stats.max_drawdown = dd;
         m_stats.max_drawdown_amount = dd_amount;
      }

      // Recalcule le recovery factor
      if(m_stats.max_drawdown_amount > 0)
         m_stats.recovery_factor = m_stats.net_profit / m_stats.max_drawdown_amount;
   }

   //--- Réinitialise les stats journalières
   void ResetDailyStats()
   {
      m_stats.daily_profit = 0;
      m_stats.daily_loss = 0;
   }

   //--- Accesseurs
   TradeStats GetStats() const { return m_stats; }
   int GetTradeCount() const { return m_trade_count; }
   double GetWinRate() const { return m_stats.win_rate; }
   double GetProfitFactor() const { return m_stats.profit_factor; }
   double GetNetProfit() const { return m_stats.net_profit; }
   double GetMaxDrawdown() const { return m_stats.max_drawdown; }
   double GetSharpeRatio() const { return m_stats.sharpe_ratio; }
   double GetDailyProfit() const { return m_stats.daily_profit; }
   double GetDailyLoss() const { return m_stats.daily_loss; }

   //--- Exporte les statistiques complètes
   void ExportStats(string filename = "")
   {
      if(filename == "")
         filename = STATS_FILENAME;

      int handle = FileOpen(filename, FILE_WRITE|FILE_TXT|FILE_ANSI);
      if(handle == INVALID_HANDLE)
      {
         Print("Statistics: Impossible d'exporter vers ", filename);
         return;
      }

      FileWriteString(handle, "=== STATISTIQUES ProTrendEA ===\n\n");
      FileWriteString(handle, StringFormat("Date de génération: %s\n\n", TimeToString(TimeCurrent())));

      FileWriteString(handle, "--- RÉSUMÉ ---\n");
      FileWriteString(handle, StringFormat("Total trades: %d\n", m_stats.total_trades));
      FileWriteString(handle, StringFormat("Trades gagnants: %d\n", m_stats.winning_trades));
      FileWriteString(handle, StringFormat("Trades perdants: %d\n", m_stats.losing_trades));
      FileWriteString(handle, StringFormat("Trades break-even: %d\n\n", m_stats.breakeven_trades));

      FileWriteString(handle, "--- PERFORMANCE ---\n");
      FileWriteString(handle, StringFormat("Win Rate: %.2f%%\n", m_stats.win_rate));
      FileWriteString(handle, StringFormat("Profit Factor: %.2f\n", m_stats.profit_factor));
      FileWriteString(handle, StringFormat("Sharpe Ratio: %.2f\n", m_stats.sharpe_ratio));
      FileWriteString(handle, StringFormat("Recovery Factor: %.2f\n\n", m_stats.recovery_factor));

      FileWriteString(handle, "--- PROFITS ---\n");
      FileWriteString(handle, StringFormat("Profit brut: %.2f\n", m_stats.gross_profit));
      FileWriteString(handle, StringFormat("Perte brute: %.2f\n", m_stats.gross_loss));
      FileWriteString(handle, StringFormat("Profit net: %.2f\n", m_stats.net_profit));
      FileWriteString(handle, StringFormat("Plus grand gain: %.2f\n", m_stats.largest_win));
      FileWriteString(handle, StringFormat("Plus grande perte: %.2f\n", m_stats.largest_loss));
      FileWriteString(handle, StringFormat("Gain moyen: %.2f\n", m_stats.average_win));
      FileWriteString(handle, StringFormat("Perte moyenne: %.2f\n\n", m_stats.average_loss));

      FileWriteString(handle, "--- DRAWDOWN ---\n");
      FileWriteString(handle, StringFormat("Drawdown max: %.2f%%\n", m_stats.max_drawdown));
      FileWriteString(handle, StringFormat("Drawdown max (montant): %.2f\n\n", m_stats.max_drawdown_amount));

      FileWriteString(handle, "--- SÉQUENCES ---\n");
      FileWriteString(handle, StringFormat("Plus longue série gagnante: %d\n", m_stats.max_win_streak));
      FileWriteString(handle, StringFormat("Plus longue série perdante: %d\n", m_stats.max_loss_streak));

      FileClose(handle);
      Print("Statistics: Exporté vers ", filename);
   }

   //--- Génère un résumé texte
   string GetSummary()
   {
      return StringFormat(
         "Trades: %d | WR: %.1f%% | PF: %.2f | Net: %.2f | DD: %.2f%%",
         m_stats.total_trades, m_stats.win_rate, m_stats.profit_factor,
         m_stats.net_profit, m_stats.max_drawdown);
   }
};

#endif // __STATISTICS_MQH__
//+------------------------------------------------------------------+
