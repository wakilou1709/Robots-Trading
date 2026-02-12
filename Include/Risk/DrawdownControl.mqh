//+------------------------------------------------------------------+
//|                                             DrawdownControl.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                    Contrôle du drawdown          |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __DRAWDOWNCONTROL_MQH__
#define __DRAWDOWNCONTROL_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CDrawdownControl - Gestion du drawdown                    |
//+------------------------------------------------------------------+
class CDrawdownControl
{
private:
   double      m_max_daily_loss;        // Perte max journalière (%)
   double      m_max_drawdown;          // Drawdown max total (%)
   double      m_warning_drawdown;      // Seuil d'avertissement (%)
   double      m_peak_equity;           // Plus haute équité
   double      m_daily_start_balance;   // Solde début de journée
   datetime    m_current_day;           // Jour courant
   bool        m_daily_limit_hit;       // Limite journalière atteinte
   bool        m_drawdown_limit_hit;    // Limite drawdown atteinte
   bool        m_trading_paused;        // Trading en pause

public:
   //--- Constructeur
   CDrawdownControl()
   {
      m_max_daily_loss = 3.0;
      m_max_drawdown = 10.0;
      m_warning_drawdown = 7.0;
      m_peak_equity = 0;
      m_daily_start_balance = 0;
      m_current_day = 0;
      m_daily_limit_hit = false;
      m_drawdown_limit_hit = false;
      m_trading_paused = false;
   }

   //--- Initialisation
   void Init(double max_daily_loss, double max_drawdown)
   {
      m_max_daily_loss = max_daily_loss;
      m_max_drawdown = max_drawdown;
      m_warning_drawdown = max_drawdown * 0.7; // 70% du max

      // Initialise avec les valeurs actuelles
      m_peak_equity = AccountInfoDouble(ACCOUNT_EQUITY);
      m_daily_start_balance = AccountInfoDouble(ACCOUNT_BALANCE);
      m_current_day = GetDayStart(TimeCurrent());
   }

   //--- Obtient le début du jour
   datetime GetDayStart(datetime time)
   {
      MqlDateTime dt;
      TimeToStruct(time, dt);
      dt.hour = 0;
      dt.min = 0;
      dt.sec = 0;
      return StructToTime(dt);
   }

   //--- Vérifie si c'est un nouveau jour
   void CheckNewDay()
   {
      datetime today = GetDayStart(TimeCurrent());

      if(today != m_current_day)
      {
         // Nouveau jour - réinitialise les limites journalières
         m_current_day = today;
         m_daily_start_balance = AccountInfoDouble(ACCOUNT_BALANCE);
         m_daily_limit_hit = false;

         // Ne réinitialise pas le drawdown limit
         // Le trading reprend seulement si le DD est repassé sous le seuil
         if(!m_drawdown_limit_hit)
            m_trading_paused = false;
      }
   }

   //--- Met à jour le pic d'équité
   void UpdatePeakEquity(double current_equity)
   {
      if(current_equity > m_peak_equity)
         m_peak_equity = current_equity;
   }

   //--- Calcule le drawdown actuel
   double GetCurrentDrawdown()
   {
      double equity = AccountInfoDouble(ACCOUNT_EQUITY);
      UpdatePeakEquity(equity);

      if(m_peak_equity <= 0)
         return 0;

      return (m_peak_equity - equity) / m_peak_equity * 100.0;
   }

   //--- Calcule la perte journalière
   double GetDailyLoss()
   {
      CheckNewDay();

      double equity = AccountInfoDouble(ACCOUNT_EQUITY);
      double loss = m_daily_start_balance - equity;

      if(loss <= 0)
         return 0;

      return loss / m_daily_start_balance * 100.0;
   }

   //--- Vérifie si le trading est autorisé
   bool IsTradingAllowed()
   {
      CheckNewDay();

      if(m_trading_paused)
         return false;

      double daily_loss = GetDailyLoss();
      double current_dd = GetCurrentDrawdown();

      // Vérifie la limite journalière
      if(daily_loss >= m_max_daily_loss)
      {
         m_daily_limit_hit = true;
         m_trading_paused = true;
         return false;
      }

      // Vérifie le drawdown maximum
      if(current_dd >= m_max_drawdown)
      {
         m_drawdown_limit_hit = true;
         m_trading_paused = true;
         return false;
      }

      return true;
   }

   //--- Vérifie s'il y a un avertissement de drawdown
   bool IsDrawdownWarning()
   {
      return GetCurrentDrawdown() >= m_warning_drawdown;
   }

   //--- Réinitialise le pic d'équité (après récupération)
   void ResetPeakEquity()
   {
      m_peak_equity = AccountInfoDouble(ACCOUNT_EQUITY);
      m_drawdown_limit_hit = false;
      m_trading_paused = false;
   }

   //--- Force la reprise du trading (avec prudence)
   void ForceResume()
   {
      m_trading_paused = false;
      m_daily_limit_hit = false;
      m_drawdown_limit_hit = false;
   }

   //--- Ajuste le risque en fonction du drawdown
   double GetRiskMultiplier()
   {
      double dd = GetCurrentDrawdown();

      // Réduction progressive du risque avec le drawdown
      if(dd >= m_warning_drawdown)
         return 0.5;  // 50% du risque normal
      else if(dd >= m_warning_drawdown * 0.5)
         return 0.75; // 75% du risque normal
      else
         return 1.0;  // 100% du risque normal
   }

   //--- Accesseurs
   bool IsDailyLimitHit() const { return m_daily_limit_hit; }
   bool IsDrawdownLimitHit() const { return m_drawdown_limit_hit; }
   bool IsTradingPaused() const { return m_trading_paused; }
   double GetPeakEquity() const { return m_peak_equity; }
   double GetMaxDailyLoss() const { return m_max_daily_loss; }
   double GetMaxDrawdown() const { return m_max_drawdown; }
   double GetDailyStartBalance() const { return m_daily_start_balance; }

   //--- Génère un rapport de status
   string GetStatusReport()
   {
      return StringFormat(
         "DD Control | Daily Loss: %.2f%% (max %.2f%%) | DD: %.2f%% (max %.2f%%) | Trading: %s",
         GetDailyLoss(), m_max_daily_loss,
         GetCurrentDrawdown(), m_max_drawdown,
         m_trading_paused ? "PAUSE" : "OK");
   }
};

#endif // __DRAWDOWNCONTROL_MQH__
//+------------------------------------------------------------------+
