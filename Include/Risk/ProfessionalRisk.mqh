//+------------------------------------------------------------------+
//|                                              ProfessionalRisk.mqh |
//|                                    ProTrendEA - Trading Robot     |
//|           Méthodes de gestion de risque des traders millionnaires |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "2.00"
#property strict

#ifndef __PROFESSIONALRISK_MQH__
#define __PROFESSIONALRISK_MQH__

//+------------------------------------------------------------------+
//| Énumération pour le grade des setups                              |
//+------------------------------------------------------------------+
enum ENUM_SETUP_GRADE
{
   SETUP_GRADE_A_PLUS,    // A+ : Setup parfait, tous les critères
   SETUP_GRADE_A,         // A  : Très bon setup
   SETUP_GRADE_B,         // B  : Setup correct
   SETUP_GRADE_C,         // C  : Setup faible - NE PAS TRADER
   SETUP_GRADE_D          // D  : Mauvais setup - ÉVITER
};

//+------------------------------------------------------------------+
//| Classe CProfessionalRisk - Gestion PRO du risque                  |
//+------------------------------------------------------------------+
class CProfessionalRisk
{
private:
   //=== PARAMÈTRES ANTI-OVERTRADING ===
   int         m_max_trades_per_day;        // Max trades par jour
   int         m_max_trades_per_week;       // Max trades par semaine
   int         m_min_minutes_between_trades; // Minutes min entre trades
   datetime    m_last_trade_time;           // Heure du dernier trade

   //=== PROTECTION PERTES CONSÉCUTIVES ===
   int         m_max_consecutive_losses;    // Max pertes consécutives
   int         m_current_consecutive_losses; // Pertes consécutives actuelles
   int         m_cooldown_after_losses;     // Minutes de pause après pertes max
   datetime    m_cooldown_until;            // Pause jusqu'à cette heure

   //=== RÉDUCTION PROGRESSIVE ===
   double      m_base_risk_percent;         // Risque de base
   double      m_current_risk_percent;      // Risque actuel (ajusté)
   double      m_risk_reduction_per_loss;   // Réduction par perte (%)
   double      m_min_risk_percent;          // Risque minimum

   //=== RR MINIMUM OBLIGATOIRE ===
   double      m_min_rr_ratio;              // Ratio RR minimum (ex: 2.0)

   //=== SESSION TRADING ===
   bool        m_session_filter_enabled;    // Filtrer par session
   int         m_london_start_hour;         // Début Londres (UTC)
   int         m_london_end_hour;           // Fin Londres (UTC)
   int         m_ny_start_hour;             // Début NY (UTC)
   int         m_ny_end_hour;               // Fin NY (UTC)

   //=== OBJECTIFS ===
   double      m_daily_profit_target;       // Objectif profit journalier (%)
   double      m_weekly_profit_target;      // Objectif profit hebdo (%)
   bool        m_stop_on_daily_target;      // Arrêter si objectif atteint

   //=== GRADE MINIMUM ===
   ENUM_SETUP_GRADE m_min_setup_grade;      // Grade minimum pour trader

   //=== COMPTEURS ===
   int         m_trades_today;              // Trades aujourd'hui
   int         m_trades_this_week;          // Trades cette semaine
   datetime    m_day_start;                 // Début du jour
   datetime    m_week_start;                // Début de la semaine
   double      m_daily_profit;              // Profit du jour
   double      m_starting_balance;          // Balance au début du jour

public:
   //+------------------------------------------------------------------+
   //| Constructeur avec valeurs par défaut PRO                         |
   //+------------------------------------------------------------------+
   CProfessionalRisk()
   {
      // Anti-overtrading (comme les pros: qualité > quantité)
      m_max_trades_per_day = 3;
      m_max_trades_per_week = 10;
      m_min_minutes_between_trades = 60;  // 1h minimum entre trades
      m_last_trade_time = 0;

      // Protection pertes consécutives
      m_max_consecutive_losses = 3;
      m_current_consecutive_losses = 0;
      m_cooldown_after_losses = 240;      // 4h de pause après 3 pertes
      m_cooldown_until = 0;

      // Réduction progressive (méthode des pros)
      m_base_risk_percent = 1.0;
      m_current_risk_percent = 1.0;
      m_risk_reduction_per_loss = 0.25;   // -0.25% par perte
      m_min_risk_percent = 0.25;

      // RR minimum (RÈGLE D'OR)
      m_min_rr_ratio = 2.0;               // Minimum 1:2

      // Sessions (Londres + NY = meilleure liquidité)
      m_session_filter_enabled = true;
      m_london_start_hour = 8;            // 8h UTC
      m_london_end_hour = 16;             // 16h UTC
      m_ny_start_hour = 13;               // 13h UTC
      m_ny_end_hour = 21;                 // 21h UTC

      // Objectifs
      m_daily_profit_target = 2.0;        // 2% par jour max
      m_weekly_profit_target = 5.0;       // 5% par semaine max
      m_stop_on_daily_target = true;

      // Grade minimum
      m_min_setup_grade = SETUP_GRADE_A;  // Seulement A ou A+

      // Compteurs
      m_trades_today = 0;
      m_trades_this_week = 0;
      m_day_start = 0;
      m_week_start = 0;
      m_daily_profit = 0;
      m_starting_balance = 0;
   }

   //+------------------------------------------------------------------+
   //| Initialisation                                                    |
   //+------------------------------------------------------------------+
   void Init(double base_risk, int max_daily_trades, int max_weekly_trades,
             double min_rr, int max_consec_losses, bool session_filter)
   {
      m_base_risk_percent = base_risk;
      m_current_risk_percent = base_risk;
      m_max_trades_per_day = max_daily_trades;
      m_max_trades_per_week = max_weekly_trades;
      m_min_rr_ratio = min_rr;
      m_max_consecutive_losses = max_consec_losses;
      m_session_filter_enabled = session_filter;

      ResetDailyCounters();
      ResetWeeklyCounters();

      m_starting_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   }

   //+------------------------------------------------------------------+
   //| Réinitialise les compteurs journaliers                           |
   //+------------------------------------------------------------------+
   void ResetDailyCounters()
   {
      MqlDateTime dt;
      TimeCurrent(dt);
      dt.hour = 0;
      dt.min = 0;
      dt.sec = 0;
      m_day_start = StructToTime(dt);

      m_trades_today = 0;
      m_daily_profit = 0;
      m_starting_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   }

   //+------------------------------------------------------------------+
   //| Réinitialise les compteurs hebdomadaires                         |
   //+------------------------------------------------------------------+
   void ResetWeeklyCounters()
   {
      MqlDateTime dt;
      TimeCurrent(dt);
      // Trouve le lundi de cette semaine
      int days_since_monday = dt.day_of_week == 0 ? 6 : dt.day_of_week - 1;
      dt.hour = 0;
      dt.min = 0;
      dt.sec = 0;
      m_week_start = StructToTime(dt) - days_since_monday * 86400;

      m_trades_this_week = 0;
   }

   //+------------------------------------------------------------------+
   //| Vérifie si c'est un nouveau jour/semaine                         |
   //+------------------------------------------------------------------+
   void CheckNewPeriod()
   {
      MqlDateTime current_dt, day_dt, week_dt;
      TimeCurrent(current_dt);
      TimeToStruct(m_day_start, day_dt);
      TimeToStruct(m_week_start, week_dt);

      // Nouveau jour?
      if(current_dt.day != day_dt.day || current_dt.mon != day_dt.mon)
      {
         ResetDailyCounters();
         // Réinitialise aussi le risque si nouvelle journée
         m_current_risk_percent = m_base_risk_percent;
         m_current_consecutive_losses = 0;
      }

      // Nouvelle semaine?
      if(current_dt.day_of_week == 1 && week_dt.day_of_week != 1)
      {
         ResetWeeklyCounters();
      }
   }

   //+------------------------------------------------------------------+
   //| VÉRIFICATION PRINCIPALE - Peut-on trader?                        |
   //+------------------------------------------------------------------+
   bool CanTrade(string &reason)
   {
      CheckNewPeriod();

      // 1. Vérifier le cooldown après pertes
      if(TimeCurrent() < m_cooldown_until)
      {
         reason = StringFormat("Cooldown actif jusqu'à %s (après %d pertes)",
                               TimeToString(m_cooldown_until, TIME_MINUTES),
                               m_max_consecutive_losses);
         return false;
      }

      // 2. Vérifier le nombre de trades journaliers
      if(m_trades_today >= m_max_trades_per_day)
      {
         reason = StringFormat("Max trades/jour atteint (%d/%d)",
                               m_trades_today, m_max_trades_per_day);
         return false;
      }

      // 3. Vérifier le nombre de trades hebdomadaires
      if(m_trades_this_week >= m_max_trades_per_week)
      {
         reason = StringFormat("Max trades/semaine atteint (%d/%d)",
                               m_trades_this_week, m_max_trades_per_week);
         return false;
      }

      // 4. Vérifier le temps minimum entre trades
      if(m_last_trade_time > 0)
      {
         int minutes_elapsed = (int)((TimeCurrent() - m_last_trade_time) / 60);
         if(minutes_elapsed < m_min_minutes_between_trades)
         {
            reason = StringFormat("Attendre %d min (patience: %d/%d min)",
                                  m_min_minutes_between_trades - minutes_elapsed,
                                  minutes_elapsed, m_min_minutes_between_trades);
            return false;
         }
      }

      // 5. Vérifier l'objectif journalier atteint
      if(m_stop_on_daily_target)
      {
         double current_balance = AccountInfoDouble(ACCOUNT_BALANCE);
         double daily_pct = ((current_balance - m_starting_balance) / m_starting_balance) * 100;

         if(daily_pct >= m_daily_profit_target)
         {
            reason = StringFormat("Objectif journalier atteint! (%.2f%% >= %.2f%%)",
                                  daily_pct, m_daily_profit_target);
            return false;
         }
      }

      // 6. Vérifier la session de trading
      if(m_session_filter_enabled && !IsInTradingSession())
      {
         reason = "Hors session de trading (Londres/NY)";
         return false;
      }

      reason = "OK";
      return true;
   }

   //+------------------------------------------------------------------+
   //| Vérifie si on est dans une session de trading                    |
   //+------------------------------------------------------------------+
   bool IsInTradingSession()
   {
      MqlDateTime dt;
      TimeGMT(dt);
      int hour = dt.hour;

      // Session Londres: 8h-16h UTC
      bool in_london = (hour >= m_london_start_hour && hour < m_london_end_hour);

      // Session NY: 13h-21h UTC
      bool in_ny = (hour >= m_ny_start_hour && hour < m_ny_end_hour);

      // Overlap Londres/NY: 13h-16h UTC (meilleur moment!)
      return in_london || in_ny;
   }

   //+------------------------------------------------------------------+
   //| Vérifie le ratio Risk/Reward                                     |
   //+------------------------------------------------------------------+
   bool CheckRiskReward(double entry, double sl, double tp, string &reason)
   {
      double risk = MathAbs(entry - sl);
      double reward = MathAbs(tp - entry);

      if(risk <= 0)
      {
         reason = "Stop loss invalide";
         return false;
      }

      double rr_ratio = reward / risk;

      if(rr_ratio < m_min_rr_ratio)
      {
         reason = StringFormat("RR insuffisant: %.2f < %.2f minimum",
                               rr_ratio, m_min_rr_ratio);
         return false;
      }

      reason = StringFormat("RR OK: %.2f", rr_ratio);
      return true;
   }

   //+------------------------------------------------------------------+
   //| Calcule le grade d'un setup                                      |
   //+------------------------------------------------------------------+
   ENUM_SETUP_GRADE CalculateSetupGrade(int confluence_score, double ml_confidence,
                                         bool trend_aligned, bool session_optimal)
   {
      int grade_points = 0;

      // Score de confluence (0-40 points)
      if(confluence_score >= 80) grade_points += 40;
      else if(confluence_score >= 70) grade_points += 30;
      else if(confluence_score >= 60) grade_points += 20;
      else if(confluence_score >= 50) grade_points += 10;

      // Confiance ML (0-30 points)
      if(ml_confidence >= 0.85) grade_points += 30;
      else if(ml_confidence >= 0.75) grade_points += 20;
      else if(ml_confidence >= 0.65) grade_points += 10;

      // Alignement tendance (0-15 points)
      if(trend_aligned) grade_points += 15;

      // Session optimale (0-15 points)
      if(session_optimal) grade_points += 15;

      // Convertit en grade
      if(grade_points >= 90) return SETUP_GRADE_A_PLUS;
      if(grade_points >= 75) return SETUP_GRADE_A;
      if(grade_points >= 55) return SETUP_GRADE_B;
      if(grade_points >= 35) return SETUP_GRADE_C;
      return SETUP_GRADE_D;
   }

   //+------------------------------------------------------------------+
   //| Vérifie si le setup est assez bon                                |
   //+------------------------------------------------------------------+
   bool IsSetupGoodEnough(ENUM_SETUP_GRADE grade, string &reason)
   {
      if(grade > m_min_setup_grade)  // Les grades sont ordonnés: A+ < A < B < C < D
      {
         reason = StringFormat("Setup grade %s insuffisant (minimum: %s)",
                               GradeToString(grade), GradeToString(m_min_setup_grade));
         return false;
      }

      reason = StringFormat("Setup grade %s OK", GradeToString(grade));
      return true;
   }

   //+------------------------------------------------------------------+
   //| Convertit un grade en string                                     |
   //+------------------------------------------------------------------+
   string GradeToString(ENUM_SETUP_GRADE grade)
   {
      switch(grade)
      {
         case SETUP_GRADE_A_PLUS: return "A+";
         case SETUP_GRADE_A: return "A";
         case SETUP_GRADE_B: return "B";
         case SETUP_GRADE_C: return "C";
         case SETUP_GRADE_D: return "D";
      }
      return "?";
   }

   //+------------------------------------------------------------------+
   //| Obtient le risque actuel ajusté                                  |
   //+------------------------------------------------------------------+
   double GetAdjustedRisk()
   {
      return m_current_risk_percent;
   }

   //+------------------------------------------------------------------+
   //| Enregistre un trade ouvert                                       |
   //+------------------------------------------------------------------+
   void OnTradeOpened()
   {
      m_trades_today++;
      m_trades_this_week++;
      m_last_trade_time = TimeCurrent();
   }

   //+------------------------------------------------------------------+
   //| Enregistre un trade fermé                                        |
   //+------------------------------------------------------------------+
   void OnTradeClosed(double profit)
   {
      if(profit < 0)
      {
         // PERTE
         m_current_consecutive_losses++;

         // Réduit le risque après chaque perte
         m_current_risk_percent -= m_risk_reduction_per_loss;
         m_current_risk_percent = MathMax(m_current_risk_percent, m_min_risk_percent);

         // Active le cooldown si max pertes atteint
         if(m_current_consecutive_losses >= m_max_consecutive_losses)
         {
            m_cooldown_until = TimeCurrent() + m_cooldown_after_losses * 60;
            Print("*** COOLDOWN ACTIVÉ: ", m_cooldown_after_losses, " minutes après ",
                  m_max_consecutive_losses, " pertes consécutives ***");
         }
      }
      else if(profit > 0)
      {
         // GAIN
         m_current_consecutive_losses = 0;

         // Restaure progressivement le risque après un gain
         m_current_risk_percent += m_risk_reduction_per_loss / 2;
         m_current_risk_percent = MathMin(m_current_risk_percent, m_base_risk_percent);
      }

      m_daily_profit += profit;
   }

   //+------------------------------------------------------------------+
   //| Rapport de statut PRO                                            |
   //+------------------------------------------------------------------+
   string GetProStatusReport()
   {
      string session = IsInTradingSession() ? "ACTIVE" : "FERMEE";

      double current_balance = AccountInfoDouble(ACCOUNT_BALANCE);
      double daily_pct = m_starting_balance > 0 ?
                         ((current_balance - m_starting_balance) / m_starting_balance) * 100 : 0;

      return StringFormat(
         "PRO | Trades: %d/%d jour, %d/%d sem | Risque: %.2f%% | Pertes consec: %d/%d | Session: %s | P&L jour: %.2f%%",
         m_trades_today, m_max_trades_per_day,
         m_trades_this_week, m_max_trades_per_week,
         m_current_risk_percent,
         m_current_consecutive_losses, m_max_consecutive_losses,
         session, daily_pct);
   }

   //+------------------------------------------------------------------+
   //| Setters pour les paramètres                                      |
   //+------------------------------------------------------------------+
   void SetMaxTradesPerDay(int value) { m_max_trades_per_day = value; }
   void SetMaxTradesPerWeek(int value) { m_max_trades_per_week = value; }
   void SetMinMinutesBetweenTrades(int value) { m_min_minutes_between_trades = value; }
   void SetMaxConsecutiveLosses(int value) { m_max_consecutive_losses = value; }
   void SetCooldownMinutes(int value) { m_cooldown_after_losses = value; }
   void SetMinRRRatio(double value) { m_min_rr_ratio = value; }
   void SetSessionFilter(bool value) { m_session_filter_enabled = value; }
   void SetDailyProfitTarget(double value) { m_daily_profit_target = value; }
   void SetStopOnDailyTarget(bool value) { m_stop_on_daily_target = value; }
   void SetMinSetupGrade(ENUM_SETUP_GRADE value) { m_min_setup_grade = value; }

   //+------------------------------------------------------------------+
   //| Getters                                                          |
   //+------------------------------------------------------------------+
   int GetTradesToday() const { return m_trades_today; }
   int GetTradesThisWeek() const { return m_trades_this_week; }
   int GetConsecutiveLosses() const { return m_current_consecutive_losses; }
   bool IsInCooldown() const { return TimeCurrent() < m_cooldown_until; }
   double GetMinRRRatio() const { return m_min_rr_ratio; }
};

#endif // __PROFESSIONALRISK_MQH__
//+------------------------------------------------------------------+
