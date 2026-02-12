//+------------------------------------------------------------------+
//|                                                  RiskManager.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                     Gestionnaire de risque       |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __RISKMANAGER_MQH__
#define __RISKMANAGER_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>
#include <ProTrendEA/Risk/PositionSizer.mqh>
#include <ProTrendEA/Risk/DrawdownControl.mqh>

//+------------------------------------------------------------------+
//| Classe CRiskManager - Orchestration de la gestion du risque      |
//+------------------------------------------------------------------+
class CRiskManager
{
private:
   CPositionSizer       m_sizer;              // Calculateur de taille
   CDrawdownControl     m_drawdown;           // Contrôle drawdown
   AccountState         m_account;            // État du compte

   //--- Paramètres
   double      m_risk_percent;                // Risque par trade (%)
   int         m_max_open_trades;             // Nombre max de positions
   int         m_max_trades_per_symbol;       // Max positions par symbole
   int         m_max_currency_exposure;       // Max exposition par devise
   double      m_max_daily_loss;              // Perte max journalière (%)
   double      m_max_drawdown;                // Drawdown max (%)

   //--- État
   int         m_current_positions;           // Positions actuelles
   double      m_total_risk_amount;           // Risque total en cours

   //--- Compteurs d'exposition par devise
   int         m_usd_exposure;
   int         m_eur_exposure;
   int         m_gbp_exposure;
   int         m_jpy_exposure;
   int         m_chf_exposure;
   int         m_aud_exposure;
   int         m_cad_exposure;
   int         m_nzd_exposure;

public:
   //--- Constructeur
   CRiskManager()
   {
      m_risk_percent = 1.0;
      m_max_open_trades = 3;
      m_max_trades_per_symbol = 1;
      m_max_currency_exposure = 2;
      m_max_daily_loss = 3.0;
      m_max_drawdown = 10.0;
      m_current_positions = 0;
      m_total_risk_amount = 0;
      ResetExposures();
   }

   //--- Initialisation
   bool Init(double risk_percent, int max_trades, double max_daily_loss, double max_drawdown)
   {
      m_risk_percent = risk_percent;
      m_max_open_trades = max_trades;
      m_max_daily_loss = max_daily_loss;
      m_max_drawdown = max_drawdown;

      m_sizer.Init(risk_percent);
      m_drawdown.Init(max_daily_loss, max_drawdown);

      UpdateAccountState();
      UpdateExposures();

      return true;
   }

   //--- Réinitialise les expositions
   void ResetExposures()
   {
      m_usd_exposure = m_eur_exposure = m_gbp_exposure = 0;
      m_jpy_exposure = m_chf_exposure = m_aud_exposure = 0;
      m_cad_exposure = m_nzd_exposure = 0;
   }

   //--- Met à jour l'état du compte
   void UpdateAccountState()
   {
      m_account.Update();
   }

   //--- Met à jour les expositions par devise
   void UpdateExposures()
   {
      ResetExposures();
      m_current_positions = 0;

      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         if(PositionSelectByTicket(PositionGetTicket(i)))
         {
            string symbol = PositionGetString(POSITION_SYMBOL);
            UpdateCurrencyExposure(symbol);
            m_current_positions++;
         }
      }
   }

   //--- Met à jour l'exposition pour un symbole
   void UpdateCurrencyExposure(string symbol)
   {
      // Extrait les devises du symbole
      string base = StringSubstr(symbol, 0, 3);
      string quote = StringSubstr(symbol, 3, 3);

      IncrementExposure(base);
      IncrementExposure(quote);
   }

   //--- Incrémente l'exposition d'une devise
   void IncrementExposure(string currency)
   {
      if(currency == "USD") m_usd_exposure++;
      else if(currency == "EUR") m_eur_exposure++;
      else if(currency == "GBP") m_gbp_exposure++;
      else if(currency == "JPY") m_jpy_exposure++;
      else if(currency == "CHF") m_chf_exposure++;
      else if(currency == "AUD") m_aud_exposure++;
      else if(currency == "CAD") m_cad_exposure++;
      else if(currency == "NZD") m_nzd_exposure++;
   }

   //--- Obtient l'exposition d'une devise
   int GetCurrencyExposure(string currency)
   {
      if(currency == "USD") return m_usd_exposure;
      if(currency == "EUR") return m_eur_exposure;
      if(currency == "GBP") return m_gbp_exposure;
      if(currency == "JPY") return m_jpy_exposure;
      if(currency == "CHF") return m_chf_exposure;
      if(currency == "AUD") return m_aud_exposure;
      if(currency == "CAD") return m_cad_exposure;
      if(currency == "NZD") return m_nzd_exposure;
      return 0;
   }

   //--- Vérifie si un nouveau trade est autorisé
   bool CanOpenNewTrade(string symbol, ulong magic)
   {
      UpdateAccountState();
      UpdateExposures();

      // Vérifie le drawdown et la perte journalière
      if(!m_drawdown.IsTradingAllowed())
         return false;

      // Vérifie le nombre maximum de positions
      if(m_current_positions >= m_max_open_trades)
         return false;

      // Vérifie les positions existantes sur ce symbole
      if(CountPositionsOnSymbol(symbol, magic) >= m_max_trades_per_symbol)
         return false;

      // Vérifie l'exposition par devise
      string base = StringSubstr(symbol, 0, 3);
      string quote = StringSubstr(symbol, 3, 3);

      if(GetCurrencyExposure(base) >= m_max_currency_exposure)
         return false;
      if(GetCurrencyExposure(quote) >= m_max_currency_exposure)
         return false;

      return true;
   }

   //--- Compte les positions sur un symbole
   int CountPositionsOnSymbol(string symbol, ulong magic)
   {
      int count = 0;
      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         if(PositionSelectByTicket(PositionGetTicket(i)))
         {
            if(PositionGetString(POSITION_SYMBOL) == symbol &&
               PositionGetInteger(POSITION_MAGIC) == magic)
               count++;
         }
      }
      return count;
   }

   //--- Vérifie la corrélation avec les positions existantes
   bool CheckCorrelation(string symbol, ENUM_SIGNAL_DIRECTION direction)
   {
      // Trouve l'index du symbole
      int symbol_index = -1;
      for(int i = 0; i < PAIR_COUNT; i++)
      {
         if(SYMBOL_NAMES[i] == symbol)
         {
            symbol_index = i;
            break;
         }
      }

      if(symbol_index < 0)
         return true; // Symbole non géré, autorise

      // Vérifie les positions existantes
      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         if(PositionSelectByTicket(PositionGetTicket(i)))
         {
            string pos_symbol = PositionGetString(POSITION_SYMBOL);
            ENUM_POSITION_TYPE pos_type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);

            // Trouve l'index du symbole de la position
            int pos_index = -1;
            for(int j = 0; j < PAIR_COUNT; j++)
            {
               if(SYMBOL_NAMES[j] == pos_symbol)
               {
                  pos_index = j;
                  break;
               }
            }

            if(pos_index >= 0 && pos_index != symbol_index)
            {
               int correlation = PAIR_CORRELATIONS[symbol_index][pos_index];

               // Si corrélé positivement, évite les directions opposées
               if(correlation == 1)
               {
                  if((direction == SIGNAL_BUY && pos_type == POSITION_TYPE_SELL) ||
                     (direction == SIGNAL_SELL && pos_type == POSITION_TYPE_BUY))
                     return false;
               }
               // Si corrélé négativement, évite les mêmes directions
               else if(correlation == -1)
               {
                  if((direction == SIGNAL_BUY && pos_type == POSITION_TYPE_BUY) ||
                     (direction == SIGNAL_SELL && pos_type == POSITION_TYPE_SELL))
                     return false;
               }
            }
         }
      }

      return true;
   }

   //--- Calcule la taille de lot pour un trade
   double CalculateLotSize(string symbol, double entry_price, double stop_loss)
   {
      // Applique le multiplicateur de risque selon le drawdown
      double risk_mult = m_drawdown.GetRiskMultiplier();
      double adjusted_risk = m_risk_percent * risk_mult;

      m_sizer.SetRiskPercent(adjusted_risk);

      double lot = m_sizer.CalculateLotSize(symbol, entry_price, stop_loss, m_account.balance);

      // Vérifie la marge
      ENUM_ORDER_TYPE order_type = (entry_price > stop_loss) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
      if(!m_sizer.CheckMargin(symbol, lot, order_type))
      {
         lot = m_sizer.GetMaxLotByMargin(symbol, order_type);
      }

      return lot;
   }

   //--- Calcule les niveaux SL/TP basés sur ATR
   void CalculateSLTP(string symbol, double entry_price, double atr_value,
                      double sl_mult, double tp_mult,
                      ENUM_SIGNAL_DIRECTION direction,
                      double &stop_loss, double &take_profit)
   {
      double sl_distance = atr_value * sl_mult;
      double tp_distance = atr_value * tp_mult;

      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);

      if(direction == SIGNAL_BUY)
      {
         stop_loss = NormalizeDouble(entry_price - sl_distance, digits);
         take_profit = NormalizeDouble(entry_price + tp_distance, digits);
      }
      else
      {
         stop_loss = NormalizeDouble(entry_price + sl_distance, digits);
         take_profit = NormalizeDouble(entry_price - tp_distance, digits);
      }
   }

   //--- Accesseurs
   CDrawdownControl* GetDrawdownControl() { return &m_drawdown; }
   CPositionSizer* GetPositionSizer() { return &m_sizer; }
   AccountState GetAccountState() { return m_account; }
   int GetCurrentPositions() const { return m_current_positions; }
   bool IsTradingAllowed() { return m_drawdown.IsTradingAllowed(); }
   double GetCurrentDrawdown() { return m_drawdown.GetCurrentDrawdown(); }
   double GetDailyLoss() { return m_drawdown.GetDailyLoss(); }

   //--- Génère un rapport de status
   string GetStatusReport()
   {
      return StringFormat(
         "Risk | Positions: %d/%d | DD: %.2f%% | Daily: %.2f%% | Trading: %s",
         m_current_positions, m_max_open_trades,
         m_drawdown.GetCurrentDrawdown(),
         m_drawdown.GetDailyLoss(),
         m_drawdown.IsTradingAllowed() ? "OK" : "STOP");
   }
};

#endif // __RISKMANAGER_MQH__
//+------------------------------------------------------------------+
