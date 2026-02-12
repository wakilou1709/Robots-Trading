//+------------------------------------------------------------------+
//|                                                PositionSizer.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                  Calcul de la taille de position |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __POSITIONSIZER_MQH__
#define __POSITIONSIZER_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CPositionSizer - Calcul de la taille de lot optimale      |
//+------------------------------------------------------------------+
class CPositionSizer
{
private:
   double      m_risk_percent;        // Risque en % du capital
   double      m_max_risk_amount;     // Risque maximum en devise
   double      m_min_lot;             // Lot minimum
   double      m_max_lot;             // Lot maximum
   double      m_lot_step;            // Incrément de lot

public:
   //--- Constructeur
   CPositionSizer()
   {
      m_risk_percent = 1.0;
      m_max_risk_amount = 0;
      m_min_lot = 0.01;
      m_max_lot = 100.0;
      m_lot_step = 0.01;
   }

   //--- Initialisation
   void Init(double risk_percent, double max_risk_amount = 0)
   {
      m_risk_percent = risk_percent;
      m_max_risk_amount = max_risk_amount;
   }

   //--- Configure les limites de lot pour un symbole
   void SetLotLimits(double min_lot, double max_lot, double step)
   {
      m_min_lot = min_lot;
      m_max_lot = max_lot;
      m_lot_step = step;
   }

   //--- Calcule le montant du risque
   double CalculateRiskAmount(double account_balance)
   {
      double risk = account_balance * m_risk_percent / 100.0;

      // Limite le risque maximum si défini
      if(m_max_risk_amount > 0 && risk > m_max_risk_amount)
         risk = m_max_risk_amount;

      return risk;
   }

   //--- Calcule la taille de lot basée sur le risque
   double CalculateLotSize(string symbol, double entry_price, double stop_loss,
                           double account_balance = 0)
   {
      // Utilise le solde du compte si non spécifié
      if(account_balance <= 0)
         account_balance = AccountInfoDouble(ACCOUNT_BALANCE);

      // Calcule le risque en devise du compte
      double risk_amount = CalculateRiskAmount(account_balance);

      // Récupère les infos du symbole
      double tick_size = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_SIZE);
      double tick_value = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_VALUE);
      double point = SymbolInfoDouble(symbol, SYMBOL_POINT);
      double contract_size = SymbolInfoDouble(symbol, SYMBOL_TRADE_CONTRACT_SIZE);

      if(tick_size <= 0 || tick_value <= 0)
      {
         Print("PositionSizer: Impossible d'obtenir les infos de ", symbol);
         return m_min_lot;
      }

      // Calcule la distance du stop en ticks
      double sl_distance = MathAbs(entry_price - stop_loss);
      double sl_ticks = sl_distance / tick_size;

      if(sl_ticks <= 0)
      {
         Print("PositionSizer: Distance SL invalide");
         return m_min_lot;
      }

      // Calcule la valeur du risque par lot
      double risk_per_lot = sl_ticks * tick_value;

      if(risk_per_lot <= 0)
      {
         Print("PositionSizer: Risque par lot invalide");
         return m_min_lot;
      }

      // Calcule la taille de lot
      double lot_size = risk_amount / risk_per_lot;

      // Normalise le lot
      lot_size = NormalizeLot(lot_size, symbol);

      return lot_size;
   }

   //--- Normalise le lot selon les contraintes du symbole
   double NormalizeLot(double lot, string symbol = "")
   {
      // Récupère les limites du symbole si spécifié
      if(symbol != "")
      {
         m_min_lot = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);
         m_max_lot = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MAX);
         m_lot_step = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);
      }

      // Applique les limites
      lot = MathMax(lot, m_min_lot);
      lot = MathMin(lot, m_max_lot);

      // Arrondit au step
      if(m_lot_step > 0)
         lot = MathFloor(lot / m_lot_step) * m_lot_step;

      return NormalizeDouble(lot, 2);
   }

   //--- Calcule le lot avec la formule de Kelly modifiée
   double CalculateKellyLot(string symbol, double entry_price, double stop_loss,
                            double win_rate, double avg_win, double avg_loss,
                            double account_balance = 0)
   {
      // Formule de Kelly: f* = (bp - q) / b
      // où b = ratio gain/perte moyen, p = probabilité de gain, q = 1-p

      if(avg_loss == 0 || win_rate <= 0 || win_rate >= 100)
         return CalculateLotSize(symbol, entry_price, stop_loss, account_balance);

      double p = win_rate / 100.0;
      double q = 1.0 - p;
      double b = MathAbs(avg_win / avg_loss);

      double kelly = (b * p - q) / b;

      // Kelly fractionnelle (on utilise 25% du Kelly pour réduire le risque)
      kelly = kelly * 0.25;

      // Limite le Kelly entre 0.5% et 5%
      kelly = MathMax(0.005, MathMin(0.05, kelly));

      // Sauvegarde le risque actuel
      double original_risk = m_risk_percent;

      // Utilise le Kelly comme risque
      m_risk_percent = kelly * 100.0;
      double lot = CalculateLotSize(symbol, entry_price, stop_loss, account_balance);

      // Restaure le risque original
      m_risk_percent = original_risk;

      return lot;
   }

   //--- Calcule la valeur du pip pour un symbole
   double GetPipValue(string symbol, double lot_size = 1.0)
   {
      double tick_size = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_SIZE);
      double tick_value = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_VALUE);
      double point = SymbolInfoDouble(symbol, SYMBOL_POINT);

      if(tick_size <= 0) return 0;

      // Pour la plupart des paires Forex, 1 pip = 10 points (5 décimales)
      // ou 1 pip = 1 point (2-3 décimales pour JPY)
      double pip_size = point * 10;
      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
      if(digits == 2 || digits == 3)
         pip_size = point;

      double ticks_per_pip = pip_size / tick_size;
      return tick_value * ticks_per_pip * lot_size;
   }

   //--- Calcule le nombre de pips jusqu'au SL
   double GetSLPips(string symbol, double entry_price, double stop_loss)
   {
      double point = SymbolInfoDouble(symbol, SYMBOL_POINT);
      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);

      double pip_size = point * 10;
      if(digits == 2 || digits == 3)
         pip_size = point;

      return MathAbs(entry_price - stop_loss) / pip_size;
   }

   //--- Vérifie si la marge est suffisante
   bool CheckMargin(string symbol, double lot_size, ENUM_ORDER_TYPE order_type)
   {
      double margin_required;

      if(!OrderCalcMargin(order_type, symbol, lot_size,
         SymbolInfoDouble(symbol, SYMBOL_ASK), margin_required))
         return false;

      double free_margin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);

      // Garde une marge de sécurité de 50%
      return (margin_required * 1.5 < free_margin);
   }

   //--- Calcule le lot maximum possible avec la marge disponible
   double GetMaxLotByMargin(string symbol, ENUM_ORDER_TYPE order_type)
   {
      double free_margin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
      double margin_per_lot;

      if(!OrderCalcMargin(order_type, symbol, 1.0,
         SymbolInfoDouble(symbol, SYMBOL_ASK), margin_per_lot))
         return m_min_lot;

      if(margin_per_lot <= 0)
         return m_min_lot;

      // Utilise 80% de la marge libre maximum
      double max_lot = (free_margin * 0.8) / margin_per_lot;

      return NormalizeLot(max_lot, symbol);
   }

   //--- Accesseurs
   double GetRiskPercent() const { return m_risk_percent; }
   void SetRiskPercent(double risk) { m_risk_percent = risk; }
};

#endif // __POSITIONSIZER_MQH__
//+------------------------------------------------------------------+
