//+------------------------------------------------------------------+
//|                                                TradeExecutor.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                       Exécution des ordres       |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __TRADEEXECUTOR_MQH__
#define __TRADEEXECUTOR_MQH__

#include <Trade/Trade.mqh>
#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CTradeExecutor - Gestion des ordres                       |
//+------------------------------------------------------------------+
class CTradeExecutor
{
private:
   CTrade         m_trade;              // Objet trade MQL5
   int            m_slippage;           // Slippage autorisé
   int            m_max_retries;        // Tentatives max
   int            m_retry_delay_ms;     // Délai entre tentatives

   //--- Trailing stop
   bool           m_use_trailing;       // Utiliser trailing
   double         m_trail_atr_mult_1;   // Multiplicateur phase 1
   double         m_trail_atr_mult_2;   // Multiplicateur phase 2

public:
   //--- Constructeur
   CTradeExecutor()
   {
      m_slippage = 10;
      m_max_retries = 3;
      m_retry_delay_ms = 500;
      m_use_trailing = true;
      m_trail_atr_mult_1 = 1.0;
      m_trail_atr_mult_2 = 0.5;
   }

   //--- Initialisation
   void Init(ulong magic, int slippage = 10, bool use_trailing = true)
   {
      m_trade.SetExpertMagicNumber(magic);
      m_trade.SetDeviationInPoints(slippage);
      m_trade.SetTypeFilling(ORDER_FILLING_IOC);
      m_trade.SetAsyncMode(false);

      m_slippage = slippage;
      m_use_trailing = use_trailing;
   }

   //--- Configure le trailing stop
   void SetTrailingConfig(double atr_mult_1, double atr_mult_2)
   {
      m_trail_atr_mult_1 = atr_mult_1;
      m_trail_atr_mult_2 = atr_mult_2;
   }

   //--- Ouvre une position
   bool OpenPosition(const TradeSignal &signal, double lot_size, PositionInfo &pos_info)
   {
      pos_info.Reset();

      if(signal.direction == SIGNAL_NONE)
         return false;

      string symbol = signal.symbol;
      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);

      // Normalise les prix
      double entry_price, sl, tp;

      if(signal.direction == SIGNAL_BUY)
      {
         entry_price = SymbolInfoDouble(symbol, SYMBOL_ASK);
         sl = NormalizeDouble(signal.stop_loss, digits);
         tp = NormalizeDouble(signal.take_profit, digits);

         // Tente d'ouvrir la position
         for(int i = 0; i < m_max_retries; i++)
         {
            if(m_trade.Buy(lot_size, symbol, entry_price, sl, tp,
               StringFormat("%s Score:%d", EA_NAME, signal.confluence_score)))
            {
               // Récupère les infos de la position
               if(PositionSelectByTicket(m_trade.ResultOrder()))
               {
                  FillPositionInfo(pos_info, signal);
                  return true;
               }
               return true;
            }

            // Attente avant nouvelle tentative
            Sleep(m_retry_delay_ms);
            entry_price = SymbolInfoDouble(symbol, SYMBOL_ASK);
         }
      }
      else // SIGNAL_SELL
      {
         entry_price = SymbolInfoDouble(symbol, SYMBOL_BID);
         sl = NormalizeDouble(signal.stop_loss, digits);
         tp = NormalizeDouble(signal.take_profit, digits);

         for(int i = 0; i < m_max_retries; i++)
         {
            if(m_trade.Sell(lot_size, symbol, entry_price, sl, tp,
               StringFormat("%s Score:%d", EA_NAME, signal.confluence_score)))
            {
               if(PositionSelectByTicket(m_trade.ResultOrder()))
               {
                  FillPositionInfo(pos_info, signal);
                  return true;
               }
               return true;
            }

            Sleep(m_retry_delay_ms);
            entry_price = SymbolInfoDouble(symbol, SYMBOL_BID);
         }
      }

      Print("TradeExecutor: Échec ouverture position sur ", symbol,
            " - Erreur: ", m_trade.ResultRetcode(), " ", m_trade.ResultRetcodeDescription());

      return false;
   }

   //--- Remplit les infos de position
   void FillPositionInfo(PositionInfo &pos_info, const TradeSignal &signal)
   {
      ulong ticket = m_trade.ResultOrder();

      if(PositionSelectByTicket(ticket))
      {
         pos_info.ticket = ticket;
         pos_info.symbol = PositionGetString(POSITION_SYMBOL);
         pos_info.type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
         pos_info.volume = PositionGetDouble(POSITION_VOLUME);
         pos_info.open_price = PositionGetDouble(POSITION_PRICE_OPEN);
         pos_info.stop_loss = PositionGetDouble(POSITION_SL);
         pos_info.take_profit = PositionGetDouble(POSITION_TP);
         pos_info.open_time = (datetime)PositionGetInteger(POSITION_TIME);
         pos_info.magic = PositionGetInteger(POSITION_MAGIC);
         pos_info.trail_phase = TRAIL_PHASE_INITIAL;
         pos_info.initial_sl = pos_info.stop_loss;

         // Calcule le risque initial
         double point = SymbolInfoDouble(pos_info.symbol, SYMBOL_POINT);
         double tick_value = SymbolInfoDouble(pos_info.symbol, SYMBOL_TRADE_TICK_VALUE);
         double tick_size = SymbolInfoDouble(pos_info.symbol, SYMBOL_TRADE_TICK_SIZE);

         double sl_distance = MathAbs(pos_info.open_price - pos_info.stop_loss);
         double sl_ticks = sl_distance / tick_size;
         pos_info.risk_amount = sl_ticks * tick_value * pos_info.volume;
      }
   }

   //--- Ferme une position
   bool ClosePosition(ulong ticket, ENUM_EXIT_REASON reason = EXIT_MANUAL)
   {
      if(!PositionSelectByTicket(ticket))
         return false;

      string symbol = PositionGetString(POSITION_SYMBOL);

      for(int i = 0; i < m_max_retries; i++)
      {
         if(m_trade.PositionClose(ticket, m_slippage))
            return true;

         Sleep(m_retry_delay_ms);
      }

      Print("TradeExecutor: Échec fermeture position ", ticket,
            " - Erreur: ", m_trade.ResultRetcode());

      return false;
   }

   //--- Ferme une position partielle
   bool ClosePartial(ulong ticket, double percentage)
   {
      if(!PositionSelectByTicket(ticket))
         return false;

      double volume = PositionGetDouble(POSITION_VOLUME);
      double close_volume = volume * percentage;

      // Normalise le volume
      string symbol = PositionGetString(POSITION_SYMBOL);
      double lot_step = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);
      double lot_min = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);

      close_volume = MathFloor(close_volume / lot_step) * lot_step;
      close_volume = MathMax(close_volume, lot_min);

      if(close_volume >= volume)
         return ClosePosition(ticket);

      for(int i = 0; i < m_max_retries; i++)
      {
         if(m_trade.PositionClosePartial(ticket, close_volume, m_slippage))
            return true;

         Sleep(m_retry_delay_ms);
      }

      return false;
   }

   //--- Modifie le SL/TP
   bool ModifyPosition(ulong ticket, double new_sl, double new_tp)
   {
      if(!PositionSelectByTicket(ticket))
         return false;

      string symbol = PositionGetString(POSITION_SYMBOL);
      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);

      new_sl = NormalizeDouble(new_sl, digits);
      new_tp = NormalizeDouble(new_tp, digits);

      double current_sl = PositionGetDouble(POSITION_SL);
      double current_tp = PositionGetDouble(POSITION_TP);

      // Vérifie si une modification est nécessaire
      if(MathAbs(new_sl - current_sl) < SymbolInfoDouble(symbol, SYMBOL_POINT) &&
         MathAbs(new_tp - current_tp) < SymbolInfoDouble(symbol, SYMBOL_POINT))
         return true; // Pas de changement

      for(int i = 0; i < m_max_retries; i++)
      {
         if(m_trade.PositionModify(ticket, new_sl, new_tp))
            return true;

         Sleep(m_retry_delay_ms);
      }

      return false;
   }

   //--- Gère le trailing stop adaptatif
   bool ManageTrailingStop(PositionInfo &pos, double current_atr)
   {
      if(!m_use_trailing || current_atr <= 0)
         return false;

      if(!PositionSelectByTicket(pos.ticket))
         return false;

      string symbol = pos.symbol;
      int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
      double point = SymbolInfoDouble(symbol, SYMBOL_POINT);

      double current_price;
      if(pos.type == POSITION_TYPE_BUY)
         current_price = SymbolInfoDouble(symbol, SYMBOL_BID);
      else
         current_price = SymbolInfoDouble(symbol, SYMBOL_ASK);

      pos.current_price = current_price;

      // Calcule le profit en R
      double profit_r = pos.GetProfitInR();

      // Détermine la phase du trailing
      double new_sl = pos.stop_loss;
      double trail_distance;

      if(profit_r >= TRAIL_PHASE2_TRIGGER)
      {
         // Phase 3: Trail serré
         pos.trail_phase = TRAIL_PHASE_TIGHT;
         trail_distance = current_atr * m_trail_atr_mult_2;
      }
      else if(profit_r >= TRAIL_PHASE1_TRIGGER)
      {
         // Phase 2: Trail standard
         pos.trail_phase = TRAIL_PHASE_TRAILING;
         trail_distance = current_atr * m_trail_atr_mult_1;
      }
      else if(profit_r >= 0.5)
      {
         // Phase 1: Breakeven + spread
         pos.trail_phase = TRAIL_PHASE_BREAKEVEN;
         double spread = SymbolInfoInteger(symbol, SYMBOL_SPREAD) * point;

         if(pos.type == POSITION_TYPE_BUY)
            new_sl = pos.open_price + spread;
         else
            new_sl = pos.open_price - spread;

         new_sl = NormalizeDouble(new_sl, digits);

         // Vérifie si le SL doit être déplacé
         if((pos.type == POSITION_TYPE_BUY && new_sl > pos.stop_loss) ||
            (pos.type == POSITION_TYPE_SELL && new_sl < pos.stop_loss))
         {
            return ModifyPosition(pos.ticket, new_sl, pos.take_profit);
         }
         return false;
      }
      else
      {
         // Pas encore de trail
         pos.trail_phase = TRAIL_PHASE_INITIAL;
         return false;
      }

      // Calcule le nouveau SL pour les phases trail
      if(pos.type == POSITION_TYPE_BUY)
      {
         new_sl = current_price - trail_distance;
         new_sl = NormalizeDouble(new_sl, digits);

         // Ne déplace le SL que vers le haut
         if(new_sl > pos.stop_loss)
         {
            pos.stop_loss = new_sl;
            return ModifyPosition(pos.ticket, new_sl, pos.take_profit);
         }
      }
      else
      {
         new_sl = current_price + trail_distance;
         new_sl = NormalizeDouble(new_sl, digits);

         // Ne déplace le SL que vers le bas
         if(new_sl < pos.stop_loss)
         {
            pos.stop_loss = new_sl;
            return ModifyPosition(pos.ticket, new_sl, pos.take_profit);
         }
      }

      return false;
   }

   //--- Ferme toutes les positions d'un symbole
   int CloseAllPositions(string symbol, ulong magic)
   {
      int closed = 0;

      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         ulong ticket = PositionGetTicket(i);
         if(PositionSelectByTicket(ticket))
         {
            if(PositionGetString(POSITION_SYMBOL) == symbol &&
               PositionGetInteger(POSITION_MAGIC) == magic)
            {
               if(ClosePosition(ticket))
                  closed++;
            }
         }
      }

      return closed;
   }

   //--- Ferme toutes les positions (tous symboles)
   int CloseAllPositions(ulong magic)
   {
      int closed = 0;

      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         ulong ticket = PositionGetTicket(i);
         if(PositionSelectByTicket(ticket))
         {
            if(PositionGetInteger(POSITION_MAGIC) == magic)
            {
               if(ClosePosition(ticket))
                  closed++;
            }
         }
      }

      return closed;
   }

   //--- Obtient les infos d'une position existante
   bool GetPositionInfo(ulong ticket, PositionInfo &pos)
   {
      pos.Reset();

      if(!PositionSelectByTicket(ticket))
         return false;

      pos.ticket = ticket;
      pos.symbol = PositionGetString(POSITION_SYMBOL);
      pos.type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      pos.volume = PositionGetDouble(POSITION_VOLUME);
      pos.open_price = PositionGetDouble(POSITION_PRICE_OPEN);
      pos.current_price = PositionGetDouble(POSITION_PRICE_CURRENT);
      pos.stop_loss = PositionGetDouble(POSITION_SL);
      pos.take_profit = PositionGetDouble(POSITION_TP);
      pos.profit = PositionGetDouble(POSITION_PROFIT);
      pos.open_time = (datetime)PositionGetInteger(POSITION_TIME);
      pos.magic = PositionGetInteger(POSITION_MAGIC);

      // Calcule le profit en pips
      double point = SymbolInfoDouble(pos.symbol, SYMBOL_POINT);
      int digits = (int)SymbolInfoInteger(pos.symbol, SYMBOL_DIGITS);
      double pip_size = (digits == 3 || digits == 5) ? point * 10 : point;

      if(pos.type == POSITION_TYPE_BUY)
         pos.profit_pips = (pos.current_price - pos.open_price) / pip_size;
      else
         pos.profit_pips = (pos.open_price - pos.current_price) / pip_size;

      return true;
   }

   //--- Accesseurs
   CTrade* GetTrade() { return &m_trade; }
   void SetSlippage(int slippage) { m_slippage = slippage; m_trade.SetDeviationInPoints(slippage); }
   void SetRetries(int retries) { m_max_retries = retries; }
   void SetTrailing(bool use) { m_use_trailing = use; }
};

#endif // __TRADEEXECUTOR_MQH__
//+------------------------------------------------------------------+
