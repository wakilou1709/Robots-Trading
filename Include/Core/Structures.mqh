//+------------------------------------------------------------------+
//|                                                   Structures.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                    Structures de données globales |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __STRUCTURES_MQH__
#define __STRUCTURES_MQH__

#include <ProTrendEA/Core/Defines.mqh>

//+------------------------------------------------------------------+
//| Structure pour les données d'indicateurs                          |
//+------------------------------------------------------------------+
struct IndicatorData
{
   //--- EMAs
   double   ema_fast;              // EMA rapide (21)
   double   ema_medium;            // EMA moyenne (55)
   double   ema_slow;              // EMA lente (200)
   double   ema_fast_prev;         // EMA rapide précédente
   double   ema_medium_prev;       // EMA moyenne précédente

   //--- ADX
   double   adx_value;             // Valeur ADX
   double   adx_plus_di;           // +DI
   double   adx_minus_di;          // -DI

   //--- RSI
   double   rsi_value;             // Valeur RSI
   double   rsi_prev;              // RSI précédent

   //--- MACD
   double   macd_main;             // Ligne MACD principale
   double   macd_signal;           // Ligne signal
   double   macd_histogram;        // Histogramme
   double   macd_hist_prev;        // Histogramme précédent

   //--- Bollinger Bands
   double   bb_upper;              // Bande supérieure
   double   bb_middle;             // Bande médiane
   double   bb_lower;              // Bande inférieure

   //--- ATR
   double   atr_value;             // Valeur ATR

   //--- Prix
   double   price_close;           // Prix de clôture actuel
   double   price_high;            // Plus haut
   double   price_low;             // Plus bas

   //--- Méthode d'initialisation
   void Reset()
   {
      ema_fast = ema_medium = ema_slow = 0;
      ema_fast_prev = ema_medium_prev = 0;
      adx_value = adx_plus_di = adx_minus_di = 0;
      rsi_value = rsi_prev = 0;
      macd_main = macd_signal = macd_histogram = macd_hist_prev = 0;
      bb_upper = bb_middle = bb_lower = 0;
      atr_value = 0;
      price_close = price_high = price_low = 0;
   }
};

//+------------------------------------------------------------------+
//| Structure pour le signal de trading                               |
//+------------------------------------------------------------------+
struct TradeSignal
{
   string                  symbol;           // Symbole
   ENUM_SIGNAL_DIRECTION   direction;        // Direction du signal
   ENUM_SIGNAL_STRENGTH    strength;         // Force du signal
   int                     confluence_score; // Score de confluence (0-100)
   double                  entry_price;      // Prix d'entrée suggéré
   double                  stop_loss;        // Stop Loss calculé
   double                  take_profit;      // Take Profit calculé
   double                  lot_size;         // Taille de lot calculée
   datetime                signal_time;      // Heure du signal
   ENUM_TIMEFRAMES         timeframe;        // Timeframe du signal

   //--- Détails du scoring
   int   score_ema;              // Score EMA
   int   score_adx;              // Score ADX
   int   score_rsi;              // Score RSI
   int   score_macd;             // Score MACD
   int   score_mtf;              // Score Multi-TF
   int   score_structure;        // Score structure de marché

   //--- Méthode d'initialisation
   void Reset()
   {
      symbol = "";
      direction = SIGNAL_NONE;
      strength = STRENGTH_NONE;
      confluence_score = 0;
      entry_price = stop_loss = take_profit = lot_size = 0;
      signal_time = 0;
      timeframe = PERIOD_CURRENT;
      score_ema = score_adx = score_rsi = score_macd = score_mtf = score_structure = 0;
   }

   //--- Vérifie si le signal est valide
   bool IsValid()
   {
      return (direction != SIGNAL_NONE && confluence_score >= SCORE_MINIMUM_ENTRY);
   }
};

//+------------------------------------------------------------------+
//| Structure pour les informations de position                       |
//+------------------------------------------------------------------+
struct PositionInfo
{
   ulong                ticket;           // Numéro du ticket
   string               symbol;           // Symbole
   ENUM_POSITION_TYPE   type;             // Type (BUY/SELL)
   double               volume;           // Volume
   double               open_price;       // Prix d'ouverture
   double               current_price;    // Prix actuel
   double               stop_loss;        // Stop Loss actuel
   double               take_profit;      // Take Profit actuel
   double               profit;           // Profit/Perte en devise du compte
   double               profit_pips;      // Profit/Perte en pips
   datetime             open_time;        // Heure d'ouverture
   ulong                magic;            // Magic number
   ENUM_TRAIL_PHASE     trail_phase;      // Phase du trailing stop
   double               initial_sl;       // SL initial (pour calcul R)
   double               risk_amount;      // Montant du risque initial

   //--- Méthode d'initialisation
   void Reset()
   {
      ticket = 0;
      symbol = "";
      type = POSITION_TYPE_BUY;
      volume = open_price = current_price = 0;
      stop_loss = take_profit = profit = profit_pips = 0;
      open_time = 0;
      magic = 0;
      trail_phase = TRAIL_PHASE_INITIAL;
      initial_sl = risk_amount = 0;
   }

   //--- Calcule le profit en R (multiples du risque)
   double GetProfitInR()
   {
      if(risk_amount <= 0) return 0;
      return profit / risk_amount;
   }
};

//+------------------------------------------------------------------+
//| Structure pour les statistiques de trading                        |
//+------------------------------------------------------------------+
struct TradeStats
{
   //--- Compteurs
   int      total_trades;         // Nombre total de trades
   int      winning_trades;       // Trades gagnants
   int      losing_trades;        // Trades perdants
   int      breakeven_trades;     // Trades à l'équilibre

   //--- Profits
   double   gross_profit;         // Profit brut
   double   gross_loss;           // Perte brute
   double   net_profit;           // Profit net
   double   largest_win;          // Plus grand gain
   double   largest_loss;         // Plus grande perte
   double   average_win;          // Gain moyen
   double   average_loss;         // Perte moyenne

   //--- Métriques avancées
   double   win_rate;             // Taux de réussite (%)
   double   profit_factor;        // Profit Factor
   double   sharpe_ratio;         // Ratio de Sharpe
   double   max_drawdown;         // Drawdown maximum (%)
   double   max_drawdown_amount;  // Drawdown max en devise
   double   recovery_factor;      // Facteur de récupération

   //--- Séquences
   int      current_streak;       // Séquence actuelle (+win/-loss)
   int      max_win_streak;       // Plus longue série gagnante
   int      max_loss_streak;      // Plus longue série perdante

   //--- Journalier
   double   daily_profit;         // Profit du jour
   double   daily_loss;           // Perte du jour
   datetime last_trade_time;      // Heure du dernier trade

   //--- Méthode d'initialisation
   void Reset()
   {
      total_trades = winning_trades = losing_trades = breakeven_trades = 0;
      gross_profit = gross_loss = net_profit = 0;
      largest_win = largest_loss = average_win = average_loss = 0;
      win_rate = profit_factor = sharpe_ratio = 0;
      max_drawdown = max_drawdown_amount = recovery_factor = 0;
      current_streak = max_win_streak = max_loss_streak = 0;
      daily_profit = daily_loss = 0;
      last_trade_time = 0;
   }

   //--- Calcule les métriques
   void Calculate()
   {
      // Taux de réussite
      if(total_trades > 0)
         win_rate = (double)winning_trades / total_trades * 100.0;

      // Profit net
      net_profit = gross_profit - MathAbs(gross_loss);

      // Profit Factor
      if(MathAbs(gross_loss) > 0)
         profit_factor = gross_profit / MathAbs(gross_loss);
      else if(gross_profit > 0)
         profit_factor = 999.99;

      // Moyennes
      if(winning_trades > 0)
         average_win = gross_profit / winning_trades;
      if(losing_trades > 0)
         average_loss = gross_loss / losing_trades;

      // Recovery Factor
      if(max_drawdown_amount > 0)
         recovery_factor = net_profit / max_drawdown_amount;
   }
};

//+------------------------------------------------------------------+
//| Structure pour l'état du compte                                   |
//+------------------------------------------------------------------+
struct AccountState
{
   double   balance;              // Solde du compte
   double   equity;               // Équité
   double   margin;               // Marge utilisée
   double   free_margin;          // Marge libre
   double   margin_level;         // Niveau de marge (%)
   int      open_positions;       // Nombre de positions ouvertes
   double   floating_pl;          // P/L flottant
   double   daily_starting_balance; // Solde de début de journée
   double   peak_equity;          // Plus haute équité (pour drawdown)

   //--- Méthode d'initialisation
   void Reset()
   {
      balance = equity = margin = free_margin = margin_level = 0;
      open_positions = 0;
      floating_pl = daily_starting_balance = peak_equity = 0;
   }

   //--- Met à jour depuis le compte
   void Update()
   {
      balance = AccountInfoDouble(ACCOUNT_BALANCE);
      equity = AccountInfoDouble(ACCOUNT_EQUITY);
      margin = AccountInfoDouble(ACCOUNT_MARGIN);
      free_margin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
      margin_level = AccountInfoDouble(ACCOUNT_MARGIN_LEVEL);
      floating_pl = equity - balance;

      // Mise à jour du pic d'équité
      if(equity > peak_equity)
         peak_equity = equity;
   }

   //--- Calcule le drawdown actuel
   double GetCurrentDrawdown()
   {
      if(peak_equity <= 0) return 0;
      return (peak_equity - equity) / peak_equity * 100.0;
   }

   //--- Calcule la perte journalière
   double GetDailyLoss()
   {
      if(daily_starting_balance <= 0) return 0;
      double current_pl = equity - daily_starting_balance;
      if(current_pl >= 0) return 0;
      return MathAbs(current_pl) / daily_starting_balance * 100.0;
   }
};

//+------------------------------------------------------------------+
//| Structure pour la gestion d'un symbole                            |
//+------------------------------------------------------------------+
struct SymbolConfig
{
   string   name;                 // Nom du symbole
   bool     enabled;              // Trading activé
   double   point;                // Valeur d'un point
   double   tick_size;            // Taille du tick
   double   tick_value;           // Valeur du tick
   double   lot_min;              // Lot minimum
   double   lot_max;              // Lot maximum
   double   lot_step;             // Incrément de lot
   double   contract_size;        // Taille du contrat
   int      digits;               // Décimales
   double   spread_current;       // Spread actuel
   double   spread_average;       // Spread moyen
   ulong    magic_number;         // Magic number pour ce symbole

   //--- Méthode d'initialisation
   void Reset()
   {
      name = "";
      enabled = false;
      point = tick_size = tick_value = 0;
      lot_min = lot_max = lot_step = contract_size = 0;
      digits = 0;
      spread_current = spread_average = 0;
      magic_number = 0;
   }

   //--- Charge les infos du symbole
   bool LoadSymbolInfo(string symbol_name, ulong magic_base, int symbol_index)
   {
      name = symbol_name;

      if(!SymbolSelect(name, true))
         return false;

      point = SymbolInfoDouble(name, SYMBOL_POINT);
      tick_size = SymbolInfoDouble(name, SYMBOL_TRADE_TICK_SIZE);
      tick_value = SymbolInfoDouble(name, SYMBOL_TRADE_TICK_VALUE);
      lot_min = SymbolInfoDouble(name, SYMBOL_VOLUME_MIN);
      lot_max = SymbolInfoDouble(name, SYMBOL_VOLUME_MAX);
      lot_step = SymbolInfoDouble(name, SYMBOL_VOLUME_STEP);
      contract_size = SymbolInfoDouble(name, SYMBOL_TRADE_CONTRACT_SIZE);
      digits = (int)SymbolInfoInteger(name, SYMBOL_DIGITS);
      spread_current = (double)SymbolInfoInteger(name, SYMBOL_SPREAD) * point;

      // Magic number unique pour chaque symbole
      magic_number = magic_base + symbol_index;
      enabled = true;

      return true;
   }

   //--- Normalise le lot
   double NormalizeLot(double lot)
   {
      lot = MathMax(lot, lot_min);
      lot = MathMin(lot, lot_max);
      lot = MathFloor(lot / lot_step) * lot_step;
      return NormalizeDouble(lot, 2);
   }

   //--- Normalise le prix
   double NormalizePrice(double price)
   {
      return NormalizeDouble(price, digits);
   }
};

//+------------------------------------------------------------------+
//| Structure pour le journal d'un trade                              |
//+------------------------------------------------------------------+
struct TradeRecord
{
   ulong                   ticket;           // Ticket
   string                  symbol;           // Symbole
   ENUM_POSITION_TYPE      type;             // Type
   double                  volume;           // Volume
   double                  open_price;       // Prix d'ouverture
   double                  close_price;      // Prix de fermeture
   double                  stop_loss;        // Stop Loss
   double                  take_profit;      // Take Profit
   datetime                open_time;        // Heure d'ouverture
   datetime                close_time;       // Heure de fermeture
   double                  profit;           // Profit/Perte
   double                  commission;       // Commission
   double                  swap;             // Swap
   int                     confluence_score; // Score à l'entrée
   ENUM_EXIT_REASON        exit_reason;      // Raison de sortie
   string                  comment;          // Commentaire

   //--- Méthode d'initialisation
   void Reset()
   {
      ticket = 0;
      symbol = "";
      type = POSITION_TYPE_BUY;
      volume = open_price = close_price = stop_loss = take_profit = 0;
      open_time = close_time = 0;
      profit = commission = swap = 0;
      confluence_score = 0;
      exit_reason = EXIT_NONE;
      comment = "";
   }

   //--- Génère une ligne CSV
   string ToCSV() const
   {
      return StringFormat("%I64u,%s,%s,%.2f,%.5f,%.5f,%.5f,%.5f,%s,%s,%.2f,%.2f,%.2f,%d,%d,%s",
         ticket, symbol,
         (type == POSITION_TYPE_BUY ? "BUY" : "SELL"),
         volume, open_price, close_price, stop_loss, take_profit,
         TimeToString(open_time), TimeToString(close_time),
         profit, commission, swap,
         confluence_score, (int)exit_reason, comment);
   }
};

#endif // __STRUCTURES_MQH__
//+------------------------------------------------------------------+
