//+------------------------------------------------------------------+
//|                                                       Logger.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                           Système de logging     |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __LOGGER_MQH__
#define __LOGGER_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CLogger - Gestion des logs                                 |
//+------------------------------------------------------------------+
class CLogger
{
private:
   string            m_filename;           // Nom du fichier log
   int               m_file_handle;        // Handle du fichier
   bool              m_enabled;            // Logging activé
   bool              m_file_logging;       // Log dans fichier
   bool              m_print_logging;      // Log dans terminal
   ENUM_LOG_LEVEL    m_min_level;          // Niveau minimum de log
   string            m_prefix;             // Préfixe des messages

   //--- Méthode privée pour formater le message
   string FormatMessage(ENUM_LOG_LEVEL level, string message)
   {
      string level_str;
      switch(level)
      {
         case LOG_DEBUG:   level_str = "[DEBUG]";   break;
         case LOG_INFO:    level_str = "[INFO]";    break;
         case LOG_WARNING: level_str = "[WARN]";    break;
         case LOG_ERROR:   level_str = "[ERROR]";   break;
         case LOG_TRADE:   level_str = "[TRADE]";   break;
         default:          level_str = "[???]";     break;
      }

      return StringFormat("%s %s %s: %s",
         TimeToString(TimeCurrent(), TIME_DATE|TIME_SECONDS),
         level_str, m_prefix, message);
   }

   //--- Écriture dans le fichier
   void WriteToFile(string msg)
   {
      if(m_file_handle == INVALID_HANDLE)
         return;

      FileWriteString(m_file_handle, msg + "\n");
      FileFlush(m_file_handle);
   }

public:
   //--- Constructeur
   CLogger()
   {
      m_filename = LOG_FILENAME;
      m_file_handle = INVALID_HANDLE;
      m_enabled = true;
      m_file_logging = true;
      m_print_logging = true;
      m_min_level = LOG_INFO;
      m_prefix = EA_NAME;
   }

   //--- Destructeur
   ~CLogger()
   {
      Deinit();
   }

   //--- Initialisation
   bool Init(string filename = "", bool file_log = true, bool print_log = true)
   {
      m_file_logging = file_log;
      m_print_logging = print_log;

      if(filename != "")
         m_filename = filename;

      if(m_file_logging)
      {
         m_file_handle = FileOpen(m_filename, FILE_WRITE|FILE_TXT|FILE_SHARE_READ|FILE_ANSI);
         if(m_file_handle == INVALID_HANDLE)
         {
            Print("Logger: Impossible d'ouvrir le fichier ", m_filename);
            m_file_logging = false;
            return false;
         }

         // En-tête du fichier
         WriteToFile("=================================================================");
         WriteToFile(StringFormat("%s v%s - Session démarrée", EA_NAME, EA_VERSION));
         WriteToFile(StringFormat("Date: %s", TimeToString(TimeCurrent(), TIME_DATE|TIME_SECONDS)));
         WriteToFile(StringFormat("Compte: %d (%s)", AccountInfoInteger(ACCOUNT_LOGIN),
            AccountInfoString(ACCOUNT_COMPANY)));
         WriteToFile(StringFormat("Solde initial: %.2f %s", AccountInfoDouble(ACCOUNT_BALANCE),
            AccountInfoString(ACCOUNT_CURRENCY)));
         WriteToFile("=================================================================");
      }

      Info("Logger initialisé avec succès");
      return true;
   }

   //--- Désinitialisation
   void Deinit()
   {
      if(m_file_handle != INVALID_HANDLE)
      {
         WriteToFile("=================================================================");
         WriteToFile("Session terminée: " + TimeToString(TimeCurrent(), TIME_DATE|TIME_SECONDS));
         WriteToFile("=================================================================");
         FileClose(m_file_handle);
         m_file_handle = INVALID_HANDLE;
      }
   }

   //--- Configuration
   void SetEnabled(bool enabled)       { m_enabled = enabled; }
   void SetMinLevel(ENUM_LOG_LEVEL level) { m_min_level = level; }
   void SetPrefix(string prefix)       { m_prefix = prefix; }

   //--- Méthode générique de log
   void Log(ENUM_LOG_LEVEL level, string message)
   {
      if(!m_enabled) return;
      if(level < m_min_level && level != LOG_TRADE) return;

      string formatted = FormatMessage(level, message);

      if(m_print_logging)
         Print(formatted);

      if(m_file_logging)
         WriteToFile(formatted);
   }

   //--- Méthodes de raccourci
   void Debug(string message)   { Log(LOG_DEBUG, message); }
   void Info(string message)    { Log(LOG_INFO, message); }
   void Warning(string message) { Log(LOG_WARNING, message); }
   void Error(string message)   { Log(LOG_ERROR, message); }
   void Trade(string message)   { Log(LOG_TRADE, message); }

   //--- Log formaté (avec paramètres)
   void DebugF(string format, double p1=0, double p2=0, double p3=0, double p4=0)
   { Debug(StringFormat(format, p1, p2, p3, p4)); }

   void InfoF(string format, double p1=0, double p2=0, double p3=0, double p4=0)
   { Info(StringFormat(format, p1, p2, p3, p4)); }

   void WarningF(string format, double p1=0, double p2=0, double p3=0, double p4=0)
   { Warning(StringFormat(format, p1, p2, p3, p4)); }

   void ErrorF(string format, double p1=0, double p2=0, double p3=0, double p4=0)
   { Error(StringFormat(format, p1, p2, p3, p4)); }

   //--- Log d'un signal
   void LogSignal(const TradeSignal &signal)
   {
      if(!m_enabled) return;

      string dir_str = (signal.direction == SIGNAL_BUY) ? "BUY" :
                       (signal.direction == SIGNAL_SELL) ? "SELL" : "NONE";

      string msg = StringFormat(
         "Signal %s sur %s | Score: %d | Entry: %.5f | SL: %.5f | TP: %.5f | Lot: %.2f",
         dir_str, signal.symbol, signal.confluence_score,
         signal.entry_price, signal.stop_loss, signal.take_profit, signal.lot_size);

      Trade(msg);

      // Détail du scoring
      Debug(StringFormat("  Scoring: EMA=%d, ADX=%d, RSI=%d, MACD=%d, MTF=%d, Structure=%d",
         signal.score_ema, signal.score_adx, signal.score_rsi,
         signal.score_macd, signal.score_mtf, signal.score_structure));
   }

   //--- Log d'ouverture de position
   void LogPositionOpen(const PositionInfo &pos)
   {
      if(!m_enabled) return;

      string type_str = (pos.type == POSITION_TYPE_BUY) ? "BUY" : "SELL";
      string msg = StringFormat(
         "OUVERTURE %s | Ticket: %I64u | %s | Vol: %.2f | Prix: %.5f | SL: %.5f | TP: %.5f",
         type_str, pos.ticket, pos.symbol, pos.volume,
         pos.open_price, pos.stop_loss, pos.take_profit);

      Trade(msg);
   }

   //--- Log de fermeture de position
   void LogPositionClose(const TradeRecord &record)
   {
      if(!m_enabled) return;

      string type_str = (record.type == POSITION_TYPE_BUY) ? "BUY" : "SELL";
      string exit_str;
      switch(record.exit_reason)
      {
         case EXIT_SL:         exit_str = "Stop Loss";     break;
         case EXIT_TP:         exit_str = "Take Profit";   break;
         case EXIT_TRAIL:      exit_str = "Trailing Stop"; break;
         case EXIT_SIGNAL:     exit_str = "Signal opposé"; break;
         case EXIT_DIVERGENCE: exit_str = "Divergence";    break;
         case EXIT_MANUAL:     exit_str = "Manuel";        break;
         case EXIT_DAILY_LOSS: exit_str = "Limite jour";   break;
         case EXIT_DRAWDOWN:   exit_str = "Drawdown max";  break;
         default:              exit_str = "Inconnu";       break;
      }

      string msg = StringFormat(
         "FERMETURE %s | Ticket: %I64u | %s | Profit: %.2f | Raison: %s",
         type_str, record.ticket, record.symbol, record.profit, exit_str);

      Trade(msg);
   }

   //--- Log des statistiques
   void LogStats(const TradeStats &stats)
   {
      if(!m_enabled) return;

      Info("=== STATISTIQUES ===");
      InfoF("Trades: %d (Gagnants: %d, Perdants: %d)",
         stats.total_trades, stats.winning_trades, stats.losing_trades);
      InfoF("Win Rate: %.1f%%", stats.win_rate);
      InfoF("Profit Factor: %.2f", stats.profit_factor);
      InfoF("Profit Net: %.2f", stats.net_profit);
      InfoF("Max Drawdown: %.2f%%", stats.max_drawdown);
      InfoF("Sharpe Ratio: %.2f", stats.sharpe_ratio);
      Info("====================");
   }

   //--- Log de l'état du compte
   void LogAccountState(AccountState &state)
   {
      if(!m_enabled) return;

      Debug(StringFormat("Compte | Balance: %.2f | Equity: %.2f | DD: %.2f%% | Positions: %d",
         state.balance, state.equity, state.GetCurrentDrawdown(), state.open_positions));
   }

   //--- Séparateur visuel
   void Separator(string title = "")
   {
      if(!m_enabled) return;

      if(title == "")
         Info("----------------------------------------");
      else
         Info(StringFormat("--- %s ---", title));
   }
};

#endif // __LOGGER_MQH__
//+------------------------------------------------------------------+
