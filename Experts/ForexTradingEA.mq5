//+------------------------------------------------------------------+
//|                                                ForexTradingEA.mq5 |
//|                      Professional Forex Trading Expert Advisor     |
//|        Uses Walk-Forward AI/ML for 5 Forex Pairs (Port 5555)      |
//+------------------------------------------------------------------+
#property copyright "ForexTradingEA"
#property link      ""
#property version   "1.00"
#property description "Professional Forex Trading EA with Walk-Forward AI/ML"
#property description "Supports: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD"
#property description "Connects to forex_ml_server.py on port 5555"

//+------------------------------------------------------------------+
//| Includes                                                          |
//+------------------------------------------------------------------+
#include <Trade/Trade.mqh>
#include <Trade/SymbolInfo.mqh>
#include <Trade/PositionInfo.mqh>
#include <Trade/AccountInfo.mqh>

//+------------------------------------------------------------------+
//| Constants                                                         |
//+------------------------------------------------------------------+
#define EA_NAME       "ForexTradingEA"
#define EA_VERSION    "1.00"
#define EA_MAGIC      567890

//+------------------------------------------------------------------+
//| Inputs - Strategy (backtest-optimized)                            |
//+------------------------------------------------------------------+
input group "=== STRATEGIE FOREX ==="
input double   InpRiskPercent = 1.5;           // % du capital par trade [WF: 1.5%]
input double   InpSL_ATR_Mult = 1.25;          // Multiplicateur SL (ATR) [WF optimal: 1.25]
input double   InpTP_ATR_Mult = 2.0;           // Multiplicateur TP (ATR) [WF optimal: 2.0]
input bool     InpUseTrailingStop = true;      // Activer trailing stop
input double   InpTrailingStart = 2.0;         // Debut trailing (ATR mult) [WF optimal: 2.0]
input double   InpTrailingStep = 1.25;         // Step trailing (ATR mult) [WF optimal: 1.25]

//+------------------------------------------------------------------+
//| Inputs - Risk Management                                          |
//+------------------------------------------------------------------+
input group "=== GESTION DU RISQUE ==="
input int      InpMaxOpenTrades = 2;           // Positions max simultanees [WF: 2]
input double   InpMaxDailyLoss = 4.0;          // Perte max journaliere (%) [WF: 4%]
input double   InpMaxDrawdown = 15.0;          // Drawdown max (%)
input int      InpMaxTradesPerDay = 6;         // Max trades/jour [WF: 6]
input int      InpMinMinutesBetweenTrades = 30; // Minutes min entre trades
input int      InpMaxConsecutiveLosses = 4;    // Max pertes consecutives
input int      InpCooldownMinutes = 120;       // Pause apres pertes max (min)

//+------------------------------------------------------------------+
//| Inputs - AI/ML Server                                             |
//+------------------------------------------------------------------+
input group "=== INTELLIGENCE ARTIFICIELLE ==="
input bool     InpEnableML = true;             // Activer IA/ML
input string   InpMLServerHost = "127.0.0.1";  // Serveur ML (IP)
input int      InpMLServerPort = 5555;         // Serveur ML (Port Forex)
input double   InpMinConfidence = 0.56;        // Confiance minimum [WF: 0.56]
input int      InpMinQualityScore = 50;        // Score qualite minimum
input bool     InpRespectNoTrade = true;       // Respecter signal NoTrade

//+------------------------------------------------------------------+
//| Inputs - Session Filter                                           |
//+------------------------------------------------------------------+
input group "=== FILTRES DE SESSION ==="
input bool     InpFilterBySession = true;      // Filtrer par session
input bool     InpTradeLondonSession = true;   // Trader session Londres (7-16 UTC)
input bool     InpTradeNYSession = true;       // Trader session New York (13-21 UTC)
input bool     InpAvoidWeekend = true;         // Eviter vendredi soir
input bool     InpFilterBySpread = true;       // Filtrer par spread
input double   InpMaxSpreadPips = 3.0;         // Spread max (pips)
input bool     InpCloseAtSessionEnd = true;    // Fermer positions a fin session [WF: 21h]
input int      InpSessionEndHour = 21;         // Heure fin session (serveur)
input int      InpMaxHoldingBars = 24;         // Max bars avant fermeture forcee [WF: 24]

//+------------------------------------------------------------------+
//| Inputs - Technical                                                |
//+------------------------------------------------------------------+
input group "=== TECHNIQUE ==="
input int      InpATR_Period = 14;             // Periode ATR
input int      InpEMA_Fast = 21;               // EMA rapide
input int      InpEMA_Slow = 50;               // EMA lente
input int      InpRSI_Period = 14;             // Periode RSI
input ENUM_TIMEFRAMES InpTimeframe = PERIOD_H1; // Timeframe

//+------------------------------------------------------------------+
//| Inputs - Logging                                                  |
//+------------------------------------------------------------------+
input group "=== LOGGING ==="
input bool     InpEnableLogging = true;        // Activer logs
input bool     InpSendAlerts = false;          // Envoyer alertes

//+------------------------------------------------------------------+
//| Structures                                                        |
//+------------------------------------------------------------------+
struct MLPrediction
{
   string   direction;           // BULLISH / BEARISH / HOLD
   double   confidence;          // 0.0 - 1.0
   double   bullish_prob;        // Probabilite haussiere
   double   bearish_prob;        // Probabilite baissiere
   bool     no_trade;            // Signal no trade
   int      quality_score;       // Score qualite 0-100
   string   regime;              // TRENDING / RANGING / VOLATILE
   bool     london_open;         // Session Londres
   bool     ny_open;             // Session NY
   bool     overlap;             // Overlap Londres-NY
   bool     cb_day;              // Central bank day
   bool     valid;               // Prediction valide
};

struct TradeStats
{
   int      trades_today;
   int      consecutive_losses;
   double   daily_pnl;
   datetime last_trade_time;
   datetime cooldown_until;
};

//+------------------------------------------------------------------+
//| Supported Forex Pairs                                             |
//+------------------------------------------------------------------+
string SUPPORTED_PAIRS[] = {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"};

//+------------------------------------------------------------------+
//| Global Variables                                                  |
//+------------------------------------------------------------------+
CTrade         g_trade;
CSymbolInfo    g_symbol;
CPositionInfo  g_position;
CAccountInfo   g_account;

int            g_atr_handle;
int            g_ema_fast_handle;
int            g_ema_slow_handle;
int            g_rsi_handle;

int            g_socket;
bool           g_ml_connected;
MLPrediction   g_last_prediction;
TradeStats     g_stats;

double         g_initial_balance;
datetime       g_last_bar_time;
bool           g_initialized;
bool           g_is_jpy_pair;          // JPY pair flag for spread/price handling
string         g_clean_symbol;         // Symbol without broker suffix (e.g., EURUSD)

//+------------------------------------------------------------------+
//| Expert initialization function                                    |
//+------------------------------------------------------------------+
int OnInit()
{
   Print("=================================================================");
   Print(EA_NAME, " v", EA_VERSION, " - Initialisation");
   Print("=================================================================");

   //--- Initialize symbol
   if(!InitSymbol())
   {
      Print("ERREUR: Impossible d'initialiser le symbole");
      return INIT_FAILED;
   }

   //--- Initialize indicators
   if(!InitIndicators())
   {
      Print("ERREUR: Impossible d'initialiser les indicateurs");
      return INIT_FAILED;
   }

   //--- Initialize ML connection
   if(InpEnableML)
   {
      g_ml_connected = ConnectToMLServer();
      if(g_ml_connected)
         Print("Connecte au serveur Forex ML sur port ", InpMLServerPort);
      else
         Print("ATTENTION: Serveur Forex ML non disponible");
   }

   //--- Initialize trade settings
   g_trade.SetExpertMagicNumber(EA_MAGIC);
   g_trade.SetDeviationInPoints(10);
   g_trade.SetTypeFilling(ORDER_FILLING_IOC);

   //--- Initialize stats
   ResetDailyStats();
   g_initial_balance = g_account.Balance();
   g_last_bar_time = 0;
   g_initialized = true;

   Print("=================================================================");
   Print("Forex EA initialise avec succes!");
   Print("Symbole: ", g_symbol.Name(), " (", g_clean_symbol, ")");
   Print("JPY pair: ", g_is_jpy_pair ? "Oui" : "Non");
   Print("ML Active: ", InpEnableML ? "Oui" : "Non");
   Print("ML Connecte: ", g_ml_connected ? "Oui" : "Non");
   Print("Params: SL=", InpSL_ATR_Mult, " TP=", InpTP_ATR_Mult,
         " Trail=", InpTrailingStart, "/", InpTrailingStep);
   Print("=================================================================");

   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                  |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_atr_handle != INVALID_HANDLE) IndicatorRelease(g_atr_handle);
   if(g_ema_fast_handle != INVALID_HANDLE) IndicatorRelease(g_ema_fast_handle);
   if(g_ema_slow_handle != INVALID_HANDLE) IndicatorRelease(g_ema_slow_handle);
   if(g_rsi_handle != INVALID_HANDLE) IndicatorRelease(g_rsi_handle);

   if(g_socket != INVALID_HANDLE)
      SocketClose(g_socket);

   Print(EA_NAME, " arrete. Raison: ", reason);
}

//+------------------------------------------------------------------+
//| Expert tick function                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   if(!g_initialized) return;

   //--- Always manage positions (trailing, session end, max hold)
   g_symbol.RefreshRates();
   ManagePositions();

   //--- Check for new bar
   datetime current_bar = iTime(g_symbol.Name(), InpTimeframe, 0);
   if(current_bar == g_last_bar_time) return;
   g_last_bar_time = current_bar;

   //--- Check daily reset
   CheckDailyReset();

   //--- Check if we can trade
   if(!CanTrade()) return;

   //--- Get ML prediction
   if(InpEnableML && !GetMLPrediction())
   {
      if(InpEnableLogging)
         Print("Pas de prediction ML disponible");
      return;
   }

   //--- Validate prediction
   if(InpEnableML && !ValidatePrediction())
   {
      if(InpEnableLogging)
         Print("Prediction non valide: ", GetNoTradeReason());
      return;
   }

   //--- Execute trade based on ML prediction (ML is primary signal)
   if(InpEnableML)
   {
      int direction = (g_last_prediction.direction == "BULLISH") ? 1 : -1;
      ExecuteTrade(direction);
   }
   else
   {
      //--- Fallback: technical-only mode (no ML)
      int tech_signal = GetTechnicalSignal();
      if(tech_signal != 0)
         ExecuteTrade(tech_signal);
   }
}

//+------------------------------------------------------------------+
//| Initialize Symbol                                                 |
//+------------------------------------------------------------------+
bool InitSymbol()
{
   string symbol = Symbol();
   g_clean_symbol = CleanSymbolName(symbol);

   //--- Check if supported
   bool supported = false;
   for(int i = 0; i < ArraySize(SUPPORTED_PAIRS); i++)
   {
      if(g_clean_symbol == SUPPORTED_PAIRS[i])
      {
         supported = true;
         break;
      }
   }

   if(!supported)
   {
      Print("ATTENTION: ", g_clean_symbol, " n'est pas dans la liste des paires supportees");
      Print("Paires supportees: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD");
   }

   //--- Detect JPY pair
   g_is_jpy_pair = (StringFind(g_clean_symbol, "JPY") >= 0);

   if(!g_symbol.Name(symbol))
      return false;

   g_symbol.RefreshRates();
   return true;
}

//+------------------------------------------------------------------+
//| Clean symbol name (remove broker suffixes like .r, .a, m, etc.)  |
//+------------------------------------------------------------------+
string CleanSymbolName(string symbol)
{
   string clean = symbol;

   // Remove common suffixes
   string suffixes[] = {".r", ".a", ".i", ".e", ".std", ".pro", "m", "f", ".z"};
   for(int i = 0; i < ArraySize(suffixes); i++)
   {
      int pos = StringFind(clean, suffixes[i]);
      if(pos > 5)  // Only trim if after the base pair name
         clean = StringSubstr(clean, 0, pos);
   }

   // Uppercase
   StringToUpper(clean);

   return clean;
}

//+------------------------------------------------------------------+
//| Initialize Indicators                                             |
//+------------------------------------------------------------------+
bool InitIndicators()
{
   string symbol = g_symbol.Name();

   g_atr_handle = iATR(symbol, InpTimeframe, InpATR_Period);
   if(g_atr_handle == INVALID_HANDLE)
   {
      Print("Erreur creation ATR");
      return false;
   }

   g_ema_fast_handle = iMA(symbol, InpTimeframe, InpEMA_Fast, 0, MODE_EMA, PRICE_CLOSE);
   g_ema_slow_handle = iMA(symbol, InpTimeframe, InpEMA_Slow, 0, MODE_EMA, PRICE_CLOSE);

   if(g_ema_fast_handle == INVALID_HANDLE || g_ema_slow_handle == INVALID_HANDLE)
   {
      Print("Erreur creation EMA");
      return false;
   }

   g_rsi_handle = iRSI(symbol, InpTimeframe, InpRSI_Period, PRICE_CLOSE);
   if(g_rsi_handle == INVALID_HANDLE)
   {
      Print("Erreur creation RSI");
      return false;
   }

   return true;
}

//+------------------------------------------------------------------+
//| Connect to ML Server                                              |
//+------------------------------------------------------------------+
bool ConnectToMLServer()
{
   g_socket = SocketCreate();
   if(g_socket == INVALID_HANDLE)
   {
      Print("Erreur creation socket: ", GetLastError());
      return false;
   }

   if(!SocketConnect(g_socket, InpMLServerHost, InpMLServerPort, 5000))
   {
      Print("Impossible de connecter au serveur ML: ", InpMLServerHost, ":", InpMLServerPort);
      SocketClose(g_socket);
      g_socket = INVALID_HANDLE;
      return false;
   }

   return true;
}

//+------------------------------------------------------------------+
//| Get ML Prediction                                                 |
//+------------------------------------------------------------------+
bool GetMLPrediction()
{
   //--- Build request with OHLCV data (same format as Gold EA)
   string request = BuildMLRequest();
   if(request == "") return false;

   //--- Create fresh socket for each request (server uses one-shot connections)
   int sock = SocketCreate();
   if(sock == INVALID_HANDLE)
   {
      Print("Erreur creation socket: ", GetLastError());
      return false;
   }

   if(!SocketConnect(sock, InpMLServerHost, InpMLServerPort, 5000))
   {
      if(InpEnableLogging)
         Print("Impossible de connecter au serveur ML: ", InpMLServerHost, ":", InpMLServerPort);
      SocketClose(sock);
      return false;
   }

   g_ml_connected = true;

   //--- Send request
   uchar req[];
   StringToCharArray(request, req, 0, WHOLE_ARRAY, CP_UTF8);

   if(SocketSend(sock, req, ArraySize(req)) <= 0)
   {
      Print("Erreur envoi requete ML");
      SocketClose(sock);
      g_ml_connected = false;
      return false;
   }

   //--- Receive response (read until \n or timeout)
   uchar resp[];
   string response = "";
   uint start_time = GetTickCount();

   while(GetTickCount() - start_time < 30000)  // 30s timeout for feature generation
   {
      uchar buf[];
      int len = SocketRead(sock, buf, 65536, 1000);
      if(len > 0)
      {
         response += CharArrayToString(buf, 0, len, CP_UTF8);
         if(StringFind(response, "\n") >= 0 || StringFind(response, "}") >= 0)
            break;
      }
      else if(len == 0)
         break;
   }

   SocketClose(sock);

   if(response == "")
   {
      Print("Pas de reponse du serveur ML");
      g_ml_connected = false;
      return false;
   }

   return ParseMLResponse(response);
}

//+------------------------------------------------------------------+
//| Build ML Request (OHLCV format, compatible with forex_ml_server)  |
//+------------------------------------------------------------------+
string BuildMLRequest()
{
   string symbol = g_symbol.Name();
   int bars = 300;
   int price_digits = g_is_jpy_pair ? 3 : 5;

   //--- Get OHLCV data
   MqlRates rates[];
   if(CopyRates(symbol, InpTimeframe, 0, bars, rates) != bars)
   {
      Print("Erreur copie rates");
      return "";
   }

   //--- Build JSON arrays
   string opens = "", highs = "", lows = "", closes = "", volumes = "", times = "";

   for(int i = 0; i < bars; i++)
   {
      if(i > 0)
      {
         opens += ",";
         highs += ",";
         lows += ",";
         closes += ",";
         volumes += ",";
         times += ",";
      }
      opens += DoubleToString(rates[i].open, price_digits);
      highs += DoubleToString(rates[i].high, price_digits);
      lows += DoubleToString(rates[i].low, price_digits);
      closes += DoubleToString(rates[i].close, price_digits);
      volumes += IntegerToString(rates[i].tick_volume);
      times += IntegerToString((long)rates[i].time);
   }

   //--- Build JSON request (same format as Gold EA → forex_ml_server.py)
   string json = "{";
   json += "\"action\":\"predict\",";
   json += "\"symbol\":\"" + g_clean_symbol + "\",";
   json += "\"timeframe\":\"" + EnumToString(InpTimeframe) + "\",";
   json += "\"spread\":" + DoubleToString(GetSpreadInPips(), 2) + ",";
   json += "\"account_balance\":" + DoubleToString(g_account.Balance(), 2) + ",";
   json += "\"data\":{";
   json += "\"open\":[" + opens + "],";
   json += "\"high\":[" + highs + "],";
   json += "\"low\":[" + lows + "],";
   json += "\"close\":[" + closes + "],";
   json += "\"volume\":[" + volumes + "],";
   json += "\"time\":[" + times + "]";
   json += "}}";

   return json;
}

//+------------------------------------------------------------------+
//| Get spread in pips                                                |
//+------------------------------------------------------------------+
double GetSpreadInPips()
{
   double spread_points = (double)g_symbol.Spread();
   if(g_is_jpy_pair)
      return spread_points * g_symbol.Point() * 100;  // JPY: 1 pip = 0.01
   else
      return spread_points * g_symbol.Point() * 10000; // Others: 1 pip = 0.0001
}

//+------------------------------------------------------------------+
//| Parse ML Response                                                 |
//+------------------------------------------------------------------+
bool ParseMLResponse(string response)
{
   g_last_prediction.valid = false;

   //--- Check for error
   if(StringFind(response, "\"status\":\"ERROR\"") >= 0)
   {
      Print("Erreur ML: ", response);
      return false;
   }

   if(StringFind(response, "\"status\":\"OK\"") < 0)
      return false;

   //--- Parse direction
   int dir_pos = StringFind(response, "\"direction\":\"");
   if(dir_pos >= 0)
   {
      int start = dir_pos + 13;
      int end = StringFind(response, "\"", start);
      g_last_prediction.direction = StringSubstr(response, start, end - start);
   }

   //--- Parse numeric fields
   g_last_prediction.confidence = ParseJsonDouble(response, "confidence");
   g_last_prediction.bullish_prob = ParseJsonDouble(response, "bullish_prob");
   g_last_prediction.bearish_prob = ParseJsonDouble(response, "bearish_prob");
   g_last_prediction.quality_score = (int)ParseJsonDouble(response, "quality_score");

   //--- Parse no_trade
   g_last_prediction.no_trade = (StringFind(response, "\"no_trade\":true") >= 0);

   //--- Parse regime
   int regime_pos = StringFind(response, "\"regime\":\"");
   if(regime_pos >= 0)
   {
      int start = regime_pos + 10;
      int end = StringFind(response, "\"", start);
      g_last_prediction.regime = StringSubstr(response, start, end - start);
   }

   //--- Parse session info
   g_last_prediction.london_open = (StringFind(response, "\"london_open\":1") >= 0);
   g_last_prediction.ny_open = (StringFind(response, "\"ny_open\":1") >= 0);
   g_last_prediction.overlap = (StringFind(response, "\"overlap\":1") >= 0);

   //--- Parse central bank
   g_last_prediction.cb_day = (StringFind(response, "\"any_cb_day\":1") >= 0);

   g_last_prediction.valid = true;

   if(InpEnableLogging)
   {
      Print("[", g_clean_symbol, "] ML: ", g_last_prediction.direction,
            " (", DoubleToString(g_last_prediction.confidence * 100, 1), "%) ",
            "Q:", g_last_prediction.quality_score,
            " Regime:", g_last_prediction.regime,
            " NoTrade:", g_last_prediction.no_trade);
   }

   return true;
}

//+------------------------------------------------------------------+
//| Parse JSON Double Value                                           |
//+------------------------------------------------------------------+
double ParseJsonDouble(string json, string key)
{
   string search = "\"" + key + "\":";
   int pos = StringFind(json, search);
   if(pos < 0) return 0;

   int start = pos + StringLen(search);
   int end = start;

   while(end < StringLen(json))
   {
      ushort c = StringGetCharacter(json, end);
      if(c == ',' || c == '}' || c == ' ') break;
      end++;
   }

   string value = StringSubstr(json, start, end - start);
   return StringToDouble(value);
}

//+------------------------------------------------------------------+
//| Validate Prediction                                               |
//+------------------------------------------------------------------+
bool ValidatePrediction()
{
   if(!g_last_prediction.valid) return false;

   //--- Check no_trade signal
   if(InpRespectNoTrade && g_last_prediction.no_trade)
      return false;

   //--- Check direction is actionable
   if(g_last_prediction.direction == "HOLD")
      return false;

   //--- Check confidence
   if(g_last_prediction.confidence < InpMinConfidence)
      return false;

   //--- Check quality score
   if(g_last_prediction.quality_score < InpMinQualityScore)
      return false;

   //--- Check session filter
   if(InpFilterBySession)
   {
      bool in_session = false;
      if(InpTradeLondonSession && g_last_prediction.london_open) in_session = true;
      if(InpTradeNYSession && g_last_prediction.ny_open) in_session = true;

      if(!in_session) return false;
   }

   return true;
}

//+------------------------------------------------------------------+
//| Get No Trade Reason                                               |
//+------------------------------------------------------------------+
string GetNoTradeReason()
{
   if(!g_last_prediction.valid) return "Prediction invalide";
   if(g_last_prediction.no_trade) return "Signal NoTrade";
   if(g_last_prediction.direction == "HOLD") return "Direction HOLD";
   if(g_last_prediction.confidence < InpMinConfidence) return "Confiance trop faible";
   if(g_last_prediction.quality_score < InpMinQualityScore) return "Score qualite insuffisant";
   return "Session non active";
}

//+------------------------------------------------------------------+
//| Check if we can trade                                             |
//+------------------------------------------------------------------+
bool CanTrade()
{
   //--- Check cooldown
   if(g_stats.cooldown_until > TimeCurrent())
   {
      if(InpEnableLogging)
         Print("En cooldown jusqu'a: ", TimeToString(g_stats.cooldown_until));
      return false;
   }

   //--- Check max trades per day
   if(g_stats.trades_today >= InpMaxTradesPerDay)
      return false;

   //--- Check time between trades
   if(g_stats.last_trade_time > 0)
   {
      int minutes_since = (int)((TimeCurrent() - g_stats.last_trade_time) / 60);
      if(minutes_since < InpMinMinutesBetweenTrades)
         return false;
   }

   //--- Check max positions
   if(CountOpenPositions() >= InpMaxOpenTrades)
      return false;

   //--- Check daily loss
   double daily_loss_pct = -g_stats.daily_pnl / g_initial_balance * 100;
   if(daily_loss_pct >= InpMaxDailyLoss)
   {
      if(InpEnableLogging)
         Print("Perte journaliere max atteinte: ", DoubleToString(daily_loss_pct, 2), "%");
      return false;
   }

   //--- Check drawdown
   double drawdown = (g_initial_balance - g_account.Equity()) / g_initial_balance * 100;
   if(drawdown >= InpMaxDrawdown)
   {
      if(InpEnableLogging)
         Print("Drawdown max atteint: ", DoubleToString(drawdown, 2), "%");
      return false;
   }

   //--- Check spread
   if(InpFilterBySpread)
   {
      double spread_pips = GetSpreadInPips();
      if(spread_pips > InpMaxSpreadPips)
      {
         if(InpEnableLogging)
            Print("Spread trop eleve: ", DoubleToString(spread_pips, 1), " pips");
         return false;
      }
   }

   //--- Check weekend
   if(InpAvoidWeekend)
   {
      MqlDateTime dt;
      TimeToStruct(TimeCurrent(), dt);
      if(dt.day_of_week == 5 && dt.hour >= 20)
         return false;
   }

   return true;
}

//+------------------------------------------------------------------+
//| Get Technical Signal                                              |
//+------------------------------------------------------------------+
int GetTechnicalSignal()
{
   double atr[], ema_fast[], ema_slow[], rsi[];

   if(CopyBuffer(g_atr_handle, 0, 0, 3, atr) != 3) return 0;
   if(CopyBuffer(g_ema_fast_handle, 0, 0, 3, ema_fast) != 3) return 0;
   if(CopyBuffer(g_ema_slow_handle, 0, 0, 3, ema_slow) != 3) return 0;
   if(CopyBuffer(g_rsi_handle, 0, 0, 3, rsi) != 3) return 0;

   ArraySetAsSeries(atr, true);
   ArraySetAsSeries(ema_fast, true);
   ArraySetAsSeries(ema_slow, true);
   ArraySetAsSeries(rsi, true);

   int signal = 0;

   //--- EMA crossover
   bool ema_bullish = (ema_fast[0] > ema_slow[0]) && (ema_fast[1] <= ema_slow[1]);
   bool ema_bearish = (ema_fast[0] < ema_slow[0]) && (ema_fast[1] >= ema_slow[1]);

   //--- RSI confirmation
   bool rsi_bullish = (rsi[0] > 50 && rsi[0] < 70);
   bool rsi_bearish = (rsi[0] < 50 && rsi[0] > 30);

   //--- Trend direction
   bool trend_up = (ema_fast[0] > ema_slow[0]);
   bool trend_down = (ema_fast[0] < ema_slow[0]);

   //--- Generate signal (trend direction + RSI non-extreme as confirmation)
   //--- ML walk-forward is the primary signal; technical only confirms direction
   if(trend_up && rsi[0] < 75) signal = 1;       // Trend up + RSI not overbought
   else if(ema_bullish) signal = 1;               // Fresh crossover always valid

   if(trend_down && rsi[0] > 25) signal = -1;    // Trend down + RSI not oversold
   else if(ema_bearish) signal = -1;              // Fresh crossover always valid

   return signal;
}

//+------------------------------------------------------------------+
//| Execute Trade                                                     |
//+------------------------------------------------------------------+
void ExecuteTrade(int direction)
{
   double atr[];
   if(CopyBuffer(g_atr_handle, 0, 0, 1, atr) != 1) return;

   double sl_distance = atr[0] * InpSL_ATR_Mult;
   double tp_distance = atr[0] * InpTP_ATR_Mult;

   //--- Calculate lot size
   double lot = CalculateLotSize(sl_distance);
   if(lot <= 0) return;

   //--- Set prices
   double price, sl, tp;
   ENUM_ORDER_TYPE order_type;

   if(direction > 0)
   {
      order_type = ORDER_TYPE_BUY;
      price = g_symbol.Ask();
      sl = price - sl_distance;
      tp = price + tp_distance;
   }
   else
   {
      order_type = ORDER_TYPE_SELL;
      price = g_symbol.Bid();
      sl = price + sl_distance;
      tp = price - tp_distance;
   }

   //--- Normalize prices
   sl = NormalizeDouble(sl, g_symbol.Digits());
   tp = NormalizeDouble(tp, g_symbol.Digits());

   //--- Build comment
   string comment = EA_NAME + " " + g_clean_symbol;
   if(InpEnableML && g_last_prediction.valid)
   {
      comment += " ML:" + IntegerToString((int)(g_last_prediction.confidence * 100)) + "%";
      comment += " Q:" + IntegerToString(g_last_prediction.quality_score);
      comment += " R:" + g_last_prediction.regime;
   }

   //--- Execute order
   if(g_trade.PositionOpen(g_symbol.Name(), order_type, lot, price, sl, tp, comment))
   {
      g_stats.trades_today++;
      g_stats.last_trade_time = TimeCurrent();

      Print("[", g_clean_symbol, "] Trade: ", (direction > 0 ? "BUY" : "SELL"),
            " Lot:", DoubleToString(lot, 2),
            " SL:", DoubleToString(sl, g_symbol.Digits()),
            " TP:", DoubleToString(tp, g_symbol.Digits()),
            " ATR:", DoubleToString(atr[0], g_symbol.Digits()));

      if(InpSendAlerts)
         Alert(EA_NAME, ": ", (direction > 0 ? "BUY" : "SELL"), " ", g_clean_symbol);
   }
   else
   {
      Print("Erreur execution: ", g_trade.ResultRetcode(),
            " - ", g_trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
//| Calculate Lot Size                                                |
//+------------------------------------------------------------------+
double CalculateLotSize(double sl_distance)
{
   double account_balance = g_account.Balance();
   double risk_amount = account_balance * InpRiskPercent / 100.0;

   double tick_value = g_symbol.TickValue();
   double tick_size = g_symbol.TickSize();

   if(tick_size == 0) return 0;

   double pip_value = tick_value * (sl_distance / tick_size);
   if(pip_value == 0) return 0;

   double lot = risk_amount / pip_value;

   //--- Normalize lot
   double min_lot = g_symbol.LotsMin();
   double max_lot = g_symbol.LotsMax();
   double lot_step = g_symbol.LotsStep();

   lot = MathFloor(lot / lot_step) * lot_step;
   lot = MathMax(min_lot, MathMin(max_lot, lot));

   return NormalizeDouble(lot, 2);
}

//+------------------------------------------------------------------+
//| Manage Existing Positions                                         |
//+------------------------------------------------------------------+
void ManagePositions()
{
   double atr[];
   if(CopyBuffer(g_atr_handle, 0, 0, 1, atr) != 1) return;

   double trailing_start = atr[0] * InpTrailingStart;
   double trailing_step = atr[0] * InpTrailingStep;

   MqlDateTime now_struct;
   TimeCurrent(now_struct);
   int current_hour = now_struct.hour;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(!g_position.SelectByIndex(i)) continue;
      if(g_position.Symbol() != g_symbol.Name()) continue;
      if(g_position.Magic() != EA_MAGIC) continue;

      //--- Session end close [WF: 13.6% of Gold exits]
      if(InpCloseAtSessionEnd && current_hour >= InpSessionEndHour)
      {
         g_trade.PositionClose(g_position.Ticket());
         if(InpEnableLogging)
            Print("[", g_clean_symbol, "] Session end close: profit=",
                  DoubleToString(g_position.Profit(), 2));
         continue;
      }

      //--- Max holding bars close
      if(InpMaxHoldingBars > 0)
      {
         datetime open_time = g_position.Time();
         int bars_held = Bars(g_symbol.Name(), InpTimeframe, open_time, TimeCurrent()) - 1;
         if(bars_held >= InpMaxHoldingBars)
         {
            g_trade.PositionClose(g_position.Ticket());
            if(InpEnableLogging)
               Print("[", g_clean_symbol, "] Max holding close: bars=", bars_held,
                     " profit=", DoubleToString(g_position.Profit(), 2));
            continue;
         }
      }

      //--- Trailing stop
      if(!InpUseTrailingStop) continue;

      double open_price = g_position.PriceOpen();
      double current_sl = g_position.StopLoss();
      double current_price = g_position.PriceCurrent();

      if(g_position.PositionType() == POSITION_TYPE_BUY)
      {
         double profit_distance = current_price - open_price;

         if(profit_distance >= trailing_start)
         {
            double new_sl = current_price - trailing_step;
            new_sl = NormalizeDouble(new_sl, g_symbol.Digits());

            if(new_sl > current_sl + g_symbol.Point())
            {
               g_trade.PositionModify(g_position.Ticket(), new_sl, g_position.TakeProfit());
            }
         }
      }
      else if(g_position.PositionType() == POSITION_TYPE_SELL)
      {
         double profit_distance = open_price - current_price;

         if(profit_distance >= trailing_start)
         {
            double new_sl = current_price + trailing_step;
            new_sl = NormalizeDouble(new_sl, g_symbol.Digits());

            if(new_sl < current_sl - g_symbol.Point() || current_sl == 0)
            {
               g_trade.PositionModify(g_position.Ticket(), new_sl, g_position.TakeProfit());
            }
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Count Open Positions                                              |
//+------------------------------------------------------------------+
int CountOpenPositions()
{
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(g_position.SelectByIndex(i))
      {
         if(g_position.Symbol() == g_symbol.Name() && g_position.Magic() == EA_MAGIC)
            count++;
      }
   }
   return count;
}

//+------------------------------------------------------------------+
//| Check Daily Reset                                                 |
//+------------------------------------------------------------------+
void CheckDailyReset()
{
   static int last_day = -1;

   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);

   if(dt.day != last_day)
   {
      ResetDailyStats();
      last_day = dt.day;
      g_initial_balance = g_account.Balance();
      Print("[", g_clean_symbol, "] Stats journalieres reinitialises");
   }
}

//+------------------------------------------------------------------+
//| Reset Daily Stats                                                 |
//+------------------------------------------------------------------+
void ResetDailyStats()
{
   g_stats.trades_today = 0;
   g_stats.consecutive_losses = 0;
   g_stats.daily_pnl = 0;
   g_stats.last_trade_time = 0;
   g_stats.cooldown_until = 0;
}

//+------------------------------------------------------------------+
//| On Trade Transaction                                              |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction& trans,
                        const MqlTradeRequest& request,
                        const MqlTradeResult& result)
{
   if(trans.type == TRADE_TRANSACTION_DEAL_ADD)
   {
      if(trans.deal_type == DEAL_TYPE_SELL || trans.deal_type == DEAL_TYPE_BUY)
      {
         HistorySelect(TimeCurrent() - 86400, TimeCurrent());
         ulong ticket = HistoryDealGetTicket(HistoryDealsTotal() - 1);
         if(ticket > 0)
         {
            double deal_profit = HistoryDealGetDouble(ticket, DEAL_PROFIT);
            g_stats.daily_pnl += deal_profit;

            if(deal_profit < 0)
            {
               g_stats.consecutive_losses++;
               if(g_stats.consecutive_losses >= InpMaxConsecutiveLosses)
               {
                  g_stats.cooldown_until = TimeCurrent() + InpCooldownMinutes * 60;
                  Print("[", g_clean_symbol, "] Cooldown: ", InpCooldownMinutes,
                        " min apres ", g_stats.consecutive_losses, " pertes");
               }
            }
            else
            {
               g_stats.consecutive_losses = 0;
            }
         }
      }
   }
}
//+------------------------------------------------------------------+
