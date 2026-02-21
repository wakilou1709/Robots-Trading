//+------------------------------------------------------------------+
//|                                             IndicesTradingEA.mq5 |
//|                                  Indices Trading with ML Server  |
//|                                   Connects to ML Server Port 5559 |
//+------------------------------------------------------------------+
#property copyright "Smart Trading AI"
#property link      ""
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>
#include <Trade\SymbolInfo.mqh>

//--- Input parameters
input group "=== ML Server Settings ==="
input string   MLServerHost = "127.0.0.1";           // ML Server Host
input int      MLServerPort = 5559;                   // ML Server Port (Indices)
input int      MLTimeout = 5000;                      // ML Server Timeout (ms)

input group "=== Trading Settings ==="
input double   RiskPercent = 1.0;                     // Risk per trade (%)
input double   MaxLotSize = 5.0;                      // Maximum lot size
input double   MinLotSize = 0.1;                      // Minimum lot size
input int      MaxTradesPerDay = 5;                   // Maximum trades per day
input int      MinConfidence = 60;                    // Minimum confidence (%)
input int      MinQualityScore = 50;                  // Minimum quality score

input group "=== Stop Loss / Take Profit ==="
input int      StopLossPoints = 500;                  // Stop Loss (points)
input int      TakeProfitPoints = 1000;               // Take Profit (points)
input bool     UseTrailingStop = true;                // Use Trailing Stop
input int      TrailingStopPoints = 300;              // Trailing Stop (points)
input int      TrailingStepPoints = 50;               // Trailing Step (points)

input group "=== Session Settings ==="
input bool     TradeUSSession = true;                 // Trade US Session (14:30-21:00 UTC)
input bool     TradeEUSession = true;                 // Trade EU Session (07:00-16:00 UTC)
input bool     AvoidFOMC = true;                      // Avoid FOMC Days
input bool     AvoidEarningsWeek = false;             // Avoid Earnings Week

input group "=== Risk Management ==="
input bool     CloseOnFriday = true;                  // Close positions on Friday
input int      FridayCloseHour = 20;                  // Friday close hour (UTC)
input int      MaxConsecutiveLosses = 3;              // Max consecutive losses before pause
input int      CooldownMinutes = 60;                  // Cooldown after max losses

input group "=== Magic Number ==="
input int      MagicNumber = 559559;                  // EA Magic Number

//--- Global variables
CTrade trade;
CPositionInfo positionInfo;
CSymbolInfo symbolInfo;

int tradesToday = 0;
int consecutiveLosses = 0;
datetime lastTradeTime = 0;
datetime lastLossTime = 0;
datetime currentDay = 0;
int socketHandle = INVALID_HANDLE;

//--- OHLCV buffer for ML
double openBuffer[];
double highBuffer[];
double lowBuffer[];
double closeBuffer[];
long volumeBuffer[];

//+------------------------------------------------------------------+
//| Expert initialization function                                     |
//+------------------------------------------------------------------+
int OnInit()
{
   //--- Initialize symbol info
   if(!symbolInfo.Name(_Symbol))
   {
      Print("Error initializing symbol info");
      return INIT_FAILED;
   }

   //--- Setup trade object
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(10);
   trade.SetTypeFilling(ORDER_FILLING_IOC);
   trade.SetAsyncMode(false);

   //--- Allocate buffers (200 bars for features)
   ArraySetAsSeries(openBuffer, true);
   ArraySetAsSeries(highBuffer, true);
   ArraySetAsSeries(lowBuffer, true);
   ArraySetAsSeries(closeBuffer, true);
   ArraySetAsSeries(volumeBuffer, true);

   //--- Test ML Server connection
   if(!TestMLConnection())
   {
      Print("WARNING: ML Server not available. Will retry on each tick.");
   }
   else
   {
      Print("ML Server connected successfully on port ", MLServerPort);
   }

   Print("IndicesTradingEA initialized for ", _Symbol);
   Print("Risk: ", RiskPercent, "%, Min Confidence: ", MinConfidence, "%");

   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                   |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(socketHandle != INVALID_HANDLE)
   {
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
   }
   Print("IndicesTradingEA deinitialized");
}

//+------------------------------------------------------------------+
//| Expert tick function                                               |
//+------------------------------------------------------------------+
void OnTick()
{
   //--- Check for new day
   MqlDateTime dt;
   TimeCurrent(dt);
   datetime today = StringToTime(StringFormat("%04d.%02d.%02d", dt.year, dt.mon, dt.day));

   if(today != currentDay)
   {
      currentDay = today;
      tradesToday = 0;
      Print("New trading day: ", TimeToString(today, TIME_DATE));
   }

   //--- Update trailing stops
   if(UseTrailingStop)
      UpdateTrailingStops();

   //--- Check if we can trade
   if(!CanTrade())
      return;

   //--- Check for existing position
   if(HasOpenPosition())
      return;

   //--- Get ML prediction
   string prediction = GetMLPrediction();
   if(prediction == "")
      return;

   //--- Parse prediction
   string direction = "";
   double confidence = 0;
   int qualityScore = 0;
   bool noTrade = false;
   string vixRegime = "";
   bool fomcWeek = false;
   bool earningsWeek = false;

   if(!ParsePrediction(prediction, direction, confidence, qualityScore, noTrade, vixRegime, fomcWeek, earningsWeek))
   {
      Print("Error parsing ML prediction");
      return;
   }

   //--- Check no-trade signal
   if(noTrade)
   {
      Print("ML Server: NO TRADE signal");
      return;
   }

   //--- Check FOMC week
   if(AvoidFOMC && fomcWeek)
   {
      Print("Avoiding trade: FOMC week");
      return;
   }

   //--- Check earnings week
   if(AvoidEarningsWeek && earningsWeek)
   {
      Print("Avoiding trade: Earnings week");
      return;
   }

   //--- Check VIX regime
   if(vixRegime == "CRISIS" || vixRegime == "PANIC")
   {
      Print("Avoiding trade: VIX regime = ", vixRegime);
      return;
   }

   //--- Check confidence and quality
   if(confidence * 100 < MinConfidence)
   {
      Print("Confidence too low: ", DoubleToString(confidence * 100, 1), "% < ", MinConfidence, "%");
      return;
   }

   if(qualityScore < MinQualityScore)
   {
      Print("Quality score too low: ", qualityScore, " < ", MinQualityScore);
      return;
   }

   //--- Calculate lot size
   double lotSize = CalculateLotSize();
   if(lotSize < MinLotSize)
   {
      Print("Lot size too small: ", lotSize);
      return;
   }

   //--- Place trade
   bool success = false;
   double sl, tp;
   double point = symbolInfo.Point();
   double ask = symbolInfo.Ask();
   double bid = symbolInfo.Bid();

   if(direction == "BULLISH")
   {
      sl = ask - StopLossPoints * point;
      tp = ask + TakeProfitPoints * point;

      success = trade.Buy(lotSize, _Symbol, ask, sl, tp,
                          StringFormat("Indices ML Conf:%.1f%% Q:%d", confidence*100, qualityScore));
   }
   else if(direction == "BEARISH")
   {
      sl = bid + StopLossPoints * point;
      tp = bid - TakeProfitPoints * point;

      success = trade.Sell(lotSize, _Symbol, bid, sl, tp,
                           StringFormat("Indices ML Conf:%.1f%% Q:%d", confidence*100, qualityScore));
   }

   if(success)
   {
      tradesToday++;
      lastTradeTime = TimeCurrent();
      Print("Trade opened: ", direction, ", Lot: ", lotSize,
            ", Confidence: ", DoubleToString(confidence*100, 1), "%",
            ", Quality: ", qualityScore);
   }
   else
   {
      Print("Trade failed: ", trade.ResultComment());
   }
}

//+------------------------------------------------------------------+
//| Check if we can trade                                              |
//+------------------------------------------------------------------+
bool CanTrade()
{
   //--- Check max trades per day
   if(tradesToday >= MaxTradesPerDay)
      return false;

   //--- Check consecutive losses cooldown
   if(consecutiveLosses >= MaxConsecutiveLosses)
   {
      if(TimeCurrent() - lastLossTime < CooldownMinutes * 60)
         return false;
      consecutiveLosses = 0; // Reset after cooldown
   }

   //--- Check Friday close
   MqlDateTime dt;
   TimeCurrent(dt);
   if(CloseOnFriday && dt.day_of_week == 5 && dt.hour >= FridayCloseHour)
      return false;

   //--- Check session
   if(!IsValidSession())
      return false;

   return true;
}

//+------------------------------------------------------------------+
//| Check if current time is in valid session                          |
//+------------------------------------------------------------------+
bool IsValidSession()
{
   MqlDateTime dt;
   TimeGMT(dt);
   int hour = dt.hour;

   // US Session: 14:30 - 21:00 UTC (roughly)
   bool inUSSession = (hour >= 14 && hour < 21);

   // EU Session: 07:00 - 16:00 UTC
   bool inEUSession = (hour >= 7 && hour < 16);

   if(TradeUSSession && inUSSession)
      return true;

   if(TradeEUSession && inEUSession)
      return true;

   return false;
}

//+------------------------------------------------------------------+
//| Check if we have an open position                                  |
//+------------------------------------------------------------------+
bool HasOpenPosition()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(positionInfo.SelectByIndex(i))
      {
         if(positionInfo.Symbol() == _Symbol && positionInfo.Magic() == MagicNumber)
            return true;
      }
   }
   return false;
}

//+------------------------------------------------------------------+
//| Calculate lot size based on risk                                   |
//+------------------------------------------------------------------+
double CalculateLotSize()
{
   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double riskAmount = balance * RiskPercent / 100.0;

   double tickValue = symbolInfo.TickValue();
   double tickSize = symbolInfo.TickSize();
   double point = symbolInfo.Point();

   if(tickValue == 0 || tickSize == 0)
      return MinLotSize;

   double pointValue = tickValue / tickSize * point;
   double stopLossValue = StopLossPoints * pointValue;

   if(stopLossValue == 0)
      return MinLotSize;

   double lotSize = riskAmount / stopLossValue;

   //--- Normalize lot size
   double lotStep = symbolInfo.LotsStep();
   lotSize = MathFloor(lotSize / lotStep) * lotStep;

   //--- Apply limits
   lotSize = MathMax(MinLotSize, lotSize);
   lotSize = MathMin(MaxLotSize, lotSize);
   lotSize = MathMin(symbolInfo.LotsMax(), lotSize);

   return NormalizeDouble(lotSize, 2);
}

//+------------------------------------------------------------------+
//| Test ML Server connection                                          |
//+------------------------------------------------------------------+
bool TestMLConnection()
{
   socketHandle = SocketCreate();
   if(socketHandle == INVALID_HANDLE)
      return false;

   if(!SocketConnect(socketHandle, MLServerHost, MLServerPort, MLTimeout))
   {
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
      return false;
   }

   //--- Send ping
   string request = "{\"action\":\"ping\"}\n";
   if(!SocketSend(socketHandle, request))
   {
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
      return false;
   }

   //--- Receive response
   string response = SocketReceive(socketHandle, MLTimeout);

   SocketClose(socketHandle);
   socketHandle = INVALID_HANDLE;

   return StringFind(response, "pong") >= 0;
}

//+------------------------------------------------------------------+
//| Get ML prediction from server                                      |
//+------------------------------------------------------------------+
string GetMLPrediction()
{
   //--- Copy OHLCV data (200 bars)
   int bars = 200;
   if(CopyOpen(_Symbol, PERIOD_H1, 0, bars, openBuffer) != bars)
      return "";
   if(CopyHigh(_Symbol, PERIOD_H1, 0, bars, highBuffer) != bars)
      return "";
   if(CopyLow(_Symbol, PERIOD_H1, 0, bars, lowBuffer) != bars)
      return "";
   if(CopyClose(_Symbol, PERIOD_H1, 0, bars, closeBuffer) != bars)
      return "";
   if(CopyTickVolume(_Symbol, PERIOD_H1, 0, bars, volumeBuffer) != bars)
      return "";

   //--- Build OHLCV JSON arrays
   string openStr = "[";
   string highStr = "[";
   string lowStr = "[";
   string closeStr = "[";
   string volStr = "[";

   for(int i = bars - 1; i >= 0; i--)
   {
      string comma = (i > 0) ? "," : "";
      openStr += DoubleToString(openBuffer[i], 5) + comma;
      highStr += DoubleToString(highBuffer[i], 5) + comma;
      lowStr += DoubleToString(lowBuffer[i], 5) + comma;
      closeStr += DoubleToString(closeBuffer[i], 5) + comma;
      volStr += IntegerToString(volumeBuffer[i]) + comma;
   }

   openStr += "]";
   highStr += "]";
   lowStr += "]";
   closeStr += "]";
   volStr += "]";

   //--- Build request
   string request = StringFormat(
      "{\"action\":\"predict\",\"symbol\":\"%s\",\"ohlcv\":{\"open\":%s,\"high\":%s,\"low\":%s,\"close\":%s,\"volume\":%s}}\n",
      _Symbol, openStr, highStr, lowStr, closeStr, volStr
   );

   //--- Connect to server
   socketHandle = SocketCreate();
   if(socketHandle == INVALID_HANDLE)
   {
      Print("Failed to create socket");
      return "";
   }

   if(!SocketConnect(socketHandle, MLServerHost, MLServerPort, MLTimeout))
   {
      Print("Failed to connect to ML server");
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
      return "";
   }

   //--- Send request
   if(!SocketSend(socketHandle, request))
   {
      Print("Failed to send request");
      SocketClose(socketHandle);
      socketHandle = INVALID_HANDLE;
      return "";
   }

   //--- Receive response
   string response = SocketReceive(socketHandle, MLTimeout);

   SocketClose(socketHandle);
   socketHandle = INVALID_HANDLE;

   return response;
}

//+------------------------------------------------------------------+
//| Socket send helper                                                 |
//+------------------------------------------------------------------+
bool SocketSend(int socket, string message)
{
   uchar data[];
   StringToCharArray(message, data, 0, WHOLE_ARRAY, CP_UTF8);
   ArrayResize(data, ArraySize(data) - 1); // Remove null terminator

   return SocketSend(socket, data, ArraySize(data)) == ArraySize(data);
}

//+------------------------------------------------------------------+
//| Socket receive helper                                              |
//+------------------------------------------------------------------+
string SocketReceive(int socket, int timeout)
{
   uchar buffer[];
   ArrayResize(buffer, 8192);

   uint startTime = GetTickCount();
   int totalRead = 0;

   while(GetTickCount() - startTime < (uint)timeout)
   {
      int available = SocketIsReadable(socket);
      if(available > 0)
      {
         uchar temp[];
         ArrayResize(temp, MathMin(available, 4096));
         int read = SocketRead(socket, temp, ArraySize(temp), 100);
         if(read > 0)
         {
            ArrayResize(buffer, totalRead + read);
            ArrayCopy(buffer, temp, totalRead, 0, read);
            totalRead += read;

            // Check for newline (end of message)
            for(int i = totalRead - read; i < totalRead; i++)
            {
               if(buffer[i] == '\n')
               {
                  ArrayResize(buffer, totalRead);
                  return CharArrayToString(buffer, 0, WHOLE_ARRAY, CP_UTF8);
               }
            }
         }
      }
      Sleep(10);
   }

   if(totalRead > 0)
   {
      ArrayResize(buffer, totalRead);
      return CharArrayToString(buffer, 0, WHOLE_ARRAY, CP_UTF8);
   }

   return "";
}

//+------------------------------------------------------------------+
//| Parse ML prediction response                                       |
//+------------------------------------------------------------------+
bool ParsePrediction(string json, string &direction, double &confidence,
                     int &qualityScore, bool &noTrade, string &vixRegime,
                     bool &fomcWeek, bool &earningsWeek)
{
   //--- Check status
   if(StringFind(json, "\"status\":\"OK\"") < 0)
      return false;

   //--- Parse direction
   int dirPos = StringFind(json, "\"direction\":\"");
   if(dirPos >= 0)
   {
      dirPos += 13;
      int endPos = StringFind(json, "\"", dirPos);
      direction = StringSubstr(json, dirPos, endPos - dirPos);
   }

   //--- Parse confidence
   int confPos = StringFind(json, "\"direction_confidence\":");
   if(confPos >= 0)
   {
      confPos += 23;
      int endPos = StringFind(json, ",", confPos);
      if(endPos < 0) endPos = StringFind(json, "}", confPos);
      confidence = StringToDouble(StringSubstr(json, confPos, endPos - confPos));
   }

   //--- Parse quality score
   int qualPos = StringFind(json, "\"trade_quality\":");
   if(qualPos >= 0)
   {
      qualPos += 16;
      int endPos = StringFind(json, ",", qualPos);
      if(endPos < 0) endPos = StringFind(json, "}", qualPos);
      qualityScore = (int)StringToInteger(StringSubstr(json, qualPos, endPos - qualPos));
   }

   //--- Parse no_trade
   noTrade = StringFind(json, "\"no_trade\":true") >= 0;

   //--- Parse VIX regime
   int vixPos = StringFind(json, "\"vix_regime\":\"");
   if(vixPos >= 0)
   {
      vixPos += 14;
      int endPos = StringFind(json, "\"", vixPos);
      vixRegime = StringSubstr(json, vixPos, endPos - vixPos);
   }

   //--- Parse FOMC week
   fomcWeek = StringFind(json, "\"fomc_week\":true") >= 0;

   //--- Parse earnings week
   earningsWeek = StringFind(json, "\"earnings_week\":true") >= 0;

   return true;
}

//+------------------------------------------------------------------+
//| Update trailing stops                                              |
//+------------------------------------------------------------------+
void UpdateTrailingStops()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(!positionInfo.SelectByIndex(i))
         continue;

      if(positionInfo.Symbol() != _Symbol || positionInfo.Magic() != MagicNumber)
         continue;

      double point = symbolInfo.Point();
      double currentSL = positionInfo.StopLoss();
      double openPrice = positionInfo.PriceOpen();

      if(positionInfo.PositionType() == POSITION_TYPE_BUY)
      {
         double bid = symbolInfo.Bid();
         double newSL = bid - TrailingStopPoints * point;

         if(bid - openPrice > TrailingStopPoints * point)
         {
            if(newSL > currentSL + TrailingStepPoints * point)
            {
               trade.PositionModify(positionInfo.Ticket(), newSL, positionInfo.TakeProfit());
            }
         }
      }
      else if(positionInfo.PositionType() == POSITION_TYPE_SELL)
      {
         double ask = symbolInfo.Ask();
         double newSL = ask + TrailingStopPoints * point;

         if(openPrice - ask > TrailingStopPoints * point)
         {
            if(newSL < currentSL - TrailingStepPoints * point || currentSL == 0)
            {
               trade.PositionModify(positionInfo.Ticket(), newSL, positionInfo.TakeProfit());
            }
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Trade transaction event                                            |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction& trans,
                        const MqlTradeRequest& request,
                        const MqlTradeResult& result)
{
   if(trans.type == TRADE_TRANSACTION_DEAL_ADD)
   {
      //--- Check if it's a closing deal for our EA
      if(trans.deal_type == DEAL_TYPE_SELL || trans.deal_type == DEAL_TYPE_BUY)
      {
         ENUM_DEAL_ENTRY entry = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(trans.deal, DEAL_ENTRY);
         if(entry == DEAL_ENTRY_OUT)
         {
            double profit = HistoryDealGetDouble(trans.deal, DEAL_PROFIT);
            if(profit < 0)
            {
               consecutiveLosses++;
               lastLossTime = TimeCurrent();
               Print("Loss recorded. Consecutive losses: ", consecutiveLosses);
            }
            else
            {
               consecutiveLosses = 0;
            }
         }
      }
   }
}
//+------------------------------------------------------------------+
