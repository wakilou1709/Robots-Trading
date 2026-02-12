//+------------------------------------------------------------------+
//|                                                SmartMLBridge.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                      Pont de communication avec Smart AI Python   |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "2.00"
#property strict

#ifndef __SMARTMLBRIDGE_MQH__
#define __SMARTMLBRIDGE_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Enumeration des regimes de marche                                |
//+------------------------------------------------------------------+
enum ENUM_MARKET_REGIME
{
   REGIME_TREND_STRONG = 0,     // Tendance forte (ADX > 40)
   REGIME_TREND_WEAK = 1,       // Tendance faible (25 < ADX < 40)
   REGIME_RANGING = 2,          // Range (ADX < 20)
   REGIME_HIGH_VOLATILITY = 3,  // Haute volatilite
   REGIME_CHOPPY = 4,           // Marche agite - NE PAS TRADER
   REGIME_UNKNOWN = 5           // Inconnu
};

//+------------------------------------------------------------------+
//| Enumeration des niveaux de risque                                |
//+------------------------------------------------------------------+
enum ENUM_RISK_LEVEL
{
   RISK_LOW = 0,
   RISK_MEDIUM = 1,
   RISK_HIGH = 2,
   RISK_EXTREME = 3
};

//+------------------------------------------------------------------+
//| Structure pour la prediction Smart ML                            |
//+------------------------------------------------------------------+
struct SmartPrediction
{
   // Direction
   string            direction;           // BUY, SELL, HOLD
   double            direction_confidence; // 0-1

   // Regime de marche
   ENUM_MARKET_REGIME market_regime;      // Regime detecte
   string            regime_name;          // Nom du regime
   double            regime_confidence;    // 0-1

   // Qualite du trade
   int               trade_quality;        // 0-100
   ENUM_RISK_LEVEL   risk_level;          // Niveau de risque
   string            risk_level_name;      // Nom du niveau

   // Signal No-Trade
   bool              no_trade;             // Eviter de trader
   string            no_trade_reason;      // Raison

   // Contexte supplementaire
   double            sentiment_score;      // -1 to 1
   double            event_risk;           // 0 to 1
   int               suggested_score_adj;  // -15 to +15

   // Statut
   bool              is_valid;
   string            status;
   double            latency_ms;

   void Reset()
   {
      direction = "HOLD";
      direction_confidence = 0.0;
      market_regime = REGIME_UNKNOWN;
      regime_name = "UNKNOWN";
      regime_confidence = 0.0;
      trade_quality = 0;
      risk_level = RISK_HIGH;
      risk_level_name = "HIGH";
      no_trade = true;
      no_trade_reason = "";
      sentiment_score = 0.0;
      event_risk = 0.5;
      suggested_score_adj = 0;
      is_valid = false;
      status = "";
      latency_ms = 0;
   }

   // Verifie si le trade est recommande
   bool IsTradeable()
   {
      return !no_trade && trade_quality >= 50 && market_regime != REGIME_CHOPPY;
   }

   // Obtient le multiplicateur de taille selon le regime
   double GetSizeMultiplier()
   {
      switch(market_regime)
      {
         case REGIME_TREND_STRONG:    return 1.0;
         case REGIME_TREND_WEAK:      return 0.7;
         case REGIME_RANGING:         return 0.5;
         case REGIME_HIGH_VOLATILITY: return 0.4;
         case REGIME_CHOPPY:          return 0.0;
         default:                     return 0.5;
      }
   }
};

//+------------------------------------------------------------------+
//| Classe CSmartMLBridge - Communication avec Smart AI Server       |
//+------------------------------------------------------------------+
class CSmartMLBridge
{
private:
   int               m_socket;
   string            m_host;
   int               m_port;
   bool              m_connected;
   int               m_timeout_ms;
   bool              m_enabled;
   int               m_retry_count;
   int               m_max_retries;
   datetime          m_last_connect;

   // Cache pour eviter trop de requetes
   SmartPrediction   m_last_prediction;
   datetime          m_last_prediction_time;
   int               m_cache_seconds;

public:
   CSmartMLBridge()
   {
      m_socket = INVALID_HANDLE;
      m_host = "127.0.0.1";
      m_port = 5556;  // Port Smart ML
      m_connected = false;
      m_timeout_ms = 500;
      m_enabled = true;
      m_retry_count = 0;
      m_max_retries = 3;
      m_last_connect = 0;
      m_cache_seconds = 5;
      m_last_prediction_time = 0;
      m_last_prediction.Reset();
   }

   ~CSmartMLBridge()
   {
      Disconnect();
   }

   //--- Initialisation
   bool Init(string host = "127.0.0.1", int port = 5556, bool enabled = true)
   {
      m_host = host;
      m_port = port;
      m_enabled = enabled;

      if(!m_enabled)
      {
         Print("SmartMLBridge: Smart AI desactive");
         return true;
      }

      return Connect();
   }

   //--- Connexion au serveur
   bool Connect()
   {
      if(!m_enabled) return false;

      if(TimeCurrent() - m_last_connect < 5)
         return false;

      m_last_connect = TimeCurrent();

      if(m_socket != INVALID_HANDLE)
      {
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
      }

      m_socket = SocketCreate();
      if(m_socket == INVALID_HANDLE)
      {
         Print("SmartMLBridge: Impossible de creer le socket. Code: ", GetLastError());
         return false;
      }

      if(!SocketConnect(m_socket, m_host, m_port, m_timeout_ms))
      {
         int error = GetLastError();
         if(m_retry_count == 0)
            Print("SmartMLBridge: Connexion echouee a ", m_host, ":", m_port, " (Code: ", error, ")");

         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
         m_retry_count++;
         return false;
      }

      m_connected = true;
      m_retry_count = 0;
      Print("SmartMLBridge: Connecte au Smart AI Server sur ", m_host, ":", m_port);
      return true;
   }

   void Disconnect()
   {
      if(m_socket != INVALID_HANDLE)
      {
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
      }
      m_connected = false;
   }

   bool IsConnected() const { return m_connected && m_socket != INVALID_HANDLE; }
   void SetEnabled(bool enabled) { m_enabled = enabled; }
   bool IsEnabled() const { return m_enabled; }
   void SetCacheSeconds(int seconds) { m_cache_seconds = seconds; }

   //--- Demande une prediction Smart
   bool GetSmartPrediction(string symbol, const IndicatorData &data,
                           double spread, SmartPrediction &prediction)
   {
      prediction.Reset();

      if(!m_enabled)
      {
         prediction.status = "DISABLED";
         return false;
      }

      // Utilise le cache si recent
      if(TimeCurrent() - m_last_prediction_time < m_cache_seconds &&
         m_last_prediction.is_valid)
      {
         prediction = m_last_prediction;
         return true;
      }

      if(!IsConnected())
      {
         if(m_retry_count >= m_max_retries)
         {
            prediction.status = "NO_CONNECTION";
            return false;
         }

         if(!Connect())
         {
            prediction.status = "CONNECTION_FAILED";
            return false;
         }
      }

      // Construit la requete JSON
      string request = BuildSmartRequest(symbol, data, spread);

      // Envoie la requete
      uchar req_bytes[];
      StringToCharArray(request, req_bytes, 0, StringLen(request));

      ResetLastError();
      int sent = SocketSend(m_socket, req_bytes, ArraySize(req_bytes));

      if(sent < 0)
      {
         Print("SmartMLBridge: Erreur envoi. Code: ", GetLastError());
         Disconnect();
         prediction.status = "SEND_ERROR";
         return false;
      }

      // Recoit la reponse
      uchar response[];
      int received = SocketRead(m_socket, response, 8192, m_timeout_ms);

      if(received <= 0)
      {
         Print("SmartMLBridge: Pas de reponse du serveur");
         Disconnect();
         prediction.status = "NO_RESPONSE";
         return false;
      }

      // Parse la reponse
      string response_str = CharArrayToString(response, 0, received);
      bool success = ParseSmartResponse(response_str, prediction);

      // Met en cache
      if(success && prediction.is_valid)
      {
         m_last_prediction = prediction;
         m_last_prediction_time = TimeCurrent();
      }

      return success;
   }

   //--- Test de connexion
   bool Ping()
   {
      if(!m_enabled) return false;

      if(!IsConnected())
      {
         if(!Connect())
            return false;
      }

      string request = "{\"type\":\"PING\"}";
      uchar req_bytes[];
      StringToCharArray(request, req_bytes, 0, StringLen(request));

      if(SocketSend(m_socket, req_bytes, ArraySize(req_bytes)) < 0)
         return false;

      uchar response[];
      int received = SocketRead(m_socket, response, 1024, m_timeout_ms);

      if(received > 0)
      {
         string resp = CharArrayToString(response, 0, received);
         return StringFind(resp, "pong") >= 0;
      }

      return false;
   }

   //--- Obtient le resume du marche
   bool GetMarketOverview(string symbol, string &overview)
   {
      if(!m_enabled || !IsConnected()) return false;

      string request = StringFormat("{\"type\":\"MARKET_OVERVIEW\",\"symbol\":\"%s\"}", symbol);
      uchar req_bytes[];
      StringToCharArray(request, req_bytes, 0, StringLen(request));

      if(SocketSend(m_socket, req_bytes, ArraySize(req_bytes)) < 0)
         return false;

      uchar response[];
      int received = SocketRead(m_socket, response, 8192, m_timeout_ms);

      if(received > 0)
      {
         overview = CharArrayToString(response, 0, received);
         return true;
      }

      return false;
   }

private:
   //--- Construit la requete Smart
   string BuildSmartRequest(string symbol, const IndicatorData &data, double spread)
   {
      string features = StringFormat(
         "[%.5f,%.5f,%.5f,%.5f,%.5f,"
         "%.2f,%.2f,%.2f,"
         "%.2f,%.2f,"
         "%.6f,%.6f,%.6f,%.6f,"
         "%.5f,%.5f,%.5f,"
         "%.5f,%.5f,%.5f,%.5f]",
         data.ema_fast, data.ema_medium, data.ema_slow,
         data.ema_fast_prev, data.ema_medium_prev,
         data.adx_value, data.adx_plus_di, data.adx_minus_di,
         data.rsi_value, data.rsi_prev,
         data.macd_main, data.macd_signal, data.macd_histogram, data.macd_hist_prev,
         data.bb_upper, data.bb_middle, data.bb_lower,
         data.atr_value, data.price_close, data.price_high, data.price_low
      );

      return StringFormat(
         "{\"type\":\"SMART_PREDICT\",\"symbol\":\"%s\",\"features\":%s,\"spread\":%.1f}",
         symbol, features, spread
      );
   }

   //--- Parse la reponse Smart
   bool ParseSmartResponse(string json, SmartPrediction &prediction)
   {
      // Status
      if(StringFind(json, "\"status\":\"OK\"") >= 0)
      {
         prediction.status = "OK";
         prediction.is_valid = true;
      }
      else
      {
         prediction.status = "ERROR";
         prediction.is_valid = false;
         return false;
      }

      // Direction
      prediction.direction = ExtractStringValue(json, "direction");
      prediction.direction_confidence = ExtractDoubleValue(json, "direction_confidence");

      // Regime
      prediction.regime_name = ExtractStringValue(json, "market_regime");
      prediction.regime_confidence = ExtractDoubleValue(json, "regime_confidence");
      prediction.market_regime = ParseRegime(prediction.regime_name);

      // Quality
      prediction.trade_quality = (int)ExtractDoubleValue(json, "trade_quality");

      // Risk level
      prediction.risk_level_name = ExtractStringValue(json, "risk_level");
      prediction.risk_level = ParseRiskLevel(prediction.risk_level_name);

      // No-trade
      prediction.no_trade = StringFind(json, "\"no_trade\":true") >= 0;
      prediction.no_trade_reason = ExtractStringValue(json, "no_trade_reason");

      // Context
      prediction.sentiment_score = ExtractDoubleValue(json, "sentiment_score");
      prediction.event_risk = ExtractDoubleValue(json, "event_risk");
      prediction.suggested_score_adj = (int)ExtractDoubleValue(json, "suggested_score_adjustment");

      // Latency
      prediction.latency_ms = ExtractDoubleValue(json, "latency_ms");

      return true;
   }

   //--- Extrait une valeur string
   string ExtractStringValue(string json, string key)
   {
      string search = "\"" + key + "\":\"";
      int start = StringFind(json, search);
      if(start < 0) return "";

      start += StringLen(search);
      int end = StringFind(json, "\"", start);
      if(end < start) return "";

      return StringSubstr(json, start, end - start);
   }

   //--- Extrait une valeur double
   double ExtractDoubleValue(string json, string key)
   {
      string search = "\"" + key + "\":";
      int start = StringFind(json, search);
      if(start < 0) return 0.0;

      start += StringLen(search);
      int end = StringFind(json, ",", start);
      int end2 = StringFind(json, "}", start);
      if(end < 0 || (end2 >= 0 && end2 < end)) end = end2;
      if(end < start) return 0.0;

      string value_str = StringSubstr(json, start, end - start);
      StringReplace(value_str, " ", "");
      return StringToDouble(value_str);
   }

   //--- Parse le regime
   ENUM_MARKET_REGIME ParseRegime(string regime_str)
   {
      if(regime_str == "TREND_STRONG")    return REGIME_TREND_STRONG;
      if(regime_str == "TREND_WEAK")      return REGIME_TREND_WEAK;
      if(regime_str == "RANGING")         return REGIME_RANGING;
      if(regime_str == "HIGH_VOLATILITY") return REGIME_HIGH_VOLATILITY;
      if(regime_str == "CHOPPY")          return REGIME_CHOPPY;
      return REGIME_UNKNOWN;
   }

   //--- Parse le niveau de risque
   ENUM_RISK_LEVEL ParseRiskLevel(string risk_str)
   {
      if(risk_str == "LOW")     return RISK_LOW;
      if(risk_str == "MEDIUM")  return RISK_MEDIUM;
      if(risk_str == "HIGH")    return RISK_HIGH;
      if(risk_str == "EXTREME") return RISK_EXTREME;
      return RISK_HIGH;
   }
};

#endif // __SMARTMLBRIDGE_MQH__
//+------------------------------------------------------------------+
