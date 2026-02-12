//+------------------------------------------------------------------+
//|                                                    MLBridge.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                           Pont de communication avec Python ML   |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __MLBRIDGE_MQH__
#define __MLBRIDGE_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Structure pour la prédiction ML                                  |
//+------------------------------------------------------------------+
struct MLPrediction
{
   string            prediction;        // BUY, SELL, HOLD
   double            confidence;        // 0-1
   int               score_adjustment;  // -15 to +15
   bool              is_valid;          // Prédiction valide
   string            status;            // OK, ERROR, BUFFERING

   void Reset()
   {
      prediction = "HOLD";
      confidence = 0.0;
      score_adjustment = 0;
      is_valid = false;
      status = "";
   }
};

//+------------------------------------------------------------------+
//| Classe CMLBridge - Communication avec Python ML Server           |
//+------------------------------------------------------------------+
class CMLBridge
{
private:
   int               m_socket;          // Handle du socket
   string            m_host;            // Adresse du serveur
   int               m_port;            // Port du serveur
   bool              m_connected;       // État de connexion
   int               m_timeout_ms;      // Timeout en ms
   bool              m_enabled;         // ML activé
   int               m_retry_count;     // Compteur de tentatives
   int               m_max_retries;     // Max tentatives
   datetime          m_last_connect;    // Dernière connexion

public:
   //--- Constructeur
   CMLBridge()
   {
      m_socket = INVALID_HANDLE;
      m_host = "127.0.0.1";
      m_port = 5555;
      m_connected = false;
      m_timeout_ms = 500;
      m_enabled = true;
      m_retry_count = 0;
      m_max_retries = 3;
      m_last_connect = 0;
   }

   //--- Destructeur
   ~CMLBridge()
   {
      Disconnect();
   }

   //--- Initialisation
   bool Init(string host = "127.0.0.1", int port = 5555, bool enabled = true)
   {
      m_host = host;
      m_port = port;
      m_enabled = enabled;

      if(!m_enabled)
      {
         Print("MLBridge: ML désactivé");
         return true;
      }

      return Connect();
   }

   //--- Connexion au serveur
   bool Connect()
   {
      if(!m_enabled) return false;

      // Évite les reconnexions trop fréquentes
      if(TimeCurrent() - m_last_connect < 5)
         return false;

      m_last_connect = TimeCurrent();

      // Ferme l'ancienne connexion si existante
      if(m_socket != INVALID_HANDLE)
      {
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
      }

      // Crée le socket
      m_socket = SocketCreate();
      if(m_socket == INVALID_HANDLE)
      {
         Print("MLBridge: Impossible de créer le socket. Code: ", GetLastError());
         return false;
      }

      // Connexion
      if(!SocketConnect(m_socket, m_host, m_port, m_timeout_ms))
      {
         int error = GetLastError();
         if(m_retry_count == 0)
            Print("MLBridge: Connexion échouée à ", m_host, ":", m_port, " (Code: ", error, ")");

         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
         m_retry_count++;
         return false;
      }

      m_connected = true;
      m_retry_count = 0;
      Print("MLBridge: Connecté au serveur ML sur ", m_host, ":", m_port);
      return true;
   }

   //--- Déconnexion
   void Disconnect()
   {
      if(m_socket != INVALID_HANDLE)
      {
         SocketClose(m_socket);
         m_socket = INVALID_HANDLE;
      }
      m_connected = false;
   }

   //--- Vérifie si connecté
   bool IsConnected() const { return m_connected && m_socket != INVALID_HANDLE; }

   //--- Active/désactive ML
   void SetEnabled(bool enabled) { m_enabled = enabled; }
   bool IsEnabled() const { return m_enabled; }

   //--- Demande une prédiction
   bool GetPrediction(string symbol, const IndicatorData &data, MLPrediction &prediction)
   {
      prediction.Reset();

      if(!m_enabled)
      {
         prediction.status = "DISABLED";
         return false;
      }

      // Reconnexion si nécessaire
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

      // Construit la requête JSON
      string request = BuildPredictionRequest(symbol, data);

      // Envoie la requête
      uchar req_bytes[];
      StringToCharArray(request, req_bytes, 0, StringLen(request));

      ResetLastError();
      int sent = SocketSend(m_socket, req_bytes, ArraySize(req_bytes));

      if(sent < 0)
      {
         Print("MLBridge: Erreur envoi. Code: ", GetLastError());
         Disconnect();
         prediction.status = "SEND_ERROR";
         return false;
      }

      // Reçoit la réponse
      uchar response[];
      int received = SocketRead(m_socket, response, 4096, m_timeout_ms);

      if(received <= 0)
      {
         Print("MLBridge: Pas de réponse du serveur");
         Disconnect();
         prediction.status = "NO_RESPONSE";
         return false;
      }

      // Parse la réponse
      string response_str = CharArrayToString(response, 0, received);
      return ParsePredictionResponse(response_str, prediction);
   }

   //--- Envoie un feedback de trade
   bool SendFeedback(string symbol, string ml_prediction, string outcome, double profit)
   {
      if(!m_enabled || !IsConnected())
         return false;

      string request = StringFormat(
         "{\"type\":\"FEEDBACK\",\"trade\":{"
         "\"symbol\":\"%s\","
         "\"ml_prediction\":\"%s\","
         "\"outcome\":\"%s\","
         "\"profit\":%.2f"
         "}}",
         symbol, ml_prediction, outcome, profit
      );

      uchar req_bytes[];
      StringToCharArray(request, req_bytes, 0, StringLen(request));

      int sent = SocketSend(m_socket, req_bytes, ArraySize(req_bytes));

      if(sent > 0)
      {
         // Lit la réponse mais l'ignore
         uchar response[];
         SocketRead(m_socket, response, 1024, 100);
         return true;
      }

      return false;
   }

   //--- Test de connexion (ping)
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

private:
   //--- Construit la requête de prédiction
   string BuildPredictionRequest(string symbol, const IndicatorData &data)
   {
      // Construit le tableau de features dans l'ordre attendu par Python
      string features = StringFormat(
         "[%.5f,%.5f,%.5f,%.5f,%.5f,"   // EMAs (5)
         "%.2f,%.2f,%.2f,"               // ADX (3)
         "%.2f,%.2f,"                    // RSI (2)
         "%.6f,%.6f,%.6f,%.6f,"          // MACD (4)
         "%.5f,%.5f,%.5f,"               // Bollinger (3)
         "%.5f,%.5f,%.5f,%.5f]",         // ATR & Price (4)
         // EMAs
         data.ema_fast, data.ema_medium, data.ema_slow,
         data.ema_fast_prev, data.ema_medium_prev,
         // ADX
         data.adx_value, data.adx_plus_di, data.adx_minus_di,
         // RSI
         data.rsi_value, data.rsi_prev,
         // MACD
         data.macd_main, data.macd_signal, data.macd_histogram, data.macd_hist_prev,
         // Bollinger
         data.bb_upper, data.bb_middle, data.bb_lower,
         // ATR & Price
         data.atr_value, data.price_close, data.price_high, data.price_low
      );

      return StringFormat(
         "{\"type\":\"PREDICT\",\"symbol\":\"%s\",\"features\":%s}",
         symbol, features
      );
   }

   //--- Parse la réponse de prédiction
   bool ParsePredictionResponse(string json, MLPrediction &prediction)
   {
      // Vérifie le statut
      if(StringFind(json, "\"status\":\"OK\"") >= 0)
      {
         prediction.status = "OK";
         prediction.is_valid = true;
      }
      else if(StringFind(json, "\"status\":\"BUFFERING\"") >= 0 ||
              StringFind(json, "\"status\":\"WAIT\"") >= 0)
      {
         prediction.status = "BUFFERING";
         prediction.is_valid = false;
         return true;  // Pas une erreur, juste en attente
      }
      else
      {
         prediction.status = "ERROR";
         prediction.is_valid = false;
         return false;
      }

      // Extract prediction
      int pred_start = StringFind(json, "\"prediction\":\"");
      if(pred_start >= 0)
      {
         pred_start += 14;
         int pred_end = StringFind(json, "\"", pred_start);
         if(pred_end > pred_start)
            prediction.prediction = StringSubstr(json, pred_start, pred_end - pred_start);
      }

      // Extract confidence
      int conf_start = StringFind(json, "\"confidence\":");
      if(conf_start >= 0)
      {
         conf_start += 13;
         int conf_end = StringFind(json, ",", conf_start);
         if(conf_end < 0) conf_end = StringFind(json, "}", conf_start);
         if(conf_end > conf_start)
         {
            string conf_str = StringSubstr(json, conf_start, conf_end - conf_start);
            prediction.confidence = StringToDouble(conf_str);
         }
      }

      // Extract score adjustment
      int adj_start = StringFind(json, "\"suggested_score_adjustment\":");
      if(adj_start >= 0)
      {
         adj_start += 29;
         int adj_end = StringFind(json, ",", adj_start);
         if(adj_end < 0) adj_end = StringFind(json, "}", adj_start);
         if(adj_end > adj_start)
         {
            string adj_str = StringSubstr(json, adj_start, adj_end - adj_start);
            prediction.score_adjustment = (int)StringToInteger(adj_str);
         }
      }

      return true;
   }
};

#endif // __MLBRIDGE_MQH__
//+------------------------------------------------------------------+
