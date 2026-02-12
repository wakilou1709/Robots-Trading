//+------------------------------------------------------------------+
//|                                                  TradeFilter.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                                     Filtres de trading           |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __TRADEFILTER_MQH__
#define __TRADEFILTER_MQH__

#include <ProTrendEA/Core/Defines.mqh>
#include <ProTrendEA/Core/Structures.mqh>

//+------------------------------------------------------------------+
//| Classe CTradeFilter - Filtrage des conditions de trading         |
//+------------------------------------------------------------------+
class CTradeFilter
{
private:
   //--- Configuration sessions
   bool        m_filter_session;         // Filtrer par session
   int         m_session_london_start;   // Début Londres (heure)
   int         m_session_london_end;     // Fin Londres
   int         m_session_ny_start;       // Début New York
   int         m_session_ny_end;         // Fin New York

   //--- Configuration spread
   bool        m_filter_spread;          // Filtrer par spread
   int         m_max_spread_points;      // Spread max en points

   //--- Configuration news
   bool        m_avoid_news;             // Éviter les news
   int         m_news_minutes_before;    // Minutes avant news
   int         m_news_minutes_after;     // Minutes après news

   //--- Configuration volatilité
   bool        m_filter_volatility;      // Filtrer volatilité anormale
   double      m_min_atr_mult;           // ATR min (multiplicateur)
   double      m_max_atr_mult;           // ATR max (multiplicateur)
   double      m_avg_atr;                // ATR moyen de référence

   //--- État
   string      m_current_symbol;         // Symbole actuel
   datetime    m_last_news_check;        // Dernier check news

public:
   //--- Constructeur
   CTradeFilter()
   {
      m_filter_session = true;
      m_session_london_start = SESSION_LONDON_START;
      m_session_london_end = SESSION_LONDON_END;
      m_session_ny_start = SESSION_NY_START;
      m_session_ny_end = SESSION_NY_END;

      m_filter_spread = true;
      m_max_spread_points = 30;

      m_avoid_news = true;
      m_news_minutes_before = 30;
      m_news_minutes_after = 15;

      m_filter_volatility = false;
      m_min_atr_mult = 0.5;
      m_max_atr_mult = 3.0;
      m_avg_atr = 0;

      m_current_symbol = "";
      m_last_news_check = 0;
   }

   //--- Initialisation
   void Init(bool filter_session, bool filter_spread, int max_spread,
             bool avoid_news)
   {
      m_filter_session = filter_session;
      m_filter_spread = filter_spread;
      m_max_spread_points = max_spread;
      m_avoid_news = avoid_news;
   }

   //--- Configure le symbole actuel
   void SetSymbol(string symbol)
   {
      m_current_symbol = symbol;
   }

   //--- Obtient la session de trading actuelle
   ENUM_TRADING_SESSION GetCurrentSession()
   {
      datetime time = TimeCurrent();
      MqlDateTime dt;
      TimeToStruct(time, dt);

      int hour = dt.hour; // Heure UTC

      // Vérifie le chevauchement Londres/NY
      if(hour >= m_session_ny_start && hour < m_session_london_end)
         return SESSION_OVERLAP;

      // Session Londres
      if(hour >= m_session_london_start && hour < m_session_london_end)
         return SESSION_LONDON;

      // Session New York
      if(hour >= m_session_ny_start && hour < m_session_ny_end)
         return SESSION_NEW_YORK;

      // Session Asie (approximatif)
      if(hour >= SESSION_ASIA_START || hour < SESSION_ASIA_END)
         return SESSION_ASIA;

      return SESSION_NONE;
   }

   //--- Vérifie si c'est une bonne session de trading
   bool IsGoodSession()
   {
      if(!m_filter_session)
         return true;

      ENUM_TRADING_SESSION session = GetCurrentSession();

      // Les meilleures sessions sont Londres, NY et le chevauchement
      return (session == SESSION_LONDON ||
              session == SESSION_NEW_YORK ||
              session == SESSION_OVERLAP);
   }

   //--- Vérifie le spread
   bool IsSpreadOK(string symbol = "")
   {
      if(!m_filter_spread)
         return true;

      if(symbol == "")
         symbol = m_current_symbol;

      if(symbol == "")
         return true;

      long spread = SymbolInfoInteger(symbol, SYMBOL_SPREAD);

      return (spread <= m_max_spread_points);
   }

   //--- Obtient le spread actuel en points
   int GetCurrentSpread(string symbol = "")
   {
      if(symbol == "")
         symbol = m_current_symbol;

      if(symbol == "")
         return 0;

      return (int)SymbolInfoInteger(symbol, SYMBOL_SPREAD);
   }

   //--- Vérifie s'il y a des news à venir (version simplifiée)
   bool IsNewsTime()
   {
      if(!m_avoid_news)
         return false;

      // Cette version vérifie les heures typiques de news majeures
      // Pour une version plus précise, il faudrait intégrer un calendrier économique

      datetime time = TimeCurrent();
      MqlDateTime dt;
      TimeToStruct(time, dt);

      // Jours de semaine seulement
      if(dt.day_of_week == 0 || dt.day_of_week == 6)
         return false;

      int hour = dt.hour;
      int minute = dt.min;

      // Heures typiques de news majeures (UTC)
      // 13:30 - Données US (NFP, CPI, etc.)
      // 14:00 - Données US supplémentaires
      // 15:00 - Annonces Fed
      // 12:00 - Annonces BCE

      int time_in_minutes = hour * 60 + minute;

      // Périodes de news typiques
      int news_times[] = {
         12 * 60,      // 12:00 BCE
         13 * 60 + 30, // 13:30 Données US
         14 * 60,      // 14:00
         15 * 60,      // 15:00 Fed
         19 * 60       // 19:00 FOMC
      };

      for(int i = 0; i < ArraySize(news_times); i++)
      {
         int diff = MathAbs(time_in_minutes - news_times[i]);
         if(diff <= m_news_minutes_before || diff <= m_news_minutes_after)
            return true;
      }

      return false;
   }

   //--- Vérifie la volatilité
   bool IsVolatilityOK(double current_atr)
   {
      if(!m_filter_volatility || m_avg_atr <= 0)
         return true;

      double ratio = current_atr / m_avg_atr;

      return (ratio >= m_min_atr_mult && ratio <= m_max_atr_mult);
   }

   //--- Met à jour l'ATR moyen de référence
   void UpdateAvgATR(string symbol, ENUM_TIMEFRAMES timeframe, int atr_period)
   {
      int handle = iATR(symbol, timeframe, atr_period);
      if(handle == INVALID_HANDLE)
         return;

      double buffer[];
      ArraySetAsSeries(buffer, true);

      // Calcule la moyenne sur 20 périodes
      if(CopyBuffer(handle, 0, 1, 20, buffer) >= 20)
      {
         double sum = 0;
         for(int i = 0; i < 20; i++)
            sum += buffer[i];
         m_avg_atr = sum / 20;
      }

      IndicatorRelease(handle);
   }

   //--- Vérifie si le vendredi après 17h (évite le weekend)
   bool IsFridayLate()
   {
      datetime time = TimeCurrent();
      MqlDateTime dt;
      TimeToStruct(time, dt);

      return (dt.day_of_week == 5 && dt.hour >= 17);
   }

   //--- Vérifie si le lundi matin (volatilité anormale possible)
   bool IsMondayEarly()
   {
      datetime time = TimeCurrent();
      MqlDateTime dt;
      TimeToStruct(time, dt);

      return (dt.day_of_week == 1 && dt.hour < 8);
   }

   //--- Vérifie toutes les conditions
   bool CanTrade(string symbol = "", double current_atr = 0)
   {
      if(symbol == "")
         symbol = m_current_symbol;

      // Vérifie la session
      if(!IsGoodSession())
         return false;

      // Vérifie le spread
      if(!IsSpreadOK(symbol))
         return false;

      // Vérifie les news
      if(IsNewsTime())
         return false;

      // Vérifie la volatilité
      if(current_atr > 0 && !IsVolatilityOK(current_atr))
         return false;

      // Évite le vendredi soir
      if(IsFridayLate())
         return false;

      // Évite le lundi matin
      if(IsMondayEarly())
         return false;

      return true;
   }

   //--- Obtient la raison du blocage
   string GetBlockReason(string symbol = "", double current_atr = 0)
   {
      if(symbol == "")
         symbol = m_current_symbol;

      if(!IsGoodSession())
         return "Session non optimale";

      if(!IsSpreadOK(symbol))
         return StringFormat("Spread trop élevé (%d > %d)", GetCurrentSpread(symbol), m_max_spread_points);

      if(IsNewsTime())
         return "Période de news";

      if(current_atr > 0 && !IsVolatilityOK(current_atr))
         return "Volatilité anormale";

      if(IsFridayLate())
         return "Vendredi soir - évite le weekend";

      if(IsMondayEarly())
         return "Lundi matin - volatilité instable";

      return "";
   }

   //--- Génère un rapport de l'état des filtres
   string GetFilterStatus(string symbol = "")
   {
      if(symbol == "")
         symbol = m_current_symbol;

      ENUM_TRADING_SESSION session = GetCurrentSession();
      string session_str;
      switch(session)
      {
         case SESSION_LONDON:   session_str = "Londres";    break;
         case SESSION_NEW_YORK: session_str = "New York";   break;
         case SESSION_OVERLAP:  session_str = "Overlap";    break;
         case SESSION_ASIA:     session_str = "Asie";       break;
         default:               session_str = "Off";        break;
      }

      return StringFormat("Filter | Session: %s | Spread: %d/%d | News: %s",
         session_str, GetCurrentSpread(symbol), m_max_spread_points,
         IsNewsTime() ? "OUI" : "Non");
   }

   //--- Accesseurs
   void SetFilterSession(bool filter) { m_filter_session = filter; }
   void SetFilterSpread(bool filter) { m_filter_spread = filter; }
   void SetMaxSpread(int max_spread) { m_max_spread_points = max_spread; }
   void SetAvoidNews(bool avoid) { m_avoid_news = avoid; }
   void SetFilterVolatility(bool filter) { m_filter_volatility = filter; }
};

#endif // __TRADEFILTER_MQH__
//+------------------------------------------------------------------+
