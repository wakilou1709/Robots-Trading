//+------------------------------------------------------------------+
//|                                                      Defines.mqh |
//|                                    ProTrendEA - Trading Robot    |
//|                              Constantes et énumérations globales |
//+------------------------------------------------------------------+
#property copyright "ProTrendEA"
#property version   "1.00"
#property strict

#ifndef __DEFINES_MQH__
#define __DEFINES_MQH__

//+------------------------------------------------------------------+
//| Constantes globales                                               |
//+------------------------------------------------------------------+
#define EA_NAME           "ProTrendEA"
#define EA_VERSION        "1.00"
#define EA_MAGIC_BASE     20240108        // Base pour Magic Number

//--- Constantes de scoring
#define SCORE_EMA_ALIGNMENT      20       // Points pour alignement EMAs
#define SCORE_ADX_STRONG         15       // Points pour ADX > seuil
#define SCORE_RSI_FAVORABLE      10       // Points pour RSI en zone
#define SCORE_MACD_CONFIRM       15       // Points pour confirmation MACD
#define SCORE_MTF_CONFIRM        25       // Points pour confirmation multi-TF
#define SCORE_MARKET_STRUCTURE   15       // Points pour structure de marché
#define SCORE_MINIMUM_ENTRY      70       // Score minimum pour entrée

//--- Limites de risque
#define MAX_POSITIONS_TOTAL      6        // Maximum positions totales
#define MAX_POSITIONS_SYMBOL     1        // Maximum positions par symbole
#define MAX_CURRENCY_EXPOSURE    2        // Maximum exposition par devise

//--- Sessions de trading (heures UTC)
#define SESSION_LONDON_START     7        // Début session Londres
#define SESSION_LONDON_END       16       // Fin session Londres
#define SESSION_NY_START         12       // Début session New York
#define SESSION_NY_END           21       // Fin session New York
#define SESSION_ASIA_START       23       // Début session Asie
#define SESSION_ASIA_END         8        // Fin session Asie

//--- Constantes de trailing stop
#define TRAIL_PHASE1_TRIGGER     2.0      // Trigger trailing activation (en R) (backtest: 2.0 ATR)
#define TRAIL_PHASE2_TRIGGER     3.0      // Trigger trail serré (en R)
#define TRAIL_PHASE1_ATR_MULT    1.25     // Multiplicateur ATR phase 1 (backtest: 1.25 ATR distance)
#define TRAIL_PHASE2_ATR_MULT    0.75     // Multiplicateur ATR phase 2 (tighter in deep profit)

//--- Constantes de fichiers
#define LOG_FILENAME             "ProTrendEA_Log.txt"
#define STATS_FILENAME           "ProTrendEA_Stats.csv"
#define TRADES_FILENAME          "ProTrendEA_Trades.csv"

//+------------------------------------------------------------------+
//| Énumérations                                                      |
//+------------------------------------------------------------------+

//--- Direction du signal
enum ENUM_SIGNAL_DIRECTION
{
   SIGNAL_NONE = 0,           // Pas de signal
   SIGNAL_BUY  = 1,           // Signal d'achat
   SIGNAL_SELL = -1           // Signal de vente
};

//--- Force du signal
enum ENUM_SIGNAL_STRENGTH
{
   STRENGTH_NONE   = 0,       // Pas de signal
   STRENGTH_WEAK   = 1,       // Signal faible (50-69)
   STRENGTH_MEDIUM = 2,       // Signal moyen (70-84)
   STRENGTH_STRONG = 3        // Signal fort (85-100)
};

//--- État de la tendance
enum ENUM_TREND_STATE
{
   TREND_NONE       = 0,      // Pas de tendance claire
   TREND_UP_WEAK    = 1,      // Tendance haussière faible
   TREND_UP_STRONG  = 2,      // Tendance haussière forte
   TREND_DOWN_WEAK  = -1,     // Tendance baissière faible
   TREND_DOWN_STRONG = -2     // Tendance baissière forte
};

//--- Phase du trailing stop
enum ENUM_TRAIL_PHASE
{
   TRAIL_PHASE_INITIAL = 0,   // Phase initiale (SL fixe)
   TRAIL_PHASE_BREAKEVEN = 1, // Phase breakeven
   TRAIL_PHASE_TRAILING = 2,  // Phase trailing standard
   TRAIL_PHASE_TIGHT = 3      // Phase trailing serré
};

//--- Session de trading
enum ENUM_TRADING_SESSION
{
   SESSION_NONE    = 0,       // Hors session
   SESSION_ASIA    = 1,       // Session Asie
   SESSION_LONDON  = 2,       // Session Londres
   SESSION_NEW_YORK = 3,      // Session New York
   SESSION_OVERLAP = 4        // Chevauchement Londres/NY
};

//--- État de la position
enum ENUM_POSITION_STATE
{
   POS_STATE_NONE     = 0,    // Pas de position
   POS_STATE_OPENING  = 1,    // En cours d'ouverture
   POS_STATE_OPEN     = 2,    // Position ouverte
   POS_STATE_CLOSING  = 3,    // En cours de fermeture
   POS_STATE_CLOSED   = 4     // Position fermée
};

//--- Raison de sortie
enum ENUM_EXIT_REASON
{
   EXIT_NONE        = 0,      // Pas de sortie
   EXIT_SL          = 1,      // Stop Loss touché
   EXIT_TP          = 2,      // Take Profit touché
   EXIT_TRAIL       = 3,      // Trailing Stop touché
   EXIT_SIGNAL      = 4,      // Signal opposé
   EXIT_DIVERGENCE  = 5,      // Divergence détectée
   EXIT_MANUAL      = 6,      // Fermeture manuelle
   EXIT_DAILY_LOSS  = 7,      // Limite perte journalière
   EXIT_DRAWDOWN    = 8,      // Limite drawdown
   EXIT_END_SESSION = 9       // Fin de session
};

//--- Type de log
enum ENUM_LOG_LEVEL
{
   LOG_DEBUG   = 0,           // Debug (très détaillé)
   LOG_INFO    = 1,           // Information
   LOG_WARNING = 2,           // Avertissement
   LOG_ERROR   = 3,           // Erreur
   LOG_TRADE   = 4            // Trade (toujours loggé)
};

//--- Paires de devises supportées
enum ENUM_SUPPORTED_PAIRS
{
   PAIR_EURUSD = 0,
   PAIR_GBPUSD = 1,
   PAIR_USDJPY = 2,
   PAIR_USDCHF = 3,
   PAIR_AUDUSD = 4,
   PAIR_USDCAD = 5,
   PAIR_NZDUSD = 6,
   PAIR_COUNT  = 7            // Nombre total de paires
};

//+------------------------------------------------------------------+
//| Macros utilitaires                                                |
//+------------------------------------------------------------------+
#define SAFE_DELETE(ptr)      if(ptr != NULL) { delete ptr; ptr = NULL; }
#define ARRAY_SIZE(arr)       (sizeof(arr) / sizeof(arr[0]))
#define IS_BUY(dir)           (dir == SIGNAL_BUY)
#define IS_SELL(dir)          (dir == SIGNAL_SELL)
#define ABS_VALUE(x)          ((x) < 0 ? -(x) : (x))
#define MAX_VALUE(a, b)       ((a) > (b) ? (a) : (b))
#define MIN_VALUE(a, b)       ((a) < (b) ? (a) : (b))
#define CLAMP(x, min, max)    MIN_VALUE(MAX_VALUE(x, min), max)

//--- Conversion points/prix
#define POINTS_TO_PRICE(pts, sym)  ((pts) * SymbolInfoDouble(sym, SYMBOL_POINT))
#define PRICE_TO_POINTS(prc, sym)  ((prc) / SymbolInfoDouble(sym, SYMBOL_POINT))

//--- Vérification de tendance
#define IS_UPTREND(state)     ((state) == TREND_UP_WEAK || (state) == TREND_UP_STRONG)
#define IS_DOWNTREND(state)   ((state) == TREND_DOWN_WEAK || (state) == TREND_DOWN_STRONG)
#define IS_STRONG_TREND(state) ((state) == TREND_UP_STRONG || (state) == TREND_DOWN_STRONG)

//+------------------------------------------------------------------+
//| Noms des symboles                                                 |
//+------------------------------------------------------------------+
const string SYMBOL_NAMES[] = {
   "EURUSD",
   "GBPUSD",
   "USDJPY",
   "USDCHF",
   "AUDUSD",
   "USDCAD",
   "NZDUSD"
};

//+------------------------------------------------------------------+
//| Corrélations entre paires (matrice simplifiée)                    |
//| 1 = corrélé positif, -1 = corrélé négatif, 0 = non corrélé       |
//+------------------------------------------------------------------+
const int PAIR_CORRELATIONS[PAIR_COUNT][PAIR_COUNT] = {
   //EUR  GBP  JPY  CHF  AUD  CAD  NZD
   {  1,   1,  -1,  -1,   1,  -1,   1 }, // EURUSD
   {  1,   1,  -1,  -1,   1,  -1,   1 }, // GBPUSD
   { -1,  -1,   1,   1,  -1,   1,  -1 }, // USDJPY
   { -1,  -1,   1,   1,  -1,   1,  -1 }, // USDCHF
   {  1,   1,  -1,  -1,   1,  -1,   1 }, // AUDUSD
   { -1,  -1,   1,   1,  -1,   1,  -1 }, // USDCAD
   {  1,   1,  -1,  -1,   1,  -1,   1 }  // NZDUSD
};

#endif // __DEFINES_MQH__
//+------------------------------------------------------------------+
