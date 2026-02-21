"""
Smart AI Trading System
=======================
Advanced ML system with news sentiment, economic calendar, and market regime detection.

Features:
- News sentiment analysis (RSS feeds + NewsAPI)
- Economic calendar events (ForexFactory)
- Fundamental data (FRED API)
- Market regime classification
- Trade quality scoring
- NO_TRADE detection
- Expert Trading Modules:
  - Smart Money Concepts (SMC)
  - Order Flow Analysis
  - COT Data
  - Inter-market Correlations
  - Seasonality
  - Retail Sentiment
  - Position Management
  - Execution Optimization
"""

from .collectors import (
    NewsCollector,
    CalendarCollector,
    FundamentalCollector,
    SentimentAnalyzer
)
from .smart_ensemble import SmartEnsemble, SmartPrediction
from .features import SmartFeatureEngine
from .models import RegimeClassifier, QualityScorer, NoTradeDetector

# Expert modules
from .experts import (
    ExpertFeatureEngine,
    SmartMoneyConcepts,
    OrderFlowAnalyzer,
    COTCollector,
    InterMarketCorrelations,
    SeasonalityAnalyzer,
    RetailSentimentCollector,
    AdvancedPositionManager,
    ExecutionOptimizer
)

__all__ = [
    # Core
    'SmartEnsemble',
    'SmartPrediction',
    'SmartFeatureEngine',
    # Collectors
    'NewsCollector',
    'CalendarCollector',
    'FundamentalCollector',
    'SentimentAnalyzer',
    # Models
    'RegimeClassifier',
    'QualityScorer',
    'NoTradeDetector',
    # Expert Modules
    'ExpertFeatureEngine',
    'SmartMoneyConcepts',
    'OrderFlowAnalyzer',
    'COTCollector',
    'InterMarketCorrelations',
    'SeasonalityAnalyzer',
    'RetailSentimentCollector',
    'AdvancedPositionManager',
    'ExecutionOptimizer'
]
