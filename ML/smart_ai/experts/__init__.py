"""
Expert Trading Modules - Advanced techniques used by professional traders
=========================================================================

Modules:
- Smart Money Concepts (SMC): Order Blocks, FVG, Liquidity Sweeps
- Order Flow: Volume Profile, Delta, POC/VAH/VAL
- COT Data: Institutional positioning from CFTC
- Correlations: Inter-market analysis (DXY, VIX, Bonds, Commodities)
- Seasonality: Day/Week/Month patterns, Holiday effects
- Retail Sentiment: Contrarian indicators from brokers
- Position Management: Scaling, Pyramiding, Partial TP
- Execution: TWAP, VWAP, Optimal timing
"""

from .smart_money_concepts import SmartMoneyConcepts
from .order_flow import OrderFlowAnalyzer
from .cot_collector import COTCollector
from .correlations import InterMarketCorrelations
from .seasonality import SeasonalityAnalyzer
from .retail_sentiment import RetailSentimentCollector
from .position_manager import AdvancedPositionManager
from .execution_optimizer import ExecutionOptimizer
from .expert_engine import ExpertFeatureEngine, ExpertAnalysis

__all__ = [
    'SmartMoneyConcepts',
    'OrderFlowAnalyzer',
    'COTCollector',
    'InterMarketCorrelations',
    'SeasonalityAnalyzer',
    'RetailSentimentCollector',
    'AdvancedPositionManager',
    'ExecutionOptimizer',
    'ExpertFeatureEngine',
    'ExpertAnalysis'
]
