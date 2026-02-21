"""
Data Collectors for Smart AI Trading System
"""

from .base_collector import BaseCollector, DataBuffer
from .news_collector import NewsCollector
from .calendar_collector import CalendarCollector
from .fundamental_collector import FundamentalCollector

# SentimentAnalyzer is built into NewsCollector
SentimentAnalyzer = NewsCollector  # Alias for backwards compatibility

__all__ = [
    'BaseCollector',
    'DataBuffer',
    'NewsCollector',
    'CalendarCollector',
    'FundamentalCollector',
    'SentimentAnalyzer'
]
