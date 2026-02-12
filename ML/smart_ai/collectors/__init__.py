"""
Data Collectors for Smart AI Trading System
Collects news, economic calendar, and fundamental data
"""

from .base_collector import BaseCollector
from .news_collector import NewsCollector
from .calendar_collector import CalendarCollector
from .fundamental_collector import FundamentalCollector

__all__ = ['BaseCollector', 'NewsCollector', 'CalendarCollector', 'FundamentalCollector']
