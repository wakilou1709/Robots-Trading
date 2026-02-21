"""
Seasonality & Temporal Patterns Analyzer
========================================
Analyzes time-based patterns:
- Day of week effects
- Month of year patterns
- End of month flows
- Quarter-end rebalancing
- Holiday effects
- Session patterns
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import calendar
import logging

logger = logging.getLogger(__name__)


# Historical day-of-week biases (simplified heuristics)
DAY_OF_WEEK_PATTERNS = {
    # Format: {symbol: {day: expected_return}} where 0=Monday
    'EURUSD': {0: 0.0002, 1: 0.0001, 2: 0.0, 3: -0.0001, 4: -0.0002},
    'GBPUSD': {0: 0.0001, 1: 0.0002, 2: 0.0, 3: -0.0001, 4: -0.0003},
    'USDJPY': {0: -0.0001, 1: 0.0001, 2: 0.0002, 3: 0.0, 4: -0.0002},
    'AUDUSD': {0: 0.0002, 1: 0.0001, 2: 0.0, 3: 0.0001, 4: -0.0002},
    'USDCAD': {0: -0.0001, 1: 0.0, 2: 0.0001, 3: 0.0001, 4: 0.0},
}

# Monthly patterns (historical tendencies)
MONTHLY_PATTERNS = {
    # Format: {symbol: {month: expected_direction}} where 1=January
    'EURUSD': {1: 1, 2: -1, 3: 0, 4: 1, 5: 0, 6: -1, 7: 0, 8: -1, 9: 1, 10: 0, 11: 0, 12: 1},
    'GBPUSD': {1: 1, 2: 0, 3: -1, 4: 1, 5: 0, 6: -1, 7: 0, 8: -1, 9: 0, 10: 1, 11: 0, 12: 1},
    'USDJPY': {1: -1, 2: 0, 3: 1, 4: 0, 5: -1, 6: 0, 7: 1, 8: 0, 9: -1, 10: 0, 11: 1, 12: 0},
}

# Major holidays that affect forex
HOLIDAYS = {
    'US': [
        (1, 1),   # New Year
        (1, 15),  # MLK Day (approx)
        (2, 19),  # Presidents Day (approx)
        (5, 27),  # Memorial Day (approx)
        (7, 4),   # Independence Day
        (9, 2),   # Labor Day (approx)
        (11, 28), # Thanksgiving (approx)
        (12, 25), # Christmas
    ],
    'UK': [
        (1, 1),   # New Year
        (4, 7),   # Easter (approx)
        (5, 6),   # May Day
        (5, 27),  # Spring Bank
        (8, 26),  # Summer Bank
        (12, 25), # Christmas
        (12, 26), # Boxing Day
    ],
    'JP': [
        (1, 1),   # New Year
        (1, 2),
        (1, 3),
        (4, 29),  # Golden Week
        (5, 3),
        (5, 4),
        (5, 5),
        (8, 13),  # Obon
        (8, 14),
        (8, 15),
    ]
}


@dataclass
class SeasonalityAnalysis:
    """Complete seasonality analysis."""
    # Current temporal position
    day_of_week: int  # 0=Monday
    day_name: str
    month: int
    week_of_month: int
    is_month_end: bool
    is_quarter_end: bool
    is_year_end: bool

    # Patterns
    day_pattern_score: float  # Expected direction based on day
    month_pattern_score: float  # Expected direction based on month
    eom_flow_expected: str  # "bullish", "bearish", "neutral"

    # Holiday effects
    near_holiday: bool
    holiday_impact: str  # "low_liquidity", "normal", "high_volatility"
    affected_currencies: List[str]

    # Session analysis
    current_session: str  # "asia", "london", "newyork", "overlap"
    session_quality: float  # 0-1
    time_to_session_end: float  # Hours

    # Composite score
    seasonality_score: float  # -1 to 1, positive = bullish
    trade_timing_quality: float  # 0-1


class SeasonalityAnalyzer:
    """
    Analyzes temporal patterns and seasonality.
    Identifies optimal trading times based on historical patterns.
    """

    def __init__(self):
        """Initialize seasonality analyzer."""
        self._historical_patterns: Dict[str, pd.DataFrame] = {}
        logger.info("SeasonalityAnalyzer initialized")

    def analyze(self, symbol: str,
                timestamp: Optional[datetime] = None) -> SeasonalityAnalysis:
        """
        Analyze seasonality for a symbol at given time.

        Args:
            symbol: Trading pair
            timestamp: Analysis time (default: now)

        Returns:
            SeasonalityAnalysis with temporal insights
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Basic temporal info
        day_of_week = timestamp.weekday()
        day_name = calendar.day_name[day_of_week]
        month = timestamp.month
        day = timestamp.day
        week_of_month = (day - 1) // 7 + 1

        # End of period flags
        days_in_month = calendar.monthrange(timestamp.year, month)[1]
        is_month_end = day >= days_in_month - 2
        is_quarter_end = is_month_end and month in [3, 6, 9, 12]
        is_year_end = is_month_end and month == 12

        # Day of week pattern
        day_score = self._get_day_pattern(symbol, day_of_week)

        # Monthly pattern
        month_score = self._get_month_pattern(symbol, month)

        # End of month flow
        eom_flow = self._analyze_eom_flow(symbol, is_month_end, is_quarter_end)

        # Holiday effects
        near_holiday, holiday_impact, affected_curr = self._check_holidays(timestamp)

        # Session analysis
        session, quality, time_to_end = self._analyze_session(symbol, timestamp)

        # Composite score
        seasonality_score = self._calculate_seasonality_score(
            day_score, month_score, eom_flow, holiday_impact
        )

        # Trade timing quality
        timing_quality = self._calculate_timing_quality(
            session, quality, near_holiday, day_of_week
        )

        return SeasonalityAnalysis(
            day_of_week=day_of_week,
            day_name=day_name,
            month=month,
            week_of_month=week_of_month,
            is_month_end=is_month_end,
            is_quarter_end=is_quarter_end,
            is_year_end=is_year_end,
            day_pattern_score=day_score,
            month_pattern_score=month_score,
            eom_flow_expected=eom_flow,
            near_holiday=near_holiday,
            holiday_impact=holiday_impact,
            affected_currencies=affected_curr,
            current_session=session,
            session_quality=quality,
            time_to_session_end=time_to_end,
            seasonality_score=seasonality_score,
            trade_timing_quality=timing_quality
        )

    def get_features(self, symbol: str,
                    timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Get seasonality features for ML model.

        Returns:
            Dict with seasonality features
        """
        analysis = self.analyze(symbol, timestamp)

        return {
            # Temporal features
            'season_day_of_week': float(analysis.day_of_week) / 4.0,
            'season_month': float(analysis.month - 1) / 11.0,
            'season_week_of_month': float(analysis.week_of_month - 1) / 4.0,

            # End of period
            'season_is_month_end': 1.0 if analysis.is_month_end else 0.0,
            'season_is_quarter_end': 1.0 if analysis.is_quarter_end else 0.0,
            'season_is_year_end': 1.0 if analysis.is_year_end else 0.0,

            # Pattern scores
            'season_day_pattern': analysis.day_pattern_score,
            'season_month_pattern': analysis.month_pattern_score,
            'season_eom_bullish': 1.0 if analysis.eom_flow_expected == 'bullish' else 0.0,
            'season_eom_bearish': 1.0 if analysis.eom_flow_expected == 'bearish' else 0.0,

            # Holiday
            'season_near_holiday': 1.0 if analysis.near_holiday else 0.0,
            'season_low_liquidity': 1.0 if analysis.holiday_impact == 'low_liquidity' else 0.0,

            # Session
            'season_session_quality': analysis.session_quality,
            'season_time_to_session_end': min(analysis.time_to_session_end / 8.0, 1.0),
            'season_is_london': 1.0 if analysis.current_session == 'london' else 0.0,
            'season_is_newyork': 1.0 if analysis.current_session == 'newyork' else 0.0,
            'season_is_overlap': 1.0 if analysis.current_session == 'overlap' else 0.0,

            # Composite
            'season_score': analysis.seasonality_score,
            'season_timing_quality': analysis.trade_timing_quality,
        }

    def _get_day_pattern(self, symbol: str, day: int) -> float:
        """Get day of week pattern score."""
        patterns = DAY_OF_WEEK_PATTERNS.get(symbol[:6], {})
        return patterns.get(day, 0.0) * 1000  # Scale to -1 to 1 range

    def _get_month_pattern(self, symbol: str, month: int) -> float:
        """Get monthly pattern score."""
        patterns = MONTHLY_PATTERNS.get(symbol[:6], {})
        return float(patterns.get(month, 0)) * 0.3  # Scale

    def _analyze_eom_flow(self, symbol: str, is_month_end: bool,
                         is_quarter_end: bool) -> str:
        """Analyze end of month/quarter flows."""
        if not is_month_end:
            return 'neutral'

        base = symbol[:3] if len(symbol) >= 3 else ''
        quote = symbol[3:6] if len(symbol) >= 6 else ''

        # USD tends to weaken at month end due to repatriation
        if quote == 'USD':
            return 'bullish'  # Non-USD strengthens
        elif base == 'USD':
            return 'bearish'  # USD weakens vs quote

        # Quarter end has larger flows
        if is_quarter_end:
            # EUR tends to strengthen at quarter end
            if base == 'EUR':
                return 'bullish'
            elif quote == 'EUR':
                return 'bearish'

        return 'neutral'

    def _check_holidays(self, timestamp: datetime) -> Tuple[bool, str, List[str]]:
        """Check for nearby holidays."""
        month = timestamp.month
        day = timestamp.day
        affected = []

        for country, holidays in HOLIDAYS.items():
            for h_month, h_day in holidays:
                if month == h_month and abs(day - h_day) <= 2:
                    if country == 'US':
                        affected.append('USD')
                    elif country == 'UK':
                        affected.append('GBP')
                    elif country == 'JP':
                        affected.append('JPY')

        if affected:
            # Multiple holidays = low liquidity
            if len(affected) > 1:
                return True, 'low_liquidity', affected
            else:
                return True, 'normal', affected

        return False, 'normal', []

    def _analyze_session(self, symbol: str,
                        timestamp: datetime) -> Tuple[str, float, float]:
        """Analyze trading session."""
        hour = timestamp.hour

        # Session times (UTC)
        sessions = {
            'asia': (0, 8),
            'london': (7, 16),
            'newyork': (13, 22),
            'overlap': (13, 16)  # London/NY overlap
        }

        # Determine current session
        if 13 <= hour < 16:
            session = 'overlap'
        elif 7 <= hour < 16:
            session = 'london'
        elif 13 <= hour < 22:
            session = 'newyork'
        elif 0 <= hour < 8:
            session = 'asia'
        else:
            session = 'off_hours'

        # Session quality by pair
        quality_map = {
            'EURUSD': {'london': 1.0, 'overlap': 1.0, 'newyork': 0.9, 'asia': 0.4},
            'GBPUSD': {'london': 1.0, 'overlap': 1.0, 'newyork': 0.8, 'asia': 0.3},
            'USDJPY': {'asia': 1.0, 'newyork': 0.9, 'london': 0.7, 'overlap': 0.8},
            'AUDUSD': {'asia': 1.0, 'overlap': 0.8, 'london': 0.6, 'newyork': 0.7},
            'USDCAD': {'newyork': 1.0, 'overlap': 0.9, 'london': 0.7, 'asia': 0.3},
        }

        pair = symbol[:6]
        pair_quality = quality_map.get(pair, {'london': 0.8, 'newyork': 0.8, 'asia': 0.5, 'overlap': 0.9})
        quality = pair_quality.get(session, 0.5)

        # Time to session end
        session_ends = {
            'asia': 8,
            'london': 16,
            'newyork': 22,
            'overlap': 16,
            'off_hours': 7
        }
        end_hour = session_ends.get(session, 24)
        time_to_end = (end_hour - hour) % 24

        return session, quality, float(time_to_end)

    def _calculate_seasonality_score(self, day_score: float, month_score: float,
                                     eom_flow: str, holiday_impact: str) -> float:
        """Calculate composite seasonality score."""
        score = 0.0

        # Day pattern
        score += day_score * 0.3

        # Month pattern
        score += month_score * 0.3

        # EOM flow
        if eom_flow == 'bullish':
            score += 0.2
        elif eom_flow == 'bearish':
            score -= 0.2

        # Holiday penalty
        if holiday_impact == 'low_liquidity':
            score *= 0.5  # Reduce confidence

        return max(-1.0, min(1.0, score))

    def _calculate_timing_quality(self, session: str, quality: float,
                                  near_holiday: bool, day_of_week: int) -> float:
        """Calculate overall trade timing quality."""
        timing = quality

        # Reduce on holidays
        if near_holiday:
            timing *= 0.7

        # Reduce on Friday (weekend risk)
        if day_of_week == 4:
            timing *= 0.8

        # Reduce on Monday (gap risk)
        if day_of_week == 0:
            timing *= 0.9

        # Reduce off-hours
        if session == 'off_hours':
            timing *= 0.5

        return timing
