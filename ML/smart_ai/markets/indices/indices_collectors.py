"""
Indices Data Collectors
Collects VIX, earnings calendar, Fed meetings, sector data, market breadth
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
import json
import os

logger = logging.getLogger(__name__)


class BaseIndicesCollector(ABC):
    """Base class for indices data collectors"""

    def __init__(self, cache_duration_minutes: int = 30):
        self.cache_duration = timedelta(minutes=cache_duration_minutes)
        self.cache: Dict[str, Any] = {}
        self.cache_time: Optional[datetime] = None

    def is_cache_valid(self) -> bool:
        if self.cache_time is None:
            return False
        return datetime.now() - self.cache_time < self.cache_duration

    @abstractmethod
    def collect(self) -> Dict[str, Any]:
        pass


class VIXCollector(BaseIndicesCollector):
    """
    VIX (Volatility Index) Collector
    Tracks fear/greed in the market
    """

    # VIX levels interpretation
    VIX_LEVELS = {
        'extreme_low': 12,      # Complacency
        'low': 15,              # Low fear
        'normal': 20,           # Normal
        'elevated': 25,         # Elevated fear
        'high': 30,             # High fear
        'extreme': 40,          # Panic
        'crisis': 50            # Market crisis
    }

    def __init__(self, fred_api_key: Optional[str] = None):
        super().__init__(cache_duration_minutes=15)
        self.fred_api_key = fred_api_key
        self.vix_history: List[float] = []

    def collect(self) -> Dict[str, Any]:
        """Collect VIX data and derived metrics"""
        if self.is_cache_valid():
            return self.cache

        try:
            vix_data = self._fetch_vix_data()
            self.cache = vix_data
            self.cache_time = datetime.now()
            return vix_data
        except Exception as e:
            logger.warning(f"VIX collection failed: {e}, using defaults")
            return self._get_default_vix()

    def _fetch_vix_data(self) -> Dict[str, Any]:
        """Fetch VIX from FRED API or fallback"""
        vix_value = 18.5  # Default normal VIX

        if self.fred_api_key:
            try:
                from fredapi import Fred
                fred = Fred(api_key=self.fred_api_key)
                vix_series = fred.get_series('VIXCLS', observation_start=datetime.now() - timedelta(days=30))
                if len(vix_series) > 0:
                    vix_value = float(vix_series.iloc[-1])
                    self.vix_history = vix_series.tail(20).tolist()
            except Exception as e:
                logger.debug(f"FRED VIX fetch failed: {e}")

        return self._calculate_vix_metrics(vix_value)

    def _calculate_vix_metrics(self, vix_value: float) -> Dict[str, Any]:
        """Calculate VIX-derived metrics"""
        # Determine VIX regime
        if vix_value < self.VIX_LEVELS['extreme_low']:
            regime = 'COMPLACENT'
            risk_level = 'HIGH'  # Complacency is risky
        elif vix_value < self.VIX_LEVELS['low']:
            regime = 'LOW_FEAR'
            risk_level = 'MEDIUM'
        elif vix_value < self.VIX_LEVELS['normal']:
            regime = 'NORMAL'
            risk_level = 'LOW'
        elif vix_value < self.VIX_LEVELS['elevated']:
            regime = 'ELEVATED'
            risk_level = 'MEDIUM'
        elif vix_value < self.VIX_LEVELS['high']:
            regime = 'HIGH_FEAR'
            risk_level = 'HIGH'
        elif vix_value < self.VIX_LEVELS['extreme']:
            regime = 'PANIC'
            risk_level = 'VERY_HIGH'
        else:
            regime = 'CRISIS'
            risk_level = 'EXTREME'

        # VIX percentile (simplified)
        vix_percentile = min(100, max(0, (vix_value - 10) / 40 * 100))

        # VIX spike detection
        vix_ma = sum(self.vix_history[-5:]) / max(1, len(self.vix_history[-5:])) if self.vix_history else vix_value
        vix_spike = vix_value > vix_ma * 1.2

        # Mean reversion signal (VIX tends to mean revert)
        vix_mean_reversion = 'NONE'
        if vix_value > 30:
            vix_mean_reversion = 'BULLISH'  # VIX likely to fall = stocks rise
        elif vix_value < 12:
            vix_mean_reversion = 'BEARISH'  # VIX likely to rise = stocks fall

        return {
            'vix': vix_value,
            'vix_regime': regime,
            'vix_risk_level': risk_level,
            'vix_percentile': vix_percentile,
            'vix_spike': vix_spike,
            'vix_mean_reversion': vix_mean_reversion,
            'vix_ma_5': vix_ma,
            'vix_above_20': vix_value > 20,
            'vix_above_30': vix_value > 30,
            'vix_below_15': vix_value < 15,
            'fear_greed_score': max(0, min(100, 100 - vix_percentile))  # Inverse of VIX
        }

    def _get_default_vix(self) -> Dict[str, Any]:
        return self._calculate_vix_metrics(18.5)


class EarningsCollector(BaseIndicesCollector):
    """
    Earnings Season Collector
    Tracks major company earnings and their market impact
    """

    # Major companies that move indices
    MARKET_MOVERS = {
        'US500': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK.B', 'JPM', 'V'],
        'US100': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'AVGO', 'COST', 'NFLX'],
        'US30': ['AAPL', 'MSFT', 'JPM', 'V', 'UNH', 'HD', 'PG', 'JNJ', 'CRM', 'MCD']
    }

    # Earnings seasons (approximate)
    EARNINGS_SEASONS = [
        (1, 15, 2, 15),   # Q4 earnings: Jan 15 - Feb 15
        (4, 15, 5, 15),   # Q1 earnings: Apr 15 - May 15
        (7, 15, 8, 15),   # Q2 earnings: Jul 15 - Aug 15
        (10, 15, 11, 15)  # Q3 earnings: Oct 15 - Nov 15
    ]

    def __init__(self):
        super().__init__(cache_duration_minutes=60)

    def collect(self) -> Dict[str, Any]:
        """Collect earnings season data"""
        if self.is_cache_valid():
            return self.cache

        now = datetime.now()

        # Check if in earnings season
        in_earnings_season = False
        days_to_season = 365

        for start_m, start_d, end_m, end_d in self.EARNINGS_SEASONS:
            season_start = datetime(now.year, start_m, start_d)
            season_end = datetime(now.year, end_m, end_d)

            if season_start <= now <= season_end:
                in_earnings_season = True
                days_to_season = 0
                break
            elif now < season_start:
                days_to = (season_start - now).days
                days_to_season = min(days_to_season, days_to)

        # Earnings week detection (Tues-Thurs typically heavy)
        earnings_week = in_earnings_season and now.weekday() in [1, 2, 3]

        # Pre-market moves are bigger during earnings
        pre_market_volatility = 'HIGH' if earnings_week else 'NORMAL'

        self.cache = {
            'in_earnings_season': in_earnings_season,
            'days_to_earnings_season': days_to_season,
            'earnings_week': earnings_week,
            'pre_market_volatility': pre_market_volatility,
            'earnings_impact_multiplier': 1.5 if earnings_week else 1.0,
            'avoid_overnight': earnings_week  # Gaps are common
        }
        self.cache_time = datetime.now()

        return self.cache


class FedCollector(BaseIndicesCollector):
    """
    Federal Reserve Data Collector
    Tracks FOMC meetings, rate decisions, and Fed speak
    """

    # FOMC meeting dates 2017-2026
    FOMC_DATES_2017 = [
        (2, 1), (3, 15), (5, 3), (6, 14),
        (7, 26), (9, 20), (11, 1), (12, 13)
    ]

    FOMC_DATES_2018 = [
        (1, 31), (3, 21), (5, 2), (6, 13),
        (8, 1), (9, 26), (11, 8), (12, 19)
    ]

    FOMC_DATES_2019 = [
        (1, 30), (3, 20), (5, 1), (6, 19),
        (7, 31), (9, 18), (10, 30), (12, 11)
    ]

    FOMC_DATES_2020 = [
        (1, 29), (3, 3), (3, 15), (4, 29),
        (6, 10), (7, 29), (9, 16), (11, 5), (12, 16)
    ]

    FOMC_DATES_2021 = [
        (1, 27), (3, 17), (4, 28), (6, 16),
        (7, 28), (9, 22), (11, 3), (12, 15)
    ]

    FOMC_DATES_2022 = [
        (1, 26), (3, 16), (5, 4), (6, 15),
        (7, 27), (9, 21), (11, 2), (12, 14)
    ]

    FOMC_DATES_2023 = [
        (2, 1), (3, 22), (5, 3), (6, 14),
        (7, 26), (9, 20), (11, 1), (12, 13)
    ]

    FOMC_DATES_2024 = [
        (1, 31), (3, 20), (5, 1), (6, 12),
        (7, 31), (9, 18), (11, 7), (12, 18)
    ]

    FOMC_DATES_2025 = [
        (1, 29), (3, 19), (5, 7), (6, 18),
        (7, 30), (9, 17), (11, 5), (12, 17)
    ]

    FOMC_DATES_2026 = [
        (1, 28), (3, 18), (4, 29), (6, 17),
        (7, 29), (9, 16), (11, 4), (12, 16)
    ]

    def __init__(self, fred_api_key: Optional[str] = None):
        super().__init__(cache_duration_minutes=60)
        self.fred_api_key = fred_api_key

    def collect(self) -> Dict[str, Any]:
        """Collect Fed-related data"""
        if self.is_cache_valid():
            return self.cache

        now = datetime.now()

        # Get next FOMC meeting
        fomc_dates = self._get_fomc_dates(now.year)
        next_fomc = None
        days_to_fomc = 365

        for month, day in fomc_dates:
            try:
                fomc_date = datetime(now.year, month, day)
                if fomc_date > now:
                    days_to = (fomc_date - now).days
                    if days_to < days_to_fomc:
                        days_to_fomc = days_to
                        next_fomc = fomc_date
            except ValueError:
                continue

        # FOMC proximity (high volatility expected)
        fomc_week = days_to_fomc <= 2  # Only block J-0, J-1, J-2 (not full week)
        fomc_day = days_to_fomc == 0

        # Fed blackout period (10 days before FOMC)
        fed_blackout = days_to_fomc <= 10

        # Get Fed Funds Rate
        fed_rate = self._get_fed_rate()

        # Rate expectations (simplified)
        rate_direction = 'HOLD'  # Could be enhanced with futures data

        self.cache = {
            'days_to_fomc': days_to_fomc,
            'fomc_week': fomc_week,
            'fomc_day': fomc_day,
            'fed_blackout': fed_blackout,
            'fed_rate': fed_rate,
            'rate_direction': rate_direction,
            'high_impact_period': fomc_week,
            'reduce_position_size': fomc_day,
            'volatility_multiplier': 2.0 if fomc_day else (1.3 if fomc_week else 1.0)
        }
        self.cache_time = datetime.now()

        return self.cache

    def _get_fomc_dates(self, year: int) -> List[tuple]:
        known_dates = {
            2017: self.FOMC_DATES_2017,
            2018: self.FOMC_DATES_2018,
            2019: self.FOMC_DATES_2019,
            2020: self.FOMC_DATES_2020,
            2021: self.FOMC_DATES_2021,
            2022: self.FOMC_DATES_2022,
            2023: self.FOMC_DATES_2023,
            2024: self.FOMC_DATES_2024,
            2025: self.FOMC_DATES_2025,
            2026: self.FOMC_DATES_2026,
        }
        if year in known_dates:
            return known_dates[year]

        # Estimate FOMC dates for unknown years (8 meetings/year, ~6 weeks apart)
        # FOMC typically meets in Jan, Mar, May, Jun, Jul, Sep, Nov, Dec
        logger.warning(
            f"No hardcoded FOMC dates for {year}. Using estimated schedule. "
            f"Update FOMC_DATES_{year} with actual Fed calendar."
        )
        return [
            (1, 29), (3, 19), (5, 7), (6, 18),
            (7, 30), (9, 17), (11, 5), (12, 17)
        ]

    def _get_fed_rate(self) -> float:
        """Get current Fed Funds Rate"""
        if self.fred_api_key:
            try:
                from fredapi import Fred
                fred = Fred(api_key=self.fred_api_key)
                rate = fred.get_series('FEDFUNDS').iloc[-1]
                return float(rate)
            except Exception:
                pass
        return 5.25  # Default current rate


class SectorCollector(BaseIndicesCollector):
    """
    Sector Rotation Collector
    Tracks sector performance and rotation patterns
    """

    # Sector ETFs for tracking
    SECTOR_ETFS = {
        'XLK': 'Technology',
        'XLF': 'Financials',
        'XLV': 'Healthcare',
        'XLE': 'Energy',
        'XLI': 'Industrials',
        'XLY': 'Consumer Discretionary',
        'XLP': 'Consumer Staples',
        'XLU': 'Utilities',
        'XLB': 'Materials',
        'XLRE': 'Real Estate',
        'XLC': 'Communication Services'
    }

    # Economic cycle sectors
    CYCLE_SECTORS = {
        'early_cycle': ['XLF', 'XLI', 'XLY'],      # Recovery
        'mid_cycle': ['XLK', 'XLC', 'XLI'],        # Expansion
        'late_cycle': ['XLE', 'XLB', 'XLV'],       # Peak
        'recession': ['XLU', 'XLP', 'XLV']         # Defensive
    }

    def __init__(self):
        super().__init__(cache_duration_minutes=60)
        self.sector_performance: Dict[str, float] = {}

    def collect(self) -> Dict[str, Any]:
        """Collect sector rotation data"""
        if self.is_cache_valid():
            return self.cache

        # Simplified sector analysis based on market conditions
        # In production, would fetch actual sector ETF performance

        now = datetime.now()

        # Seasonal sector tendencies
        month = now.month

        if month in [1, 2, 3]:  # Q1 - Tech tends to lead
            leading_sectors = ['XLK', 'XLC']
            lagging_sectors = ['XLE', 'XLU']
            cycle_phase = 'early_cycle'
        elif month in [4, 5, 6]:  # Q2 - Rotation begins
            leading_sectors = ['XLI', 'XLF']
            lagging_sectors = ['XLP', 'XLU']
            cycle_phase = 'mid_cycle'
        elif month in [7, 8, 9]:  # Q3 - Defensive rotation
            leading_sectors = ['XLV', 'XLP']
            lagging_sectors = ['XLY', 'XLK']
            cycle_phase = 'late_cycle'
        else:  # Q4 - Year-end rally
            leading_sectors = ['XLY', 'XLK']
            lagging_sectors = ['XLU', 'XLRE']
            cycle_phase = 'mid_cycle'

        # Risk-on vs Risk-off indicator
        # Simplified: Tech leading = risk-on, Utilities leading = risk-off
        risk_appetite = 'RISK_ON' if 'XLK' in leading_sectors else 'RISK_OFF'

        self.cache = {
            'leading_sectors': leading_sectors,
            'lagging_sectors': lagging_sectors,
            'cycle_phase': cycle_phase,
            'risk_appetite': risk_appetite,
            'tech_leading': 'XLK' in leading_sectors,
            'defensives_leading': any(s in leading_sectors for s in ['XLU', 'XLP', 'XLV']),
            'sector_rotation_signal': self._get_rotation_signal(cycle_phase)
        }
        self.cache_time = datetime.now()

        return self.cache

    def _get_rotation_signal(self, cycle_phase: str) -> str:
        """Get trading signal based on sector rotation"""
        if cycle_phase == 'early_cycle':
            return 'BULLISH'
        elif cycle_phase == 'mid_cycle':
            return 'NEUTRAL'
        elif cycle_phase == 'late_cycle':
            return 'CAUTIOUS'
        else:
            return 'BEARISH'


class MarketBreadthCollector(BaseIndicesCollector):
    """
    Market Breadth Collector
    Tracks advance/decline, new highs/lows, etc.
    """

    def __init__(self):
        super().__init__(cache_duration_minutes=30)
        self.breadth_history: List[Dict] = []

    def collect(self) -> Dict[str, Any]:
        """Collect market breadth data"""
        if self.is_cache_valid():
            return self.cache

        # Simplified breadth indicators
        # In production, would calculate from actual market data

        now = datetime.now()

        # Simulate breadth based on time patterns
        # Monday often weak, Friday often strong
        day_factor = {0: -0.1, 1: 0.05, 2: 0.1, 3: 0.05, 4: 0.15}
        base_breadth = 0.5 + day_factor.get(now.weekday(), 0)

        # Add some variation
        hour_factor = 0.1 if 14 <= now.hour <= 16 else 0  # Afternoon often stronger
        breadth_ratio = min(1.0, max(0.0, base_breadth + hour_factor))

        # Advance/Decline interpretation
        if breadth_ratio > 0.7:
            breadth_signal = 'STRONG_BULLISH'
            market_health = 'HEALTHY'
        elif breadth_ratio > 0.55:
            breadth_signal = 'BULLISH'
            market_health = 'HEALTHY'
        elif breadth_ratio > 0.45:
            breadth_signal = 'NEUTRAL'
            market_health = 'NEUTRAL'
        elif breadth_ratio > 0.3:
            breadth_signal = 'BEARISH'
            market_health = 'WEAK'
        else:
            breadth_signal = 'STRONG_BEARISH'
            market_health = 'WEAK'

        # McClellan-style oscillator (simplified)
        mcclellan = (breadth_ratio - 0.5) * 100

        # Divergence detection
        # If price up but breadth weak = bearish divergence
        breadth_divergence = 'NONE'

        self.cache = {
            'advance_decline_ratio': breadth_ratio,
            'breadth_signal': breadth_signal,
            'market_health': market_health,
            'mcclellan_oscillator': mcclellan,
            'breadth_divergence': breadth_divergence,
            'broad_participation': breadth_ratio > 0.6,
            'narrow_leadership': breadth_ratio < 0.4,
            'thrust_signal': abs(mcclellan) > 30
        }
        self.cache_time = datetime.now()

        return self.cache


class SessionCollector(BaseIndicesCollector):
    """
    Trading Session Collector for Indices
    Tracks US market sessions and key times
    """

    # Key market times (Eastern Time)
    MARKET_TIMES = {
        'pre_market_start': 4,      # 4:00 AM ET
        'pre_market_end': 9,        # 9:00 AM ET
        'market_open': 9,           # 9:30 AM ET
        'morning_session_end': 11,  # 11:30 AM ET
        'lunch_lull_start': 11,     # 11:30 AM ET
        'lunch_lull_end': 14,       # 2:00 PM ET
        'power_hour_start': 15,     # 3:00 PM ET
        'market_close': 16,         # 4:00 PM ET
        'after_hours_end': 20       # 8:00 PM ET
    }

    def __init__(self, utc_offset: int = None):
        """
        Args:
            utc_offset: Offset from UTC to Eastern Time. If None, auto-detects DST.
                        -5 = EST (Nov-Mar), -4 = EDT (Mar-Nov)
        """
        super().__init__(cache_duration_minutes=5)
        self._fixed_offset = utc_offset  # None = auto-detect DST

    def _get_et_offset(self, dt: datetime) -> int:
        """Get Eastern Time UTC offset, accounting for DST."""
        if self._fixed_offset is not None:
            return self._fixed_offset

        # US DST: 2nd Sunday of March to 1st Sunday of November
        year = dt.year

        # Find 2nd Sunday of March
        march_first = datetime(year, 3, 1)
        march_first_dow = march_first.weekday()  # 0=Monday, 6=Sunday
        days_to_sunday = (6 - march_first_dow) % 7
        dst_start = march_first + timedelta(days=days_to_sunday + 7)  # 2nd Sunday

        # Find 1st Sunday of November
        nov_first = datetime(year, 11, 1)
        nov_first_dow = nov_first.weekday()
        days_to_sunday = (6 - nov_first_dow) % 7
        dst_end = nov_first + timedelta(days=days_to_sunday)  # 1st Sunday

        if dst_start <= dt < dst_end:
            return -4  # EDT
        else:
            return -5  # EST

    def collect(self) -> Dict[str, Any]:
        """Collect session-related data"""
        now = datetime.now()
        now_utc = datetime.utcnow()

        # Convert UTC to Eastern Time with DST awareness
        utc_offset = self._get_et_offset(now_utc)
        et_hour = (now_utc.hour + utc_offset + 24) % 24

        # Determine current session
        if et_hour < 4:
            session = 'OVERNIGHT'
            session_quality = 'LOW'
            liquidity = 'VERY_LOW'
        elif et_hour < 9:
            session = 'PRE_MARKET'
            session_quality = 'MEDIUM'
            liquidity = 'LOW'
        elif et_hour < 10:
            session = 'MARKET_OPEN'
            session_quality = 'HIGH'
            liquidity = 'HIGH'
        elif et_hour < 11:
            session = 'MORNING'
            session_quality = 'HIGH'
            liquidity = 'HIGH'
        elif et_hour < 14:
            session = 'LUNCH_LULL'
            session_quality = 'LOW'
            liquidity = 'MEDIUM'
        elif et_hour < 15:
            session = 'AFTERNOON'
            session_quality = 'MEDIUM'
            liquidity = 'HIGH'
        elif et_hour < 16:
            session = 'POWER_HOUR'
            session_quality = 'HIGH'
            liquidity = 'VERY_HIGH'
        elif et_hour < 20:
            session = 'AFTER_HOURS'
            session_quality = 'LOW'
            liquidity = 'LOW'
        else:
            session = 'OVERNIGHT'
            session_quality = 'LOW'
            liquidity = 'VERY_LOW'

        # Market open/close flags (use UTC weekday to avoid local timezone issues)
        market_open = 9 <= et_hour < 16 and now_utc.weekday() < 5

        # First/last 30 minutes (most volatile)
        opening_volatility = et_hour == 9
        closing_volatility = et_hour == 15 and now.minute >= 30

        # Triple witching (3rd Friday of March, June, Sept, Dec)
        triple_witching = self._is_triple_witching(now)

        return {
            'session': session,
            'session_quality': session_quality,
            'liquidity': liquidity,
            'market_open': market_open,
            'et_hour': et_hour,
            'opening_volatility': opening_volatility,
            'closing_volatility': closing_volatility,
            'power_hour': session == 'POWER_HOUR',
            'lunch_lull': session == 'LUNCH_LULL',
            'triple_witching': triple_witching,
            'avoid_trading': session in ['OVERNIGHT', 'LUNCH_LULL'] or not market_open
        }

    def _is_triple_witching(self, dt: datetime) -> bool:
        """Check if it's a triple witching day"""
        if dt.month not in [3, 6, 9, 12]:
            return False
        if dt.weekday() != 4:  # Friday
            return False
        # Third Friday
        first_day = datetime(dt.year, dt.month, 1)
        first_friday = first_day + timedelta(days=(4 - first_day.weekday()) % 7)
        third_friday = first_friday + timedelta(weeks=2)
        return dt.date() == third_friday.date()


# Factory function
def create_indices_collectors(fred_api_key: Optional[str] = None) -> Dict[str, BaseIndicesCollector]:
    """Create all indices collectors"""
    return {
        'vix': VIXCollector(fred_api_key),
        'earnings': EarningsCollector(),
        'fed': FedCollector(fred_api_key),
        'sector': SectorCollector(),
        'breadth': MarketBreadthCollector(),
        'session': SessionCollector()
    }
