"""
Forex-Specific Data Collectors
===============================
Collects unique data sources for forex trading:
1. ForexMacroCollector - DXY, VIX, yields via yfinance (cached 1h)
2. ForexSessionCollector - London/NY/Asian/overlap with pair emphasis
3. ForexCentralBankCollector - FOMC/ECB/BOE/BOJ/RBA dates 2021-2026
4. ForexCOTCollector - Wraps existing COTCollector for forex futures

Pattern: gold_collectors.py
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    from fredapi import Fred
    HAS_FRED = True
except ImportError:
    HAS_FRED = False

logger = logging.getLogger(__name__)


# ============================================================
# Forex Macro Collector
# ============================================================

class ForexMacroCollector:
    """
    Collects macro data relevant to forex pairs.

    Key relationships:
    - DXY: Core driver for all USD pairs
    - VIX: Risk sentiment (risk-on = sell USD, risk-off = buy USD)
    - US 10Y (TNX): Yield differentials drive currency flows
    - US 2Y (IRX proxy): Short-end rates reflect policy expectations
    - Yield curve spread: Recession signal, risk sentiment
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred = None
        self._using_fallback = True
        if HAS_FRED and fred_api_key:
            try:
                self.fred = Fred(api_key=fred_api_key)
                self._using_fallback = False
                logger.info("FRED API initialized for Forex macro data")
            except Exception as e:
                logger.warning(f"FRED initialization failed: {e}")

        self._cache = {}
        self._cache_ttl = 3600  # 1 hour

        logger.info(f"ForexMacroCollector initialized (using_fallback={self._using_fallback})")

    def is_real_data(self) -> bool:
        return not self._using_fallback

    def get_historical_macro_series(self, start_date: str, end_date: str) -> Optional['pd.DataFrame']:
        """
        Get historical DXY, VIX, 10Y yield, and 2Y yield series via yfinance.

        Returns:
            DataFrame with columns [dxy_value, vix_level, yield_10y, yield_2y, yield_curve_spread]
        """
        if not HAS_YFINANCE or pd is None:
            logger.warning("yfinance not available for historical macro data")
            return None

        try:
            dxy = yf.download("DX-Y.NYB", start=start_date, end=end_date, progress=False)
            vix = yf.download("^VIX", start=start_date, end=end_date, progress=False)
            tnx = yf.download("^TNX", start=start_date, end=end_date, progress=False)
            irx = yf.download("^IRX", start=start_date, end=end_date, progress=False)

            if dxy.empty and vix.empty and tnx.empty:
                logger.warning("yfinance returned no data for macro series")
                return None

            result = pd.DataFrame(index=pd.date_range(start=start_date, end=end_date, freq='D'))

            def _squeeze_close(frame):
                if frame.empty:
                    return pd.Series(dtype=float)
                col = frame['Close']
                return col.squeeze() if isinstance(col, pd.DataFrame) else col

            if not dxy.empty:
                result['dxy_value'] = _squeeze_close(dxy)
            if not vix.empty:
                result['vix_level'] = _squeeze_close(vix)
            if not tnx.empty:
                result['yield_10y'] = _squeeze_close(tnx)
            if not irx.empty:
                result['yield_2y'] = _squeeze_close(irx)

            # Forward-fill weekends/holidays, limit to 5 days
            result = result.ffill(limit=5).bfill(limit=5)

            # Compute derived features
            if 'yield_10y' in result.columns and 'yield_2y' in result.columns:
                result['yield_curve_spread'] = result['yield_10y'] - result['yield_2y']

            if 'dxy_value' in result.columns:
                result['dxy_sma_20'] = result['dxy_value'].rolling(20).mean()
                result['dxy_change_5d'] = result['dxy_value'].pct_change(5)

            if 'vix_level' in result.columns:
                result['vix_sma_20'] = result['vix_level'].rolling(20).mean()
                result['vix_percentile'] = result['vix_level'].rolling(252, min_periods=50).rank(pct=True)

            # Risk-on composite: low VIX + weak DXY = risk-on
            if 'vix_level' in result.columns and 'dxy_value' in result.columns:
                vix_z = (result['vix_level'] - result['vix_level'].rolling(50, min_periods=10).mean()) / \
                        (result['vix_level'].rolling(50, min_periods=10).std() + 1e-10)
                dxy_z = (result['dxy_value'] - result['dxy_value'].rolling(50, min_periods=10).mean()) / \
                        (result['dxy_value'].rolling(50, min_periods=10).std() + 1e-10)
                result['risk_on_composite'] = -(vix_z + dxy_z) / 2  # Positive = risk-on

            logger.info(f"Loaded historical forex macro: {len(result)} days, cols={list(result.columns)}")
            return result

        except Exception as e:
            logger.warning(f"yfinance macro fetch error: {e}")
            return None

    def get_live_macro(self) -> Dict[str, float]:
        """Get latest macro data for live trading."""
        if not HAS_YFINANCE:
            return self._get_defaults()

        cache_key = 'live_macro'
        if cache_key in self._cache:
            cached_time, cached_data = self._cache[cache_key]
            if (datetime.now() - cached_time).total_seconds() < self._cache_ttl:
                return cached_data

        try:
            tickers = yf.download(
                "DX-Y.NYB ^VIX ^TNX ^IRX",
                period="5d", progress=False, group_by='ticker'
            )

            data = self._get_defaults()

            for sym, key in [("DX-Y.NYB", "dxy_value"), ("^VIX", "vix_level"),
                             ("^TNX", "yield_10y"), ("^IRX", "yield_2y")]:
                try:
                    col = tickers[sym]['Close']
                    if hasattr(col, 'iloc') and len(col.dropna()) > 0:
                        data[key] = float(col.dropna().iloc[-1])
                except Exception:
                    pass

            if data['yield_10y'] > 0 and data['yield_2y'] > 0:
                data['yield_curve_spread'] = data['yield_10y'] - data['yield_2y']

            self._cache[cache_key] = (datetime.now(), data)
            return data

        except Exception as e:
            logger.warning(f"Live macro fetch error: {e}")
            return self._get_defaults()

    def _get_defaults(self) -> Dict[str, float]:
        return {
            'dxy_value': 100.0,
            'vix_level': 15.0,
            'yield_10y': 4.0,
            'yield_2y': 4.5,
            'yield_curve_spread': -0.5,
            'dxy_sma_20': 100.0,
            'dxy_change_5d': 0.0,
            'vix_sma_20': 15.0,
            'vix_percentile': 0.5,
            'risk_on_composite': 0.0,
        }


# ============================================================
# Forex Session Collector
# ============================================================

class ForexSessionCollector:
    """
    Identifies forex trading sessions with per-pair emphasis.

    Sessions (UTC):
    - Asian:   00:00 - 08:00
    - London:  08:00 - 16:00
    - New York: 13:00 - 21:00
    - Overlap: 13:00 - 16:00 (highest liquidity)

    Per-pair emphasis:
    - USDJPY: Asian session boosted
    - EURUSD/GBPUSD: London session boosted
    - USDCAD: NY session boosted
    - AUDUSD: Asian session boosted
    """

    # Session emphasis per pair (session_name -> weight multiplier)
    PAIR_SESSION_EMPHASIS = {
        'EURUSD': {'london': 1.3, 'new_york': 1.1, 'asian': 0.7, 'overlap': 1.2},
        'GBPUSD': {'london': 1.4, 'new_york': 1.0, 'asian': 0.6, 'overlap': 1.2},
        'USDJPY': {'london': 1.0, 'new_york': 1.0, 'asian': 1.4, 'overlap': 1.1},
        'AUDUSD': {'london': 0.9, 'new_york': 1.0, 'asian': 1.3, 'overlap': 1.0},
        'USDCAD': {'london': 1.0, 'new_york': 1.3, 'asian': 0.7, 'overlap': 1.1},
    }

    def __init__(self):
        logger.info("ForexSessionCollector initialized")

    def get_session_features(self, timestamp: Optional[datetime] = None,
                             symbol: str = 'EURUSD') -> Dict[str, float]:
        """Get session features for a given timestamp and pair."""
        if timestamp is None:
            timestamp = datetime.utcnow()

        hour = timestamp.hour
        dow = timestamp.weekday()

        # Session detection
        asian = 1 if 0 <= hour < 8 else 0
        london = 1 if 8 <= hour < 16 else 0
        new_york = 1 if 13 <= hour < 21 else 0
        overlap = 1 if 13 <= hour < 16 else 0

        # Session name
        if overlap:
            session_name = 'overlap'
        elif london:
            session_name = 'london'
        elif new_york:
            session_name = 'new_york'
        elif asian:
            session_name = 'asian'
        else:
            session_name = 'off_hours'

        # Pair-specific session quality
        emphasis = self.PAIR_SESSION_EMPHASIS.get(symbol, {})
        session_quality = emphasis.get(session_name, 0.8)

        # Market active (0 = weekend/off-hours, 1 = active)
        market_active = 1 if dow < 5 and 0 <= hour < 22 else 0

        features = {
            'fx_asian_session': asian,
            'fx_london_session': london,
            'fx_ny_session': new_york,
            'fx_overlap_session': overlap,
            'fx_session_quality': session_quality,
            'fx_market_active': market_active,

            # Day patterns
            'fx_is_monday': 1 if dow == 0 else 0,
            'fx_is_friday': 1 if dow == 4 else 0,
            'fx_weekend_risk': 1 if dow == 4 and hour >= 20 else 0,

            # Cyclical encoding
            'fx_hour_sin': np.sin(2 * np.pi * hour / 24),
            'fx_hour_cos': np.cos(2 * np.pi * hour / 24),
            'fx_dow_sin': np.sin(2 * np.pi * dow / 5),
            'fx_dow_cos': np.cos(2 * np.pi * dow / 5),
        }

        return features


# ============================================================
# Forex Central Bank Collector
# ============================================================

class ForexCentralBankCollector:
    """
    Hardcoded central bank meeting dates 2021-2026.
    Returns days_until, is_day, is_week, blackout, post_drift.
    Selects relevant banks per pair.

    Relevant banks per pair:
    - EURUSD: FOMC, ECB
    - GBPUSD: FOMC, BOE
    - USDJPY: FOMC, BOJ
    - AUDUSD: FOMC, RBA
    - USDCAD: FOMC, BOC
    """

    # FOMC meeting dates (announcement day, typically Wednesday)
    FOMC_DATES = [
        # 2021
        '2021-01-27', '2021-03-17', '2021-04-28', '2021-06-16',
        '2021-07-28', '2021-09-22', '2021-11-03', '2021-12-15',
        # 2022
        '2022-01-26', '2022-03-16', '2022-05-04', '2022-06-15',
        '2022-07-27', '2022-09-21', '2022-11-02', '2022-12-14',
        # 2023
        '2023-02-01', '2023-03-22', '2023-05-03', '2023-06-14',
        '2023-07-26', '2023-09-20', '2023-11-01', '2023-12-13',
        # 2024
        '2024-01-31', '2024-03-20', '2024-05-01', '2024-06-12',
        '2024-07-31', '2024-09-18', '2024-11-07', '2024-12-18',
        # 2025
        '2025-01-29', '2025-03-19', '2025-05-07', '2025-06-18',
        '2025-07-30', '2025-09-17', '2025-11-05', '2025-12-17',
        # 2026
        '2026-01-28', '2026-03-18', '2026-05-06', '2026-06-17',
        '2026-07-29', '2026-09-16', '2026-11-04', '2026-12-16',
    ]

    # ECB Governing Council dates
    ECB_DATES = [
        # 2021
        '2021-01-21', '2021-03-11', '2021-04-22', '2021-06-10',
        '2021-07-22', '2021-09-09', '2021-10-28', '2021-12-16',
        # 2022
        '2022-02-03', '2022-03-10', '2022-04-14', '2022-06-09',
        '2022-07-21', '2022-09-08', '2022-10-27', '2022-12-15',
        # 2023
        '2023-02-02', '2023-03-16', '2023-05-04', '2023-06-15',
        '2023-07-27', '2023-09-14', '2023-10-26', '2023-12-14',
        # 2024
        '2024-01-25', '2024-03-07', '2024-04-11', '2024-06-06',
        '2024-07-18', '2024-09-12', '2024-10-17', '2024-12-12',
        # 2025
        '2025-01-30', '2025-03-06', '2025-04-17', '2025-06-05',
        '2025-07-24', '2025-09-11', '2025-10-30', '2025-12-18',
        # 2026
        '2026-01-22', '2026-03-05', '2026-04-16', '2026-06-04',
        '2026-07-16', '2026-09-10', '2026-10-29', '2026-12-17',
    ]

    # Bank of England MPC dates
    BOE_DATES = [
        # 2021
        '2021-02-04', '2021-03-18', '2021-05-06', '2021-06-24',
        '2021-08-05', '2021-09-23', '2021-11-04', '2021-12-16',
        # 2022
        '2022-02-03', '2022-03-17', '2022-05-05', '2022-06-16',
        '2022-08-04', '2022-09-22', '2022-11-03', '2022-12-15',
        # 2023
        '2023-02-02', '2023-03-23', '2023-05-11', '2023-06-22',
        '2023-08-03', '2023-09-21', '2023-11-02', '2023-12-14',
        # 2024
        '2024-02-01', '2024-03-21', '2024-05-09', '2024-06-20',
        '2024-08-01', '2024-09-19', '2024-11-07', '2024-12-19',
        # 2025
        '2025-02-06', '2025-03-20', '2025-05-08', '2025-06-19',
        '2025-08-07', '2025-09-18', '2025-11-06', '2025-12-18',
        # 2026
        '2026-02-05', '2026-03-19', '2026-05-07', '2026-06-18',
        '2026-08-06', '2026-09-17', '2026-11-05', '2026-12-17',
    ]

    # Bank of Japan dates (approximate — BOJ doesn't follow fixed schedule)
    BOJ_DATES = [
        # 2021
        '2021-01-21', '2021-03-19', '2021-04-27', '2021-06-18',
        '2021-07-16', '2021-09-22', '2021-10-28', '2021-12-17',
        # 2022
        '2022-01-18', '2022-03-18', '2022-04-28', '2022-06-17',
        '2022-07-21', '2022-09-22', '2022-10-28', '2022-12-20',
        # 2023
        '2023-01-18', '2023-03-10', '2023-04-28', '2023-06-16',
        '2023-07-28', '2023-09-22', '2023-10-31', '2023-12-19',
        # 2024
        '2024-01-23', '2024-03-19', '2024-04-26', '2024-06-14',
        '2024-07-31', '2024-09-20', '2024-10-31', '2024-12-19',
        # 2025
        '2025-01-24', '2025-03-14', '2025-05-01', '2025-06-17',
        '2025-07-31', '2025-09-19', '2025-10-31', '2025-12-19',
        # 2026
        '2026-01-22', '2026-03-13', '2026-04-28', '2026-06-16',
        '2026-07-29', '2026-09-17', '2026-10-29', '2026-12-18',
    ]

    # Reserve Bank of Australia dates
    RBA_DATES = [
        # 2021
        '2021-02-02', '2021-03-02', '2021-04-06', '2021-05-04',
        '2021-06-01', '2021-07-06', '2021-08-03', '2021-09-07',
        '2021-10-05', '2021-11-02', '2021-12-07',
        # 2022
        '2022-02-01', '2022-03-01', '2022-04-05', '2022-05-03',
        '2022-06-07', '2022-07-05', '2022-08-02', '2022-09-06',
        '2022-10-04', '2022-11-01', '2022-12-06',
        # 2023
        '2023-02-07', '2023-03-07', '2023-04-04', '2023-05-02',
        '2023-06-06', '2023-07-04', '2023-08-01', '2023-09-05',
        '2023-10-03', '2023-11-07', '2023-12-05',
        # 2024
        '2024-02-06', '2024-03-19', '2024-05-07', '2024-06-18',
        '2024-08-06', '2024-09-24', '2024-11-05', '2024-12-10',
        # 2025
        '2025-02-18', '2025-04-01', '2025-05-20', '2025-07-08',
        '2025-08-12', '2025-09-30', '2025-11-04', '2025-12-09',
        # 2026
        '2026-02-03', '2026-03-17', '2026-05-05', '2026-06-16',
        '2026-08-04', '2026-09-15', '2026-11-03', '2026-12-08',
    ]

    # Bank of Canada dates
    BOC_DATES = [
        # 2021
        '2021-01-20', '2021-03-10', '2021-04-21', '2021-06-09',
        '2021-07-14', '2021-09-08', '2021-10-27', '2021-12-08',
        # 2022
        '2022-01-26', '2022-03-02', '2022-04-13', '2022-06-01',
        '2022-07-13', '2022-09-07', '2022-10-26', '2022-12-07',
        # 2023
        '2023-01-25', '2023-03-08', '2023-04-12', '2023-06-07',
        '2023-07-12', '2023-09-06', '2023-10-25', '2023-12-06',
        # 2024
        '2024-01-24', '2024-03-06', '2024-04-10', '2024-06-05',
        '2024-07-24', '2024-09-04', '2024-10-23', '2024-12-11',
        # 2025
        '2025-01-29', '2025-03-12', '2025-04-16', '2025-06-04',
        '2025-07-30', '2025-09-03', '2025-10-29', '2025-12-10',
        # 2026
        '2026-01-21', '2026-03-04', '2026-04-15', '2026-06-03',
        '2026-07-15', '2026-09-02', '2026-10-28', '2026-12-09',
    ]

    # Which banks are relevant for each pair
    PAIR_BANKS = {
        'EURUSD': ['FOMC', 'ECB'],
        'GBPUSD': ['FOMC', 'BOE'],
        'USDJPY': ['FOMC', 'BOJ'],
        'AUDUSD': ['FOMC', 'RBA'],
        'USDCAD': ['FOMC', 'BOC'],
    }

    ALL_BANK_DATES = {
        'FOMC': FOMC_DATES,
        'ECB': ECB_DATES,
        'BOE': BOE_DATES,
        'BOJ': BOJ_DATES,
        'RBA': RBA_DATES,
        'BOC': BOC_DATES,
    }

    def __init__(self):
        # Pre-parse dates
        self._parsed_dates = {}
        for bank, dates in self.ALL_BANK_DATES.items():
            self._parsed_dates[bank] = sorted([
                pd.Timestamp(d) for d in dates
            ]) if pd is not None else []

        logger.info("ForexCentralBankCollector initialized")

    def get_cb_features(self, timestamp: Optional[datetime] = None,
                        symbol: str = 'EURUSD') -> Dict[str, float]:
        """Get central bank features for a given timestamp and pair."""
        if pd is None:
            return self._get_defaults()

        if timestamp is None:
            timestamp = datetime.utcnow()

        ts = pd.Timestamp(timestamp)
        banks = self.PAIR_BANKS.get(symbol, ['FOMC'])

        features = {}
        any_cb_day = False
        any_cb_week = False
        min_days_until = 999

        for bank in banks:
            dates = self._parsed_dates.get(bank, [])
            prefix = bank.lower()

            # Find next meeting
            future_dates = [d for d in dates if d >= ts]
            past_dates = [d for d in dates if d < ts]

            if future_dates:
                next_date = future_dates[0]
                days_until = (next_date - ts).days
            else:
                days_until = 90  # fallback

            # Is today a meeting day?
            is_day = 1 if any(abs((ts - d).days) < 1 for d in dates) else 0

            # Is this week a meeting week?
            is_week = 1 if days_until <= 7 else 0

            # Blackout period (1 week before meeting)
            blackout = 1 if 0 < days_until <= 7 else 0

            # Post-decision drift (3 days after meeting)
            post_drift = 0
            if past_dates:
                days_since_last = (ts - past_dates[-1]).days
                post_drift = 1 if 0 < days_since_last <= 3 else 0

            features[f'{prefix}_days_until'] = min(days_until, 90)
            features[f'{prefix}_is_day'] = is_day
            features[f'{prefix}_is_week'] = is_week
            features[f'{prefix}_blackout'] = blackout
            features[f'{prefix}_post_drift'] = post_drift

            if is_day:
                any_cb_day = True
            if is_week:
                any_cb_week = True
            min_days_until = min(min_days_until, days_until)

        # Aggregate features
        features['cb_any_day'] = 1 if any_cb_day else 0
        features['cb_any_week'] = 1 if any_cb_week else 0
        features['cb_min_days_until'] = min(min_days_until, 90)

        return features

    def _get_defaults(self) -> Dict[str, float]:
        return {
            'fomc_days_until': 30,
            'fomc_is_day': 0,
            'fomc_is_week': 0,
            'fomc_blackout': 0,
            'fomc_post_drift': 0,
            'cb_any_day': 0,
            'cb_any_week': 0,
            'cb_min_days_until': 30,
        }


# ============================================================
# Forex COT Collector (wraps existing COTCollector)
# ============================================================

class ForexCOTCollector:
    """
    Wraps the existing COTCollector for forex futures.
    Returns net_position, percentile, extreme flags.
    Weekly data ffilled to hourly.
    """

    # Map forex pair to COT currency codes
    PAIR_TO_COT = {
        'EURUSD': ('EUR', 'USD'),
        'GBPUSD': ('GBP', 'USD'),
        'USDJPY': ('USD', 'JPY'),
        'AUDUSD': ('AUD', 'USD'),
        'USDCAD': ('USD', 'CAD'),
    }

    def __init__(self):
        self._cot_collector = None
        try:
            from smart_ai.experts.cot_collector import COTCollector
            self._cot_collector = COTCollector()
        except ImportError:
            try:
                from ...experts.cot_collector import COTCollector
                self._cot_collector = COTCollector()
            except ImportError:
                logger.warning("COTCollector not available for forex")

        logger.info(f"ForexCOTCollector initialized (has_cot={self._cot_collector is not None})")

    def get_cot_features(self, symbol: str = 'EURUSD') -> Dict[str, float]:
        """Get COT features for a forex pair."""
        defaults = {
            'cot_net_position': 0.0,
            'cot_net_change': 0.0,
            'cot_percentile': 0.5,
            'cot_commercial_net': 0.0,
            'cot_extreme_long': 0,
            'cot_extreme_short': 0,
        }

        if self._cot_collector is None:
            return defaults

        pair_codes = self.PAIR_TO_COT.get(symbol)
        if pair_codes is None:
            return defaults

        base_currency, quote_currency = pair_codes

        try:
            # Get base currency COT
            if hasattr(self._cot_collector, 'get_latest'):
                cot_data = self._cot_collector.get_latest(base_currency)
                if cot_data is not None:
                    return {
                        'cot_net_position': float(getattr(cot_data, 'noncommercial_net', 0)),
                        'cot_net_change': float(getattr(cot_data, 'net_change', 0)),
                        'cot_percentile': float(getattr(cot_data, 'net_percentile', 50)) / 100.0,
                        'cot_commercial_net': float(getattr(cot_data, 'commercial_net', 0)),
                        'cot_extreme_long': 1 if getattr(cot_data, 'is_extreme_long', False) else 0,
                        'cot_extreme_short': 1 if getattr(cot_data, 'is_extreme_short', False) else 0,
                    }
        except Exception as e:
            logger.warning(f"COT fetch error for {symbol}: {e}")

        return defaults


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    print("\n=== Forex Macro Data ===")
    macro = ForexMacroCollector()
    data = macro.get_live_macro()
    for k, v in sorted(data.items()):
        print(f"  {k}: {v}")

    print("\n=== Session Features (EURUSD) ===")
    session = ForexSessionCollector()
    features = session.get_session_features(symbol='EURUSD')
    for k, v in features.items():
        print(f"  {k}: {v}")

    print("\n=== Central Bank Features (EURUSD) ===")
    cb = ForexCentralBankCollector()
    features = cb.get_cb_features(symbol='EURUSD')
    for k, v in features.items():
        print(f"  {k}: {v}")

    print("\n=== COT Features (EURUSD) ===")
    cot = ForexCOTCollector()
    features = cot.get_cot_features(symbol='EURUSD')
    for k, v in features.items():
        print(f"  {k}: {v}")
