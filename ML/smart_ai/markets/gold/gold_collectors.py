"""
Gold-Specific Data Collectors

Collects unique data sources for gold trading:
1. DXY (US Dollar Index) - Inverse correlation
2. Real Yields (10Y - Inflation expectations)
3. Gold/Silver Ratio
4. Central Bank Activity
5. Geopolitical Risk Index
6. ETF Flows (GLD, IAU)
7. COT Data for Gold Futures
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np

try:
    import requests
except ImportError:
    requests = None

try:
    from fredapi import Fred
    HAS_FRED = True
except ImportError:
    HAS_FRED = False

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

try:
    import pandas as pd
except ImportError:
    pd = None

logger = logging.getLogger(__name__)


class GoldMacroCollector:
    """
    Collects macro data relevant to gold prices.

    Key relationships:
    - Gold vs DXY: Strong inverse correlation (-0.7 to -0.9)
    - Gold vs Real Yields: Inverse correlation (gold = zero yield asset)
    - Gold vs Inflation: Positive correlation (inflation hedge)
    - Gold vs VIX: Positive in crises (safe haven)
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred = None
        self._using_fallback = True  # Assume fallback until proven otherwise
        if HAS_FRED and fred_api_key:
            try:
                self.fred = Fred(api_key=fred_api_key)
                self._using_fallback = False
                logger.info("FRED API initialized for Gold macro data")
            except Exception as e:
                logger.warning(f"FRED initialization failed: {e}")

        self._cache = {}
        self._cache_ttl = 3600  # 1 hour

        logger.info(f"GoldMacroCollector initialized (using_fallback={self._using_fallback})")

    def is_real_data(self) -> bool:
        """Return True if collector has real data (FRED or yfinance), not constants."""
        return not self._using_fallback

    def get_historical_macro_series(self, start_date: str, end_date: str) -> Optional['pd.DataFrame']:
        """
        Get historical DXY, VIX, and 10Y yield series via yfinance.

        Args:
            start_date: Start date string 'YYYY-MM-DD'
            end_date: End date string 'YYYY-MM-DD'

        Returns:
            DataFrame with columns [dxy_value, vix_level, nominal_yield_10y]
            and DatetimeIndex, or None on failure.
        """
        if not HAS_YFINANCE or pd is None:
            logger.warning("yfinance not available for historical macro data")
            return None

        try:
            dxy = yf.download("DX-Y.NYB", start=start_date, end=end_date, progress=False)
            vix = yf.download("^VIX", start=start_date, end=end_date, progress=False)
            tnx = yf.download("^TNX", start=start_date, end=end_date, progress=False)

            if dxy.empty and vix.empty and tnx.empty:
                logger.warning("yfinance returned no data for macro series")
                return None

            result = pd.DataFrame(index=pd.date_range(start=start_date, end=end_date, freq='D'))

            if not dxy.empty:
                close_col = dxy['Close'].squeeze() if isinstance(dxy['Close'], pd.DataFrame) else dxy['Close']
                result['dxy_value'] = close_col
            if not vix.empty:
                close_col = vix['Close'].squeeze() if isinstance(vix['Close'], pd.DataFrame) else vix['Close']
                result['vix_level'] = close_col
            if not tnx.empty:
                close_col = tnx['Close'].squeeze() if isinstance(tnx['Close'], pd.DataFrame) else tnx['Close']
                result['nominal_yield_10y'] = close_col

            # Forward-fill weekends/holidays, limit to 5 days
            result = result.ffill(limit=5).bfill(limit=5)

            logger.info(f"Loaded historical macro: {len(result)} days, "
                       f"cols={list(result.columns)}")
            return result

        except Exception as e:
            logger.warning(f"yfinance macro fetch error: {e}")
            return None

    def get_dxy_data(self) -> Dict[str, float]:
        """
        Get US Dollar Index data.

        DXY is the most important correlation for gold.
        Strong USD = Weak Gold (typically)
        """
        if not self.fred:
            return self._get_default_dxy()

        try:
            # DXY from FRED (DTWEXBGS is trade-weighted USD)
            dxy = self.fred.get_series('DTWEXBGS', observation_start='2020-01-01')

            if dxy is None or len(dxy) == 0:
                return self._get_default_dxy()

            current = dxy.iloc[-1]
            prev_day = dxy.iloc[-2] if len(dxy) > 1 else current
            prev_week = dxy.iloc[-5] if len(dxy) > 5 else current
            prev_month = dxy.iloc[-22] if len(dxy) > 22 else current

            # Calculate changes
            daily_change = (current - prev_day) / prev_day
            weekly_change = (current - prev_week) / prev_week
            monthly_change = (current - prev_month) / prev_month

            # Moving averages
            ma_20 = dxy.tail(20).mean()
            ma_50 = dxy.tail(50).mean()

            return {
                'dxy_value': current,
                'dxy_daily_change': daily_change,
                'dxy_weekly_change': weekly_change,
                'dxy_monthly_change': monthly_change,
                'dxy_vs_ma20': (current - ma_20) / ma_20,
                'dxy_vs_ma50': (current - ma_50) / ma_50,
                'dxy_trend': 1 if current > ma_20 > ma_50 else (-1 if current < ma_20 < ma_50 else 0)
            }
        except Exception as e:
            logger.warning(f"DXY fetch error: {e}")
            return self._get_default_dxy()

    def _get_default_dxy(self) -> Dict[str, float]:
        return {
            'dxy_value': 100.0,
            'dxy_daily_change': 0.0,
            'dxy_weekly_change': 0.0,
            'dxy_monthly_change': 0.0,
            'dxy_vs_ma20': 0.0,
            'dxy_vs_ma50': 0.0,
            'dxy_trend': 0
        }

    def get_real_yields(self) -> Dict[str, float]:
        """
        Get real yield data (nominal yield - inflation expectations).

        Negative real yields = Bullish for gold
        Positive real yields = Bearish for gold
        """
        if not self.fred:
            return self._get_default_yields()

        try:
            # 10-Year Treasury Yield
            nominal_10y = self.fred.get_series('DGS10', observation_start='2020-01-01')

            # 10-Year Breakeven Inflation Rate
            breakeven = self.fred.get_series('T10YIE', observation_start='2020-01-01')

            if nominal_10y is None or breakeven is None:
                return self._get_default_yields()

            # Real yield = Nominal - Inflation expectations
            current_nominal = nominal_10y.iloc[-1]
            current_breakeven = breakeven.iloc[-1]
            real_yield = current_nominal - current_breakeven

            # Previous values
            prev_real = (nominal_10y.iloc[-2] - breakeven.iloc[-2]) if len(nominal_10y) > 1 else real_yield
            prev_week_real = (nominal_10y.iloc[-5] - breakeven.iloc[-5]) if len(nominal_10y) > 5 else real_yield

            return {
                'real_yield': real_yield,
                'nominal_yield_10y': current_nominal,
                'breakeven_inflation': current_breakeven,
                'real_yield_change_daily': real_yield - prev_real,
                'real_yield_change_weekly': real_yield - prev_week_real,
                'real_yield_negative': 1 if real_yield < 0 else 0,
                'real_yield_bullish_gold': 1 if real_yield < -0.5 else 0
            }
        except Exception as e:
            logger.warning(f"Real yields fetch error: {e}")
            return self._get_default_yields()

    def _get_default_yields(self) -> Dict[str, float]:
        return {
            'real_yield': 0.0,
            'nominal_yield_10y': 4.0,
            'breakeven_inflation': 2.5,
            'real_yield_change_daily': 0.0,
            'real_yield_change_weekly': 0.0,
            'real_yield_negative': 0,
            'real_yield_bullish_gold': 0
        }

    def get_inflation_data(self) -> Dict[str, float]:
        """Get inflation data - gold is an inflation hedge."""
        if not self.fred:
            return self._get_default_inflation()

        try:
            # CPI Year-over-Year
            cpi = self.fred.get_series('CPIAUCSL', observation_start='2020-01-01')

            if cpi is None or len(cpi) < 13:
                return self._get_default_inflation()

            # YoY inflation
            current_cpi = cpi.iloc[-1]
            year_ago_cpi = cpi.iloc[-13] if len(cpi) >= 13 else cpi.iloc[0]
            yoy_inflation = (current_cpi - year_ago_cpi) / year_ago_cpi * 100

            # Month-over-month
            prev_cpi = cpi.iloc[-2]
            mom_inflation = (current_cpi - prev_cpi) / prev_cpi * 100

            return {
                'cpi_yoy': yoy_inflation,
                'cpi_mom': mom_inflation,
                'inflation_high': 1 if yoy_inflation > 3 else 0,
                'inflation_accelerating': 1 if mom_inflation > 0.3 else 0,
                'inflation_bullish_gold': 1 if yoy_inflation > 4 else 0
            }
        except Exception as e:
            logger.warning(f"Inflation fetch error: {e}")
            return self._get_default_inflation()

    def _get_default_inflation(self) -> Dict[str, float]:
        return {
            'cpi_yoy': 3.0,
            'cpi_mom': 0.2,
            'inflation_high': 0,
            'inflation_accelerating': 0,
            'inflation_bullish_gold': 0
        }

    def get_vix_data(self) -> Dict[str, float]:
        """
        Get VIX (fear index) data.

        High VIX + Gold rally = Flight to safety
        """
        if not self.fred:
            return self._get_default_vix()

        try:
            vix = self.fred.get_series('VIXCLS', observation_start='2020-01-01')

            if vix is None or len(vix) == 0:
                return self._get_default_vix()

            current = vix.iloc[-1]
            ma_20 = vix.tail(20).mean()
            percentile = (vix < current).mean()

            return {
                'vix_level': current,
                'vix_vs_ma20': (current - ma_20) / ma_20,
                'vix_percentile': percentile,
                'vix_elevated': 1 if current > 25 else 0,
                'vix_extreme': 1 if current > 35 else 0,
                'vix_spike': 1 if current > ma_20 * 1.3 else 0
            }
        except Exception as e:
            logger.warning(f"VIX fetch error: {e}")
            return self._get_default_vix()

    def _get_default_vix(self) -> Dict[str, float]:
        return {
            'vix_level': 15.0,
            'vix_vs_ma20': 0.0,
            'vix_percentile': 0.5,
            'vix_elevated': 0,
            'vix_extreme': 0,
            'vix_spike': 0
        }

    def collect_all(self) -> Dict[str, float]:
        """Collect all macro data for gold."""
        if not self.fred:
            self._using_fallback = True
        data = {}
        data.update(self.get_dxy_data())
        data.update(self.get_real_yields())
        data.update(self.get_inflation_data())
        data.update(self.get_vix_data())
        return data


class GoldSilverRatioCollector:
    """
    Tracks Gold/Silver ratio - important indicator for gold direction.

    High ratio (>80): Gold overvalued vs Silver, potential gold weakness
    Low ratio (<60): Silver catching up, often bullish precious metals
    """

    def __init__(self):
        self._mt5_initialized = False
        logger.info("GoldSilverRatioCollector initialized")

    def _init_mt5(self) -> bool:
        if not HAS_MT5:
            return False
        if self._mt5_initialized:
            return True

        if mt5.initialize():
            self._mt5_initialized = True
            return True
        return False

    def get_ratio(self) -> Dict[str, float]:
        """Calculate Gold/Silver ratio."""
        if not self._init_mt5():
            return self._get_default_ratio()

        try:
            # Get gold price
            gold_tick = mt5.symbol_info_tick('XAUUSD')
            if gold_tick is None:
                gold_tick = mt5.symbol_info_tick('GOLD')

            # Get silver price
            silver_tick = mt5.symbol_info_tick('XAGUSD')
            if silver_tick is None:
                silver_tick = mt5.symbol_info_tick('SILVER')

            if gold_tick is None or silver_tick is None:
                return self._get_default_ratio()

            gold_price = gold_tick.bid
            silver_price = silver_tick.bid

            if silver_price <= 0:
                return self._get_default_ratio()

            ratio = gold_price / silver_price

            # Historical average is around 60-70
            historical_avg = 65

            return {
                'gold_silver_ratio': ratio,
                'ratio_vs_avg': (ratio - historical_avg) / historical_avg,
                'ratio_elevated': 1 if ratio > 80 else 0,
                'ratio_depressed': 1 if ratio < 50 else 0,
                'gold_overvalued': 1 if ratio > 85 else 0,
                'silver_undervalued': 1 if ratio > 75 else 0
            }
        except Exception as e:
            logger.warning(f"Gold/Silver ratio error: {e}")
            return self._get_default_ratio()

    def get_historical_ratio_series(self, start_date: str, end_date: str) -> Optional['pd.Series']:
        """
        Get historical Gold/Silver ratio via yfinance futures.

        Args:
            start_date: Start date string 'YYYY-MM-DD'
            end_date: End date string 'YYYY-MM-DD'

        Returns:
            pd.Series of gold/silver ratio with DatetimeIndex, or None on failure.
        """
        if not HAS_YFINANCE or pd is None:
            logger.warning("yfinance not available for historical ratio data")
            return None

        try:
            gold = yf.download("GC=F", start=start_date, end=end_date, progress=False)
            silver = yf.download("SI=F", start=start_date, end=end_date, progress=False)

            if gold.empty or silver.empty:
                logger.warning("yfinance returned no data for gold/silver futures")
                return None

            gold_close = gold['Close'].squeeze() if isinstance(gold['Close'], pd.DataFrame) else gold['Close']
            silver_close = silver['Close'].squeeze() if isinstance(silver['Close'], pd.DataFrame) else silver['Close']

            # Align on common dates
            common_idx = gold_close.index.intersection(silver_close.index)
            if len(common_idx) == 0:
                return None

            ratio = gold_close.loc[common_idx] / silver_close.loc[common_idx].replace(0, np.nan)
            ratio = ratio.dropna()
            ratio.name = 'gold_silver_ratio'

            logger.info(f"Loaded historical gold/silver ratio: {len(ratio)} days")
            return ratio

        except Exception as e:
            logger.warning(f"yfinance ratio fetch error: {e}")
            return None

    def _get_default_ratio(self) -> Dict[str, float]:
        return {
            'gold_silver_ratio': 70.0,
            'ratio_vs_avg': 0.0,
            'ratio_elevated': 0,
            'ratio_depressed': 0,
            'gold_overvalued': 0,
            'silver_undervalued': 0
        }


class GoldSessionCollector:
    """
    Tracks gold-specific session patterns.

    Key gold trading sessions:
    - Asian session: Often low volatility
    - London AM Fix (10:30 AM London): Major price setting
    - London PM Fix (3:00 PM London): Second price setting
    - COMEX open (8:20 AM NY): US futures action
    - COMEX close (1:30 PM NY): Position squaring
    """

    # Session times (UTC)
    SESSIONS = {
        'asia': (23, 7),        # 11 PM - 7 AM UTC
        'london': (7, 16),      # 7 AM - 4 PM UTC
        'new_york': (13, 22),   # 1 PM - 10 PM UTC
        'london_fix_am': (10, 11),  # 10-11 AM UTC (AM Fix)
        'london_fix_pm': (15, 16),  # 3-4 PM UTC (PM Fix)
        'comex_active': (14, 19)    # 2-7 PM UTC (COMEX most active)
    }

    def __init__(self):
        logger.info("GoldSessionCollector initialized")

    def get_session_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Get current session features for gold."""
        if timestamp is None:
            timestamp = datetime.utcnow()

        hour = timestamp.hour
        day_of_week = timestamp.weekday()

        features = {
            # Session detection
            'gold_asia_session': 1 if self._in_session(hour, 'asia') else 0,
            'gold_london_session': 1 if self._in_session(hour, 'london') else 0,
            'gold_ny_session': 1 if self._in_session(hour, 'new_york') else 0,

            # Key gold times
            'gold_london_fix_am': 1 if self._in_session(hour, 'london_fix_am') else 0,
            'gold_london_fix_pm': 1 if self._in_session(hour, 'london_fix_pm') else 0,
            'gold_comex_active': 1 if self._in_session(hour, 'comex_active') else 0,

            # Session overlap (high liquidity)
            'gold_london_ny_overlap': 1 if 13 <= hour < 16 else 0,

            # Low liquidity warning
            'gold_low_liquidity': 1 if (hour >= 21 or hour < 2) else 0,

            # Day of week patterns
            'gold_monday': 1 if day_of_week == 0 else 0,
            'gold_friday': 1 if day_of_week == 4 else 0,
            'gold_weekend_risk': 1 if day_of_week == 4 and hour >= 20 else 0,

            # Best trading times for gold
            'gold_prime_time': 1 if 8 <= hour < 17 else 0,  # London + NY overlap

            # Cyclical encoding
            'gold_hour_sin': np.sin(2 * np.pi * hour / 24),
            'gold_hour_cos': np.cos(2 * np.pi * hour / 24),
            'gold_dow_sin': np.sin(2 * np.pi * day_of_week / 5),
            'gold_dow_cos': np.cos(2 * np.pi * day_of_week / 5)
        }

        return features

    def _in_session(self, hour: int, session: str) -> bool:
        start, end = self.SESSIONS.get(session, (0, 0))
        if start < end:
            return start <= hour < end
        else:  # Overnight session
            return hour >= start or hour < end


class GoldSeasonalCollector:
    """
    Tracks gold seasonal patterns.

    Historical patterns:
    - January-February: Often bullish (Chinese New Year buying)
    - March: Mixed
    - April-June: Often weak (tax selling)
    - July-August: Summer doldrums
    - September-November: Often bullish (Indian wedding season, Diwali)
    - December: Mixed (year-end positioning)
    """

    SEASONAL_BIAS = {
        1: 0.6,   # January: Bullish
        2: 0.6,   # February: Bullish
        3: 0.5,   # March: Neutral
        4: 0.4,   # April: Slightly bearish
        5: 0.4,   # May: Slightly bearish
        6: 0.45,  # June: Slightly bearish
        7: 0.5,   # July: Neutral
        8: 0.5,   # August: Neutral
        9: 0.6,   # September: Bullish
        10: 0.65, # October: Bullish
        11: 0.6,  # November: Bullish
        12: 0.5   # December: Neutral
    }

    def __init__(self):
        logger.info("GoldSeasonalCollector initialized")

    def get_seasonal_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Get seasonal features for gold."""
        if timestamp is None:
            timestamp = datetime.utcnow()

        month = timestamp.month
        day = timestamp.day

        # Seasonal bias
        seasonal_bias = self.SEASONAL_BIAS.get(month, 0.5)

        # Special events
        chinese_new_year = month == 1 or (month == 2 and day < 15)
        diwali_season = month == 10 or month == 11
        year_end = month == 12 and day > 20

        return {
            'gold_seasonal_bias': seasonal_bias,
            'gold_seasonal_bullish': 1 if seasonal_bias > 0.55 else 0,
            'gold_seasonal_bearish': 1 if seasonal_bias < 0.45 else 0,
            'gold_chinese_new_year': 1 if chinese_new_year else 0,
            'gold_diwali_season': 1 if diwali_season else 0,
            'gold_year_end': 1 if year_end else 0,
            'gold_q1': 1 if month <= 3 else 0,
            'gold_q2': 1 if 4 <= month <= 6 else 0,
            'gold_q3': 1 if 7 <= month <= 9 else 0,
            'gold_q4': 1 if month >= 10 else 0,
            'gold_month_sin': np.sin(2 * np.pi * month / 12),
            'gold_month_cos': np.cos(2 * np.pi * month / 12)
        }


if __name__ == '__main__':
    # Test collectors
    logging.basicConfig(level=logging.INFO)

    print("\n=== Gold Macro Data ===")
    macro = GoldMacroCollector()
    data = macro.collect_all()
    for k, v in sorted(data.items()):
        print(f"  {k}: {v}")

    print("\n=== Gold/Silver Ratio ===")
    ratio_collector = GoldSilverRatioCollector()
    ratio = ratio_collector.get_ratio()
    for k, v in ratio.items():
        print(f"  {k}: {v}")

    print("\n=== Session Features ===")
    session = GoldSessionCollector()
    features = session.get_session_features()
    for k, v in features.items():
        print(f"  {k}: {v}")

    print("\n=== Seasonal Features ===")
    seasonal = GoldSeasonalCollector()
    features = seasonal.get_seasonal_features()
    for k, v in features.items():
        print(f"  {k}: {v}")
