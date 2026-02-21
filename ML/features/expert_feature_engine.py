"""
expert_feature_engine.py - Unified Feature Engine for Expert Level Trading
===========================================================================
Single source of truth for features across training, inference, and backtesting.
Ensures perfect alignment between all components.

Features: 93 technical + 24 collector = 117 total
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))


class ExpertFeatureEngine:
    """
    Unified feature engine that produces identical features for:
    - Training
    - Inference (real-time)
    - Backtesting

    This ensures no feature mismatch between components.
    """

    # Feature groups and their counts
    FEATURE_GROUPS = {
        'ema': 12,           # EMA levels and price positions
        'rsi': 3,            # RSI variants
        'macd': 3,           # MACD components
        'bollinger': 4,      # Bollinger band features
        'stochastic': 2,     # Stochastic oscillator
        'atr': 2,            # ATR and ATR%
        'adx': 4,            # ADX and DI components
        'williams': 1,       # Williams %R
        'cci': 1,            # CCI
        'price_action': 8,   # HH, LL, patterns
        'order_blocks': 4,   # OB and FVG
        'structure': 2,      # BOS
        'support_resistance': 6,  # S/R levels
        'candle_patterns': 7,     # Candle patterns
        'pivot': 3,          # Pivot points
        'volume': 7,         # Volume analysis
        'volatility': 6,     # Volatility measures
        'session': 8,        # Session features
        'momentum': 9,       # Momentum indicators
        'collector': 24,     # News, Calendar, Fundamental
    }

    TOTAL_FEATURES = sum(FEATURE_GROUPS.values())  # 117

    def __init__(self, include_collectors: bool = False):
        """
        Initialize feature engine.

        Args:
            include_collectors: Include collector features (News, Calendar, FRED).
                Disabled by default because historical collector features are
                simulated with random noise and should not be used in production.
        """
        self.include_collectors = include_collectors
        self.feature_names = self._generate_feature_names()

    def _generate_feature_names(self) -> List[str]:
        """Generate ordered list of feature names."""
        names = []

        # EMA features (12)
        for period in [8, 13, 21, 55, 100, 200]:
            names.append(f'ema_{period}')
            names.append(f'price_vs_ema_{period}')

        # EMA crossovers
        names.extend(['ema_8_21_cross', 'ema_21_55_cross'])

        # RSI (3)
        names.extend(['rsi_7', 'rsi_14', 'rsi_21'])

        # MACD (3)
        names.extend(['macd', 'macd_signal', 'macd_histogram'])

        # Bollinger (4)
        names.extend(['bb_upper', 'bb_lower', 'bb_percent', 'bb_width'])

        # Stochastic (2)
        names.extend(['stoch_k', 'stoch_d'])

        # ATR (2)
        names.extend(['atr', 'atr_percent'])

        # ADX (4)
        names.extend(['adx', 'plus_di', 'minus_di', 'di_diff'])

        # Williams %R (1)
        names.append('williams_r')

        # CCI (1)
        names.append('cci')

        # Price action (8)
        names.extend(['higher_high', 'lower_low', 'higher_low', 'lower_high',
                      'bull_ob', 'bear_ob', 'fvg_bull', 'fvg_bear'])

        # Structure (2)
        names.extend(['bos_bull', 'bos_bear'])

        # Support/Resistance (6)
        names.extend(['dist_high_20', 'dist_low_20', 'dist_high_50', 'dist_low_50',
                      'pd_zone', 'range_position'])

        # Candle patterns (7)
        names.extend(['body_ratio', 'doji', 'hammer', 'shooting_star',
                      'engulfing_bull', 'engulfing_bear', 'inside_bar'])

        # Pivot (3)
        names.extend(['pivot_dist', 'r1_dist', 's1_dist'])

        # Volume (7)
        names.extend(['volume_ratio', 'volume_spike', 'obv', 'obv_slope',
                      'mfi', 'vol_price_corr', 'cvd'])

        # Volatility (6)
        names.extend(['atr_percentile', 'hist_volatility', 'vol_regime_low',
                      'vol_regime_high', 'bb_width_percentile', 'vol_change'])

        # Session (8)
        names.extend(['is_asian', 'is_london', 'is_ny', 'is_overlap',
                      'london_open_kz', 'ny_open_kz', 'dow_mon', 'dow_fri'])

        # Momentum (9)
        names.extend(['momentum_5', 'momentum_10', 'momentum_20', 'momentum_50',
                      'roc_12', 'momentum_accel', 'trend_alignment',
                      'consecutive_up', 'consecutive_down'])

        # Collector features (24)
        if self.include_collectors:
            # News (6)
            names.extend(['news_sentiment_base', 'news_sentiment_quote',
                         'news_sentiment_combined', 'news_confidence',
                         'news_count_1h', 'news_impact_avg'])

            # Calendar (8)
            names.extend(['hours_to_high_impact_base', 'hours_to_high_impact_quote',
                         'hours_to_any_event_base', 'hours_to_any_event_quote',
                         'high_impact_count_24h', 'event_risk_score',
                         'is_pre_event', 'is_post_event'])

            # Fundamental (10)
            names.extend(['rate_differential', 'rate_base', 'rate_quote',
                         'gdp_diff', 'cpi_diff', 'unemp_diff',
                         'vix_level', 'vix_normalized', 'yield_spread', 'dxy_index'])

        return names

    def calculate_features(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> pd.DataFrame:
        """
        Calculate all features for given OHLCV data.

        Args:
            df: DataFrame with columns [open, high, low, close, volume]
            symbol: Trading symbol for collector features

        Returns:
            DataFrame with all features
        """
        # Ensure lowercase columns
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]

        # Ensure we have required columns
        required = ['open', 'high', 'low', 'close']
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        if 'volume' not in df.columns:
            df['volume'] = 1000  # Default volume

        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']
        volume = df['volume']

        features = pd.DataFrame(index=df.index)

        # =============================================
        # EMA FEATURES (12)
        # =============================================
        for period in [8, 13, 21, 55, 100, 200]:
            ema = close.ewm(span=period, adjust=False).mean()
            features[f'ema_{period}'] = ema
            features[f'price_vs_ema_{period}'] = (close - ema) / ema

        features['ema_8_21_cross'] = (features['ema_8'] > features['ema_21']).astype(float)
        features['ema_21_55_cross'] = (features['ema_21'] > features['ema_55']).astype(float)

        # =============================================
        # RSI (3)
        # =============================================
        for period in [7, 14, 21]:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # =============================================
        # MACD (3)
        # =============================================
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        features['macd'] = ema_12 - ema_26
        features['macd_signal'] = features['macd'].ewm(span=9, adjust=False).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']

        # =============================================
        # BOLLINGER BANDS (4)
        # =============================================
        sma_20 = close.rolling(20).mean()
        std_20 = close.rolling(20).std()
        features['bb_upper'] = sma_20 + 2 * std_20
        features['bb_lower'] = sma_20 - 2 * std_20
        features['bb_percent'] = (close - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'] + 1e-10)
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / sma_20

        # =============================================
        # STOCHASTIC (2)
        # =============================================
        low_14 = low.rolling(14).min()
        high_14 = high.rolling(14).max()
        features['stoch_k'] = 100 * (close - low_14) / (high_14 - low_14 + 1e-10)
        features['stoch_d'] = features['stoch_k'].rolling(3).mean()

        # =============================================
        # ATR (2)
        # =============================================
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        features['atr'] = tr.rolling(14).mean()
        features['atr_percent'] = features['atr'] / close * 100

        # =============================================
        # ADX (4)
        # =============================================
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        atr_14 = features['atr']
        plus_di = 100 * plus_dm.rolling(14).mean() / (atr_14 + 1e-10)
        minus_di = 100 * minus_dm.rolling(14).mean() / (atr_14 + 1e-10)

        features['plus_di'] = plus_di
        features['minus_di'] = minus_di
        features['di_diff'] = plus_di - minus_di

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        features['adx'] = dx.rolling(14).mean()

        # =============================================
        # WILLIAMS %R (1)
        # =============================================
        features['williams_r'] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-10)

        # =============================================
        # CCI (1)
        # =============================================
        typical_price = (high + low + close) / 3
        sma_tp = typical_price.rolling(20).mean()
        mad = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
        features['cci'] = (typical_price - sma_tp) / (0.015 * mad + 1e-10)

        # =============================================
        # PRICE ACTION (8)
        # =============================================
        features['higher_high'] = (high > high.shift(1)).astype(float)
        features['lower_low'] = (low < low.shift(1)).astype(float)
        features['higher_low'] = (low > low.shift(1)).astype(float)
        features['lower_high'] = (high < high.shift(1)).astype(float)

        # Order blocks (simplified)
        body = close - open_price
        features['bull_ob'] = ((body.shift(1) < 0) & (body > 0) & (close > high.shift(1))).astype(float)
        features['bear_ob'] = ((body.shift(1) > 0) & (body < 0) & (close < low.shift(1))).astype(float)

        # Fair value gaps (simplified)
        features['fvg_bull'] = (low > high.shift(2)).astype(float)
        features['fvg_bear'] = (high < low.shift(2)).astype(float)

        # =============================================
        # STRUCTURE (2)
        # =============================================
        swing_high = high.rolling(5, center=True).max() == high
        swing_low = low.rolling(5, center=True).min() == low

        features['bos_bull'] = (close > high.rolling(20).max().shift(1)).astype(float)
        features['bos_bear'] = (close < low.rolling(20).min().shift(1)).astype(float)

        # =============================================
        # SUPPORT/RESISTANCE (6)
        # =============================================
        high_20 = high.rolling(20).max()
        low_20 = low.rolling(20).min()
        high_50 = high.rolling(50).max()
        low_50 = low.rolling(50).min()

        features['dist_high_20'] = (high_20 - close) / close * 100
        features['dist_low_20'] = (close - low_20) / close * 100
        features['dist_high_50'] = (high_50 - close) / close * 100
        features['dist_low_50'] = (close - low_50) / close * 100
        features['pd_zone'] = ((close > low_20) & (close < low_20 + (high_20 - low_20) * 0.3)).astype(float)
        features['range_position'] = (close - low_20) / (high_20 - low_20 + 1e-10)

        # =============================================
        # CANDLE PATTERNS (7)
        # =============================================
        body_size = (close - open_price).abs()
        full_range = high - low + 1e-10

        features['body_ratio'] = body_size / full_range
        features['doji'] = (body_size < 0.1 * full_range).astype(float)

        lower_wick = np.minimum(open_price, close) - low
        upper_wick = high - np.maximum(open_price, close)

        features['hammer'] = ((lower_wick > 2 * body_size) & (upper_wick < body_size)).astype(float)
        features['shooting_star'] = ((upper_wick > 2 * body_size) & (lower_wick < body_size)).astype(float)

        prev_body = (close.shift(1) - open_price.shift(1))
        curr_body = close - open_price

        features['engulfing_bull'] = ((prev_body < 0) & (curr_body > 0) &
                                       (curr_body.abs() > prev_body.abs())).astype(float)
        features['engulfing_bear'] = ((prev_body > 0) & (curr_body < 0) &
                                       (curr_body.abs() > prev_body.abs())).astype(float)
        features['inside_bar'] = ((high < high.shift(1)) & (low > low.shift(1))).astype(float)

        # =============================================
        # PIVOT POINTS (3)
        # =============================================
        pivot = (high.shift(1) + low.shift(1) + close.shift(1)) / 3
        r1 = 2 * pivot - low.shift(1)
        s1 = 2 * pivot - high.shift(1)

        features['pivot_dist'] = (close - pivot) / pivot * 100
        features['r1_dist'] = (r1 - close) / close * 100
        features['s1_dist'] = (close - s1) / close * 100

        # =============================================
        # VOLUME (7)
        # =============================================
        vol_sma = volume.rolling(20).mean()
        features['volume_ratio'] = volume / (vol_sma + 1e-10)
        features['volume_spike'] = (volume > 2 * vol_sma).astype(float)

        # OBV
        obv = (np.sign(close.diff()) * volume).cumsum()
        features['obv'] = obv
        features['obv_slope'] = obv.diff(5) / 5

        # MFI
        typical_price = (high + low + close) / 3
        raw_mf = typical_price * volume
        pos_mf = raw_mf.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
        neg_mf = raw_mf.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
        features['mfi'] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-10)))

        # Volume-price correlation (use lagged volume to avoid look-ahead)
        features['vol_price_corr'] = volume.shift(1).rolling(20).corr(close)

        # CVD (Cumulative Volume Delta) - simplified
        features['cvd'] = ((close - open_price) / full_range * volume).cumsum()

        # =============================================
        # VOLATILITY (6)
        # =============================================
        atr_pct = features['atr_percent'].rolling(100).rank(pct=True)
        features['atr_percentile'] = atr_pct

        returns = close.pct_change()
        features['hist_volatility'] = returns.rolling(20).std() * np.sqrt(252)

        vol_20 = returns.rolling(20).std()
        vol_50 = returns.rolling(50).std()
        features['vol_regime_low'] = (vol_20 < vol_50 * 0.8).astype(float)
        features['vol_regime_high'] = (vol_20 > vol_50 * 1.2).astype(float)

        bb_width_pct = features['bb_width'].rolling(100).rank(pct=True)
        features['bb_width_percentile'] = bb_width_pct

        features['vol_change'] = vol_20 / vol_20.shift(5) - 1

        # =============================================
        # SESSION FEATURES (8)
        # =============================================
        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour
            dow = df.index.dayofweek
        else:
            hour = pd.Series(12, index=df.index)
            dow = pd.Series(2, index=df.index)

        features['is_asian'] = ((hour >= 0) & (hour < 8)).astype(float)
        features['is_london'] = ((hour >= 8) & (hour < 16)).astype(float)
        features['is_ny'] = ((hour >= 13) & (hour < 22)).astype(float)
        features['is_overlap'] = ((hour >= 13) & (hour < 16)).astype(float)

        features['london_open_kz'] = ((hour >= 7) & (hour <= 9)).astype(float)
        features['ny_open_kz'] = ((hour >= 13) & (hour <= 15)).astype(float)

        features['dow_mon'] = (dow == 0).astype(float)
        features['dow_fri'] = (dow == 4).astype(float)

        # =============================================
        # MOMENTUM (9)
        # =============================================
        for period in [5, 10, 20, 50]:
            features[f'momentum_{period}'] = close / close.shift(period) - 1

        features['roc_12'] = (close - close.shift(12)) / close.shift(12) * 100
        features['momentum_accel'] = features['momentum_5'] - features['momentum_5'].shift(5)

        # Trend alignment
        trend_5 = (close > close.shift(5)).astype(int)
        trend_10 = (close > close.shift(10)).astype(int)
        trend_20 = (close > close.shift(20)).astype(int)
        features['trend_alignment'] = (trend_5 + trend_10 + trend_20) / 3

        # Consecutive bars
        up_streak = (close > close.shift(1)).astype(int)
        down_streak = (close < close.shift(1)).astype(int)

        features['consecutive_up'] = up_streak.groupby((up_streak != up_streak.shift()).cumsum()).cumsum()
        features['consecutive_down'] = down_streak.groupby((down_streak != down_streak.shift()).cumsum()).cumsum()

        # =============================================
        # COLLECTOR FEATURES (24) - Simulated for historical
        # =============================================
        if self.include_collectors:
            features = self._add_collector_features(features, df, symbol)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)

        # Log warning if too many NaN values
        nan_pct = features.isna().mean().mean()
        if nan_pct > 0.10:
            feat_logger = logging.getLogger(__name__)
            feat_logger.warning(
                f"High NaN rate ({nan_pct:.1%}) in features before fill. "
                "Check data quality and warmup period."
            )

        # Limit forward/backward fill propagation to avoid stale data
        features = features.ffill(limit=5).bfill(limit=5).fillna(0)

        # Normalize EMAs to price-relative values
        for period in [8, 13, 21, 55, 100, 200]:
            features[f'ema_{period}'] = features[f'ema_{period}'] / close

        # Normalize other absolute values
        features['bb_upper'] = features['bb_upper'] / close
        features['bb_lower'] = features['bb_lower'] / close
        features['atr'] = features['atr'] / close
        features['obv'] = features['obv'] / features['obv'].abs().max() if features['obv'].abs().max() > 0 else 0
        features['cvd'] = features['cvd'] / features['cvd'].abs().max() if features['cvd'].abs().max() > 0 else 0

        return features

    def _add_collector_features(self, features: pd.DataFrame, df: pd.DataFrame,
                                symbol: str) -> pd.DataFrame:
        """Add simulated collector features for historical data.

        WARNING: These features are generated with random noise (np.random)
        and do NOT contain real market data. They should only be used for
        prototyping and testing pipeline integration, never for production
        model training. Set include_collectors=False (the default) to disable.
        """
        logger = logging.getLogger(__name__)
        logger.warning(
            "Using SIMULATED collector features (random noise). "
            "These are NOT real market data. Set include_collectors=False for production."
        )
        n = len(df)
        np.random.seed(42)

        # NEWS FEATURES (6)
        sentiment_base = np.cumsum(np.random.normal(0, 0.1, n))
        sentiment_base = np.clip(sentiment_base / (np.std(sentiment_base) + 1e-10) * 0.3, -1, 1)

        features['news_sentiment_base'] = sentiment_base
        features['news_sentiment_quote'] = -sentiment_base * 0.5 + np.random.normal(0, 0.1, n)
        features['news_sentiment_combined'] = features['news_sentiment_base'] - features['news_sentiment_quote']

        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour
            features['news_count_1h'] = np.where((hour >= 8) & (hour <= 16),
                                                  np.random.poisson(3, n),
                                                  np.random.poisson(1, n))
        else:
            features['news_count_1h'] = np.random.poisson(2, n)

        features['news_confidence'] = np.clip(features['news_count_1h'] / 5, 0, 1)
        features['news_impact_avg'] = np.random.uniform(0.3, 0.7, n)

        # CALENDAR FEATURES (8)
        hours_to_event = np.random.exponential(48, n)
        hours_to_event = np.clip(hours_to_event, 0.5, 168)

        features['hours_to_high_impact_base'] = hours_to_event
        features['hours_to_high_impact_quote'] = hours_to_event * np.random.uniform(0.8, 1.2, n)
        features['hours_to_any_event_base'] = hours_to_event * 0.5
        features['hours_to_any_event_quote'] = hours_to_event * 0.6
        features['high_impact_count_24h'] = np.random.poisson(0.5, n)
        features['event_risk_score'] = np.clip(1 - hours_to_event / 24, 0, 1)
        features['is_pre_event'] = (hours_to_event < 2).astype(float)
        features['is_post_event'] = (np.random.random(n) < 0.02).astype(float)

        # FUNDAMENTAL FEATURES (10)
        base_ccy = symbol[:3].upper()
        quote_ccy = symbol[3:6].upper() if len(symbol) >= 6 else 'USD'

        rates = {
            'USD': 5.25, 'EUR': 4.50, 'GBP': 5.25, 'JPY': 0.10,
            'AUD': 4.35, 'CAD': 5.00, 'CHF': 1.75, 'NZD': 5.50
        }

        features['rate_base'] = rates.get(base_ccy, 3.0)
        features['rate_quote'] = rates.get(quote_ccy, 3.0)
        features['rate_differential'] = features['rate_base'] - features['rate_quote']

        features['gdp_diff'] = np.random.normal(0.5, 0.2, n)
        features['cpi_diff'] = np.random.normal(0.0, 0.3, n)
        features['unemp_diff'] = np.random.normal(0.0, 0.5, n)

        # VIX proxy from volatility
        if 'hist_volatility' in features.columns:
            features['vix_level'] = features['hist_volatility'] * 100
            features['vix_normalized'] = np.clip((features['vix_level'] - 10) / 40, 0, 1)
        else:
            features['vix_level'] = 15.0
            features['vix_normalized'] = 0.1

        features['yield_spread'] = np.random.normal(-0.3, 0.2, n)
        features['dxy_index'] = 100 + np.cumsum(np.random.normal(0, 0.1, n)) * 0.1

        return features

    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return self.feature_names.copy()

    def get_feature_count(self) -> int:
        """Get total number of features."""
        return len(self.feature_names)


# Convenience function
def calculate_expert_features(df: pd.DataFrame, symbol: str = 'EURUSD',
                              include_collectors: bool = True) -> pd.DataFrame:
    """
    Calculate expert-level features for given data.

    Args:
        df: OHLCV DataFrame
        symbol: Trading symbol
        include_collectors: Include collector features

    Returns:
        DataFrame with all features
    """
    engine = ExpertFeatureEngine(include_collectors=include_collectors)
    return engine.calculate_features(df, symbol)


if __name__ == "__main__":
    # Test
    print("ExpertFeatureEngine Test")
    print("=" * 50)

    engine = ExpertFeatureEngine()
    print(f"Total features: {engine.get_feature_count()}")
    print(f"Feature names: {engine.get_feature_names()[:10]}...")

    # Generate test data
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    test_df = pd.DataFrame({
        'open': np.random.uniform(1.08, 1.10, 500),
        'high': np.random.uniform(1.09, 1.11, 500),
        'low': np.random.uniform(1.07, 1.09, 500),
        'close': np.random.uniform(1.08, 1.10, 500),
        'volume': np.random.uniform(1000, 5000, 500)
    }, index=dates)

    features = engine.calculate_features(test_df, 'EURUSD')
    print(f"\nGenerated features shape: {features.shape}")
    print(f"Sample features:\n{features.iloc[-1].head(10)}")
