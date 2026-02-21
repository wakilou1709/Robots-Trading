"""
Binary Options Feature Engine
==============================
Specialized feature engineering for binary options trading.

Key differences from Forex/Crypto:
1. NO position management (SL/TP irrelevant)
2. Direction is EVERYTHING - need high accuracy
3. Fixed expiration time - features must predict at expiry
4. Short-term momentum > long-term trend
5. Session timing is critical
6. News calendar events cause binary-unfriendly volatility

Focus areas:
- Short-term momentum indicators
- Overbought/oversold conditions (mean reversion)
- Session timing features
- News event proximity (avoid)
- Candle pattern recognition
- Multi-timeframe confluence
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, time
import logging

# Add parent paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

# Import shared collectors (same as forex for news/calendar)
try:
    from smart_ai.collectors.news_collector import NewsCollector
    from smart_ai.collectors.calendar_collector import CalendarCollector
    HAS_FOREX_COLLECTORS = True
except ImportError:
    HAS_FOREX_COLLECTORS = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BinaryFeatureEngine:
    """
    Generates features optimized for binary options direction prediction.

    Feature categories:
    - Short-term momentum (25+ features)
    - Mean reversion signals (15+ features)
    - Candle patterns (20+ features)
    - Session/Time features (15+ features)
    - News proximity (5+ features)
    - Multi-timeframe (10+ features)

    Total: ~90 direction-focused features

    NO features for:
    - Position sizing
    - Stop loss placement
    - Take profit levels
    - Trade management
    """

    def __init__(self, expiration_bars: int = 1):
        """
        Initialize binary options feature engine.

        Args:
            expiration_bars: Number of bars until option expires (1 = next bar)
        """
        self.expiration_bars = expiration_bars

        # Session times (UTC)
        self.sessions = {
            'sydney': (time(22, 0), time(7, 0)),
            'tokyo': (time(0, 0), time(9, 0)),
            'london': (time(8, 0), time(17, 0)),
            'newyork': (time(13, 0), time(22, 0))
        }

        # High volatility periods to avoid
        self.avoid_times = {
            'london_open': (time(8, 0), time(8, 30)),
            'newyork_open': (time(13, 0), time(13, 30)),
            'london_close': (time(16, 30), time(17, 0))
        }

        logger.info(f"BinaryFeatureEngine initialized (expiration: {expiration_bars} bars)")

    def generate_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate short-term momentum features.
        Focus on immediate price direction prediction.
        """
        features = pd.DataFrame(index=df.index)

        # Immediate returns
        features['return_1'] = df['close'].pct_change(1)
        features['return_2'] = df['close'].pct_change(2)
        features['return_3'] = df['close'].pct_change(3)
        features['return_5'] = df['close'].pct_change(5)

        # Momentum acceleration
        features['momentum_accel'] = features['return_1'] - features['return_1'].shift(1)

        # Very short RSI (faster signals)
        for period in [3, 5, 7, 9]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss.replace(0, np.inf)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # RSI divergence (price vs RSI)
        features['rsi_divergence'] = features['return_5'].rolling(5).corr(features['rsi_5'].diff(5))

        # Stochastic
        for period in [5, 9, 14]:
            lowest_low = df['low'].rolling(period).min()
            highest_high = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        features['williams_r'] = -100 * (df['high'].rolling(14).max() - df['close']) / \
                                  (df['high'].rolling(14).max() - df['low'].rolling(14).min() + 1e-10)

        # CCI (Commodity Channel Index)
        tp = (df['high'] + df['low'] + df['close']) / 3
        sma_tp = tp.rolling(20).mean()
        mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
        features['cci'] = (tp - sma_tp) / (0.015 * mad + 1e-10)

        # Money Flow Index
        if 'volume' in df.columns and df['volume'].sum() > 0:
            mf = tp * df['volume']
            mf_pos = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
            mf_neg = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
            features['mfi'] = 100 - (100 / (1 + mf_pos / (mf_neg + 1e-10)))

        # Rate of Change (multiple periods)
        for period in [3, 5, 10]:
            features[f'roc_{period}'] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period) * 100

        return features

    def generate_mean_reversion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate mean reversion features.
        Binary options often benefit from fading extremes.
        """
        features = pd.DataFrame(index=df.index)

        # Distance from moving averages
        for period in [5, 10, 20]:
            sma = df['close'].rolling(period).mean()
            features[f'dist_sma_{period}'] = (df['close'] - sma) / sma
            features[f'extreme_above_{period}'] = (features[f'dist_sma_{period}'] > 0.02).astype(int)
            features[f'extreme_below_{period}'] = (features[f'dist_sma_{period}'] < -0.02).astype(int)

        # Bollinger Band features
        sma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        bb_upper = sma20 + 2 * std20
        bb_lower = sma20 - 2 * std20

        features['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower + 1e-10)
        features['bb_squeeze'] = (bb_upper - bb_lower) / sma20
        features['above_upper_bb'] = (df['close'] > bb_upper).astype(int)
        features['below_lower_bb'] = (df['close'] < bb_lower).astype(int)

        # Keltner Channel
        atr = self._calculate_atr(df, 10)
        kc_upper = sma20 + 1.5 * atr
        kc_lower = sma20 - 1.5 * atr
        features['kc_position'] = (df['close'] - kc_lower) / (kc_upper - kc_lower + 1e-10)

        # Z-score (how many std from mean)
        for period in [10, 20]:
            mean = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'zscore_{period}'] = (df['close'] - mean) / (std + 1e-10)

        # Overextension detection
        features['overextended_up'] = (features['zscore_20'] > 2).astype(int)
        features['overextended_down'] = (features['zscore_20'] < -2).astype(int)

        return features

    def generate_candle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate candlestick pattern features.
        Important for short-term direction prediction.
        """
        features = pd.DataFrame(index=df.index)

        # Basic candle metrics
        body = df['close'] - df['open']
        body_abs = abs(body)
        range_size = df['high'] - df['low']
        upper_wick = df['high'] - df[['close', 'open']].max(axis=1)
        lower_wick = df[['close', 'open']].min(axis=1) - df['low']

        # Body ratios
        features['body_ratio'] = body_abs / (range_size + 1e-10)
        features['upper_wick_ratio'] = upper_wick / (range_size + 1e-10)
        features['lower_wick_ratio'] = lower_wick / (range_size + 1e-10)

        # Candle direction
        features['bullish_candle'] = (body > 0).astype(int)
        features['bearish_candle'] = (body < 0).astype(int)

        # Strong candles (large body, small wicks)
        body_ratio_filled = features['body_ratio'].fillna(0)
        features['strong_bullish'] = ((body > 0) & (body_ratio_filled > 0.7)).astype(int)
        features['strong_bearish'] = ((body < 0) & (body_ratio_filled > 0.7)).astype(int)

        # Doji (indecision)
        features['doji'] = (body_ratio_filled < 0.1).astype(int)

        # Hammer/Hanging man patterns
        features['hammer'] = ((lower_wick > 2 * body_abs) & (upper_wick < body_abs * 0.3)).fillna(False).astype(int)
        features['shooting_star'] = ((upper_wick > 2 * body_abs) & (lower_wick < body_abs * 0.3)).fillna(False).astype(int)

        # Engulfing patterns
        features['bullish_engulf'] = ((body > 0) &
                                       (df['open'] < df['close'].shift(1)) &
                                       (df['close'] > df['open'].shift(1)) &
                                       (body_abs > body_abs.shift(1))).fillna(False).astype(int)
        features['bearish_engulf'] = ((body < 0) &
                                       (df['open'] > df['close'].shift(1)) &
                                       (df['close'] < df['open'].shift(1)) &
                                       (body_abs > body_abs.shift(1))).fillna(False).astype(int)

        # Three bar patterns
        features['three_white_soldiers'] = ((body > 0) &
                                             (body.shift(1) > 0) &
                                             (body.shift(2) > 0) &
                                             (df['close'] > df['close'].shift(1)) &
                                             (df['close'].shift(1) > df['close'].shift(2))).fillna(False).astype(int)

        features['three_black_crows'] = ((body < 0) &
                                          (body.shift(1) < 0) &
                                          (body.shift(2) < 0) &
                                          (df['close'] < df['close'].shift(1)) &
                                          (df['close'].shift(1) < df['close'].shift(2))).fillna(False).astype(int)

        # Consecutive candles
        features['consec_bullish'] = (features['bullish_candle'].rolling(3).sum() == 3).fillna(False).astype(int)
        features['consec_bearish'] = (features['bearish_candle'].rolling(3).sum() == 3).fillna(False).astype(int)

        # Reversal potential (exhaustion after consecutive moves)
        consec_bull_shift = features['consec_bullish'].shift(1).fillna(0).astype(bool)
        consec_bear_shift = features['consec_bearish'].shift(1).fillna(0).astype(bool)
        features['bullish_exhaustion'] = (consec_bull_shift & (body < 0)).astype(int)
        features['bearish_exhaustion'] = (consec_bear_shift & (body > 0)).astype(int)

        return features

    def generate_session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate session/time features.
        Binary options are sensitive to session timing.
        """
        features = pd.DataFrame(index=df.index)

        # Extract time components
        if hasattr(df.index, 'hour'):
            hour = df.index.hour
            minute = df.index.minute
            day_of_week = df.index.dayofweek
        else:
            # Try to convert
            try:
                dt_index = pd.to_datetime(df.index)
                hour = dt_index.hour
                minute = dt_index.minute
                day_of_week = dt_index.dayofweek
            except:
                # If can't extract time, return empty features
                logger.warning("Cannot extract time from index")
                return features

        # Hour of day (cyclical encoding)
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)

        # Day of week
        features['day_of_week'] = day_of_week
        features['is_monday'] = (day_of_week == 0).astype(int)
        features['is_friday'] = (day_of_week == 4).astype(int)

        # Session detection
        current_time = hour + minute / 60

        # London session (8:00-17:00 UTC)
        features['london_session'] = ((hour >= 8) & (hour < 17)).astype(int)

        # New York session (13:00-22:00 UTC)
        features['newyork_session'] = ((hour >= 13) & (hour < 22)).astype(int)

        # Session overlap (best liquidity)
        features['session_overlap'] = ((hour >= 13) & (hour < 17)).astype(int)

        # Asian session (low volatility for EUR/USD)
        features['asian_session'] = ((hour >= 0) & (hour < 8)).astype(int)

        # Avoid volatile open periods
        features['london_open'] = ((hour == 8) & (minute < 30)).astype(int)
        features['newyork_open'] = ((hour == 13) & (minute < 30)).astype(int)

        # High-risk time flag
        features['avoid_trade'] = (features['london_open'] | features['newyork_open']).astype(int)

        # Best trading hours (based on backtests)
        features['prime_hours'] = (((hour >= 9) & (hour < 12)) |
                                    ((hour >= 14) & (hour < 16))).astype(int)

        return features

    def generate_confluence_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate confluence features combining multiple signals.
        Strong confluence = higher probability of correct direction.
        """
        features = pd.DataFrame(index=df.index)

        # Get sub-features
        momentum = self.generate_momentum_features(df)
        mean_rev = self.generate_mean_reversion_features(df)
        candles = self.generate_candle_features(df)

        # Bullish confluence
        bullish_signals = []
        if 'rsi_5' in momentum.columns:
            bullish_signals.append((momentum['rsi_5'] < 30).fillna(False).astype(int))  # Oversold
        if 'below_lower_bb' in mean_rev.columns:
            bullish_signals.append(mean_rev['below_lower_bb'].fillna(0).astype(int))
        if 'hammer' in candles.columns:
            bullish_signals.append(candles['hammer'].fillna(0).astype(int))
        if 'bullish_engulf' in candles.columns:
            bullish_signals.append(candles['bullish_engulf'].fillna(0).astype(int))

        if bullish_signals:
            features['bullish_confluence'] = pd.concat(bullish_signals, axis=1).sum(axis=1).fillna(0)
            features['strong_bullish_signal'] = (features['bullish_confluence'] >= 2).astype(int)

        # Bearish confluence
        bearish_signals = []
        if 'rsi_5' in momentum.columns:
            bearish_signals.append((momentum['rsi_5'] > 70).fillna(False).astype(int))  # Overbought
        if 'above_upper_bb' in mean_rev.columns:
            bearish_signals.append(mean_rev['above_upper_bb'].fillna(0).astype(int))
        if 'shooting_star' in candles.columns:
            bearish_signals.append(candles['shooting_star'].fillna(0).astype(int))
        if 'bearish_engulf' in candles.columns:
            bearish_signals.append(candles['bearish_engulf'].fillna(0).astype(int))

        if bearish_signals:
            features['bearish_confluence'] = pd.concat(bearish_signals, axis=1).sum(axis=1).fillna(0)
            features['strong_bearish_signal'] = (features['bearish_confluence'] >= 2).astype(int)

        # Net signal
        if 'bullish_confluence' in features.columns and 'bearish_confluence' in features.columns:
            features['net_confluence'] = features['bullish_confluence'] - features['bearish_confluence']

        return features

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(period).mean()

    def generate_all_features(self, df: pd.DataFrame, symbol: str = "") -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all binary options features.

        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info(f"Generating binary options features ({len(df)} bars)...")

        # Generate all feature categories
        momentum = self.generate_momentum_features(df)
        mean_rev = self.generate_mean_reversion_features(df)
        candles = self.generate_candle_features(df)
        session = self.generate_session_features(df)
        confluence = self.generate_confluence_features(df)

        # Combine all
        all_features = pd.concat([
            momentum, mean_rev, candles, session, confluence
        ], axis=1)

        # Clean up
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        all_features = all_features.fillna(0)

        # Drop warmup period
        warmup = 50
        all_features = all_features.iloc[warmup:]

        feature_names = list(all_features.columns)
        logger.info(f"Generated {len(feature_names)} binary features")

        return all_features, feature_names

    def get_feature_importance_for_direction(self) -> Dict[str, str]:
        """
        Return feature importance hints for direction prediction.
        """
        return {
            'high_importance': [
                'rsi_5', 'rsi_7', 'stoch_k_5', 'bb_position',
                'bullish_confluence', 'bearish_confluence',
                'strong_bullish', 'strong_bearish',
                'bullish_engulf', 'bearish_engulf'
            ],
            'medium_importance': [
                'zscore_10', 'roc_3', 'momentum_accel',
                'session_overlap', 'prime_hours',
                'hammer', 'shooting_star'
            ],
            'low_importance': [
                'hour_sin', 'hour_cos', 'day_of_week',
                'doji'
            ],
            'negative_importance': [
                'avoid_trade', 'london_open', 'newyork_open'
            ]
        }


if __name__ == '__main__':
    # Test binary feature engine
    print("Testing Binary Options Feature Engine...")
    print("=" * 60)

    engine = BinaryFeatureEngine(expiration_bars=1)

    # Create sample data with datetime index
    dates = pd.date_range('2024-01-01 00:00', periods=200, freq='H')
    np.random.seed(42)
    base_price = 1.1000
    prices = base_price + np.cumsum(np.random.randn(200) * 0.0005)

    df = pd.DataFrame({
        'open': prices + np.random.randn(200) * 0.0002,
        'high': prices + abs(np.random.randn(200) * 0.0005),
        'low': prices - abs(np.random.randn(200) * 0.0005),
        'close': prices,
        'volume': np.random.uniform(1000, 5000, 200)
    }, index=dates)

    # Generate features
    features_df, feature_names = engine.generate_all_features(df, 'EURUSD')

    print(f"\nGenerated {len(feature_names)} features")
    print(f"Data shape: {features_df.shape}")

    # Show feature importance hints
    importance = engine.get_feature_importance_for_direction()
    print("\nFeature importance for direction prediction:")
    for category, feats in importance.items():
        print(f"  {category}: {len(feats)} features")

    # Show sample values
    print("\nSample feature values (last row):")
    for col in feature_names[:15]:
        print(f"  {col}: {features_df[col].iloc[-1]:.4f}")
