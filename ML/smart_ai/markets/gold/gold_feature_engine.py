"""
Gold Feature Engine

Specialized feature engineering for XAUUSD trading using techniques
from professional gold traders:

1. DXY Correlation Analysis
2. Real Yields Impact
3. Gold/Silver Ratio
4. Session-Specific Patterns (London Fix, COMEX)
5. Seasonal Patterns (Chinese NY, Diwali)
6. Safe Haven Flows (VIX correlation)
7. Technical Analysis (optimized for gold)
8. Support/Resistance at round numbers ($1900, $2000, etc.)
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Local imports
from .gold_collectors import (
    GoldMacroCollector,
    GoldSilverRatioCollector,
    GoldSessionCollector,
    GoldSeasonalCollector
)

logger = logging.getLogger(__name__)


class GoldFeatureEngine:
    """
    Generates gold-specific features for ML models.

    Feature categories:
    - Technical (40+ features): Price action, momentum, volatility
    - Macro (20+ features): DXY, yields, inflation, VIX
    - Ratio (10+ features): Gold/Silver, correlations
    - Session (15+ features): London Fix, COMEX timing
    - Seasonal (15+ features): Monthly patterns, events
    - Round Numbers (10+ features): Key price levels

    Total: ~110 gold-specific features
    """

    # Key gold price levels (psychological)
    ROUND_NUMBERS = [1800, 1850, 1900, 1950, 2000, 2050, 2100, 2150, 2200, 2250, 2300, 2400, 2500]

    def __init__(self, fred_api_key: Optional[str] = None):
        """Initialize gold feature engine with all collectors."""
        # Initialize collectors
        self.macro_collector = GoldMacroCollector(fred_api_key=fred_api_key)
        self.ratio_collector = GoldSilverRatioCollector()
        self.session_collector = GoldSessionCollector()
        self.seasonal_collector = GoldSeasonalCollector()

        self.feature_names = []
        logger.info("GoldFeatureEngine initialized")

    def generate_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate technical analysis features optimized for gold."""
        features = pd.DataFrame(index=df.index)

        # === PRICE ACTION ===
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_2'] = df['close'].pct_change(2)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)
        features['returns_20'] = df['close'].pct_change(20)

        # Log returns
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Range and position
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Body and wicks
        body = df['close'] - df['open']
        features['body_ratio'] = body / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # === MOVING AVERAGES (Gold traders love MAs) ===
        for period in [9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # Golden cross / Death cross (50/200)
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['ma_spread_50_200'] = (sma_50 - sma_200) / sma_200

        # === MOMENTUM ===
        # RSI
        for period in [9, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / df['close']
        features['macd_signal'] = macd_signal / df['close']
        features['macd_hist'] = (macd - macd_signal) / df['close']
        features['macd_cross_up'] = ((macd > macd_signal) & (macd.shift(1) <= macd_signal.shift(1))).astype(int)
        features['macd_cross_down'] = ((macd < macd_signal) & (macd.shift(1) >= macd_signal.shift(1))).astype(int)

        # Stochastic
        for period in [9, 14, 21]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        features['williams_r_14'] = -100 * (df['high'].rolling(14).max() - df['close']) / \
                                    (df['high'].rolling(14).max() - df['low'].rolling(14).min() + 1e-10)

        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = df['close'].pct_change(period)

        # === VOLATILITY ===
        # ATR
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)

        for period in [10, 14, 21]:
            atr = tr.rolling(period).mean()
            features[f'atr_{period}'] = atr / df['close']
            features[f'atr_{period}_percentile'] = atr.rolling(100).apply(
                lambda x: (x.iloc[-1] > x).mean() if len(x) > 0 else 0.5
            )

        # Bollinger Bands
        for period in [20, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'bb_width_{period}'] = 4 * std / sma
            features[f'bb_position_{period}'] = (df['close'] - (sma - 2 * std)) / (4 * std + 1e-10)
            features[f'bb_squeeze_{period}'] = (std < std.rolling(100).mean() * 0.8).astype(int)

        # Keltner Channels
        ema_20 = df['close'].ewm(span=20).mean()
        atr_10 = tr.rolling(10).mean()
        features['keltner_position'] = (df['close'] - ema_20) / (2 * atr_10 + 1e-10)

        # === ADX (Trend Strength) ===
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        for period in [14, 21]:
            tr_smooth = tr.rolling(period).mean()
            plus_di = 100 * plus_dm.rolling(period).mean() / (tr_smooth + 1e-10)
            minus_di = 100 * minus_dm.rolling(period).mean() / (tr_smooth + 1e-10)
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            features[f'adx_{period}'] = dx.rolling(period).mean()
            features[f'di_diff_{period}'] = plus_di - minus_di

        # === VOLUME (if available) ===
        if 'volume' in df.columns and df['volume'].sum() > 0:
            features['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()

            # OBV
            obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
            features['obv_slope'] = obv.diff(10) / (obv.rolling(10).std() + 1e-10)

            # Volume-Price Trend
            vpt = ((df['close'].diff() / df['close'].shift(1)) * df['volume']).cumsum()
            features['vpt_slope'] = vpt.diff(10) / (vpt.rolling(10).std() + 1e-10)

        return features

    def generate_round_number_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate features based on psychological round number levels.

        Gold traders pay close attention to:
        - $1900, $2000, $2100, etc. (major)
        - $1950, $2050, etc. (minor)
        """
        features = pd.DataFrame(index=df.index)

        current_price = df['close']

        # Find nearest round numbers
        for level in self.ROUND_NUMBERS:
            dist = (current_price - level) / level
            features[f'dist_to_{level}'] = dist

        # Distance to nearest support/resistance
        features['nearest_round_above'] = current_price.apply(
            lambda x: min([l for l in self.ROUND_NUMBERS if l > x], default=x + 100)
        )
        features['nearest_round_below'] = current_price.apply(
            lambda x: max([l for l in self.ROUND_NUMBERS if l < x], default=x - 100)
        )

        features['dist_to_resistance'] = (features['nearest_round_above'] - current_price) / current_price
        features['dist_to_support'] = (current_price - features['nearest_round_below']) / current_price

        # At or near round number (within 0.5%)
        features['at_round_number'] = (features['dist_to_support'].abs() < 0.005).astype(int) | \
                                      (features['dist_to_resistance'].abs() < 0.005).astype(int)

        # Approaching resistance
        features['approaching_resistance'] = ((features['dist_to_resistance'] < 0.01) &
                                              (features['dist_to_resistance'] > 0)).astype(int)

        # Approaching support
        features['approaching_support'] = ((features['dist_to_support'] < 0.01) &
                                           (features['dist_to_support'] > 0)).astype(int)

        # Clean up temporary columns
        features = features.drop(['nearest_round_above', 'nearest_round_below'], axis=1)

        return features

    def generate_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate candlestick pattern features."""
        features = pd.DataFrame(index=df.index)

        # Body characteristics
        body = df['close'] - df['open']
        body_abs = abs(body)
        range_size = df['high'] - df['low']

        # Consecutive patterns
        bullish = (df['close'] > df['open']).astype(int)
        features['consec_bullish'] = bullish.rolling(3).sum()
        features['consec_bearish'] = (1 - bullish).rolling(3).sum()

        # Doji (small body)
        features['doji'] = (body_abs / (range_size + 1e-10) < 0.1).astype(int)

        # Hammer/Shooting star
        features['hammer'] = (
            (df['close'] > df['open']) &
            (body_abs / (range_size + 1e-10) > 0.3) &
            ((df['open'] - df['low']) > body_abs * 2)
        ).astype(int)

        features['shooting_star'] = (
            (df['close'] < df['open']) &
            (body_abs / (range_size + 1e-10) > 0.3) &
            ((df['high'] - df['open']) > body_abs * 2)
        ).astype(int)

        # Engulfing patterns
        features['bullish_engulfing'] = (
            (df['close'] > df['open']) &
            (df['close'].shift(1) < df['open'].shift(1)) &
            (df['close'] > df['open'].shift(1)) &
            (df['open'] < df['close'].shift(1))
        ).astype(int)

        features['bearish_engulfing'] = (
            (df['close'] < df['open']) &
            (df['close'].shift(1) > df['open'].shift(1)) &
            (df['close'] < df['open'].shift(1)) &
            (df['open'] > df['close'].shift(1))
        ).astype(int)

        # Inside bar (consolidation)
        features['inside_bar'] = (
            (df['high'] < df['high'].shift(1)) &
            (df['low'] > df['low'].shift(1))
        ).astype(int)

        # Outside bar (volatility expansion)
        features['outside_bar'] = (
            (df['high'] > df['high'].shift(1)) &
            (df['low'] < df['low'].shift(1))
        ).astype(int)

        return features

    def generate_macro_features(self) -> Dict[str, float]:
        """Generate macro-economic features for gold."""
        return self.macro_collector.collect_all()

    def generate_ratio_features(self) -> Dict[str, float]:
        """Generate gold/silver ratio features."""
        return self.ratio_collector.get_ratio()

    def generate_session_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Generate session-specific features."""
        return self.session_collector.get_session_features(timestamp)

    def generate_seasonal_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Generate seasonal features."""
        return self.seasonal_collector.get_seasonal_features(timestamp)

    def generate_all_features(self, df: pd.DataFrame,
                               timestamp: Optional[datetime] = None) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all gold-specific features.

        Args:
            df: OHLCV DataFrame with gold price data
            timestamp: Current timestamp for session/seasonal features

        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info(f"Generating gold features ({len(df)} bars)...")

        if timestamp is None:
            timestamp = datetime.now()

        # Technical features (time-series)
        tech_features = self.generate_technical_features(df)
        round_features = self.generate_round_number_features(df)
        pattern_features = self.generate_pattern_features(df)

        # Combine time-series features
        all_features = pd.concat([tech_features, round_features, pattern_features], axis=1)

        # Point-in-time features (broadcast to all rows)
        macro_dict = self.generate_macro_features()
        ratio_dict = self.generate_ratio_features()
        session_dict = self.generate_session_features(timestamp)
        seasonal_dict = self.generate_seasonal_features(timestamp)

        # Add point-in-time features
        for feat_dict in [macro_dict, ratio_dict, session_dict, seasonal_dict]:
            for key, value in feat_dict.items():
                all_features[key] = value

        # Clean up
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        nan_pct = all_features.isna().mean().mean()
        if nan_pct > 0.10:
            logger.warning(f"High NaN rate ({nan_pct:.1%}) in gold features before fill.")
        all_features = all_features.ffill(limit=5).bfill(limit=5).fillna(0)

        # Drop warmup period
        warmup = 200
        all_features = all_features.iloc[warmup:]

        self.feature_names = list(all_features.columns)
        logger.info(f"Generated {len(self.feature_names)} gold features")

        return all_features, self.feature_names

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Return features grouped by category."""
        return {
            'technical': [
                'returns_1', 'rsi_14', 'macd', 'stoch_k_14', 'adx_14',
                'bb_position_20', 'atr_14', 'golden_cross'
            ],
            'round_numbers': [
                'dist_to_resistance', 'dist_to_support', 'at_round_number',
                'approaching_resistance', 'approaching_support'
            ],
            'patterns': [
                'doji', 'hammer', 'shooting_star', 'bullish_engulfing',
                'bearish_engulfing', 'inside_bar', 'outside_bar'
            ],
            'macro': [
                'dxy_value', 'dxy_trend', 'real_yield', 'vix_level',
                'cpi_yoy', 'inflation_bullish_gold'
            ],
            'ratio': [
                'gold_silver_ratio', 'ratio_vs_avg', 'gold_overvalued'
            ],
            'session': [
                'gold_london_fix_am', 'gold_london_fix_pm', 'gold_comex_active',
                'gold_london_ny_overlap', 'gold_prime_time'
            ],
            'seasonal': [
                'gold_seasonal_bias', 'gold_chinese_new_year', 'gold_diwali_season',
                'gold_q1', 'gold_q4'
            ]
        }


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    # Create synthetic gold data
    import MetaTrader5 as mt5

    if mt5.initialize():
        rates = mt5.copy_rates_from_pos('XAUUSD', mt5.TIMEFRAME_H1, 0, 5000)
        if rates is not None:
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)

            engine = GoldFeatureEngine()
            features, names = engine.generate_all_features(df)

            print(f"\nGenerated {len(names)} features")
            print(f"Sample:\n{features.tail()}")

        mt5.shutdown()
