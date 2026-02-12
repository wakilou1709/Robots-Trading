"""
Elite Labeling System (Optimized/Fast Version)
===============================================
Vectorized implementation for fast processing.
Uses pandas vectorized operations instead of loops.

Author: ProTrendEA Elite Trading System
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FastEliteLabeler:
    """
    Fast elite labeling using vectorized operations.
    Processes 30k+ rows in seconds instead of minutes.
    """

    def __init__(self,
                 min_rr: float = 2.5,
                 atr_period: int = 14,
                 swing_lookback: int = 5):
        self.min_rr = min_rr
        self.atr_period = atr_period
        self.swing_lookback = swing_lookback

    def create_elite_labels(self, df: pd.DataFrame,
                           forward_periods: int = 15,
                           pair: str = "EURUSD") -> pd.DataFrame:
        """Create elite labels using vectorized operations."""
        df = df.copy()
        logger.info(f"Creating fast elite labels for {pair}...")

        # Step 1: Calculate ATR
        df['atr'] = self._fast_atr(df)

        # Step 2: Add ICT features (vectorized)
        df = self._add_killzones_fast(df)
        df = self._add_market_structure_fast(df)
        df = self._add_order_blocks_fast(df)
        df = self._add_fvg_fast(df)
        df = self._add_premium_discount_fast(df)
        df = self._add_institutional_patterns_fast(df)

        # Step 3: Calculate setup quality
        df = self._calculate_setup_quality(df)

        # Step 4: Create RR-based labels
        df = self._create_labels_fast(df, forward_periods)

        # Step 5: Apply killzone filter
        df = self._apply_filters(df)

        # Log stats
        self._log_stats(df)

        return df

    def _fast_atr(self, df: pd.DataFrame) -> pd.Series:
        """Vectorized ATR calculation."""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(self.atr_period).mean()

    def _add_killzones_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized killzone detection."""
        df['killzone_quality'] = 0.3  # Default off-hours

        try:
            if not hasattr(df.index, 'hour'):
                df.index = pd.to_datetime(df.index)

            hours = df.index.hour

            # Asian (0-8 UTC)
            df.loc[(hours >= 0) & (hours < 8), 'killzone_quality'] = 0.4

            # London Open (7-10 UTC) - Best
            df.loc[(hours >= 7) & (hours < 10), 'killzone_quality'] = 1.0

            # London (10-12 UTC)
            df.loc[(hours >= 10) & (hours < 12), 'killzone_quality'] = 0.7

            # NY Open (12-15 UTC) - Excellent
            df.loc[(hours >= 12) & (hours < 15), 'killzone_quality'] = 0.95

            # NY Session (15-17 UTC)
            df.loc[(hours >= 15) & (hours < 17), 'killzone_quality'] = 0.6

            # Late NY / Close (17-21 UTC)
            df.loc[(hours >= 17) & (hours < 21), 'killzone_quality'] = 0.4

        except Exception as e:
            logger.warning(f"Killzone detection failed: {e}")
            df['killzone_quality'] = 0.7  # Default to acceptable

        return df

    def _add_market_structure_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized market structure analysis."""
        lb = self.swing_lookback
        high = df['high']
        low = df['low']
        close = df['close']

        # Rolling highs/lows
        rolling_high = high.rolling(lb).max()
        rolling_low = low.rolling(lb).min()
        prev_rolling_high = rolling_high.shift(lb)
        prev_rolling_low = rolling_low.shift(lb)

        # Market structure signals
        df['higher_high'] = (rolling_high > prev_rolling_high).astype(float)
        df['lower_low'] = (rolling_low < prev_rolling_low).astype(float)
        df['higher_low'] = (rolling_low > prev_rolling_low).astype(float)
        df['lower_high'] = (rolling_high < prev_rolling_high).astype(float)

        # Break of Structure
        df['bos_bull'] = (close > rolling_high.shift(1)).astype(float)
        df['bos_bear'] = (close < rolling_low.shift(1)).astype(float)

        # Market bias (simple approximation)
        df['ms_bias'] = (
            df['higher_high'].rolling(10).sum() -
            df['lower_low'].rolling(10).sum()
        ).apply(lambda x: 1 if x > 2 else (-1 if x < -2 else 0))

        return df

    def _add_order_blocks_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized order block detection."""
        close = df['close']
        open_ = df['open']
        atr = df['atr']

        body = (close - open_).abs()
        big_body = body > 1.5 * atr

        # Bullish OB: bearish candle before big up move
        bullish_candle = close > open_
        bearish_candle = close < open_

        # Simple OB detection
        df['bull_ob'] = (bearish_candle & big_body.shift(-1) & bullish_candle.shift(-1)).astype(float)
        df['bear_ob'] = (bullish_candle & big_body.shift(-1) & bearish_candle.shift(-1)).astype(float)

        # OB zones active (within last 10 bars)
        df['ob_bull_zone'] = df['bull_ob'].rolling(10).max()
        df['ob_bear_zone'] = df['bear_ob'].rolling(10).max()

        return df

    def _add_fvg_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized Fair Value Gap detection."""
        high = df['high']
        low = df['low']
        atr = df['atr']

        # Bullish FVG: current low > high 2 bars ago
        gap_up = low - high.shift(2)
        df['fvg_bull'] = (gap_up > 0.3 * atr).astype(float)

        # Bearish FVG: current high < low 2 bars ago
        gap_down = low.shift(2) - high
        df['fvg_bear'] = (gap_down > 0.3 * atr).astype(float)

        # FVG size normalized
        df['fvg_size'] = (gap_up / atr.replace(0, np.nan)).clip(-5, 5).fillna(0)

        return df

    def _add_premium_discount_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized premium/discount zone calculation."""
        close = df['close']
        high = df['high']
        low = df['low']

        # 50-bar range
        range_high = high.rolling(50).max()
        range_low = low.rolling(50).min()
        equilibrium = (range_high + range_low) / 2
        range_size = range_high - range_low

        # Premium/Discount position
        df['pd_zone'] = ((close - equilibrium) / (range_size / 2).replace(0, np.nan)).clip(-1, 1).fillna(0)
        df['in_premium'] = (df['pd_zone'] > 0.5).astype(float)
        df['in_discount'] = (df['pd_zone'] < -0.5).astype(float)

        return df

    def _add_institutional_patterns_fast(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized institutional pattern detection."""
        close = df['close']
        open_ = df['open']
        high = df['high']
        low = df['low']
        atr = df['atr']

        body = (close - open_).abs()
        full_range = high - low
        upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
        lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low

        # Body ratio
        df['body_ratio'] = (body / full_range.replace(0, np.nan)).fillna(0.5)

        # Patterns
        df['large_range'] = (full_range > 1.5 * atr).astype(float)
        df['bull_rejection'] = ((lower_wick > 2 * body) & (df['body_ratio'] < 0.3)).astype(float)
        df['bear_rejection'] = ((upper_wick > 2 * body) & (df['body_ratio'] < 0.3)).astype(float)

        # Engulfing
        prev_body = close.shift(1) - open_.shift(1)
        curr_body = close - open_

        df['bullish_engulfing'] = (
            (prev_body < 0) & (curr_body > 0) &
            (open_ < close.shift(1)) & (close > open_.shift(1))
        ).astype(float)

        df['bearish_engulfing'] = (
            (prev_body > 0) & (curr_body < 0) &
            (open_ > close.shift(1)) & (close < open_.shift(1))
        ).astype(float)

        # Displacement (3-bar strong move)
        move_3 = close - close.shift(3)
        df['displacement_bull'] = (move_3 > 2 * atr).astype(float)
        df['displacement_bear'] = (move_3 < -2 * atr).astype(float)

        return df

    def _calculate_setup_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate overall setup quality score."""
        # Bullish quality
        bull_quality = (
            df['killzone_quality'] * 0.2 +
            (df['ms_bias'] > 0).astype(float) * 0.2 +
            df['ob_bull_zone'] * 0.15 +
            df['fvg_bull'] * 0.1 +
            df['in_discount'] * 0.15 +
            df['bull_rejection'] * 0.1 +
            df['bullish_engulfing'] * 0.1
        )

        # Bearish quality
        bear_quality = (
            df['killzone_quality'] * 0.2 +
            (df['ms_bias'] < 0).astype(float) * 0.2 +
            df['ob_bear_zone'] * 0.15 +
            df['fvg_bear'] * 0.1 +
            df['in_premium'] * 0.15 +
            df['bear_rejection'] * 0.1 +
            df['bearish_engulfing'] * 0.1
        )

        df['bull_setup_quality'] = bull_quality
        df['bear_setup_quality'] = bear_quality
        df['setup_quality'] = pd.concat([bull_quality, bear_quality], axis=1).max(axis=1)

        # Elite setup flags
        df['elite_setup_bull'] = (bull_quality >= 0.4).astype(float)
        df['elite_setup_bear'] = (bear_quality >= 0.4).astype(float)

        return df

    def _create_labels_fast(self, df: pd.DataFrame, forward_periods: int) -> pd.DataFrame:
        """Create labels using vectorized operations."""
        close = df['close']
        high = df['high']
        low = df['low']
        atr = df['atr']

        # SL/TP distances
        sl_distance = 1.5 * atr
        tp_distance = sl_distance * self.min_rr

        # Future highs and lows (rolling max/min over forward period)
        future_high = high.shift(-1).rolling(forward_periods).max()
        future_low = low.shift(-1).rolling(forward_periods).min()

        # Potential moves
        potential_up = future_high - close
        potential_down = close - future_low

        # Initialize labels to HOLD
        df['label'] = 1

        # BUY conditions: elite bull setup AND potential_up >= TP AND potential_up > potential_down
        buy_condition = (
            (df['elite_setup_bull'] > 0) &
            (potential_up >= tp_distance) &
            (potential_up > potential_down) &
            (potential_down < sl_distance)  # SL not hit first (approximation)
        )
        df.loc[buy_condition, 'label'] = 2

        # SELL conditions: elite bear setup AND potential_down >= TP AND potential_down > potential_up
        sell_condition = (
            (df['elite_setup_bear'] > 0) &
            (potential_down >= tp_distance) &
            (potential_down > potential_up) &
            (potential_up < sl_distance)  # SL not hit first (approximation)
        )
        # Only apply SELL where not already BUY
        df.loc[sell_condition & (df['label'] != 2), 'label'] = 0

        # Achieved RR
        df['achieved_rr'] = 0.0
        df.loc[df['label'] == 2, 'achieved_rr'] = self.min_rr
        df.loc[df['label'] == 0, 'achieved_rr'] = -self.min_rr

        return df

    def _apply_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply final filters."""
        # Downgrade low killzone quality trades
        low_kz = df['killzone_quality'] < 0.5
        df.loc[low_kz & (df['label'] != 1), 'label'] = 1
        return df

    def _log_stats(self, df: pd.DataFrame):
        """Log label statistics."""
        total = len(df)
        buy_count = (df['label'] == 2).sum()
        sell_count = (df['label'] == 0).sum()
        hold_count = (df['label'] == 1).sum()

        logger.info(f"Label Distribution:")
        logger.info(f"  BUY:  {buy_count:5d} ({100*buy_count/total:.1f}%)")
        logger.info(f"  SELL: {sell_count:5d} ({100*sell_count/total:.1f}%)")
        logger.info(f"  HOLD: {hold_count:5d} ({100*hold_count/total:.1f}%)")

        if 'setup_quality' in df.columns:
            avg_quality = df[df['label'] != 1]['setup_quality'].mean()
            if not np.isnan(avg_quality):
                logger.info(f"  Average Setup Quality: {avg_quality:.2f}")


def create_elite_labels_fast(df: pd.DataFrame, pair: str = "EURUSD") -> pd.DataFrame:
    """Convenience function."""
    labeler = FastEliteLabeler(min_rr=2.5)
    return labeler.create_elite_labels(df, pair=pair)
