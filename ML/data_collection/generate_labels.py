"""
Training Label Generation
=========================
Generates labels for ML model training:
1. Market Regime labels (5 classes)
2. Trade Quality labels (0-100)
3. Direction labels (BUY/SELL/HOLD)
4. Optimal trade outcomes
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from enum import IntEnum
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MarketRegime(IntEnum):
    """Market regime classes."""
    TREND_STRONG = 0
    TREND_WEAK = 1
    RANGING = 2
    HIGH_VOLATILITY = 3
    CHOPPY = 4


class Direction(IntEnum):
    """Direction classes."""
    SELL = 0
    HOLD = 1
    BUY = 2


class LabelGenerator:
    """
    Generates training labels from historical OHLCV data.
    Uses future price movements to create ground truth labels.
    """

    def __init__(self, atr_period: int = 14, adx_period: int = 14):
        """
        Initialize label generator.

        Args:
            atr_period: ATR calculation period
            adx_period: ADX calculation period
        """
        self.atr_period = atr_period
        self.adx_period = adx_period

    def generate_all_labels(self, df: pd.DataFrame,
                           forward_periods: int = 10) -> pd.DataFrame:
        """
        Generate all label types for a DataFrame.

        Args:
            df: OHLCV DataFrame with datetime index
            forward_periods: Bars to look ahead for labels

        Returns:
            DataFrame with all labels added
        """
        df = df.copy()

        # Calculate technical indicators for labeling
        df = self._add_indicators(df)

        # Generate labels
        df['regime_label'] = self._generate_regime_labels(df)
        df['direction_label'] = self._generate_direction_labels(df, forward_periods)
        df['quality_label'] = self._generate_quality_labels(df, forward_periods)

        # Future returns for validation
        df['future_return'] = df['close'].shift(-forward_periods) / df['close'] - 1
        df['max_favorable'] = self._calculate_max_favorable(df, forward_periods)
        df['max_adverse'] = self._calculate_max_adverse(df, forward_periods)

        # Drop rows without valid labels (end of data)
        df = df.dropna(subset=['regime_label', 'direction_label', 'quality_label'])

        return df

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators needed for labeling."""
        # ATR
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=self.atr_period).mean()

        # Normalized ATR
        df['atr_pct'] = df['atr'] / df['close'] * 100

        # ADX
        df['adx'] = self._calculate_adx(df)

        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

        # EMAs
        df['ema_fast'] = df['close'].ewm(span=8).mean()
        df['ema_slow'] = df['close'].ewm(span=21).mean()
        df['ema_trend'] = df['ema_fast'] - df['ema_slow']

        # Volatility ratio
        df['vol_ratio'] = df['atr'] / df['atr'].rolling(50).mean()

        # Price momentum
        df['momentum'] = df['close'].pct_change(10) * 100

        # Swing detection for choppiness
        df['swing_range'] = df['high'].rolling(10).max() - df['low'].rolling(10).min()

        return df

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX indicator."""
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = low.diff().abs() * -1

        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        minus_dm = minus_dm.abs()

        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)

        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()

        return adx

    def _generate_regime_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate market regime labels.

        Regimes:
        0: TREND_STRONG - ADX > 40, clear direction
        1: TREND_WEAK - 25 < ADX < 40
        2: RANGING - ADX < 20, low volatility
        3: HIGH_VOLATILITY - Vol ratio > 2
        4: CHOPPY - Frequent direction changes
        """
        labels = pd.Series(index=df.index, dtype=int)

        # Conditions
        adx = df['adx'].fillna(20)
        vol_ratio = df['vol_ratio'].fillna(1)
        bb_width = df['bb_width'].fillna(0.02)
        momentum = df['momentum'].fillna(0)

        # High volatility
        high_vol = vol_ratio > 2.0
        labels[high_vol] = MarketRegime.HIGH_VOLATILITY

        # Strong trend
        strong_trend = (adx > 40) & (abs(momentum) > 1)
        labels[strong_trend] = MarketRegime.TREND_STRONG

        # Weak trend
        weak_trend = (adx >= 25) & (adx <= 40) & ~high_vol
        labels[weak_trend] = MarketRegime.TREND_WEAK

        # Ranging
        ranging = (adx < 20) & (bb_width < 0.015) & ~high_vol
        labels[ranging] = MarketRegime.RANGING

        # Choppy (detect via sign changes in momentum)
        momentum_sign = np.sign(momentum)
        sign_changes = (momentum_sign != momentum_sign.shift()).rolling(10).sum()
        choppy = (sign_changes > 4) & (adx < 30)
        labels[choppy] = MarketRegime.CHOPPY

        # Default to TREND_WEAK for unlabeled
        labels[labels.isna()] = MarketRegime.TREND_WEAK

        return labels.astype(int)

    def _generate_direction_labels(self, df: pd.DataFrame,
                                   forward_periods: int) -> pd.Series:
        """
        Generate direction labels based on future price movement.

        Labels:
        0: SELL - Future return < -threshold
        1: HOLD - |Future return| < threshold
        2: BUY - Future return > threshold
        """
        # Calculate future return
        future_return = df['close'].shift(-forward_periods) / df['close'] - 1

        # Adaptive threshold based on ATR
        threshold = df['atr_pct'] * 0.5 / 100  # Half ATR as threshold
        threshold = threshold.clip(lower=0.001, upper=0.01)  # 0.1% to 1%

        labels = pd.Series(index=df.index, dtype=int)
        labels[future_return > threshold] = Direction.BUY
        labels[future_return < -threshold] = Direction.SELL
        labels[(future_return >= -threshold) & (future_return <= threshold)] = Direction.HOLD

        return labels.fillna(Direction.HOLD).astype(int)

    def _generate_quality_labels(self, df: pd.DataFrame,
                                forward_periods: int) -> pd.Series:
        """
        Generate trade quality labels (0-100).

        Quality is based on:
        - Risk/reward of the move
        - Whether price moved favorably
        - Maximum adverse excursion
        - Trend alignment
        """
        quality = pd.Series(index=df.index, dtype=float)

        # Calculate metrics
        future_return = df['close'].shift(-forward_periods) / df['close'] - 1
        max_favorable = self._calculate_max_favorable(df, forward_periods)
        max_adverse = self._calculate_max_adverse(df, forward_periods)

        # Base quality from profitability
        atr_pct = df['atr_pct'].fillna(df['atr_pct'].mean())
        profit_factor = (future_return.abs() / (atr_pct / 100)).clip(0, 3)

        # Risk/reward (favorable vs adverse)
        risk_reward = max_favorable / (max_adverse + 1e-10)
        rr_score = (risk_reward.clip(0, 5) / 5) * 40  # Max 40 points

        # Directional accuracy
        correct_direction = ((future_return > 0) & (df['ema_trend'] > 0)) | \
                           ((future_return < 0) & (df['ema_trend'] < 0))
        direction_score = correct_direction.astype(float) * 30  # Max 30 points

        # Trend strength bonus
        adx_score = (df['adx'].fillna(20) / 100).clip(0, 0.5) * 20  # Max 10 points

        # Low volatility bonus
        vol_score = (1 - df['vol_ratio'].clip(0, 2) / 2) * 10  # Max 10 points

        # Combine
        quality = rr_score + direction_score + adx_score + vol_score

        # Penalize choppy conditions
        choppy_penalty = (df['regime_label'] == MarketRegime.CHOPPY).astype(float) * 20
        quality = (quality - choppy_penalty).clip(0, 100)

        return quality.fillna(50).astype(int)

    def _calculate_max_favorable(self, df: pd.DataFrame,
                                 forward_periods: int) -> pd.Series:
        """Calculate maximum favorable excursion."""
        max_fav = pd.Series(index=df.index, dtype=float)

        for i in range(len(df) - forward_periods):
            entry_price = df['close'].iloc[i]
            future_high = df['high'].iloc[i+1:i+forward_periods+1].max()
            future_low = df['low'].iloc[i+1:i+forward_periods+1].min()

            # Max favorable depends on direction (we use absolute)
            max_up = (future_high - entry_price) / entry_price
            max_down = (entry_price - future_low) / entry_price
            max_fav.iloc[i] = max(max_up, max_down)

        return max_fav

    def _calculate_max_adverse(self, df: pd.DataFrame,
                               forward_periods: int) -> pd.Series:
        """Calculate maximum adverse excursion."""
        max_adv = pd.Series(index=df.index, dtype=float)

        for i in range(len(df) - forward_periods):
            entry_price = df['close'].iloc[i]
            future_prices = df['close'].iloc[i+1:i+forward_periods+1]

            # Find the worst point before the best
            final_return = future_prices.iloc[-1] / entry_price - 1

            if final_return > 0:  # Long trade
                # Max drawdown before profit
                running_low = df['low'].iloc[i+1:i+forward_periods+1].cummin()
                max_adv.iloc[i] = ((entry_price - running_low.min()) / entry_price).clip(0)
            else:  # Short trade
                running_high = df['high'].iloc[i+1:i+forward_periods+1].cummax()
                max_adv.iloc[i] = ((running_high.max() - entry_price) / entry_price).clip(0)

        return max_adv


def process_historical_data(data_dir: str, output_dir: str,
                           forward_periods: int = 10):
    """
    Process all historical data files and generate labels.

    Args:
        data_dir: Directory with historical parquet files
        output_dir: Directory to save labeled data
        forward_periods: Bars to look ahead
    """
    os.makedirs(output_dir, exist_ok=True)

    generator = LabelGenerator()

    # Find all parquet files
    parquet_files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]

    if not parquet_files:
        logger.warning(f"No parquet files found in {data_dir}")
        return

    logger.info(f"Processing {len(parquet_files)} data files...")

    stats = {
        'files_processed': 0,
        'total_samples': 0,
        'regime_distribution': {},
        'direction_distribution': {},
        'avg_quality': 0
    }

    for filename in parquet_files:
        try:
            filepath = os.path.join(data_dir, filename)
            df = pd.read_parquet(filepath)

            logger.info(f"Processing {filename} ({len(df)} bars)")

            # Generate labels
            labeled_df = generator.generate_all_labels(df, forward_periods)

            # Save labeled data
            output_path = os.path.join(output_dir, f"labeled_{filename}")
            labeled_df.to_parquet(output_path)

            # Update stats
            stats['files_processed'] += 1
            stats['total_samples'] += len(labeled_df)

            # Track distributions
            regime_counts = labeled_df['regime_label'].value_counts().to_dict()
            for regime, count in regime_counts.items():
                regime_name = MarketRegime(regime).name
                stats['regime_distribution'][regime_name] = \
                    stats['regime_distribution'].get(regime_name, 0) + count

            direction_counts = labeled_df['direction_label'].value_counts().to_dict()
            for direction, count in direction_counts.items():
                direction_name = Direction(direction).name
                stats['direction_distribution'][direction_name] = \
                    stats['direction_distribution'].get(direction_name, 0) + count

            # Average quality
            stats['avg_quality'] += labeled_df['quality_label'].mean() * len(labeled_df)

            logger.info(f"Saved {output_path}")

        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")

    # Finalize stats
    if stats['total_samples'] > 0:
        stats['avg_quality'] /= stats['total_samples']

    # Print summary
    print("\n" + "=" * 60)
    print("Label Generation Summary")
    print("=" * 60)
    print(f"Files processed: {stats['files_processed']}")
    print(f"Total samples: {stats['total_samples']:,}")
    print(f"\nRegime Distribution:")
    for regime, count in sorted(stats['regime_distribution'].items()):
        pct = count / stats['total_samples'] * 100
        print(f"  {regime}: {count:,} ({pct:.1f}%)")
    print(f"\nDirection Distribution:")
    for direction, count in sorted(stats['direction_distribution'].items()):
        pct = count / stats['total_samples'] * 100
        print(f"  {direction}: {count:,} ({pct:.1f}%)")
    print(f"\nAverage Quality Score: {stats['avg_quality']:.1f}/100")

    # Save stats
    import json
    stats_path = os.path.join(output_dir, 'label_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)


def main():
    """Main entry point."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'data', 'historical')
    output_dir = os.path.join(base_dir, '..', 'data', 'training')

    print("=" * 60)
    print("Training Label Generation")
    print("=" * 60)

    if not os.path.exists(data_dir):
        print(f"\nERROR: Historical data directory not found: {data_dir}")
        print("Please run collect_historical_data.py first.")
        return

    process_historical_data(data_dir, output_dir, forward_periods=10)

    print("\nLabel generation complete!")


if __name__ == '__main__':
    main()
