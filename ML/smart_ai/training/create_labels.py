"""
Label Generator - Creates training labels for Smart AI models
Generates regime labels, quality labels, and no-trade labels from historical data
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from enum import IntEnum

logger = logging.getLogger(__name__)


class RegimeLabel(IntEnum):
    """Market regime labels."""
    TREND_STRONG = 0
    TREND_WEAK = 1
    RANGING = 2
    HIGH_VOLATILITY = 3
    CHOPPY = 4


class LabelGenerator:
    """
    Generates training labels from historical OHLCV data.

    Creates labels for:
    - Market regime (5 classes)
    - Trade quality (0-100)
    - No-trade binary (0/1)
    """

    def __init__(self, lookforward_bars: int = 10):
        """
        Initialize label generator.

        Args:
            lookforward_bars: Number of bars to look forward for outcome
        """
        self.lookforward_bars = lookforward_bars

        # Thresholds for regime classification
        self.regime_thresholds = {
            'adx_strong': 40,
            'adx_weak': 25,
            'adx_range': 20,
            'volatility_high': 2.0,
            'volatility_extreme': 3.0
        }

    def generate_regime_labels(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate market regime labels from OHLCV + indicator data.

        Args:
            df: DataFrame with columns: open, high, low, close, volume,
                adx, plus_di, minus_di, atr, etc.

        Returns:
            Array of regime labels (0-4)
        """
        labels = np.zeros(len(df), dtype=int)

        # Calculate additional features if not present
        if 'atr_ratio' not in df.columns:
            df = self._add_volatility_features(df)

        if 'signal_consistency' not in df.columns:
            df = self._add_consistency_features(df)

        for i in range(len(df)):
            adx = df.iloc[i].get('adx', 20)
            atr_ratio = df.iloc[i].get('atr_ratio', 1.0)
            signal_consistency = df.iloc[i].get('signal_consistency', 0.5)
            plus_di = df.iloc[i].get('plus_di', 25)
            minus_di = df.iloc[i].get('minus_di', 25)
            di_diff = abs(plus_di - minus_di)

            # Classify regime
            if atr_ratio > self.regime_thresholds['volatility_extreme']:
                labels[i] = RegimeLabel.HIGH_VOLATILITY
            elif signal_consistency < 0.3 and adx < 30:
                labels[i] = RegimeLabel.CHOPPY
            elif adx > self.regime_thresholds['adx_strong'] and di_diff > 10:
                labels[i] = RegimeLabel.TREND_STRONG
            elif adx > self.regime_thresholds['adx_weak']:
                labels[i] = RegimeLabel.TREND_WEAK
            elif adx < self.regime_thresholds['adx_range']:
                labels[i] = RegimeLabel.RANGING
            elif atr_ratio > self.regime_thresholds['volatility_high']:
                labels[i] = RegimeLabel.HIGH_VOLATILITY
            else:
                labels[i] = RegimeLabel.TREND_WEAK

        logger.info(f"Generated {len(labels)} regime labels")
        self._log_label_distribution(labels, 'Regime')

        return labels

    def generate_quality_labels(self, df: pd.DataFrame,
                               signal_column: str = 'signal') -> np.ndarray:
        """
        Generate trade quality labels based on future price movement.

        Quality is scored 0-100 based on:
        - Profit potential (max favorable excursion)
        - Risk (max adverse excursion)
        - Clean movement (low retracement)

        Args:
            df: DataFrame with OHLCV data and signal column
            signal_column: Column name for trade signal (1=buy, -1=sell, 0=none)

        Returns:
            Array of quality scores (0-100)
        """
        quality = np.zeros(len(df))

        for i in range(len(df) - self.lookforward_bars):
            signal = df.iloc[i].get(signal_column, 0)
            if signal == 0:
                quality[i] = 25  # Neutral quality for no signal
                continue

            entry_price = df.iloc[i]['close']
            future_bars = df.iloc[i+1:i+1+self.lookforward_bars]

            if len(future_bars) < self.lookforward_bars:
                quality[i] = 25
                continue

            if signal > 0:  # Buy signal
                mfe = (future_bars['high'].max() - entry_price) / entry_price
                mae = (entry_price - future_bars['low'].min()) / entry_price
                final_move = (future_bars.iloc[-1]['close'] - entry_price) / entry_price
            else:  # Sell signal
                mfe = (entry_price - future_bars['low'].min()) / entry_price
                mae = (future_bars['high'].max() - entry_price) / entry_price
                final_move = (entry_price - future_bars.iloc[-1]['close']) / entry_price

            # Calculate quality score
            quality[i] = self._calculate_quality_score(mfe, mae, final_move)

        logger.info(f"Generated {len(quality)} quality labels")
        logger.info(f"Quality distribution: mean={quality.mean():.1f}, std={quality.std():.1f}")

        return quality

    def generate_no_trade_labels(self, df: pd.DataFrame,
                                  loss_threshold: float = -0.005) -> np.ndarray:
        """
        Generate no-trade binary labels.

        Label = 1 (avoid) when:
        - Next N bars result in loss > threshold
        - High volatility spike incoming
        - Signal reverses quickly

        Args:
            df: DataFrame with OHLCV and indicator data
            loss_threshold: Loss threshold for marking as avoid (negative)

        Returns:
            Binary array (0=OK to trade, 1=avoid)
        """
        no_trade = np.zeros(len(df), dtype=int)

        for i in range(len(df) - self.lookforward_bars):
            entry_price = df.iloc[i]['close']
            future_bars = df.iloc[i+1:i+1+self.lookforward_bars]

            if len(future_bars) < self.lookforward_bars:
                continue

            # Check for adverse movement
            max_loss_up = (future_bars['high'].max() - entry_price) / entry_price
            max_loss_down = (entry_price - future_bars['low'].min()) / entry_price
            max_adverse = max(max_loss_up, max_loss_down)

            # Check for volatility spike
            current_atr = df.iloc[i].get('atr', 0)
            future_range = (future_bars['high'].max() - future_bars['low'].min())
            if current_atr > 0:
                volatility_spike = future_range / (current_atr * self.lookforward_bars) > 2.0
            else:
                volatility_spike = False

            # Check for whipsaw
            direction_changes = self._count_direction_changes(future_bars)
            whipsaw = direction_changes >= self.lookforward_bars * 0.6

            # Mark as no-trade
            if max_adverse > abs(loss_threshold) * 3:
                no_trade[i] = 1
            elif volatility_spike:
                no_trade[i] = 1
            elif whipsaw:
                no_trade[i] = 1

        logger.info(f"Generated {len(no_trade)} no-trade labels")
        logger.info(f"No-trade ratio: {no_trade.mean():.1%}")

        return no_trade

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-related features."""
        df = df.copy()

        if 'atr' in df.columns:
            # ATR ratio (current vs rolling average)
            df['atr_ma'] = df['atr'].rolling(20).mean()
            df['atr_ratio'] = df['atr'] / df['atr_ma'].replace(0, 1)
            df['atr_ratio'] = df['atr_ratio'].fillna(1.0)
        else:
            # Calculate ATR if not present
            high_low = df['high'] - df['low']
            high_close = abs(df['high'] - df['close'].shift())
            low_close = abs(df['low'] - df['close'].shift())
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            df['atr'] = true_range.rolling(14).mean()
            df['atr_ma'] = df['atr'].rolling(20).mean()
            df['atr_ratio'] = df['atr'] / df['atr_ma'].replace(0, 1)
            df['atr_ratio'] = df['atr_ratio'].fillna(1.0)

        return df

    def _add_consistency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add signal consistency features."""
        df = df.copy()

        # Calculate price direction
        df['direction'] = np.sign(df['close'] - df['close'].shift())

        # Calculate consistency over rolling window
        def rolling_consistency(x):
            if len(x) == 0:
                return 0.5
            positive = (x > 0).sum()
            negative = (x < 0).sum()
            total = positive + negative
            if total == 0:
                return 0.5
            return max(positive, negative) / total

        df['signal_consistency'] = df['direction'].rolling(10).apply(
            rolling_consistency, raw=True
        ).fillna(0.5)

        return df

    def _calculate_quality_score(self, mfe: float, mae: float,
                                  final_move: float) -> float:
        """
        Calculate trade quality score (0-100).

        Args:
            mfe: Maximum Favorable Excursion (positive)
            mae: Maximum Adverse Excursion (positive)
            final_move: Final P&L (positive = profit)

        Returns:
            Quality score 0-100
        """
        score = 50  # Base score

        # Profit component (0-30 points)
        if final_move > 0:
            profit_score = min(30, final_move * 1000)  # 3% move = 30 points
            score += profit_score

        # Risk/Reward component (0-20 points)
        if mae > 0 and mfe > 0:
            rr_ratio = mfe / mae
            if rr_ratio > 3:
                score += 20
            elif rr_ratio > 2:
                score += 15
            elif rr_ratio > 1:
                score += 10
            elif rr_ratio > 0.5:
                score += 5

        # Clean movement component (0-20 points)
        if mfe > 0:
            efficiency = final_move / mfe if mfe > 0 else 0
            if efficiency > 0.7:
                score += 20
            elif efficiency > 0.5:
                score += 15
            elif efficiency > 0.3:
                score += 10

        # MAE penalty (-30 to 0)
        if mae > 0.02:  # More than 2% adverse
            score -= min(30, mae * 500)

        return max(0, min(100, score))

    def _count_direction_changes(self, future_bars: pd.DataFrame) -> int:
        """Count direction changes in price movement."""
        if len(future_bars) < 2:
            return 0

        directions = np.sign(future_bars['close'].diff().dropna())
        changes = (directions != directions.shift()).sum()

        return changes

    def _log_label_distribution(self, labels: np.ndarray, name: str):
        """Log label distribution."""
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)

        logger.info(f"{name} label distribution:")
        for u, c in zip(unique, counts):
            pct = c / total * 100
            logger.info(f"  Class {u}: {c} ({pct:.1f}%)")


def prepare_training_data(df: pd.DataFrame,
                          feature_columns: List[str],
                          lookforward: int = 10) -> Dict[str, np.ndarray]:
    """
    Prepare training data with all labels.

    Args:
        df: DataFrame with features and OHLCV
        feature_columns: List of feature column names
        lookforward: Lookforward period for labeling

    Returns:
        Dictionary with X, y_regime, y_quality, y_no_trade
    """
    generator = LabelGenerator(lookforward_bars=lookforward)

    # Generate labels
    y_regime = generator.generate_regime_labels(df)
    y_quality = generator.generate_quality_labels(df)
    y_no_trade = generator.generate_no_trade_labels(df)

    # Extract features
    X = df[feature_columns].values

    # Remove rows with NaN
    valid_mask = ~np.any(np.isnan(X), axis=1)
    X = X[valid_mask]
    y_regime = y_regime[valid_mask]
    y_quality = y_quality[valid_mask]
    y_no_trade = y_no_trade[valid_mask]

    logger.info(f"Prepared {len(X)} training samples with {X.shape[1]} features")

    return {
        'X': X,
        'y_regime': y_regime,
        'y_quality': y_quality,
        'y_no_trade': y_no_trade
    }
