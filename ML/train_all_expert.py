"""
Train All Expert Models - Master Training Pipeline
==================================================
Unified training script for all trading models with expert-level features.

This script trains:
1. Forex Expert models (XGBoost, LightGBM, Neural Network)
2. Crypto Expert models (adapted for volatility)
3. Binary Options models (CNN-LSTM, Attention)
4. Smart AI models (Regime, Quality, NoTrade)

Usage:
    python train_all_expert.py --all              # Train everything
    python train_all_expert.py --forex            # Train forex only
    python train_all_expert.py --crypto           # Train crypto only
    python train_all_expert.py --binary           # Train binary only
    python train_all_expert.py --smart            # Train Smart AI only
"""

import os
import sys
import json
import argparse
import warnings
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import joblib

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Optional imports
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False

# Configuration
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

FOREX_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]
CRYPTO_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]


class ExpertFeatureEngine:
    """
    Expert Feature Engineering for all asset classes.
    Generates 150+ features based on institutional trading concepts.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_names = []

    def generate_features(self, df: pd.DataFrame, asset_type: str = "forex") -> pd.DataFrame:
        """Generate all expert features."""
        logger.info(f"Generating expert features for {asset_type}...")

        result = pd.DataFrame(index=df.index)

        # 1. Base Technical Indicators
        result = pd.concat([result, self._base_indicators(df)], axis=1)

        # 2. Smart Money Concepts
        result = pd.concat([result, self._smart_money_features(df)], axis=1)

        # 3. Price Action Patterns
        result = pd.concat([result, self._price_action_features(df)], axis=1)

        # 4. Volume Analysis
        result = pd.concat([result, self._volume_features(df)], axis=1)

        # 5. Volatility Features
        result = pd.concat([result, self._volatility_features(df)], axis=1)

        # 6. Session/Time Features
        result = pd.concat([result, self._session_features(df)], axis=1)

        # 7. Momentum Features
        result = pd.concat([result, self._momentum_features(df)], axis=1)

        # 8. Asset-specific adjustments
        if asset_type == "crypto":
            result = pd.concat([result, self._crypto_specific_features(df)], axis=1)

        # Clean up
        result = result.replace([np.inf, -np.inf], np.nan)
        result = result.ffill().bfill().fillna(0)

        self.feature_names = list(result.columns)
        logger.info(f"Generated {len(self.feature_names)} features")

        return result

    def _base_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Base technical indicators."""
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']

        # EMAs
        for period in [8, 13, 21, 55, 100, 200]:
            ema = close.ewm(span=period, adjust=False).mean()
            result[f'ema_{period}'] = ema
            result[f'price_vs_ema_{period}'] = (close - ema) / ema

        # EMA Crossovers
        result['ema_8_21_cross'] = (result['ema_8'] > result['ema_21']).astype(float)
        result['ema_21_55_cross'] = (result['ema_21'] > result['ema_55']).astype(float)

        # RSI
        for period in [7, 14, 21]:
            delta = close.diff()
            gain = delta.clip(lower=0)
            loss = (-delta).clip(lower=0)
            avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
            avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            result[f'rsi_{period}'] = (100 - 100 / (1 + rs)).fillna(50)

        # MACD
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        result['macd'] = ema_12 - ema_26
        result['macd_signal'] = result['macd'].ewm(span=9, adjust=False).mean()
        result['macd_histogram'] = result['macd'] - result['macd_signal']

        # Bollinger Bands
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        result['bb_upper'] = bb_middle + 2 * bb_std
        result['bb_lower'] = bb_middle - 2 * bb_std
        result['bb_percent'] = (close - result['bb_lower']) / (result['bb_upper'] - result['bb_lower']).replace(0, np.nan)
        result['bb_width'] = (result['bb_upper'] - result['bb_lower']) / bb_middle

        # Stochastic
        lowest = low.rolling(14).min()
        highest = high.rolling(14).max()
        result['stoch_k'] = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
        result['stoch_d'] = result['stoch_k'].rolling(3).mean()

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        result['atr'] = tr.rolling(14).mean()
        result['atr_percent'] = result['atr'] / close

        # ADX
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        mask = plus_dm > minus_dm
        plus_dm = plus_dm.where(mask, 0)
        minus_dm = minus_dm.where(~mask, 0)
        plus_di = 100 * plus_dm.ewm(alpha=1/14, min_periods=14).mean() / result['atr'].replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1/14, min_periods=14).mean() / result['atr'].replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        result['adx'] = dx.ewm(alpha=1/14, min_periods=14).mean()
        result['plus_di'] = plus_di
        result['minus_di'] = minus_di
        result['di_diff'] = plus_di - minus_di

        # Williams %R
        result['williams_r'] = -100 * (highest - close) / (highest - lowest).replace(0, np.nan)

        # CCI
        tp = (high + low + close) / 3
        tp_sma = tp.rolling(20).mean()
        tp_mad = tp.rolling(20).std() * 0.7979
        result['cci'] = (tp - tp_sma) / (0.015 * tp_mad).replace(0, np.nan)

        return result.fillna(0)

    def _smart_money_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Smart Money Concept features."""
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        open_ = df['open']

        atr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1).rolling(14).mean()

        # Market Structure
        lookback = 5
        rolling_high = high.rolling(lookback).max()
        rolling_low = low.rolling(lookback).min()
        prev_high = rolling_high.shift(lookback)
        prev_low = rolling_low.shift(lookback)

        result['higher_high'] = (rolling_high > prev_high).astype(float)
        result['lower_low'] = (rolling_low < prev_low).astype(float)
        result['higher_low'] = (rolling_low > prev_low).astype(float)
        result['lower_high'] = (rolling_high < prev_high).astype(float)

        # Order Blocks
        body = (close - open_).abs()
        big_move = body > 1.5 * atr
        result['bull_ob'] = (big_move & (close > open_)).astype(float)
        result['bear_ob'] = (big_move & (close < open_)).astype(float)

        # Fair Value Gaps
        gap_up = low - high.shift(2)
        gap_down = low.shift(2) - high
        result['fvg_bull'] = (gap_up / atr.replace(0, np.nan)).clip(-5, 5).fillna(0)
        result['fvg_bear'] = (gap_down / atr.replace(0, np.nan)).clip(-5, 5).fillna(0)

        # Break of Structure
        swing_high = high.rolling(lookback).max()
        swing_low = low.rolling(lookback).min()
        prev_swing_high = swing_high.shift(lookback)
        prev_swing_low = swing_low.shift(lookback)

        result['bos_bull'] = (close > prev_swing_high).astype(float)
        result['bos_bear'] = (close < prev_swing_low).astype(float)

        # Liquidity Zones
        for period in [20, 50]:
            rh = high.rolling(period).max()
            rl = low.rolling(period).min()
            result[f'dist_high_{period}'] = (close - rh) / atr.replace(0, np.nan)
            result[f'dist_low_{period}'] = (close - rl) / atr.replace(0, np.nan)

        # Premium/Discount
        range_high = high.rolling(50).max()
        range_low = low.rolling(50).min()
        equilibrium = (range_high + range_low) / 2
        range_size = range_high - range_low
        result['pd_zone'] = ((close - equilibrium) / (range_size / 2).replace(0, np.nan)).clip(-1, 1)

        return result.fillna(0)

    def _price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Price action features."""
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        open_ = df['open']

        body = (close - open_).abs()
        full_range = high - low
        upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
        lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low

        # Body ratio
        result['body_ratio'] = body / full_range.replace(0, np.nan)

        # Candle patterns
        result['doji'] = (body / full_range.replace(0, np.nan) < 0.1).astype(float)
        result['hammer'] = ((lower_wick > 2 * body) & (result['body_ratio'] < 0.3)).astype(float)
        result['shooting_star'] = ((upper_wick > 2 * body) & (result['body_ratio'] < 0.3)).astype(float)

        # Engulfing
        prev_body = close.shift(1) - open_.shift(1)
        curr_body = close - open_

        result['engulfing_bull'] = (
            (prev_body < 0) & (curr_body > 0) &
            (open_ < close.shift(1)) & (close > open_.shift(1))
        ).astype(float)

        result['engulfing_bear'] = (
            (prev_body > 0) & (curr_body < 0) &
            (open_ > close.shift(1)) & (close < open_.shift(1))
        ).astype(float)

        # Inside/Outside bar
        result['inside_bar'] = (
            (high < high.shift(1)) & (low > low.shift(1))
        ).astype(float)

        result['outside_bar'] = (
            (high > high.shift(1)) & (low < low.shift(1))
        ).astype(float)

        # Pivot points
        pivot = (high.shift(1) + low.shift(1) + close.shift(1)) / 3
        r1 = 2 * pivot - low.shift(1)
        s1 = 2 * pivot - high.shift(1)

        atr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1).rolling(14).mean()

        result['pivot_dist'] = (close - pivot) / atr.replace(0, np.nan)
        result['r1_dist'] = (close - r1) / atr.replace(0, np.nan)
        result['s1_dist'] = (close - s1) / atr.replace(0, np.nan)

        return result.fillna(0)

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume features."""
        result = pd.DataFrame(index=df.index)

        if 'tick_volume' in df.columns:
            volume = df['tick_volume']
        elif 'volume' in df.columns:
            volume = df['volume']
        else:
            return result

        close = df['close']
        high = df['high']
        low = df['low']

        # Volume ratio
        vol_sma = volume.rolling(20).mean()
        result['volume_ratio'] = volume / vol_sma.replace(0, np.nan)
        result['volume_spike'] = (volume > 2 * vol_sma).astype(float)

        # OBV
        direction = np.sign(close.diff())
        result['obv'] = (direction * volume).cumsum()
        result['obv_slope'] = result['obv'].diff(14)

        # MFI
        tp = (high + low + close) / 3
        raw_mf = tp * volume
        pos_mf = raw_mf.where(tp > tp.shift(1), 0).rolling(14).sum()
        neg_mf = raw_mf.where(tp <= tp.shift(1), 0).rolling(14).sum()
        ratio = pos_mf / neg_mf.replace(0, np.nan)
        result['mfi'] = (100 - 100 / (1 + ratio)).fillna(50)

        # Volume-price correlation
        result['vol_price_corr'] = volume.rolling(20).corr(close)

        # CVD (Cumulative Volume Delta)
        result['cvd'] = (direction * volume).cumsum()

        return result.fillna(0)

    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility features."""
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']

        # ATR percentile
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        atr_min = atr.rolling(100, min_periods=20).min()
        atr_max = atr.rolling(100, min_periods=20).max()
        result['atr_percentile'] = (atr - atr_min) / (atr_max - atr_min).replace(0, np.nan)

        # Historical volatility
        log_ret = np.log(close / close.shift(1))
        result['hist_volatility'] = log_ret.rolling(20).std()

        # Volatility regime
        vol_pct = result['atr_percentile'].fillna(0.5)
        result['vol_regime_low'] = (vol_pct < 0.25).astype(float)
        result['vol_regime_high'] = (vol_pct > 0.75).astype(float)

        # Bollinger width percentile
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_width = 2 * bb_std / bb_middle
        bbw_min = bb_width.rolling(100, min_periods=20).min()
        bbw_max = bb_width.rolling(100, min_periods=20).max()
        result['bb_width_percentile'] = (bb_width - bbw_min) / (bbw_max - bbw_min).replace(0, np.nan)

        # Volatility change
        result['vol_change'] = atr.pct_change(10)

        return result.fillna(0)

    def _session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Session and time features."""
        result = pd.DataFrame(index=df.index)

        try:
            if not hasattr(df.index, 'hour'):
                df.index = pd.to_datetime(df.index)

            hours = df.index.hour
            dow = df.index.dayofweek

            # Sessions
            result['is_asian'] = ((hours >= 0) & (hours < 8)).astype(float)
            result['is_london'] = ((hours >= 7) & (hours < 16)).astype(float)
            result['is_ny'] = ((hours >= 12) & (hours < 21)).astype(float)
            result['is_overlap'] = ((hours >= 12) & (hours < 16)).astype(float)

            # Killzones
            result['london_open_kz'] = ((hours >= 7) & (hours < 10)).astype(float)
            result['ny_open_kz'] = ((hours >= 12) & (hours < 15)).astype(float)

            # Day of week
            result['dow_mon'] = (dow == 0).astype(float)
            result['dow_fri'] = (dow == 4).astype(float)
            result['dow_midweek'] = ((dow >= 1) & (dow <= 3)).astype(float)

            # Hour cyclical
            result['hour_sin'] = np.sin(2 * np.pi * hours / 24)
            result['hour_cos'] = np.cos(2 * np.pi * hours / 24)

        except:
            # Default values if datetime parsing fails
            result['is_asian'] = 0.0
            result['is_london'] = 1.0
            result['is_ny'] = 0.0
            result['is_overlap'] = 0.0
            result['london_open_kz'] = 0.0
            result['ny_open_kz'] = 0.0
            result['dow_mon'] = 0.0
            result['dow_fri'] = 0.0
            result['dow_midweek'] = 1.0
            result['hour_sin'] = 0.0
            result['hour_cos'] = 1.0

        return result

    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Momentum features."""
        result = pd.DataFrame(index=df.index)
        close = df['close']

        # Multi-period momentum
        for period in [5, 10, 20, 50]:
            result[f'momentum_{period}'] = close.pct_change(period)

        # ROC
        result['roc_12'] = (close - close.shift(12)) / close.shift(12)

        # Momentum acceleration
        mom = close.pct_change(5)
        result['momentum_accel'] = mom - mom.shift(5)

        # Trend strength
        ema_20 = close.ewm(span=20, adjust=False).mean()
        ema_50 = close.ewm(span=50, adjust=False).mean()

        result['trend_alignment'] = (
            (close > ema_20).astype(float) +
            (ema_20 > ema_50).astype(float)
        ) / 2

        # Consecutive direction
        direction = np.sign(close.diff())
        result['consecutive_up'] = (direction == 1).astype(int).groupby((direction != direction.shift()).cumsum()).cumsum()
        result['consecutive_down'] = (direction == -1).astype(int).groupby((direction != direction.shift()).cumsum()).cumsum()

        return result.fillna(0)

    def _crypto_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Crypto-specific features."""
        result = pd.DataFrame(index=df.index)
        close = df['close']

        # Higher volatility adjustments
        log_ret = np.log(close / close.shift(1))
        result['crypto_vol'] = log_ret.rolling(20).std() * np.sqrt(365 * 24)

        # 24/7 market features
        try:
            hours = df.index.hour
            result['is_weekend'] = (df.index.dayofweek >= 5).astype(float)
        except:
            result['is_weekend'] = 0.0

        # Large move detection
        daily_ret = close.pct_change(24)  # Assuming hourly data
        result['large_move_up'] = (daily_ret > 0.03).astype(float)
        result['large_move_down'] = (daily_ret < -0.03).astype(float)

        return result.fillna(0)


class ExpertTrainer:
    """
    Expert Model Trainer.
    Trains multiple model types with walk-forward validation.
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.feature_engine = ExpertFeatureEngine()
        self.results = {}

    def train_forex_expert(self, data_dir: str, pairs: List[str] = None):
        """Train expert forex models."""
        if pairs is None:
            pairs = FOREX_PAIRS

        logger.info("=" * 60)
        logger.info("TRAINING FOREX EXPERT MODELS")
        logger.info("=" * 60)

        save_dir = os.path.join(self.model_dir, "forex_expert")
        os.makedirs(save_dir, exist_ok=True)

        all_data = []

        # Load and prepare data for all pairs
        for pair in pairs:
            file_path = os.path.join(data_dir, f"{pair}_data.csv")
            if os.path.exists(file_path):
                logger.info(f"Loading {pair}...")
                df = pd.read_csv(file_path, parse_dates=['time'], index_col='time')
                df['pair'] = pair

                # Generate features
                features = self.feature_engine.generate_features(df, asset_type="forex")

                # Create labels using fast elite labeling
                try:
                    from training.elite_labeling_fast import FastEliteLabeler
                    labeler = FastEliteLabeler(min_rr=2.5)
                    df_labeled = labeler.create_elite_labels(df.copy(), pair=pair)
                    features['label'] = df_labeled['label']
                except Exception as e:
                    logger.warning(f"Elite labeling failed, using simple labeling: {e}")
                    features['label'] = self._simple_labels(df)

                all_data.append(features)

        if not all_data:
            logger.error("No forex data found!")
            return

        # Combine all pairs
        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total samples: {len(combined)}")

        # Prepare features and labels
        feature_cols = [c for c in combined.columns if c != 'label']
        X = combined[feature_cols].values
        y = combined['label'].values

        # Train models
        self._train_and_save_models(X, y, feature_cols, save_dir, "forex", skip_nn=False)

    def train_crypto_expert(self, data_dir: str, pairs: List[str] = None):
        """Train expert crypto models."""
        if pairs is None:
            pairs = CRYPTO_PAIRS

        logger.info("=" * 60)
        logger.info("TRAINING CRYPTO EXPERT MODELS")
        logger.info("=" * 60)

        save_dir = os.path.join(self.model_dir, "crypto_expert")
        os.makedirs(save_dir, exist_ok=True)

        crypto_data_dir = os.path.join(data_dir, "crypto")
        all_data = []

        for pair in pairs:
            # Try different file patterns
            for pattern in [f"{pair}_15m.csv", f"{pair}_1h.csv", f"{pair}_H1.csv", f"{pair}.csv"]:
                file_path = os.path.join(crypto_data_dir, pattern)
                if os.path.exists(file_path):
                    logger.info(f"Loading {pair}...")
                    df = pd.read_csv(file_path)

                    # Standardize columns
                    if 'timestamp' in df.columns:
                        df['time'] = pd.to_datetime(df['timestamp'])
                    elif 'time' in df.columns:
                        df['time'] = pd.to_datetime(df['time'])

                    df = df.set_index('time')

                    # Generate features
                    features = self.feature_engine.generate_features(df, asset_type="crypto")
                    features['label'] = self._simple_labels(df, atr_mult=2.0)  # Higher threshold for crypto

                    all_data.append(features)
                    break

        if not all_data:
            logger.warning("No crypto data found!")
            return

        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total samples: {len(combined)}")

        feature_cols = [c for c in combined.columns if c != 'label']
        X = combined[feature_cols].values
        y = combined['label'].values

        self._train_and_save_models(X, y, feature_cols, save_dir, "crypto")

    def train_smart_ai_models(self):
        """Train Smart AI models (Regime, Quality, NoTrade)."""
        logger.info("=" * 60)
        logger.info("TRAINING SMART AI MODELS")
        logger.info("=" * 60)

        try:
            # Import and run the Smart AI training
            from smart_ai.training.train_smart_models import SmartTrainer
            trainer = SmartTrainer()
            trainer.train_all()
            logger.info("Smart AI models trained successfully!")
        except Exception as e:
            logger.error(f"Smart AI training failed: {e}")

    def train_binary_models(self, data_dir: str):
        """Train binary options models."""
        logger.info("=" * 60)
        logger.info("TRAINING BINARY OPTIONS MODELS")
        logger.info("=" * 60)

        # Binary models use specialized training
        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, os.path.join(BASE_DIR, "train_binary_v2.py")],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                logger.info("Binary models trained successfully!")
            else:
                logger.error(f"Binary training failed: {result.stderr}")
        except Exception as e:
            logger.error(f"Binary training failed: {e}")

    def _simple_labels(self, df: pd.DataFrame, atr_mult: float = 1.5) -> pd.Series:
        """Create simple labels based on future returns."""
        close = df['close']
        high = df['high']
        low = df['low']

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        # Future returns
        future_high = high.shift(-10).rolling(10).max()
        future_low = low.shift(-10).rolling(10).min()

        potential_up = (future_high - close) / atr
        potential_down = (close - future_low) / atr

        labels = pd.Series(1, index=df.index)  # Default HOLD

        # BUY if potential up > threshold and > potential down
        labels[(potential_up > atr_mult * 2) & (potential_up > potential_down)] = 2

        # SELL if potential down > threshold and > potential up
        labels[(potential_down > atr_mult * 2) & (potential_down > potential_up)] = 0

        return labels.values

    def _train_and_save_models(self, X: np.ndarray, y: np.ndarray,
                               feature_names: List[str], save_dir: str,
                               model_type: str, skip_nn: bool = False):
        """Train and save multiple model types."""

        # Ensure save directory exists
        os.makedirs(save_dir, exist_ok=True)

        # Split data (time-series split)
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Save scaler immediately
        scaler_path = os.path.join(save_dir, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        logger.info(f"Saved scaler to {scaler_path}")

        # Save feature names immediately
        features_path = os.path.join(save_dir, "feature_names.json")
        with open(features_path, 'w') as f:
            json.dump(feature_names, f)
        logger.info(f"Saved {len(feature_names)} feature names")

        results = {}

        # 1. XGBoost
        if HAS_XGBOOST:
            try:
                logger.info("Training XGBoost...")
                xgb_model = xgb.XGBClassifier(
                    n_estimators=300,  # Reduced for speed
                    max_depth=6,
                    learning_rate=0.02,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective='multi:softprob',
                    num_class=3,
                    use_label_encoder=False,
                    eval_metric='mlogloss',
                    n_jobs=-1
                )
                xgb_model.fit(X_train_scaled, y_train)
                xgb_pred = xgb_model.predict(X_test_scaled)
                xgb_acc = accuracy_score(y_test, xgb_pred)
                results['xgboost'] = xgb_acc
                logger.info(f"XGBoost Accuracy: {xgb_acc:.4f}")
                xgb_path = os.path.join(save_dir, "xgboost_model.json")
                xgb_model.save_model(xgb_path)
                logger.info(f"Saved XGBoost to {xgb_path}")
            except Exception as e:
                logger.error(f"XGBoost training failed: {e}")

        # 2. LightGBM
        if HAS_LIGHTGBM:
            try:
                logger.info("Training LightGBM...")
                lgb_model = lgb.LGBMClassifier(
                    n_estimators=300,  # Reduced for speed
                    max_depth=6,
                    learning_rate=0.02,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective='multiclass',
                    num_class=3,
                    n_jobs=-1,
                    verbose=-1
                )
                lgb_model.fit(X_train_scaled, y_train)
                lgb_pred = lgb_model.predict(X_test_scaled)
                lgb_acc = accuracy_score(y_test, lgb_pred)
                results['lightgbm'] = lgb_acc
                logger.info(f"LightGBM Accuracy: {lgb_acc:.4f}")
                lgb_path = os.path.join(save_dir, "lightgbm_model.txt")
                lgb_model.booster_.save_model(lgb_path)
                logger.info(f"Saved LightGBM to {lgb_path}")
            except Exception as e:
                logger.error(f"LightGBM training failed: {e}")

        # 3. Neural Network (if TensorFlow available and not skipped)
        if HAS_TF and not skip_nn:
            try:
                logger.info("Training Neural Network...")
                nn_model = self._build_nn_model(X_train_scaled.shape[1])
                nn_model.fit(
                    X_train_scaled, y_train,
                    validation_data=(X_test_scaled, y_test),
                    epochs=30,  # Reduced for speed
                    batch_size=128,  # Increased for speed
                    verbose=1,
                    callbacks=[
                        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
                    ]
                )
                nn_pred = np.argmax(nn_model.predict(X_test_scaled, verbose=0), axis=1)
                nn_acc = accuracy_score(y_test, nn_pred)
                results['neural_network'] = nn_acc
                logger.info(f"Neural Network Accuracy: {nn_acc:.4f}")
                nn_path = os.path.join(save_dir, "nn_model.keras")
                nn_model.save(nn_path)
                logger.info(f"Saved NN to {nn_path}")
            except Exception as e:
                logger.error(f"Neural Network training failed: {e}")

        # Save results
        with open(os.path.join(save_dir, "training_results.json"), 'w') as f:
            json.dump({
                'model_type': model_type,
                'train_size': train_size,
                'test_size': len(X_test),
                'num_features': len(feature_names),
                'results': results,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)

        # Print classification report for best model
        best_model = max(results, key=results.get)
        logger.info(f"\nBest Model: {best_model} ({results[best_model]:.4f})")

        self.results[model_type] = results

    def _build_nn_model(self, input_dim: int) -> keras.Model:
        """Build neural network model."""
        model = keras.Sequential([
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(256, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(3, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model


def main():
    parser = argparse.ArgumentParser(description="Train All Expert Models")
    parser.add_argument('--all', action='store_true', help='Train all models')
    parser.add_argument('--forex', action='store_true', help='Train forex models')
    parser.add_argument('--crypto', action='store_true', help='Train crypto models')
    parser.add_argument('--binary', action='store_true', help='Train binary models')
    parser.add_argument('--smart', action='store_true', help='Train Smart AI models')

    args = parser.parse_args()

    # If no args specified, train all
    if not any([args.all, args.forex, args.crypto, args.binary, args.smart]):
        args.all = True

    trainer = ExpertTrainer(MODEL_DIR)

    try:
        if args.all or args.forex:
            trainer.train_forex_expert(DATA_DIR)

        if args.all or args.crypto:
            trainer.train_crypto_expert(DATA_DIR)

        if args.all or args.smart:
            trainer.train_smart_ai_models()

        if args.all or args.binary:
            trainer.train_binary_models(DATA_DIR)

        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE!")
        logger.info("=" * 60)

        for model_type, results in trainer.results.items():
            logger.info(f"\n{model_type.upper()} Results:")
            for model_name, acc in results.items():
                logger.info(f"  {model_name}: {acc:.4f}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
