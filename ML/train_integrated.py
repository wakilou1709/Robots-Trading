"""
train_integrated.py - Integrated Training with Collector Features
==================================================================
Trains Crypto and Binary models with enriched features from:
- Technical indicators (90+ features)
- News sentiment (6 features)
- Economic calendar (8 features)
- Fundamentals/FRED (11 features)

Total: ~115 features per model

Usage:
    python train_integrated.py --crypto
    python train_integrated.py --binary
    python train_integrated.py --all
"""

import os
import sys
import json
import argparse
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

# Add paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "smart_ai"))

# Import collector features
try:
    from smart_ai.features.collector_features import CollectorFeatureEngine, add_collector_features
    HAS_COLLECTORS = True
except ImportError:
    HAS_COLLECTORS = False
    print("[WARN] Collector features not available")

# ML imports
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import tensorflow as tf
    from tensorflow.keras import layers
    HAS_TF = True
except ImportError:
    HAS_TF = False

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Directories
DATA_DIR = os.path.join(BASE_DIR, "data")
CRYPTO_DATA_DIR = os.path.join(DATA_DIR, "crypto")
BINARY_DATA_DIR = os.path.join(DATA_DIR, "binary")

CRYPTO_MODEL_DIR = os.path.join(BASE_DIR, "saved_models", "crypto_integrated")
BINARY_MODEL_DIR = os.path.join(BASE_DIR, "saved_models", "binary_integrated")


class TechnicalFeatures:
    """Generate technical features from OHLCV data."""

    @staticmethod
    def generate(df: pd.DataFrame) -> pd.DataFrame:
        """Generate all technical features."""
        features = pd.DataFrame(index=df.index)

        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']

        # RSI multi-period
        for period in [5, 7, 14, 21, 28]:
            delta = close.diff()
            gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            loss = (-delta).clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            rs = gain / loss.replace(0, np.nan)
            features[f'rsi_{period}'] = (100 - 100 / (1 + rs)).fillna(50)

        # Stochastic
        for period in [5, 14, 21]:
            lowest = low.rolling(period).min()
            highest = high.rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # MACD variants
        for fast, slow in [(8, 17), (12, 26), (5, 35)]:
            ema_fast = close.ewm(span=fast, adjust=False).mean()
            ema_slow = close.ewm(span=slow, adjust=False).mean()
            macd = ema_fast - ema_slow
            signal = macd.ewm(span=9, adjust=False).mean()
            features[f'macd_{fast}_{slow}'] = macd
            features[f'macd_signal_{fast}_{slow}'] = signal
            features[f'macd_hist_{fast}_{slow}'] = macd - signal

        # EMAs and price position
        for span in [8, 13, 21, 34, 55, 89, 144, 200]:
            ema = close.ewm(span=span, adjust=False).mean()
            features[f'ema_{span}'] = ema
            features[f'price_vs_ema_{span}'] = (close - ema) / ema.replace(0, np.nan)

        # Bollinger Bands
        for period in [10, 20, 50]:
            bb_mid = close.rolling(period).mean()
            bb_std = close.rolling(period).std()
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std
            features[f'bb_percent_{period}'] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
            features[f'bb_width_{period}'] = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan)

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        for period in [7, 14, 28]:
            features[f'atr_{period}'] = tr.rolling(period).mean()

        features['atr_ratio'] = features['atr_7'] / features['atr_28'].replace(0, np.nan)

        # ADX
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        atr = features['atr_14']

        plus_di = 100 * plus_dm.ewm(alpha=1/14).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1/14).mean() / atr.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)

        features['adx'] = dx.ewm(alpha=1/14).mean()
        features['adx_plus_di'] = plus_di
        features['adx_minus_di'] = minus_di
        features['di_diff'] = plus_di - minus_di

        # Williams %R
        features['williams_r'] = -100 * (high.rolling(14).max() - close) / \
                                  (high.rolling(14).max() - low.rolling(14).min()).replace(0, np.nan)

        # CCI
        tp = (high + low + close) / 3
        features['cci'] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std()).replace(0, np.nan)

        # Momentum & Returns
        for period in [1, 3, 5, 10, 20]:
            features[f'return_{period}'] = close.pct_change(period)
            features[f'momentum_{period}'] = close.diff(period)

        # Volatility
        returns = close.pct_change()
        for period in [5, 10, 20, 50]:
            features[f'volatility_{period}'] = returns.rolling(period).std() * np.sqrt(252)

        # Market structure
        rolling_high = high.rolling(20).max()
        rolling_low = low.rolling(20).min()
        features['higher_high'] = (rolling_high > rolling_high.shift(20)).astype(float)
        features['lower_low'] = (rolling_low < rolling_low.shift(20)).astype(float)
        features['market_structure'] = features['higher_high'] - features['lower_low']

        # Candlestick patterns
        body = close - open_price
        body_abs = body.abs()
        candle_range = (high - low).replace(0, np.nan)

        features['body_ratio'] = body_abs / candle_range
        features['candle_direction'] = np.sign(body)

        # Time features
        if isinstance(df.index, pd.DatetimeIndex):
            features['hour'] = df.index.hour
            features['day_of_week'] = df.index.dayofweek
            features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        return features


def create_labels(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Create binary labels (1=up, 0=down)."""
    future_return = df['close'].shift(-horizon) - df['close']
    labels = (future_return > 0).astype(int)
    return labels


def train_models(X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
    """Train ensemble of models."""
    models = {}
    results = {}

    # XGBoost
    if HAS_XGB:
        logger.info("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=30,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train, y_train,
                      eval_set=[(X_val, y_val)],
                      verbose=False)

        y_pred = xgb_model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        models['xgboost'] = xgb_model
        results['xgboost'] = acc
        logger.info(f"  XGBoost: {acc:.4f}")

    # LightGBM
    if HAS_LGB:
        logger.info("Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            num_leaves=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        lgb_model.fit(X_train, y_train,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(30, verbose=False)])

        y_pred = lgb_model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        models['lightgbm'] = lgb_model
        results['lightgbm'] = acc
        logger.info(f"  LightGBM: {acc:.4f}")

    # Neural Network
    if HAS_TF:
        logger.info("Training Neural Network...")
        nn_model = tf.keras.Sequential([
            layers.Input(shape=(X_train.shape[1],)),
            layers.BatchNormalization(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid')
        ])

        nn_model.compile(
            optimizer=tf.keras.optimizers.Adam(0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        nn_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=64,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
            ],
            verbose=1
        )

        y_pred = (nn_model.predict(X_val, verbose=0) > 0.5).astype(int).flatten()
        acc = accuracy_score(y_val, y_pred)
        models['neural_network'] = nn_model
        results['neural_network'] = acc
        logger.info(f"  Neural Network: {acc:.4f}")

    return {'models': models, 'results': results}


def train_crypto():
    """Train Crypto models with integrated features."""
    logger.info("=" * 60)
    logger.info("TRAINING CRYPTO INTEGRATED MODELS")
    logger.info("=" * 60)

    os.makedirs(CRYPTO_MODEL_DIR, exist_ok=True)

    # Crypto pairs
    pairs = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'XRPUSDT', 'SOLUSDT']

    all_data = []
    collector_engine = CollectorFeatureEngine() if HAS_COLLECTORS else None

    for pair in pairs:
        # Try different file patterns
        for pattern in [f"{pair}_15m.csv", f"{pair}_1h.csv", f"{pair}.csv"]:
            file_path = os.path.join(CRYPTO_DATA_DIR, pattern)
            if os.path.exists(file_path):
                logger.info(f"Loading {pair} from {pattern}")

                df = pd.read_csv(file_path)

                # Handle datetime
                df.columns = [c.lower() for c in df.columns]

                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime'])
                    df = df.set_index('datetime')
                elif 'timestamp' in df.columns:
                    df['datetime'] = pd.to_datetime(df['timestamp'])
                    df = df.set_index('datetime')
                elif 'time' in df.columns:
                    df['datetime'] = pd.to_datetime(df['time'])
                    df = df.set_index('datetime')

                # Generate technical features
                tech_features = TechnicalFeatures.generate(df)

                # Generate collector features
                if collector_engine:
                    coll_features = collector_engine.simulate_historical_features(df, pair)
                    features = pd.concat([tech_features, coll_features], axis=1)
                else:
                    features = tech_features

                # Create labels
                labels = create_labels(df)

                # Combine
                combined = features.copy()
                combined['label'] = labels
                combined['pair'] = pair

                # Remove only rows with NaN labels (last row due to shift)
                combined = combined[combined['label'].notna()]

                # Fill remaining NaN in features
                combined = combined.ffill().fillna(0)

                # Skip warmup period
                combined = combined.iloc[200:]

                all_data.append(combined)
                logger.info(f"  {pair}: {len(combined)} samples, {len(features.columns)} features")
                break
        else:
            logger.warning(f"No data found for {pair}")

    if not all_data:
        logger.error("No crypto data found!")
        return

    # Combine all data
    full_data = pd.concat(all_data, ignore_index=True)
    logger.info(f"\nTotal: {len(full_data)} samples")

    feature_cols = [c for c in full_data.columns if c not in ['label', 'pair']]
    X = full_data[feature_cols].values
    y = full_data['label'].values

    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"  Technical: ~90")
    logger.info(f"  Collector: ~25")

    # Split
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Scale
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train
    ensemble = train_models(X_train_scaled, y_train, X_val_scaled, y_val)

    # Save
    logger.info("\nSaving models...")
    for name, model in ensemble['models'].items():
        if name == 'xgboost':
            model.save_model(os.path.join(CRYPTO_MODEL_DIR, "xgboost_model.json"))
        elif name == 'lightgbm':
            model.booster_.save_model(os.path.join(CRYPTO_MODEL_DIR, "lightgbm_model.txt"))
        elif name == 'neural_network':
            model.save(os.path.join(CRYPTO_MODEL_DIR, "nn_model.keras"))

    joblib.dump(scaler, os.path.join(CRYPTO_MODEL_DIR, "scaler.pkl"))

    with open(os.path.join(CRYPTO_MODEL_DIR, "feature_names.json"), 'w') as f:
        json.dump(feature_cols, f)

    with open(os.path.join(CRYPTO_MODEL_DIR, "training_results.json"), 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "samples": len(full_data),
            "features": len(feature_cols),
            "includes_collectors": HAS_COLLECTORS,
            "results": {k: float(v) for k, v in ensemble['results'].items()}
        }, f, indent=2)

    logger.info("\nCRYPTO INTEGRATED Results:")
    for name, acc in sorted(ensemble['results'].items(), key=lambda x: -x[1]):
        logger.info(f"  {name}: {acc:.4f}")


def train_binary():
    """Train Binary models with integrated features."""
    logger.info("=" * 60)
    logger.info("TRAINING BINARY INTEGRATED MODELS")
    logger.info("=" * 60)

    os.makedirs(BINARY_MODEL_DIR, exist_ok=True)

    # Binary assets
    assets = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURGBP", "XAUUSD", "BTCUSD", "ETHUSD"]

    all_data = []
    collector_engine = CollectorFeatureEngine() if HAS_COLLECTORS else None

    for asset in assets:
        file_path = os.path.join(BINARY_DATA_DIR, f"{asset}_1h.csv")
        if os.path.exists(file_path):
            logger.info(f"Loading {asset}")

            df = pd.read_csv(file_path)
            df.columns = [c.lower() for c in df.columns]

            # Handle datetime
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df = df.set_index('datetime')
            elif 'timestamp' in df.columns:
                df['datetime'] = pd.to_datetime(df['timestamp'])
                df = df.set_index('datetime')
            else:
                # Try first column
                df['datetime'] = pd.to_datetime(df.iloc[:, 0])
                df = df.set_index('datetime')

            # Generate technical features
            tech_features = TechnicalFeatures.generate(df)

            # Generate collector features
            if collector_engine:
                coll_features = collector_engine.simulate_historical_features(df, asset)
                features = pd.concat([tech_features, coll_features], axis=1)
            else:
                features = tech_features

            # Create labels
            labels = create_labels(df)

            # Combine
            combined = features.copy()
            combined['label'] = labels
            combined['asset'] = asset

            # Remove only rows with NaN labels
            combined = combined[combined['label'].notna()]
            combined = combined.ffill().fillna(0)

            # Skip warmup
            combined = combined.iloc[200:]

            # Optional: filter quality (skip choppy)
            if 'adx' in combined.columns and len(combined) > 0:
                quality_mask = combined['adx'] > 15
                combined = combined[quality_mask]

            all_data.append(combined)
            logger.info(f"  {asset}: {len(combined)} samples")
        else:
            logger.warning(f"No data for {asset}")

    if not all_data:
        logger.error("No binary data found!")
        return

    # Combine
    full_data = pd.concat(all_data, ignore_index=True)
    logger.info(f"\nTotal: {len(full_data)} samples")

    feature_cols = [c for c in full_data.columns if c not in ['label', 'asset']]
    X = full_data[feature_cols].values
    y = full_data['label'].values

    logger.info(f"Features: {len(feature_cols)}")

    # Split
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Scale
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train
    ensemble = train_models(X_train_scaled, y_train, X_val_scaled, y_val)

    # Save
    logger.info("\nSaving models...")
    for name, model in ensemble['models'].items():
        if name == 'xgboost':
            model.save_model(os.path.join(BINARY_MODEL_DIR, "xgboost_model.json"))
        elif name == 'lightgbm':
            model.booster_.save_model(os.path.join(BINARY_MODEL_DIR, "lightgbm_model.txt"))
        elif name == 'neural_network':
            model.save(os.path.join(BINARY_MODEL_DIR, "nn_model.keras"))

    joblib.dump(scaler, os.path.join(BINARY_MODEL_DIR, "scaler.pkl"))

    with open(os.path.join(BINARY_MODEL_DIR, "feature_names.json"), 'w') as f:
        json.dump(feature_cols, f)

    with open(os.path.join(BINARY_MODEL_DIR, "training_results.json"), 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "samples": len(full_data),
            "features": len(feature_cols),
            "includes_collectors": HAS_COLLECTORS,
            "results": {k: float(v) for k, v in ensemble['results'].items()}
        }, f, indent=2)

    logger.info("\nBINARY INTEGRATED Results:")
    for name, acc in sorted(ensemble['results'].items(), key=lambda x: -x[1]):
        logger.info(f"  {name}: {acc:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Integrated Training with Collector Features")
    parser.add_argument('--crypto', action='store_true', help='Train Crypto models')
    parser.add_argument('--binary', action='store_true', help='Train Binary models')
    parser.add_argument('--all', action='store_true', help='Train all models')

    args = parser.parse_args()

    if args.all or args.crypto:
        train_crypto()

    if args.all or args.binary:
        train_binary()

    if not (args.crypto or args.binary or args.all):
        print("Usage: python train_integrated.py --crypto|--binary|--all")


if __name__ == "__main__":
    main()
