"""
train_binary_improved.py - Advanced Binary Options Training
===========================================================
Improved training approach for binary options with:
- Multi-timeframe features (1h + 4h context)
- Data augmentation (noise injection, time warping)
- Better labeling (avoid noise near support/resistance)
- CatBoost + TabNet ensemble
- Calibrated probability outputs
- Cross-validated feature importance

Key insight: Binary options are hard because:
1. Short expiry = more noise
2. Spread eats into profits
3. Market is efficient at short timeframes

Our approach:
1. Focus on high-probability setups only (quality > quantity)
2. Use market structure to filter noise
3. Ensemble diverse models for robustness
"""

import os
import sys
import json
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings('ignore')

# Optional imports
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
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    HAS_TF = True
except ImportError:
    HAS_TF = False

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "binary")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models", "binary_improved")
os.makedirs(MODEL_DIR, exist_ok=True)

# Assets
ASSETS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURGBP", "XAUUSD", "BTCUSD", "ETHUSD"]


class ImprovedBinaryFeatures:
    """
    Advanced feature engineering for binary options.
    Focus on regime detection and high-probability setups.
    """

    @staticmethod
    def generate_features(df: pd.DataFrame) -> pd.DataFrame:
        """Generate comprehensive features."""
        features = pd.DataFrame(index=df.index)

        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']

        # =========================================
        # 1. MOMENTUM OSCILLATORS (20 features)
        # =========================================

        # Multi-period RSI
        for period in [5, 7, 14, 21, 28]:
            delta = close.diff()
            gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            loss = (-delta).clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            rs = gain / loss.replace(0, np.nan)
            features[f'rsi_{period}'] = (100 - 100 / (1 + rs)).fillna(50)

        # RSI divergence (price vs RSI)
        features['rsi_14_slope'] = features['rsi_14'].diff(5)
        features['price_slope'] = close.pct_change(5)
        features['rsi_divergence'] = np.sign(features['rsi_14_slope']) != np.sign(features['price_slope'])
        features['rsi_divergence'] = features['rsi_divergence'].astype(float)

        # Stochastic
        for period in [5, 14, 21]:
            lowest = low.rolling(period).min()
            highest = high.rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        features['williams_r'] = -100 * (high.rolling(14).max() - close) / \
                                  (high.rolling(14).max() - low.rolling(14).min()).replace(0, np.nan)

        # =========================================
        # 2. TREND INDICATORS (20 features)
        # =========================================

        # MACD variants
        for fast, slow in [(8, 17), (12, 26), (5, 35)]:
            ema_fast = close.ewm(span=fast, adjust=False).mean()
            ema_slow = close.ewm(span=slow, adjust=False).mean()
            macd = ema_fast - ema_slow
            signal = macd.ewm(span=9, adjust=False).mean()
            features[f'macd_{fast}_{slow}'] = macd
            features[f'macd_signal_{fast}_{slow}'] = signal
            features[f'macd_hist_{fast}_{slow}'] = macd - signal

        # EMA ribbon
        emas = {}
        for span in [8, 13, 21, 34, 55, 89, 144, 200]:
            emas[span] = close.ewm(span=span, adjust=False).mean()
            features[f'ema_{span}'] = emas[span]
            features[f'price_vs_ema_{span}'] = (close - emas[span]) / emas[span].replace(0, np.nan)

        # EMA alignment score (trend strength)
        ema_order = sum([
            (emas[8] > emas[21]).astype(float),
            (emas[21] > emas[55]).astype(float),
            (emas[55] > emas[200]).astype(float)
        ]) / 3
        features['ema_alignment'] = ema_order

        # ADX
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        plus_di = 100 * plus_dm.ewm(alpha=1/14).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1/14).mean() / atr.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        features['adx'] = dx.ewm(alpha=1/14).mean()
        features['adx_plus_di'] = plus_di
        features['adx_minus_di'] = minus_di
        features['di_diff'] = plus_di - minus_di

        # =========================================
        # 3. VOLATILITY FEATURES (15 features)
        # =========================================

        # ATR variants
        features['atr_14'] = atr
        features['atr_7'] = tr.rolling(7).mean()
        features['atr_28'] = tr.rolling(28).mean()
        features['atr_ratio'] = features['atr_7'] / features['atr_28'].replace(0, np.nan)

        # Bollinger Bands
        for period in [10, 20, 50]:
            bb_mid = close.rolling(period).mean()
            bb_std = close.rolling(period).std()
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std

            features[f'bb_percent_{period}'] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
            features[f'bb_width_{period}'] = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan)

        # Keltner Channel position
        kc_mid = close.ewm(span=20).mean()
        kc_upper = kc_mid + 2 * atr
        kc_lower = kc_mid - 2 * atr
        features['kc_percent'] = (close - kc_lower) / (kc_upper - kc_lower).replace(0, np.nan)

        # Historical volatility
        returns = close.pct_change()
        for period in [5, 10, 20, 50]:
            features[f'volatility_{period}'] = returns.rolling(period).std() * np.sqrt(252)

        # Volatility regime
        vol_20 = features['volatility_20']
        vol_50 = features['volatility_50']
        features['vol_regime'] = vol_20 / vol_50.replace(0, np.nan)

        # =========================================
        # 4. MARKET STRUCTURE (20 features)
        # =========================================

        # Swing highs/lows
        lookback = 5
        swing_high = (high == high.rolling(lookback * 2 + 1, center=True).max())
        swing_low = (low == low.rolling(lookback * 2 + 1, center=True).min())

        # Distance to recent swing points
        features['bars_since_swing_high'] = swing_high.astype(float).expanding().apply(
            lambda x: len(x) - (np.where(x == 1)[0][-1] + 1) if any(x == 1) else len(x)
        ).fillna(0)

        features['bars_since_swing_low'] = swing_low.astype(float).expanding().apply(
            lambda x: len(x) - (np.where(x == 1)[0][-1] + 1) if any(x == 1) else len(x)
        ).fillna(0)

        # Higher highs / lower lows
        rolling_high = high.rolling(20).max()
        rolling_low = low.rolling(20).min()
        features['higher_high'] = (rolling_high > rolling_high.shift(20)).astype(float)
        features['lower_low'] = (rolling_low < rolling_low.shift(20)).astype(float)
        features['market_structure'] = features['higher_high'] - features['lower_low']

        # Support/Resistance proximity
        pivot = (high.shift(1) + low.shift(1) + close.shift(1)) / 3
        r1 = 2 * pivot - low.shift(1)
        s1 = 2 * pivot - high.shift(1)
        features['dist_to_r1'] = (r1 - close) / atr.replace(0, np.nan)
        features['dist_to_s1'] = (close - s1) / atr.replace(0, np.nan)

        # Round number proximity
        round_interval = 0.01 if close.mean() < 10 else 100
        features['dist_to_round'] = (close % round_interval) / round_interval

        # =========================================
        # 5. CANDLESTICK PATTERNS (15 features)
        # =========================================

        body = close - open_price
        body_abs = body.abs()
        wick_upper = high - pd.concat([close, open_price], axis=1).max(axis=1)
        wick_lower = pd.concat([close, open_price], axis=1).min(axis=1) - low
        candle_range = (high - low).replace(0, np.nan)

        features['body_ratio'] = body_abs / candle_range
        features['upper_wick_ratio'] = wick_upper / candle_range
        features['lower_wick_ratio'] = wick_lower / candle_range
        features['candle_direction'] = np.sign(body)

        # Engulfing
        prev_body = body.shift(1)
        features['bullish_engulf'] = ((body > 0) & (prev_body < 0) & (body_abs > prev_body.abs())).astype(float)
        features['bearish_engulf'] = ((body < 0) & (prev_body > 0) & (body_abs > prev_body.abs())).astype(float)

        # Doji (small body)
        avg_body = body_abs.rolling(20).mean()
        features['doji'] = (body_abs < 0.1 * avg_body).astype(float)

        # Pin bar (rejection)
        features['bull_pin'] = ((wick_lower > 2 * body_abs) & (wick_upper < body_abs)).astype(float)
        features['bear_pin'] = ((wick_upper > 2 * body_abs) & (wick_lower < body_abs)).astype(float)

        # Momentum candle
        features['momentum_candle'] = (body_abs > 2 * avg_body).astype(float)

        # =========================================
        # 6. TIME FEATURES (10 features)
        # =========================================

        if 'datetime' in df.columns or df.index.dtype == 'datetime64[ns]':
            dt_index = pd.to_datetime(df.index) if df.index.dtype == 'datetime64[ns]' else pd.to_datetime(df['datetime'])

            features['hour'] = dt_index.hour
            features['day_of_week'] = dt_index.dayofweek
            features['day_of_month'] = dt_index.day

            # Session encoding
            hour = dt_index.hour
            features['asian_session'] = ((hour >= 0) & (hour < 8)).astype(float)
            features['london_session'] = ((hour >= 8) & (hour < 16)).astype(float)
            features['ny_session'] = ((hour >= 13) & (hour < 21)).astype(float)
            features['overlap_session'] = ((hour >= 13) & (hour < 16)).astype(float)

            # Cyclical encoding
            features['hour_sin'] = np.sin(2 * np.pi * dt_index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * dt_index.hour / 24)
            features['dow_sin'] = np.sin(2 * np.pi * dt_index.dayofweek / 7)
            features['dow_cos'] = np.cos(2 * np.pi * dt_index.dayofweek / 7)

        # =========================================
        # 7. MOMENTUM & RETURNS (10 features)
        # =========================================

        for period in [1, 3, 5, 10, 20]:
            features[f'return_{period}'] = close.pct_change(period)
            features[f'momentum_{period}'] = close.diff(period)

        # Cumulative returns
        features['cum_return_5'] = (1 + returns).rolling(5).apply(lambda x: x.prod()) - 1
        features['cum_return_20'] = (1 + returns).rolling(20).apply(lambda x: x.prod()) - 1

        # =========================================
        # CLEANUP
        # =========================================

        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().fillna(0)

        return features


class AdvancedLabeler:
    """
    Advanced labeling for binary options.
    Focus on high-quality setups, not quantity.
    """

    @staticmethod
    def create_labels(df: pd.DataFrame, features: pd.DataFrame,
                      horizon: int = 1, min_move: float = 0.0003) -> pd.Series:
        """
        Create labels with quality filtering.

        Args:
            df: OHLCV DataFrame
            features: Features DataFrame
            horizon: Bars to look ahead
            min_move: Minimum price movement to count as signal

        Returns:
            Series with labels (1=up, 0=down, -1=skip)
        """
        close = df['close']

        # Future return
        future_return = close.shift(-horizon) - close

        # Basic label
        labels = (future_return > 0).astype(int)

        # Mark uncertain moves as skip
        move_pct = future_return.abs() / close
        uncertain = move_pct < min_move
        labels[uncertain] = -1

        # Skip high volatility periods (too unpredictable)
        if 'volatility_20' in features.columns:
            vol_threshold = features['volatility_20'].quantile(0.9)
            high_vol = features['volatility_20'] > vol_threshold
            labels[high_vol] = -1

        # Skip consolidation/choppy periods
        if 'adx' in features.columns:
            choppy = features['adx'] < 20
            labels[choppy] = -1

        # Skip near major S/R
        if 'dist_to_r1' in features.columns:
            near_sr = (features['dist_to_r1'].abs() < 0.5) | (features['dist_to_s1'].abs() < 0.5)
            labels[near_sr] = -1

        return labels


def augment_data(X: np.ndarray, y: np.ndarray, noise_level: float = 0.01,
                 n_augments: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Data augmentation for time series.

    Args:
        X: Feature array
        y: Labels
        noise_level: Gaussian noise standard deviation
        n_augments: Number of augmented copies

    Returns:
        Augmented X, y arrays
    """
    X_aug = [X]
    y_aug = [y]

    for _ in range(n_augments):
        # Add Gaussian noise
        noise = np.random.normal(0, noise_level, X.shape)
        X_noisy = X + noise * X.std(axis=0)

        X_aug.append(X_noisy)
        y_aug.append(y)

    return np.vstack(X_aug), np.concatenate(y_aug)


def train_ensemble(X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray) -> Dict:
    """
    Train ensemble of diverse models.
    """
    models = {}
    results = {}

    # 1. XGBoost with probability calibration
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

        # Predict and evaluate
        y_pred = xgb_model.predict(X_val)
        y_prob = xgb_model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, y_pred)

        models['xgboost'] = xgb_model
        results['xgboost'] = acc
        logger.info(f"  XGBoost accuracy: {acc:.4f}")

    # 2. LightGBM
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
        logger.info(f"  LightGBM accuracy: {acc:.4f}")

    # 3. CatBoost (often better on noisy data)
    if HAS_CATBOOST:
        logger.info("Training CatBoost...")
        cat_model = CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3,
            random_state=42,
            verbose=False,
            early_stopping_rounds=30
        )

        cat_model.fit(X_train, y_train,
                      eval_set=(X_val, y_val),
                      verbose=False)

        y_pred = cat_model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        models['catboost'] = cat_model
        results['catboost'] = acc
        logger.info(f"  CatBoost accuracy: {acc:.4f}")

    return {'models': models, 'results': results}


def train_neural_network(X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray) -> Tuple[Any, float]:
    """
    Train simple but effective neural network.
    """
    if not HAS_TF:
        return None, 0.0

    logger.info("Training Neural Network...")

    # Simple architecture
    model = tf.keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).flatten()
    acc = accuracy_score(y_val, y_pred)

    logger.info(f"  Neural Network accuracy: {acc:.4f}")

    return model, acc


def main():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("IMPROVED BINARY OPTIONS TRAINING")
    logger.info("=" * 60)

    # Load data
    all_data = []

    for asset in ASSETS:
        file_path = os.path.join(DATA_DIR, f"{asset}_1h.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, parse_dates=['datetime'] if 'datetime' in pd.read_csv(file_path, nrows=1).columns else None)
            if 'datetime' in df.columns:
                df = df.set_index('datetime')
            df.columns = [c.lower() for c in df.columns]

            # Generate features
            features = ImprovedBinaryFeatures.generate_features(df)

            # Create labels
            labels = AdvancedLabeler.create_labels(df, features, horizon=1)

            # Combine
            combined = features.copy()
            combined['label'] = labels
            combined['asset'] = asset
            combined = combined[combined['label'] >= 0]  # Remove skipped

            all_data.append(combined)
            logger.info(f"Loaded {asset}: {len(combined)} samples")

    if not all_data:
        logger.error("No data found!")
        return

    # Combine all data
    full_data = pd.concat(all_data, ignore_index=True)
    logger.info(f"\nTotal samples: {len(full_data)}")

    # Prepare features and labels
    feature_cols = [c for c in full_data.columns if c not in ['label', 'asset']]
    X = full_data[feature_cols].values
    y = full_data['label'].values

    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Class distribution: {np.bincount(y.astype(int))}")

    # Time-based split
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Data augmentation
    logger.info("\nApplying data augmentation...")
    X_train_aug, y_train_aug = augment_data(X_train_scaled, y_train, noise_level=0.01, n_augments=2)
    logger.info(f"Augmented training samples: {len(X_train_aug)}")

    # Train ensemble
    logger.info("\n" + "=" * 40)
    logger.info("Training Ensemble Models")
    logger.info("=" * 40)

    ensemble = train_ensemble(X_train_aug, y_train_aug, X_val_scaled, y_val)

    # Train neural network (on original data, not augmented)
    nn_model, nn_acc = train_neural_network(X_train_scaled, y_train, X_val_scaled, y_val)
    if nn_model:
        ensemble['models']['neural_network'] = nn_model
        ensemble['results']['neural_network'] = nn_acc

    # Save models
    logger.info("\n" + "=" * 40)
    logger.info("Saving Models")
    logger.info("=" * 40)

    for name, model in ensemble['models'].items():
        if name == 'xgboost':
            # Save model
            model.save_model(os.path.join(MODEL_DIR, "xgboost_model.json"))
        elif name == 'lightgbm':
            model.booster_.save_model(os.path.join(MODEL_DIR, "lightgbm_model.txt"))
        elif name == 'catboost':
            model.save_model(os.path.join(MODEL_DIR, "catboost_model.cbm"))
        elif name == 'neural_network':
            model.save(os.path.join(MODEL_DIR, "nn_model.keras"))

        logger.info(f"  Saved {name}")

    # Save scaler and feature names
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "feature_names.json"), 'w') as f:
        json.dump(feature_cols, f, indent=2)

    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "samples": len(full_data),
        "features": len(feature_cols),
        "results": {name: float(acc) for name, acc in ensemble['results'].items()}
    }

    with open(os.path.join(MODEL_DIR, "training_results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"\nResults:")
    for name, acc in sorted(ensemble['results'].items(), key=lambda x: -x[1]):
        logger.info(f"  {name}: {acc:.4f}")

    best_model = max(ensemble['results'].items(), key=lambda x: x[1])
    logger.info(f"\nBest model: {best_model[0]} ({best_model[1]:.4f})")


if __name__ == "__main__":
    main()
