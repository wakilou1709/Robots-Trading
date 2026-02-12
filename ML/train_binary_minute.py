"""
train_binary_minute.py - Binary Options Training with Minute Data
==================================================================
Uses 1-minute and 5-minute data for better 60-second predictions.
Includes multi-timeframe features and optimized labeling.
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_minute_data_mt5(symbol: str, timeframe: str = 'M1',
                              days: int = 30) -> Optional[pd.DataFrame]:
    """
    Download minute data from MT5.

    Args:
        symbol: Trading pair
        timeframe: M1 (1 min), M5 (5 min), M15 (15 min)
        days: Number of days to download

    Returns:
        DataFrame with OHLCV data
    """
    try:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            logger.warning("MT5 not available, using simulated data")
            return None

        # Map timeframe
        tf_map = {
            'M1': mt5.TIMEFRAME_M1,
            'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15,
            'M30': mt5.TIMEFRAME_M30,
            'H1': mt5.TIMEFRAME_H1,
        }

        tf = tf_map.get(timeframe, mt5.TIMEFRAME_M1)

        # Calculate bars needed
        if timeframe == 'M1':
            bars = days * 24 * 60
        elif timeframe == 'M5':
            bars = days * 24 * 12
        else:
            bars = days * 24 * 4

        bars = min(bars, 100000)  # MT5 limit

        # Download
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)

        if rates is None or len(rates) == 0:
            logger.warning(f"No data for {symbol}")
            mt5.shutdown()
            return None

        df = pd.DataFrame(rates)
        df['datetime'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('datetime')
        df = df[['open', 'high', 'low', 'close', 'tick_volume']]
        df.columns = ['open', 'high', 'low', 'close', 'volume']

        mt5.shutdown()
        logger.info(f"Downloaded {len(df)} bars for {symbol} {timeframe}")

        return df

    except ImportError:
        logger.warning("MetaTrader5 not installed")
        return None
    except Exception as e:
        logger.error(f"MT5 error: {e}")
        return None


def generate_minute_data(symbol: str, days: int = 30,
                         base_price: float = 1.10) -> pd.DataFrame:
    """
    Generate synthetic minute data for testing.
    Uses realistic price dynamics with volatility clustering.

    Args:
        symbol: Trading pair
        days: Number of days
        base_price: Starting price

    Returns:
        DataFrame with OHLCV data
    """
    logger.info(f"Generating synthetic M1 data for {symbol} ({days} days)")

    # Parameters based on symbol
    if 'JPY' in symbol:
        base_price = 150.0
        volatility = 0.0003
        pip = 0.01
    elif 'XAU' in symbol:
        base_price = 2000.0
        volatility = 0.0005
        pip = 0.1
    elif 'BTC' in symbol:
        base_price = 45000.0
        volatility = 0.001
        pip = 1.0
    elif 'ETH' in symbol:
        base_price = 2500.0
        volatility = 0.0012
        pip = 0.1
    else:  # Forex majors
        volatility = 0.00015
        pip = 0.0001

    # Generate timestamps (M1)
    n_bars = days * 24 * 60
    start = datetime.now() - timedelta(days=days)
    timestamps = pd.date_range(start=start, periods=n_bars, freq='1min')

    # Generate returns with GARCH-like volatility
    np.random.seed(42)

    # Base returns
    returns = np.random.normal(0, volatility, n_bars)

    # Add volatility clustering
    vol_regime = np.ones(n_bars)
    regime_switch = np.random.random(n_bars) < 0.01  # 1% regime switch prob
    current_regime = 1.0

    for i in range(n_bars):
        if regime_switch[i]:
            current_regime = np.random.choice([0.5, 1.0, 1.5, 2.0])
        vol_regime[i] = current_regime

    returns = returns * vol_regime

    # Add session effects
    hours = timestamps.hour
    session_vol = np.where(
        (hours >= 8) & (hours <= 16), 1.2,  # London
        np.where((hours >= 13) & (hours <= 21), 1.3,  # NY
        np.where((hours >= 0) & (hours <= 7), 0.6, 1.0))  # Asia
    )
    returns = returns * session_vol

    # Add some trending behavior
    trend = np.cumsum(np.random.normal(0, 0.00001, n_bars))
    returns = returns + np.diff(trend, prepend=0) * 0.1

    # Generate prices
    close = base_price * np.exp(np.cumsum(returns))

    # Generate OHLC
    high = close * (1 + np.abs(np.random.normal(0, volatility * 0.5, n_bars)))
    low = close * (1 - np.abs(np.random.normal(0, volatility * 0.5, n_bars)))
    open_price = np.roll(close, 1)
    open_price[0] = base_price

    # Adjust H/L to include O/C
    high = np.maximum(high, np.maximum(open_price, close))
    low = np.minimum(low, np.minimum(open_price, close))

    # Volume with session patterns
    base_volume = 1000
    volume = base_volume * session_vol * (1 + np.random.exponential(0.5, n_bars))

    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume.astype(int)
    }, index=timestamps)

    logger.info(f"Generated {len(df)} bars, price range: {df['close'].min():.5f} - {df['close'].max():.5f}")

    return df


def calculate_minute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate features optimized for minute data and binary options.

    Args:
        df: DataFrame with OHLCV data

    Returns:
        DataFrame with features
    """
    features = pd.DataFrame(index=df.index)

    close = df['close']
    high = df['high']
    low = df['low']
    open_price = df['open']
    volume = df['volume']

    # =============================================
    # SHORT-TERM MOMENTUM (critical for 60s)
    # =============================================

    # Recent price changes
    for period in [1, 2, 3, 5, 10, 15, 30]:
        features[f'returns_{period}'] = close.pct_change(period) * 100
        features[f'momentum_{period}'] = close - close.shift(period)

    # Acceleration
    features['acceleration_5'] = features['momentum_5'] - features['momentum_5'].shift(1)
    features['acceleration_10'] = features['momentum_10'] - features['momentum_10'].shift(1)

    # Price velocity
    features['velocity_3'] = close.diff().rolling(3).mean()
    features['velocity_5'] = close.diff().rolling(5).mean()

    # =============================================
    # MICRO RSI (short periods)
    # =============================================

    delta = close.diff()
    for period in [3, 5, 7, 14]:
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

    # RSI momentum
    features['rsi_momentum'] = features['rsi_5'] - features['rsi_5'].shift(3)

    # =============================================
    # STOCHASTIC OSCILLATORS
    # =============================================

    for period in [5, 14, 21]:
        low_n = low.rolling(period).min()
        high_n = high.rolling(period).max()
        features[f'stoch_k_{period}'] = 100 * (close - low_n) / (high_n - low_n + 1e-10)
        features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

    # Stochastic momentum
    features['stoch_momentum'] = features['stoch_k_5'] - features['stoch_k_5'].shift(3)

    # =============================================
    # BOLLINGER BANDS (multiple periods)
    # =============================================

    for period in [10, 20]:
        sma = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = sma + 2 * std
        lower = sma - 2 * std

        features[f'bb_position_{period}'] = (close - lower) / (upper - lower + 1e-10)
        features[f'bb_width_{period}'] = (upper - lower) / sma
        features[f'bb_squeeze_{period}'] = (features[f'bb_width_{period}'] <
                                             features[f'bb_width_{period}'].rolling(20).mean()).astype(float)

    # =============================================
    # MACD VARIANTS
    # =============================================

    # Fast MACD for minute data
    ema_5 = close.ewm(span=5).mean()
    ema_13 = close.ewm(span=13).mean()
    features['macd_fast'] = ema_5 - ema_13
    features['macd_fast_signal'] = features['macd_fast'].ewm(span=5).mean()
    features['macd_fast_hist'] = features['macd_fast'] - features['macd_fast_signal']

    # Standard MACD
    ema_12 = close.ewm(span=12).mean()
    ema_26 = close.ewm(span=26).mean()
    features['macd'] = ema_12 - ema_26
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    features['macd_hist'] = features['macd'] - features['macd_signal']

    # MACD momentum
    features['macd_momentum'] = features['macd_hist'] - features['macd_hist'].shift(3)

    # =============================================
    # VOLATILITY
    # =============================================

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    for period in [5, 14]:
        features[f'atr_{period}'] = tr.rolling(period).mean()

    # Volatility ratio
    features['volatility_ratio'] = features['atr_5'] / (features['atr_14'] + 1e-10)

    # Historical volatility
    returns = close.pct_change()
    features['hvol_5'] = returns.rolling(5).std() * np.sqrt(252 * 24 * 60)
    features['hvol_20'] = returns.rolling(20).std() * np.sqrt(252 * 24 * 60)

    # Volatility regime
    features['vol_regime'] = (features['hvol_5'] > features['hvol_20']).astype(float)

    # =============================================
    # PRICE ACTION
    # =============================================

    # Candle patterns
    body = close - open_price
    full_range = high - low + 1e-10

    features['body_ratio'] = body / full_range
    features['upper_wick'] = (high - np.maximum(close, open_price)) / full_range
    features['lower_wick'] = (np.minimum(close, open_price) - low) / full_range

    # Doji detection
    features['is_doji'] = (np.abs(body) < 0.1 * full_range).astype(float)

    # Engulfing patterns
    prev_body = body.shift(1)
    features['bullish_engulf'] = ((body > 0) & (prev_body < 0) & (body > -prev_body)).astype(float)
    features['bearish_engulf'] = ((body < 0) & (prev_body > 0) & (-body > prev_body)).astype(float)

    # =============================================
    # MULTI-TIMEFRAME (aggregated)
    # =============================================

    # 5-minute aggregation
    close_5m = close.rolling(5).apply(lambda x: x.iloc[-1])
    high_5m = high.rolling(5).max()
    low_5m = low.rolling(5).min()

    features['trend_5m'] = (close_5m > close_5m.shift(5)).astype(float)
    features['momentum_5m'] = (close - close.shift(5)) / close.shift(5) * 100

    # 15-minute aggregation
    close_15m = close.rolling(15).apply(lambda x: x.iloc[-1])
    features['trend_15m'] = (close_15m > close_15m.shift(15)).astype(float)
    features['momentum_15m'] = (close - close.shift(15)) / close.shift(15) * 100

    # =============================================
    # VOLUME ANALYSIS
    # =============================================

    features['volume_sma_10'] = volume.rolling(10).mean()
    features['volume_ratio'] = volume / (features['volume_sma_10'] + 1e-10)

    # Volume-price relationship
    features['volume_price_trend'] = (volume * (close - close.shift(1))).rolling(10).sum()

    # =============================================
    # SUPPORT/RESISTANCE LEVELS
    # =============================================

    # Distance to recent high/low
    high_20 = high.rolling(20).max()
    low_20 = low.rolling(20).min()

    features['dist_to_high_20'] = (high_20 - close) / close * 100
    features['dist_to_low_20'] = (close - low_20) / close * 100
    features['range_position'] = (close - low_20) / (high_20 - low_20 + 1e-10)

    # =============================================
    # TIME FEATURES
    # =============================================

    if isinstance(df.index, pd.DatetimeIndex):
        features['hour'] = df.index.hour
        features['minute'] = df.index.minute
        features['day_of_week'] = df.index.dayofweek

        # Session encoding
        hour = df.index.hour
        features['is_london'] = ((hour >= 8) & (hour <= 16)).astype(float)
        features['is_ny'] = ((hour >= 13) & (hour <= 21)).astype(float)
        features['is_asia'] = ((hour >= 0) & (hour <= 7)).astype(float)
        features['is_overlap'] = ((hour >= 13) & (hour <= 16)).astype(float)

    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.ffill().fillna(0)

    return features


def create_binary_labels(df: pd.DataFrame, horizon: int = 1,
                         min_move_pips: float = 0.0) -> pd.Series:
    """
    Create binary labels for next-bar direction.

    Args:
        df: DataFrame with close prices
        horizon: Number of bars to look ahead (1 = next bar)
        min_move_pips: Minimum move in pips to count as valid

    Returns:
        Series with labels (1 = up, 0 = down, NaN = no trade)
    """
    close = df['close']
    future_close = close.shift(-horizon)

    diff = future_close - close

    if min_move_pips > 0:
        # Determine pip value
        if close.mean() > 100:  # JPY or crypto
            pip = 0.01 if close.mean() < 200 else 1.0
        else:
            pip = 0.0001

        min_move = min_move_pips * pip

        # Only label significant moves
        labels = pd.Series(np.nan, index=df.index)
        labels[diff > min_move] = 1
        labels[diff < -min_move] = 0
    else:
        labels = (diff > 0).astype(float)

    return labels


def train_binary_minute_model(symbol: str, days: int = 30,
                               use_mt5: bool = True) -> Dict:
    """
    Train binary options model with minute data.

    Args:
        symbol: Trading pair
        days: Days of data to use
        use_mt5: Try to use MT5 for real data

    Returns:
        Dict with results
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Training Binary Minute Model for {symbol}")
    logger.info(f"{'='*60}")

    # Get data
    df = None
    if use_mt5:
        df = download_minute_data_mt5(symbol, 'M1', days)

    if df is None:
        df = generate_minute_data(symbol, days)

    logger.info(f"Data shape: {df.shape}")

    # Calculate features
    logger.info("Calculating features...")
    features = calculate_minute_features(df)
    logger.info(f"Features: {len(features.columns)}")

    # Create labels (1-bar ahead = 1 minute)
    labels = create_binary_labels(df, horizon=1)

    # Combine
    combined = pd.concat([features, labels.rename('label')], axis=1)
    combined = combined[combined['label'].notna()]
    combined = combined.ffill().fillna(0)

    # Skip warmup
    combined = combined.iloc[100:]

    logger.info(f"Training samples: {len(combined)}")

    # Prepare data
    feature_cols = [c for c in combined.columns if c != 'label']
    X = combined[feature_cols].values
    y = combined['label'].values

    # Train/test split (time-based)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
    logger.info(f"Class balance - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {'symbol': symbol, 'models': {}}

    # Train LightGBM
    try:
        import lightgbm as lgb

        logger.info("\nTraining LightGBM...")

        train_data = lgb.Dataset(X_train_scaled, label=y_train)
        valid_data = lgb.Dataset(X_test_scaled, label=y_test, reference=train_data)

        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'min_data_in_leaf': 50,
            'max_depth': 6,
        }

        model_lgb = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[valid_data],
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]
        )

        y_pred_lgb = (model_lgb.predict(X_test_scaled) > 0.5).astype(int)
        acc_lgb = accuracy_score(y_test, y_pred_lgb)

        logger.info(f"  LightGBM Accuracy: {acc_lgb:.4f}")
        results['models']['lightgbm'] = {'accuracy': acc_lgb, 'model': model_lgb}

    except Exception as e:
        logger.error(f"LightGBM error: {e}")

    # Train XGBoost
    try:
        import xgboost as xgb

        logger.info("\nTraining XGBoost...")

        dtrain = xgb.DMatrix(X_train_scaled, label=y_train)
        dtest = xgb.DMatrix(X_test_scaled, label=y_test)

        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 50,
            'verbosity': 0,
        }

        model_xgb = xgb.train(
            params,
            dtrain,
            num_boost_round=500,
            evals=[(dtest, 'test')],
            early_stopping_rounds=30,
            verbose_eval=False
        )

        y_pred_xgb = (model_xgb.predict(dtest) > 0.5).astype(int)
        acc_xgb = accuracy_score(y_test, y_pred_xgb)

        logger.info(f"  XGBoost Accuracy: {acc_xgb:.4f}")
        results['models']['xgboost'] = {'accuracy': acc_xgb, 'model': model_xgb}

    except Exception as e:
        logger.error(f"XGBoost error: {e}")

    # Train Neural Network
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        from tensorflow import keras
        from tensorflow.keras import layers

        logger.info("\nTraining Neural Network...")

        model_nn = keras.Sequential([
            layers.Input(shape=(X_train_scaled.shape[1],)),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])

        model_nn.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )

        model_nn.fit(
            X_train_scaled, y_train,
            validation_data=(X_test_scaled, y_test),
            epochs=50,
            batch_size=64,
            callbacks=[early_stop],
            verbose=0
        )

        y_pred_nn = (model_nn.predict(X_test_scaled, verbose=0) > 0.5).astype(int).flatten()
        acc_nn = accuracy_score(y_test, y_pred_nn)

        logger.info(f"  Neural Network Accuracy: {acc_nn:.4f}")
        results['models']['neural_network'] = {'accuracy': acc_nn, 'model': model_nn}

    except Exception as e:
        logger.error(f"Neural Network error: {e}")

    # Store scaler and feature names
    results['scaler'] = scaler
    results['feature_names'] = feature_cols
    results['data_range'] = (df.index[0], df.index[-1])

    return results


def save_models(results: Dict, save_dir: str):
    """Save trained models."""
    os.makedirs(save_dir, exist_ok=True)

    # Save scaler
    joblib.dump(results['scaler'], os.path.join(save_dir, 'scaler.pkl'))

    # Save feature names
    with open(os.path.join(save_dir, 'feature_names.json'), 'w') as f:
        json.dump(results['feature_names'], f)

    # Save models
    for name, model_info in results['models'].items():
        model = model_info['model']

        if name == 'lightgbm':
            model.save_model(os.path.join(save_dir, 'lightgbm_model.txt'))
        elif name == 'xgboost':
            model.save_model(os.path.join(save_dir, 'xgboost_model.json'))
        elif name == 'neural_network':
            model.save(os.path.join(save_dir, 'nn_model.keras'))

    # Save results summary
    summary = {
        'symbol': results['symbol'],
        'accuracies': {name: info['accuracy'] for name, info in results['models'].items()},
        'feature_count': len(results['feature_names']),
        'data_range': [str(results['data_range'][0]), str(results['data_range'][1])],
        'trained_at': datetime.now().isoformat()
    }

    with open(os.path.join(save_dir, 'training_results.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Models saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train Binary Options with Minute Data')
    parser.add_argument('--symbols', nargs='+',
                        default=['EURUSD', 'GBPUSD', 'USDJPY'],
                        help='Symbols to train')
    parser.add_argument('--days', type=int, default=30,
                        help='Days of data to use')
    parser.add_argument('--use-mt5', action='store_true',
                        help='Use MT5 for real data')

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("BINARY OPTIONS MINUTE DATA TRAINING")
    logger.info("=" * 60)

    all_results = {}

    for symbol in args.symbols:
        results = train_binary_minute_model(symbol, args.days, args.use_mt5)
        all_results[symbol] = results

        # Save models
        save_dir = os.path.join(SCRIPT_DIR, 'saved_models', 'binary_minute', symbol.lower())
        save_models(results, save_dir)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 60)

    for symbol, results in all_results.items():
        logger.info(f"\n{symbol}:")
        for name, info in results['models'].items():
            logger.info(f"  {name}: {info['accuracy']:.4f}")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
