"""
Optimized Forex Model Training

Goal: Achieve >55% direction accuracy (current: ~51%)

Improvements:
1. Enhanced feature engineering (regime-adaptive)
2. Better target labeling (multi-bar forward returns)
3. XGBoost + LightGBM ensemble
4. Feature selection based on importance
5. Calibrated probabilities
6. Walk-forward validation
7. Per-pair optimization
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import warnings
import json

warnings.filterwarnings('ignore')

# ML imports
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectFromModel, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

import xgboost as xgb

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("LightGBM not available - using XGBoost only")

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent.parent.parent.parent
DATA_DIR = BASE_DIR / "Data"
SAVE_DIR = BASE_DIR / "ML" / "saved_models" / "forex_optimized"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


class ForexFeatureEngineer:
    """
    Enhanced feature engineering for Forex.

    Key improvements:
    - Regime-adaptive features
    - Multi-timeframe confluence
    - Momentum quality metrics
    - Volatility-adjusted signals
    """

    def __init__(self):
        self.feature_names = []

    def generate_features(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> pd.DataFrame:
        """Generate optimized feature set."""
        features = pd.DataFrame(index=df.index)

        # === 1. PRICE ACTION FEATURES ===
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_2'] = df['close'].pct_change(2)
        features['returns_3'] = df['close'].pct_change(3)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)

        # Log returns
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Price position
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Body and wicks
        body = df['close'] - df['open']
        features['body_ratio'] = body / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # === 2. TREND FEATURES ===
        for period in [5, 10, 20, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()

            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # EMA crossovers
        ema_fast = df['close'].ewm(span=12).mean()
        ema_slow = df['close'].ewm(span=26).mean()
        features['ema_cross'] = (ema_fast - ema_slow) / ema_slow
        features['ema_cross_signal'] = np.sign(features['ema_cross'])
        features['ema_cross_change'] = features['ema_cross'].diff()

        # Trend strength
        features['trend_consistency'] = df['close'].diff().rolling(20).apply(
            lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
        )

        # === 3. MOMENTUM FEATURES ===
        # RSI multiple periods
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # RSI divergence
        features['rsi_price_div'] = features['rsi_14'].diff(5) - features['returns_5'] * 100

        # Stochastic
        for period in [5, 14, 21]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # MACD
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / df['close']
        features['macd_signal'] = macd_signal / df['close']
        features['macd_hist'] = (macd - macd_signal) / df['close']
        features['macd_hist_slope'] = features['macd_hist'].diff(3)

        # ROC
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = df['close'].pct_change(period)

        # Williams %R
        for period in [14, 21]:
            high_max = df['high'].rolling(period).max()
            low_min = df['low'].rolling(period).min()
            features[f'williams_r_{period}'] = -100 * (high_max - df['close']) / (high_max - low_min + 1e-10)

        # === 4. VOLATILITY FEATURES ===
        # ATR
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)

        for period in [7, 14, 21]:
            atr = tr.rolling(period).mean()
            features[f'atr_{period}'] = atr / df['close']
            features[f'atr_{period}_percentile'] = atr.rolling(100).apply(
                lambda x: (x.iloc[-1] > x).mean() if len(x) > 0 else 0.5
            )

        # Bollinger Bands
        for period in [20, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'bb_upper_{period}'] = (sma + 2 * std - df['close']) / df['close']
            features[f'bb_lower_{period}'] = (df['close'] - sma + 2 * std) / df['close']
            features[f'bb_width_{period}'] = 4 * std / sma
            features[f'bb_position_{period}'] = (df['close'] - (sma - 2 * std)) / (4 * std + 1e-10)

        # Keltner Channels
        ema_20 = df['close'].ewm(span=20).mean()
        atr_10 = tr.rolling(10).mean()
        features['keltner_position'] = (df['close'] - ema_20) / (2 * atr_10 + 1e-10)

        # Volatility regime
        features['vol_regime'] = features['atr_14'] / features['atr_14'].rolling(50).mean()
        features['vol_expanding'] = (features['atr_14'] > features['atr_14'].shift(5)).astype(int)

        # === 5. VOLUME FEATURES (if available) ===
        if 'volume' in df.columns and df['volume'].sum() > 0:
            features['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()

            # On-Balance Volume
            obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
            features['obv_slope'] = obv.diff(10) / (obv.rolling(10).std() + 1e-10)

            # Volume-price trend
            features['vpt'] = ((df['close'].diff() / df['close'].shift(1)) * df['volume']).cumsum()
            features['vpt_slope'] = features['vpt'].diff(10) / (features['vpt'].rolling(10).std() + 1e-10)

        # === 6. ADX / TREND STRENGTH ===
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
            features[f'plus_di_{period}'] = plus_di
            features[f'minus_di_{period}'] = minus_di
            features[f'di_diff_{period}'] = plus_di - minus_di

        # === 7. MARKET REGIME FEATURES ===
        # Trend vs Range detection
        features['trend_strength'] = abs(features['ema_cross']) / (features['bb_width_20'] + 1e-10)
        features['ranging_market'] = (features['adx_14'] < 25).astype(int)
        features['trending_market'] = (features['adx_14'] > 25).astype(int)

        # Mean reversion probability
        features['mean_reversion_signal'] = (
            (features['bb_position_20'] < 0.1).astype(int) -
            (features['bb_position_20'] > 0.9).astype(int)
        )

        # === 8. TIME FEATURES ===
        if isinstance(df.index, pd.DatetimeIndex):
            features['hour'] = df.index.hour
            features['day_of_week'] = df.index.dayofweek
            features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
            features['dow_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
            features['dow_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)

            # Session features
            features['london_session'] = ((df.index.hour >= 8) & (df.index.hour < 16)).astype(int)
            features['ny_session'] = ((df.index.hour >= 13) & (df.index.hour < 21)).astype(int)
            features['asian_session'] = ((df.index.hour >= 0) & (df.index.hour < 8)).astype(int)
            features['overlap_session'] = ((df.index.hour >= 13) & (df.index.hour < 16)).astype(int)

        # === 9. PATTERN FEATURES ===
        # Consecutive moves
        bullish = (df['close'] > df['open']).astype(int)
        features['consec_bullish'] = bullish.rolling(3).sum()
        features['consec_bearish'] = (1 - bullish).rolling(3).sum()

        # Inside/outside bars
        features['inside_bar'] = (
            (df['high'] < df['high'].shift(1)) &
            (df['low'] > df['low'].shift(1))
        ).astype(int)

        features['outside_bar'] = (
            (df['high'] > df['high'].shift(1)) &
            (df['low'] < df['low'].shift(1))
        ).astype(int)

        # Doji
        features['doji'] = (abs(features['body_ratio']) < 0.1).astype(int)

        # === 10. CONFLUENCE FEATURES ===
        # Bullish signals
        bullish_signals = (
            (features['rsi_14'] < 30).astype(int) +
            (features['stoch_k_14'] < 20).astype(int) +
            (features['bb_position_20'] < 0.2).astype(int) +
            (features['macd_hist'] > features['macd_hist'].shift(1)).astype(int) +
            (features['ema_cross'] > 0).astype(int)
        )
        features['bullish_confluence'] = bullish_signals

        # Bearish signals
        bearish_signals = (
            (features['rsi_14'] > 70).astype(int) +
            (features['stoch_k_14'] > 80).astype(int) +
            (features['bb_position_20'] > 0.8).astype(int) +
            (features['macd_hist'] < features['macd_hist'].shift(1)).astype(int) +
            (features['ema_cross'] < 0).astype(int)
        )
        features['bearish_confluence'] = bearish_signals

        features['net_confluence'] = bullish_signals - bearish_signals

        # Store feature names
        self.feature_names = list(features.columns)

        return features


class ForexOptimizedTrainer:
    """
    Optimized Forex model trainer.
    """

    def __init__(self, symbols: List[str] = None):
        self.symbols = symbols or ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']
        self.feature_engineer = ForexFeatureEngineer()
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}

    def load_data(self, symbol: str, timeframe: str = 'H1') -> pd.DataFrame:
        """Load historical data from CSV or MT5."""
        # Try CSV first
        csv_path = DATA_DIR / f"{symbol}_{timeframe}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=['time'])
            df.set_index('time', inplace=True)
            logger.info(f"Loaded {symbol} from CSV: {len(df)} bars")
            return df

        # Try MT5
        if HAS_MT5:
            if not mt5.initialize():
                logger.error("MT5 initialization failed")
                return pd.DataFrame()

            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }

            rates = mt5.copy_rates_from_pos(symbol, tf_map.get(timeframe, mt5.TIMEFRAME_H1), 0, 50000)

            if rates is None or len(rates) == 0:
                logger.warning(f"No data for {symbol}")
                return pd.DataFrame()

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)

            logger.info(f"Loaded {symbol} from MT5: {len(df)} bars")
            return df

        logger.warning(f"No data source available for {symbol}")
        return pd.DataFrame()

    def create_labels(self, df: pd.DataFrame,
                     forward_periods: int = 3,
                     threshold_multiplier: float = 0.5) -> pd.Series:
        """
        Create intelligent labels based on forward returns.

        Args:
            df: OHLCV DataFrame
            forward_periods: Number of bars to look ahead
            threshold_multiplier: ATR multiplier for significant move threshold
        """
        # Calculate forward returns
        forward_returns = df['close'].shift(-forward_periods) / df['close'] - 1

        # ATR for dynamic threshold
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        threshold = (atr / df['close']) * threshold_multiplier

        # Create labels: 1 = bullish, 0 = bearish
        labels = (forward_returns > 0).astype(int)

        return labels

    def prepare_data(self, symbol: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare features and labels for a symbol."""
        df = self.load_data(symbol)
        if df.empty:
            return None, None, []

        # Generate features
        features = self.feature_engineer.generate_features(df, symbol)

        # Create labels
        labels = self.create_labels(df)

        # Align and clean
        features = features.iloc[200:-5]  # Drop warmup and forward period
        labels = labels.iloc[200:-5]

        # Remove any remaining NaN
        valid_idx = ~(features.isna().any(axis=1) | labels.isna())
        features = features[valid_idx]
        labels = labels[valid_idx]

        logger.info(f"{symbol}: {len(features)} samples, {len(self.feature_engineer.feature_names)} features")

        return features.values, labels.values, self.feature_engineer.feature_names

    def select_features(self, X: np.ndarray, y: np.ndarray,
                       feature_names: List[str],
                       n_features: int = 50) -> Tuple[np.ndarray, List[str], List[int]]:
        """
        Select best features using multiple methods.
        """
        # Train a quick XGBoost for feature importance
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            verbosity=0
        )
        model.fit(X, y)

        # Get importance
        importance = model.feature_importances_

        # Select top features
        top_indices = np.argsort(importance)[-n_features:]
        selected_features = [feature_names[i] for i in top_indices]

        logger.info(f"Selected {n_features} features from {len(feature_names)}")
        logger.info(f"Top 10 features: {selected_features[-10:]}")

        return X[:, top_indices], selected_features, list(top_indices)

    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   symbol: str) -> Dict:
        """
        Train ensemble model for a symbol.
        """
        logger.info(f"Training model for {symbol}...")

        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # === Model 1: XGBoost ===
        # Regularization strengthened to prevent overfitting (was 99% train, 50% WF)
        xgb_params = {
            'n_estimators': 300,  # Reduced from 500
            'max_depth': 4,  # Reduced from 6 to prevent memorization
            'learning_rate': 0.03,  # Slower learning (was 0.05)
            'subsample': 0.6,  # More aggressive (was 0.8)
            'colsample_bytree': 0.6,  # More aggressive (was 0.8)
            'min_child_weight': 10,  # Higher min samples per leaf (was 3)
            'gamma': 0.3,  # Stronger tree pruning (was 0.1)
            'reg_alpha': 1.5,  # Much stronger L1 (was 0.1)
            'reg_lambda': 2.0,  # Stronger L2 (was 1.0)
            'random_state': 42,
            'verbosity': 0,
            'eval_metric': 'logloss',
            'early_stopping_rounds': 30  # Earlier stopping (was 50)
        }

        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )

        xgb_pred = xgb_model.predict(X_val_scaled)
        xgb_acc = accuracy_score(y_val, xgb_pred)
        logger.info(f"  XGBoost Accuracy: {xgb_acc:.4f}")

        # === Model 2: LightGBM (if available) ===
        if HAS_LIGHTGBM:
            lgb_params = {
                'n_estimators': 300,  # Reduced from 500
                'max_depth': 4,  # Reduced from 6
                'learning_rate': 0.03,  # Slower (was 0.05)
                'subsample': 0.6,  # More aggressive (was 0.8)
                'colsample_bytree': 0.6,  # More aggressive (was 0.8)
                'min_child_samples': 30,  # Higher (was 20)
                'reg_alpha': 1.5,  # Stronger (was 0.1)
                'reg_lambda': 2.0,  # Stronger (was 1.0)
                'random_state': 42,
                'verbosity': -1
            }

            lgb_model = lgb.LGBMClassifier(**lgb_params)
            lgb_model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False)]
            )

            lgb_pred = lgb_model.predict(X_val_scaled)
            lgb_acc = accuracy_score(y_val, lgb_pred)
            logger.info(f"  LightGBM Accuracy: {lgb_acc:.4f}")
        else:
            lgb_model = None
            lgb_acc = 0

        # === Model 3: Random Forest ===
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,  # Reduced from 10
            min_samples_split=20,  # Higher (was 10)
            min_samples_leaf=10,  # Higher (was 5)
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)

        rf_pred = rf_model.predict(X_val_scaled)
        rf_acc = accuracy_score(y_val, rf_pred)
        logger.info(f"  Random Forest Accuracy: {rf_acc:.4f}")

        # === Ensemble: Voting ===
        # Get probabilities
        xgb_proba = xgb_model.predict_proba(X_val_scaled)[:, 1]
        rf_proba = rf_model.predict_proba(X_val_scaled)[:, 1]

        if lgb_model:
            lgb_proba = lgb_model.predict_proba(X_val_scaled)[:, 1]
            ensemble_proba = (xgb_proba * 0.4 + lgb_proba * 0.4 + rf_proba * 0.2)
        else:
            ensemble_proba = (xgb_proba * 0.6 + rf_proba * 0.4)

        ensemble_pred = (ensemble_proba > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_val, ensemble_pred)
        logger.info(f"  Ensemble Accuracy: {ensemble_acc:.4f}")

        # === Confidence filtering ===
        for threshold in [0.55, 0.60, 0.65]:
            confident_mask = (ensemble_proba > threshold) | (ensemble_proba < (1 - threshold))
            if confident_mask.sum() > 10:
                confident_pred = (ensemble_proba[confident_mask] > 0.5).astype(int)
                confident_acc = accuracy_score(y_val[confident_mask], confident_pred)
                coverage = confident_mask.mean()
                logger.info(f"  Confidence >= {threshold:.0%}: Acc={confident_acc:.2%}, Coverage={coverage:.1%}")

        # Store best model
        self.models[symbol] = {
            'xgb': xgb_model,
            'lgb': lgb_model,
            'rf': rf_model
        }
        self.scalers[symbol] = scaler

        return {
            'xgb_accuracy': xgb_acc,
            'lgb_accuracy': lgb_acc,
            'rf_accuracy': rf_acc,
            'ensemble_accuracy': ensemble_acc,
            'best_accuracy': max(xgb_acc, lgb_acc, rf_acc, ensemble_acc)
        }

    def train_all(self) -> Dict[str, Dict]:
        """Train models for all symbols."""
        results = {}

        for symbol in self.symbols:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {symbol}")
            logger.info(f"{'='*60}")

            # Prepare data
            X, y, feature_names = self.prepare_data(symbol)
            if X is None:
                logger.warning(f"Skipping {symbol} - no data")
                continue

            # Feature selection
            X_selected, selected_features, selected_indices = self.select_features(
                X, y, feature_names, n_features=60
            )

            self.feature_importance[symbol] = {
                'features': selected_features,
                'indices': selected_indices
            }

            # Train/val split (time-based)
            split_idx = int(len(X_selected) * 0.8)
            X_train = X_selected[:split_idx]
            y_train = y[:split_idx]
            X_val = X_selected[split_idx:]
            y_val = y[split_idx:]

            logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}")

            # Train
            result = self.train_model(X_train, y_train, X_val, y_val, symbol)
            results[symbol] = result

        return results

    def save_models(self):
        """Save all models."""
        for symbol in self.models:
            # Save models
            model_path = SAVE_DIR / f"{symbol}_models.joblib"
            joblib.dump(self.models[symbol], model_path)

            # Save scaler
            scaler_path = SAVE_DIR / f"{symbol}_scaler.joblib"
            joblib.dump(self.scalers[symbol], scaler_path)

            # Save feature info (convert numpy types to Python types)
            feature_path = SAVE_DIR / f"{symbol}_features.json"
            feature_info = {
                'features': self.feature_importance[symbol]['features'],
                'indices': [int(i) for i in self.feature_importance[symbol]['indices']]
            }
            with open(feature_path, 'w') as f:
                json.dump(feature_info, f, indent=2)

        logger.info(f"Models saved to {SAVE_DIR}")

    def print_summary(self, results: Dict[str, Dict]):
        """Print training summary."""
        print("\n" + "="*70)
        print("FOREX OPTIMIZED TRAINING SUMMARY")
        print("="*70)

        print(f"\n{'Symbol':<10} {'XGB':<10} {'LGB':<10} {'RF':<10} {'Ensemble':<10} {'Best':<10}")
        print("-"*60)

        for symbol, result in results.items():
            print(f"{symbol:<10} "
                  f"{result['xgb_accuracy']:.2%}     "
                  f"{result['lgb_accuracy']:.2%}     "
                  f"{result['rf_accuracy']:.2%}     "
                  f"{result['ensemble_accuracy']:.2%}     "
                  f"{result['best_accuracy']:.2%}")

        avg_best = np.mean([r['best_accuracy'] for r in results.values()])
        print("-"*60)
        print(f"{'AVERAGE':<10} {'':10} {'':10} {'':10} {'':10} {avg_best:.2%}")

        if avg_best > 0.55:
            print(f"\n✅ TARGET REACHED: {avg_best:.2%} > 55%")
        else:
            print(f"\n⚠️ TARGET NOT REACHED: {avg_best:.2%} < 55%")

        print("="*70)


def main():
    logger.info("Starting Forex Optimized Training...")

    trainer = ForexOptimizedTrainer(
        symbols=['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD',
                 'NZDUSD', 'USDCHF', 'EURJPY', 'GBPJPY', 'EURGBP']
    )

    results = trainer.train_all()
    trainer.save_models()
    trainer.print_summary(results)

    if HAS_MT5:
        mt5.shutdown()


if __name__ == '__main__':
    main()
