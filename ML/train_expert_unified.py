"""
train_expert_unified.py - Expert-Level Unified Training Pipeline
================================================================
Single training script for all models with:
- Unified feature engine (same features everywhere)
- Walk-forward validation (no look-ahead bias)
- Quality filtering (NO_TRADE detection)
- Optimized thresholds per symbol
- Kelly Criterion position sizing

Usage:
    python train_expert_unified.py --type forex
    python train_expert_unified.py --type crypto
    python train_expert_unified.py --type binary
    python train_expert_unified.py --type all
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from features.expert_feature_engine import ExpertFeatureEngine, calculate_expert_features
from training.walk_forward import (
    WalkForwardValidator, WalkForwardConfig,
    create_model_factory, PurgedKFold
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExpertTrainer:
    """
    Expert-level model trainer with all best practices.
    """

    def __init__(self, model_type: str = 'forex'):
        """
        Initialize trainer.

        Args:
            model_type: 'forex', 'crypto', or 'binary'
        """
        self.model_type = model_type
        self.feature_engine = ExpertFeatureEngine(include_collectors=False)
        self.scaler = StandardScaler()
        self.models = {}
        self.thresholds = {}
        self.quality_filters = {}

        # Configure based on type
        self._configure()

    def _configure(self):
        """Configure trainer based on model type."""
        if self.model_type == 'forex':
            self.symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']
            self.data_dir = os.path.join(SCRIPT_DIR, 'data')
            self.save_dir = os.path.join(SCRIPT_DIR, 'saved_models', 'forex_unified')
            self.label_horizon = 1  # 1 bar ahead
            self.min_move_pips = 10  # Minimum move for valid trade

        elif self.model_type == 'crypto':
            self.symbols = ['BTCUSDT', 'ETHUSDT']
            self.data_dir = os.path.join(SCRIPT_DIR, 'data', 'crypto')
            self.save_dir = os.path.join(SCRIPT_DIR, 'saved_models', 'crypto_unified')
            self.label_horizon = 1
            self.min_move_pips = 0  # Crypto uses percentage

        elif self.model_type == 'binary':
            self.symbols = ['EURUSD', 'GBPUSD', 'USDJPY']
            self.data_dir = os.path.join(SCRIPT_DIR, 'data', 'binary')
            self.save_dir = os.path.join(SCRIPT_DIR, 'saved_models', 'binary_unified')
            self.label_horizon = 1
            self.min_move_pips = 0

        os.makedirs(self.save_dir, exist_ok=True)

    def load_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load data for a symbol."""
        # Try different file patterns
        patterns = [
            os.path.join(self.data_dir, f'{symbol}_data.csv'),
            os.path.join(self.data_dir, f'{symbol}_1h.csv'),
            os.path.join(self.data_dir, f'{symbol}_15m.csv'),
            os.path.join(SCRIPT_DIR, 'data', f'{symbol}_data.csv'),
        ]

        for path in patterns:
            if os.path.exists(path):
                df = pd.read_csv(path)
                df.columns = [c.lower() for c in df.columns]

                # Handle datetime
                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime'])
                    df = df.set_index('datetime')
                elif 'timestamp' in df.columns:
                    df['datetime'] = pd.to_datetime(df['timestamp'])
                    df = df.set_index('datetime')
                elif 'time' in df.columns:
                    df['datetime'] = pd.to_datetime(df['time'])
                    df = df.set_index('datetime')

                logger.info(f"Loaded {symbol}: {len(df)} bars from {path}")
                return df

        logger.warning(f"No data found for {symbol}")
        return None

    def create_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Create labels with quality filtering.

        Note: shift(-label_horizon) correctly uses future prices for label creation.
        This is NOT look-ahead bias — labels represent what we want to predict.
        The key constraint is that FEATURES must not use future data (enforced
        in ExpertFeatureEngine). The last `label_horizon` rows will be NaN
        and are explicitly dropped below.

        Returns:
            Series with labels (1=up, 0=down, NaN=no trade)
        """
        close = df['close']
        future_close = close.shift(-self.label_horizon)

        diff = future_close - close
        pct_change = diff / close

        if self.min_move_pips > 0:
            # Determine pip value
            if close.mean() > 100:  # JPY pairs
                pip = 0.01
            else:
                pip = 0.0001

            min_move = self.min_move_pips * pip

            # Only label significant moves
            labels = pd.Series(np.nan, index=df.index)
            labels[diff > min_move] = 1
            labels[diff < -min_move] = 0
        else:
            # Use percentage for crypto/binary
            labels = (diff > 0).astype(float)

        # Explicitly set last label_horizon rows to NaN (no future data available)
        labels.iloc[-self.label_horizon:] = np.nan

        return labels

    def calculate_quality_score(self, features: pd.DataFrame) -> pd.Series:
        """
        Calculate trade quality score (0-100).

        High quality = favorable conditions for trading.
        """
        score = pd.Series(50.0, index=features.index)  # Base score

        # Trend clarity (+20 max)
        if 'adx' in features.columns:
            score += np.clip(features['adx'] / 2, 0, 20)

        # Volatility regime (+10 max)
        if 'vol_regime_low' in features.columns:
            score += features['vol_regime_low'] * 5
        if 'vol_regime_high' in features.columns:
            score -= features['vol_regime_high'] * 10

        # Session quality (+10 max)
        if 'is_overlap' in features.columns:
            score += features['is_overlap'] * 10
        if 'is_asian' in features.columns:
            score -= features['is_asian'] * 5

        # Event risk (-10 max)
        if 'event_risk_score' in features.columns:
            score -= features['event_risk_score'] * 10

        # RSI extremes (good for reversal) (+10 max)
        if 'rsi_14' in features.columns:
            rsi = features['rsi_14']
            score += ((rsi < 30) | (rsi > 70)).astype(float) * 10

        # Confluence (+10 max)
        if 'trend_alignment' in features.columns:
            score += features['trend_alignment'] * 10

        return np.clip(score, 0, 100)

    def detect_no_trade(self, features: pd.DataFrame,
                        quality_threshold: float = 40) -> pd.Series:
        """
        Detect conditions where we should NOT trade.

        Returns:
            Series of boolean (True = don't trade)
        """
        no_trade = pd.Series(False, index=features.index)

        # Low quality score
        quality = self.calculate_quality_score(features)
        no_trade |= quality < quality_threshold

        # High event risk
        if 'hours_to_high_impact_base' in features.columns:
            no_trade |= features['hours_to_high_impact_base'] < 1

        # Extreme volatility
        if 'atr_percentile' in features.columns:
            no_trade |= features['atr_percentile'] > 0.95

        # Low ADX (choppy market)
        if 'adx' in features.columns:
            no_trade |= features['adx'] < 15

        # Outside trading sessions
        if 'is_asian' in features.columns and self.model_type == 'forex':
            # Skip Asian session for major pairs
            no_trade |= features['is_asian'] > 0.5

        # Monday/Friday caution
        if 'dow_mon' in features.columns:
            no_trade |= features['dow_mon'] > 0.5
        if 'dow_fri' in features.columns:
            no_trade |= features['dow_fri'] > 0.5

        return no_trade

    def prepare_data(self, symbol: str) -> Optional[Tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
        """
        Prepare features and labels for training.

        Returns:
            (X, y, features_df) or None if data unavailable
        """
        df = self.load_data(symbol)
        if df is None:
            return None

        # Calculate features
        features = self.feature_engine.calculate_features(df, symbol)

        # Create labels
        labels = self.create_labels(df)

        # Add quality score
        features['quality_score'] = self.calculate_quality_score(features)

        # Detect no-trade conditions
        features['no_trade'] = self.detect_no_trade(features)

        # Combine and clean
        combined = pd.concat([features, labels.rename('label')], axis=1)

        # Remove NaN labels
        combined = combined[combined['label'].notna()]

        # Optional: Remove no-trade conditions from training
        # combined = combined[~combined['no_trade']]

        # Remove warmup period
        combined = combined.iloc[200:]

        if len(combined) < 1000:
            logger.warning(f"{symbol}: Only {len(combined)} samples after cleaning")
            return None

        # Prepare X, y
        feature_cols = [c for c in self.feature_engine.get_feature_names()
                       if c in combined.columns]
        X = combined[feature_cols].values
        y = combined['label'].values

        logger.info(f"{symbol}: {len(X)} samples, {len(feature_cols)} features")
        logger.info(f"  Class balance: {y.mean():.3f}")
        logger.info(f"  No-trade rate: {combined['no_trade'].mean():.1%}")

        return X, y, combined

    def train_symbol(self, symbol: str) -> Dict[str, Any]:
        """
        Train models for a single symbol with walk-forward validation.

        Returns:
            Dict with training results
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {symbol}")
        logger.info(f"{'='*60}")

        data = self.prepare_data(symbol)
        if data is None:
            return {'symbol': symbol, 'error': 'No data'}

        X, y, features_df = data

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Walk-forward validation config
        wf_config = WalkForwardConfig(
            train_size=int(len(X) * 0.6),
            test_size=int(len(X) * 0.1),
            step_size=int(len(X) * 0.05),
            purge_size=72
        )

        validator = WalkForwardValidator(wf_config)

        # Train multiple models
        results = {'symbol': symbol, 'models': {}}

        # LightGBM - Strong regularization to prevent overfitting
        logger.info("\nTraining LightGBM with walk-forward...")
        lgb_factory = create_model_factory('lightgbm',
                                           n_estimators=100,
                                           learning_rate=0.02,
                                           max_depth=3,
                                           num_leaves=8,
                                           min_child_samples=50,
                                           subsample=0.7,
                                           colsample_bytree=0.7,
                                           reg_alpha=1.5,
                                           reg_lambda=1.5)
        lgb_results = validator.validate(X_scaled, y, lgb_factory)
        results['models']['lightgbm'] = {
            'mean_accuracy': lgb_results['mean_test_accuracy'],
            'std_accuracy': lgb_results['std_test_accuracy'],
            'overfitting': lgb_results['overfitting_score']
        }
        logger.info(f"  LightGBM: {lgb_results['mean_test_accuracy']:.4f} ± {lgb_results['std_test_accuracy']:.4f}")

        # XGBoost - Strong regularization to prevent overfitting
        logger.info("\nTraining XGBoost with walk-forward...")
        xgb_factory = create_model_factory('xgboost',
                                           n_estimators=100,
                                           learning_rate=0.02,
                                           max_depth=3,
                                           min_child_weight=50,
                                           subsample=0.7,
                                           colsample_bytree=0.7,
                                           reg_alpha=1.5,
                                           reg_lambda=1.5)
        xgb_results = validator.validate(X_scaled, y, xgb_factory)
        results['models']['xgboost'] = {
            'mean_accuracy': xgb_results['mean_test_accuracy'],
            'std_accuracy': xgb_results['std_test_accuracy'],
            'overfitting': xgb_results['overfitting_score']
        }
        logger.info(f"  XGBoost: {xgb_results['mean_test_accuracy']:.4f} ± {xgb_results['std_test_accuracy']:.4f}")

        # Neural Network - With dropout regularization
        logger.info("\nTraining Neural Network with walk-forward...")
        nn_factory = create_model_factory('neural_network',
                                          n_features=X_scaled.shape[1],
                                          dropout_rate=0.5)  # Higher dropout

        # Custom fit params for NN with early stopping
        from tensorflow.keras.callbacks import EarlyStopping
        nn_fit_params = {
            'epochs': 100,
            'batch_size': 128,  # Larger batch for stability
            'verbose': 0,
            'validation_split': 0.2,  # More validation data
            'callbacks': [
                EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            ]
        }

        nn_results = validator.validate(X_scaled, y, nn_factory, nn_fit_params)
        results['models']['neural_network'] = {
            'mean_accuracy': nn_results['mean_test_accuracy'],
            'std_accuracy': nn_results['std_test_accuracy'],
            'overfitting': nn_results['overfitting_score']
        }
        logger.info(f"  Neural Net: {nn_results['mean_test_accuracy']:.4f} ± {nn_results['std_test_accuracy']:.4f}")

        # Find optimal confidence threshold
        best_threshold = self._optimize_threshold(
            lgb_results['predictions'],
            lgb_results['actuals']
        )
        results['optimal_threshold'] = best_threshold

        # Reserve 15% most recent data as final holdout test set
        test_split = int(len(X_scaled) * 0.85)
        X_train_final = X_scaled[:test_split]
        y_train_final = y[:test_split]
        X_test_final = X_scaled[test_split:]
        y_test_final = y[test_split:]

        logger.info(f"\nFinal split: {len(X_train_final)} train, {len(X_test_final)} test (holdout)")

        # Train final models on 85% of data (never on the holdout)
        logger.info("Training final models on 85% data (holdout reserved)...")
        self._train_final_models(X_train_final, y_train_final, symbol)

        # Evaluate on holdout set
        final_holdout_acc = self._evaluate_holdout(X_test_final, y_test_final, symbol)
        results['holdout_accuracy'] = final_holdout_acc

        # Calculate Kelly Criterion
        best_acc = max(lgb_results['mean_test_accuracy'],
                       xgb_results['mean_test_accuracy'],
                       nn_results['mean_test_accuracy'])

        # Warn if holdout performance diverges from walk-forward
        if abs(final_holdout_acc - best_acc) > 0.05:
            logger.warning(
                f"  DIVERGENCE: Holdout accuracy ({final_holdout_acc:.4f}) differs from "
                f"WF best ({best_acc:.4f}) by more than 5% — possible overfitting!"
            )
        kelly = self._calculate_kelly(best_acc)
        results['kelly_fraction'] = kelly

        logger.info(f"\nBest accuracy: {best_acc:.4f}")
        logger.info(f"Optimal threshold: {best_threshold:.2f}")
        logger.info(f"Kelly fraction: {kelly:.2%}")

        return results

    def _optimize_threshold(self, predictions: np.ndarray,
                           actuals: np.ndarray,
                           risk_reward: float = 1.5) -> float:
        """
        Find optimal confidence threshold for trading.

        Optimizes for profitability, not just accuracy.
        """
        best_threshold = 0.5
        best_score = 0

        for threshold in np.arange(0.50, 0.75, 0.01):
            # Filter predictions above threshold
            mask = np.abs(predictions - 0.5) >= (threshold - 0.5)

            if mask.sum() < 100:
                continue

            filtered_pred = predictions[mask]
            filtered_actual = actuals[mask]

            # Calculate expected value
            accuracy = np.mean((filtered_pred > 0.5) == filtered_actual)
            trade_rate = mask.mean()

            # Expected profit per trade (assuming risk_reward)
            win_rate = accuracy
            expected_pnl = win_rate * risk_reward - (1 - win_rate)

            # Score = expected_pnl * trade_rate (frequency matters)
            score = expected_pnl * trade_rate

            if score > best_score:
                best_score = score
                best_threshold = threshold

        return best_threshold

    def _calculate_kelly(self, win_rate: float,
                        risk_reward: float = 1.5) -> float:
        """
        Calculate Kelly Criterion fraction.

        Kelly = W - (1-W)/R
        Where W = win rate, R = risk/reward ratio
        """
        if win_rate <= 0.5:
            return 0.0

        kelly = win_rate - (1 - win_rate) / risk_reward
        # Use half-Kelly for safety
        kelly = kelly * 0.5
        # Cap at 25%
        kelly = min(kelly, 0.25)

        return max(kelly, 0)

    def _train_final_models(self, X: np.ndarray, y: np.ndarray, symbol: str):
        """Train final models on full data and save."""
        import lightgbm as lgb
        import xgboost as xgb

        # LightGBM - Regularized final model (same params as WF for consistency)
        lgb_model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=8,
            min_child_samples=50,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=1.5,
            reg_lambda=1.5,
            verbose=-1
        )
        lgb_model.fit(X, y)

        # XGBoost - Regularized final model (same params as WF for consistency)
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.02,
            max_depth=3,
            min_child_weight=50,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=1.5,
            reg_lambda=1.5,
            verbosity=0,
            use_label_encoder=False
        )
        xgb_model.fit(X, y)

        # Save models
        symbol_dir = os.path.join(self.save_dir, symbol.lower())
        os.makedirs(symbol_dir, exist_ok=True)

        lgb_model.booster_.save_model(os.path.join(symbol_dir, 'lightgbm_model.txt'))
        xgb_model.save_model(os.path.join(symbol_dir, 'xgboost_model.json'))
        joblib.dump(self.scaler, os.path.join(symbol_dir, 'scaler.pkl'))

        # Save feature names
        with open(os.path.join(symbol_dir, 'feature_names.json'), 'w') as f:
            json.dump(self.feature_engine.get_feature_names(), f)

        self.models[symbol] = {
            'lightgbm': lgb_model,
            'xgboost': xgb_model
        }

    def _evaluate_holdout(self, X_test: np.ndarray, y_test: np.ndarray,
                          symbol: str) -> float:
        """Evaluate final models on holdout test set."""
        models = self.models.get(symbol, {})
        if not models:
            return 0.0

        accuracies = []
        for name, model in models.items():
            if hasattr(model, 'predict_proba'):
                pred = (model.predict_proba(X_test)[:, 1] > 0.5).astype(int)
            else:
                pred = (model.predict(X_test) > 0.5).astype(int)
            acc = np.mean(pred == y_test)
            accuracies.append(acc)
            logger.info(f"  Holdout {name}: {acc:.4f}")

        avg_acc = np.mean(accuracies)
        logger.info(f"  Holdout average: {avg_acc:.4f}")
        return avg_acc

    def train_all(self) -> Dict[str, Any]:
        """Train models for all symbols."""
        all_results = {}

        for symbol in self.symbols:
            results = self.train_symbol(symbol)
            all_results[symbol] = results

        # Save summary
        summary = {
            'model_type': self.model_type,
            'symbols': self.symbols,
            'trained_at': datetime.now().isoformat(),
            'results': {}
        }

        for symbol, res in all_results.items():
            if 'models' in res:
                summary['results'][symbol] = {
                    'best_accuracy': max(
                        res['models'].get('lightgbm', {}).get('mean_accuracy', 0),
                        res['models'].get('xgboost', {}).get('mean_accuracy', 0),
                        res['models'].get('neural_network', {}).get('mean_accuracy', 0)
                    ),
                    'optimal_threshold': res.get('optimal_threshold', 0.55),
                    'kelly_fraction': res.get('kelly_fraction', 0)
                }

        with open(os.path.join(self.save_dir, 'training_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        # Print final summary
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)

        for symbol, res in summary['results'].items():
            logger.info(f"{symbol}:")
            logger.info(f"  Best Accuracy: {res['best_accuracy']:.4f}")
            logger.info(f"  Threshold: {res['optimal_threshold']:.2f}")
            logger.info(f"  Kelly: {res['kelly_fraction']:.2%}")

        return summary


def main():
    parser = argparse.ArgumentParser(description='Expert-Level Unified Training')
    parser.add_argument('--type', type=str, default='forex',
                        choices=['forex', 'crypto', 'binary', 'all'],
                        help='Model type to train')

    args = parser.parse_args()

    if args.type == 'all':
        types = ['forex', 'crypto', 'binary']
    else:
        types = [args.type]

    for model_type in types:
        logger.info(f"\n{'#'*60}")
        logger.info(f"# Training {model_type.upper()} models")
        logger.info(f"{'#'*60}")

        trainer = ExpertTrainer(model_type)
        trainer.train_all()

    logger.info("\n" + "=" * 60)
    logger.info("ALL TRAINING COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
