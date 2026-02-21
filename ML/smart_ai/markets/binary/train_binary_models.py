"""
Train Binary Options Models
============================
Trains ML models optimized for binary options direction prediction.

Key differences from Forex/Crypto:
1. ONLY direction matters (no position management)
2. Need HIGH accuracy (>56% for 80% payout breakeven)
3. Focus on short-term momentum
4. Different model architecture (precision over recall)

Models trained:
1. Direction Predictor (CALL/PUT) - PRIMARY
2. Confidence Scorer (0-100) - Filter low-confidence
3. Trade Quality (should trade or not)
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, precision_score
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import logging

# Add paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from smart_ai.markets.binary.features.binary_feature_engine import BinaryFeatureEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BinaryModelTrainer:
    """
    Trains ML models optimized for binary options.

    Focus: Direction prediction with high accuracy.
    Target: Win rate > 56% (breakeven for 80% payout)
    """

    def __init__(self, data_dir: str, output_dir: str, expiration_bars: int = 1):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.expiration_bars = expiration_bars
        os.makedirs(output_dir, exist_ok=True)

        self.feature_engine = BinaryFeatureEngine(expiration_bars=expiration_bars)
        self.scaler = StandardScaler()

        # Model parameters OPTIMIZED for direction accuracy
        # Higher precision is critical for profitability
        # NOTE: For 80% payout, breakeven = 55.56%. Must exceed this to be profitable.
        self.direction_params = {
            'n_estimators': 300,
            'max_depth': 3,  # Shallower = less overfitting (was 4)
            'learning_rate': 0.02,  # Slower learning for better generalization (was 0.03)
            'subsample': 0.6,  # More aggressive subsampling (was 0.7)
            'colsample_bytree': 0.6,  # More aggressive feature sampling (was 0.7)
            'min_child_weight': 10,  # Higher = less overfitting (was 5)
            'gamma': 0.3,  # Stronger regularization (was 0.1)
            'reg_alpha': 1.0,  # Stronger L1 regularization (was 0.1)
            'reg_lambda': 2.0,  # Stronger L2 regularization (was 1.0)
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'use_label_encoder': False
        }

        self.confidence_params = {
            'n_estimators': 150,
            'max_depth': 3,
            'learning_rate': 0.1,
            'objective': 'reg:squarederror'
        }

    def load_forex_data(self) -> Dict[str, pd.DataFrame]:
        """Load Forex data for binary options (same underlying assets)."""
        data = {}

        # Binary options typically use H1 data
        for file in os.listdir(self.data_dir):
            if file.endswith('_H1.parquet'):
                symbol = file.replace('_H1.parquet', '')
                filepath = os.path.join(self.data_dir, file)

                try:
                    df = pd.read_parquet(filepath)
                    if len(df) >= 500:  # Need more data for short-term
                        data[symbol] = df
                        logger.info(f"Loaded {symbol}: {len(df)} bars")
                except Exception as e:
                    logger.warning(f"Error loading {file}: {e}")

        return data

    def create_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary direction labels.

        For binary options:
        - 1 = CALL (price will go UP)
        - 0 = PUT (price will go DOWN)

        Label is based on price at expiration vs entry.
        """
        labels = pd.DataFrame(index=df.index)

        # Future price at expiration
        future_close = df['close'].shift(-self.expiration_bars)
        current_close = df['close']

        # Binary direction (1=UP, 0=DOWN)
        labels['direction'] = (future_close > current_close).astype(int)

        # Magnitude of move (for quality scoring)
        labels['move_magnitude'] = abs(future_close - current_close) / current_close

        # Confidence target (based on magnitude - bigger move = more confident)
        magnitude_percentile = labels['move_magnitude'].rolling(100).rank(pct=True)
        labels['confidence'] = (magnitude_percentile * 100).fillna(50)

        # Trade quality (should we trade?)
        # Only trade when move is significant enough
        min_move = df['close'].rolling(20).std() / df['close'] * 0.5
        labels['should_trade'] = (labels['move_magnitude'] > min_move).astype(int)

        # Remove last rows (no future data)
        labels = labels.iloc[:-self.expiration_bars]

        return labels.dropna()

    def prepare_training_data(self, data: Dict[str, pd.DataFrame]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Prepare features and labels from all symbols.
        """
        all_features = []
        all_labels = {'direction': [], 'confidence': [], 'should_trade': []}

        feature_names = None

        for symbol, df in data.items():
            logger.info(f"Processing {symbol}...")

            try:
                # Generate features
                features_df, names = self.feature_engine.generate_all_features(df, symbol)

                if feature_names is None:
                    feature_names = names
                else:
                    # Align features
                    for name in feature_names:
                        if name not in features_df.columns:
                            features_df[name] = 0
                    features_df = features_df[feature_names]

                # Create labels
                labels = self.create_labels(df)

                # Align indices
                common_idx = features_df.index.intersection(labels.index)
                features_df = features_df.loc[common_idx]
                labels = labels.loc[common_idx]

                if len(features_df) < 100:
                    logger.warning(f"Skipping {symbol}: not enough data")
                    continue

                all_features.append(features_df.values)
                all_labels['direction'].append(labels['direction'].values)
                all_labels['confidence'].append(labels['confidence'].values)
                all_labels['should_trade'].append(labels['should_trade'].values)

                logger.info(f"  {symbol}: {len(features_df)} samples")

            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")

        # Concatenate
        X = np.vstack(all_features)
        y = {
            'direction': np.concatenate(all_labels['direction']),
            'confidence': np.concatenate(all_labels['confidence']),
            'should_trade': np.concatenate(all_labels['should_trade'])
        }

        self.feature_names = feature_names
        return X, y

    def train_models(self, X: np.ndarray, y: Dict[str, np.ndarray]) -> Dict[str, any]:
        """
        Train binary options models with focus on accuracy.
        """
        # Time-based split (no random shuffle to avoid look-ahead bias)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_dir_train, y_dir_test = y['direction'][:split_idx], y['direction'][split_idx:]
        y_conf_train, y_conf_test = y['confidence'][:split_idx], y['confidence'][split_idx:]
        y_trade_train, y_trade_test = y['should_trade'][:split_idx], y['should_trade'][split_idx:]

        logger.info(f"Time-based split: train={len(X_train)}, test={len(X_test)}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        models = {}

        # 1. Direction Predictor (CRITICAL - must be accurate)
        logger.info("Training Direction Predictor...")

        # Train base model
        base_model = xgb.XGBClassifier(**self.direction_params)
        base_model.fit(X_train_scaled, y_dir_train)

        # Calibrate probabilities for better confidence estimates
        calibrated_model = CalibratedClassifierCV(base_model, cv=3, method='isotonic')
        calibrated_model.fit(X_train_scaled, y_dir_train)

        # Evaluate
        dir_pred = calibrated_model.predict(X_test_scaled)
        dir_proba = calibrated_model.predict_proba(X_test_scaled)

        dir_acc = accuracy_score(y_dir_test, dir_pred)
        dir_precision = precision_score(y_dir_test, dir_pred, average='weighted')

        logger.info(f"Direction Accuracy: {dir_acc:.2%}")
        logger.info(f"Direction Precision: {dir_precision:.2%}")

        models['direction'] = calibrated_model
        models['direction_base'] = base_model

        # 2. Evaluate with confidence threshold
        logger.info("\nEvaluating with confidence thresholds...")
        max_proba = dir_proba.max(axis=1)

        for threshold in [0.55, 0.60, 0.65, 0.70]:
            mask = max_proba >= threshold
            if mask.sum() > 0:
                filtered_acc = accuracy_score(y_dir_test[mask], dir_pred[mask])
                filtered_count = mask.sum()
                logger.info(f"  Confidence >= {threshold:.0%}: Accuracy={filtered_acc:.2%}, Trades={filtered_count} ({filtered_count/len(mask)*100:.1f}%)")

        # 3. Confidence Scorer
        logger.info("\nTraining Confidence Scorer...")
        confidence_model = xgb.XGBRegressor(**self.confidence_params)
        confidence_model.fit(X_train_scaled, y_conf_train)

        conf_pred = confidence_model.predict(X_test_scaled)
        conf_corr = np.corrcoef(y_conf_test, conf_pred)[0, 1]
        logger.info(f"Confidence Correlation: {conf_corr:.3f}")
        models['confidence'] = confidence_model

        # 4. Should Trade Classifier
        logger.info("\nTraining Trade Quality Classifier...")
        trade_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            objective='binary:logistic',
            use_label_encoder=False
        )
        trade_model.fit(X_train_scaled, y_trade_train)

        trade_pred = trade_model.predict(X_test_scaled)
        trade_acc = accuracy_score(y_trade_test, trade_pred)
        logger.info(f"Trade Quality Accuracy: {trade_acc:.2%}")
        models['should_trade'] = trade_model

        # Calculate expected profitability
        # For 80% payout: need >55.6% accuracy
        payout = 0.80
        breakeven = 1 / (1 + payout)
        expected_return = dir_acc * payout - (1 - dir_acc)

        logger.info(f"\n--- PROFITABILITY ANALYSIS ---")
        logger.info(f"Payout Rate: {payout*100:.0f}%")
        logger.info(f"Breakeven Win Rate: {breakeven*100:.1f}%")
        logger.info(f"Achieved Win Rate: {dir_acc*100:.1f}%")
        logger.info(f"Expected Return per Trade: {expected_return*100:+.2f}%")

        if dir_acc > breakeven:
            logger.info("STATUS: PROFITABLE")
        else:
            logger.critical(
                f"STATUS: UNPROFITABLE - Accuracy {dir_acc:.2%} < breakeven {breakeven:.2%}. "
                f"Expected loss of {expected_return*100:.2f}% per trade. "
                f"DO NOT USE THIS MODEL FOR LIVE TRADING."
            )

        # Store metrics
        self.metrics = {
            'direction_accuracy': float(dir_acc),
            'direction_precision': float(dir_precision),
            'confidence_correlation': float(conf_corr),
            'trade_quality_accuracy': float(trade_acc),
            'breakeven_winrate': float(breakeven),
            'expected_return_per_trade': float(expected_return),
            'is_profitable': bool(dir_acc > breakeven),
            'train_samples': int(len(X_train)),
            'test_samples': int(len(X_test)),
            'features_count': int(X.shape[1])
        }

        return models

    def save_models(self, models: Dict[str, any]):
        """Save trained models and metadata."""
        # Save models
        joblib.dump(models['direction'], os.path.join(self.output_dir, 'binary_direction.joblib'))
        joblib.dump(models['direction_base'], os.path.join(self.output_dir, 'binary_direction_base.joblib'))
        joblib.dump(models['confidence'], os.path.join(self.output_dir, 'binary_confidence.joblib'))
        joblib.dump(models['should_trade'], os.path.join(self.output_dir, 'binary_should_trade.joblib'))
        joblib.dump(self.scaler, os.path.join(self.output_dir, 'binary_scaler.joblib'))

        # Save feature names
        with open(os.path.join(self.output_dir, 'binary_feature_names.json'), 'w') as f:
            json.dump(self.feature_names, f, indent=2)

        # Save metrics
        self.metrics['timestamp'] = datetime.now().isoformat()
        self.metrics['expiration_bars'] = self.expiration_bars

        with open(os.path.join(self.output_dir, 'binary_model_metrics.json'), 'w') as f:
            json.dump(self.metrics, f, indent=2)

        logger.info(f"Models saved to {self.output_dir}")

    def train(self):
        """Run full training pipeline."""
        print("=" * 70)
        print("BINARY OPTIONS MODEL TRAINING")
        print(f"Expiration: {self.expiration_bars} bar(s)")
        print("=" * 70)

        # Load data
        logger.info("Loading data...")
        data = self.load_forex_data()
        logger.info(f"Loaded {len(data)} symbols")

        if not data:
            logger.error("No data found!")
            return

        # Prepare training data
        logger.info("Preparing training data...")
        X, y = self.prepare_training_data(data)
        logger.info(f"Total samples: {len(X)}, Features: {X.shape[1]}")

        # Check class balance
        unique, counts = np.unique(y['direction'], return_counts=True)
        logger.info(f"Direction distribution: {dict(zip(unique, counts))}")

        # Train models
        logger.info("Training models...")
        models = self.train_models(X, y)

        # Save
        self.save_models(models)

        # Print summary
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY")
        print("=" * 70)
        print(f"Features: {self.metrics['features_count']}")
        print(f"Train samples: {self.metrics['train_samples']}")
        print(f"Test samples: {self.metrics['test_samples']}")
        print(f"\nDirection Accuracy: {self.metrics['direction_accuracy']:.2%}")
        print(f"Breakeven Required: {self.metrics['breakeven_winrate']:.2%}")
        print(f"Expected Return/Trade: {self.metrics['expected_return_per_trade']*100:+.2f}%")
        print(f"\nProfitable: {'YES' if self.metrics['is_profitable'] else 'NO'}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    data_dir = os.path.join(base_dir, 'data', 'historical')
    output_dir = os.path.join(base_dir, 'saved_models', 'binary')

    # Train for H1 expiration (1 bar = 1 hour)
    trainer = BinaryModelTrainer(data_dir, output_dir, expiration_bars=1)
    trainer.train()
