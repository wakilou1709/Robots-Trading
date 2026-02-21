"""
Train Crypto-Specific Models
=============================
Trains ML models using crypto-specific features:
- On-chain metrics
- Whale activity
- Crypto sentiment (Fear & Greed)
- Crypto news
- Technical analysis (adapted)

Models trained:
1. Direction Predictor (BUY/HOLD/SELL)
2. Regime Classifier (TREND/RANGE/VOLATILE)
3. Quality Scorer (0-100)
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import logging

# Add paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from smart_ai.markets.crypto.features.crypto_feature_engine import CryptoFeatureEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CryptoModelTrainer:
    """
    Trains ML models optimized for cryptocurrency trading.
    """

    def __init__(self, data_dir: str, output_dir: str):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.feature_engine = CryptoFeatureEngine()
        self.scaler = StandardScaler()

        # Model parameters optimized for crypto
        self.direction_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'objective': 'multi:softmax',
            'num_class': 3,  # BUY, HOLD, SELL
            'eval_metric': 'mlogloss',
            'use_label_encoder': False
        }

        self.regime_params = {
            'n_estimators': 150,
            'max_depth': 5,
            'learning_rate': 0.05,
            'objective': 'multi:softmax',
            'num_class': 4,  # TREND_UP, TREND_DOWN, RANGE, VOLATILE
            'use_label_encoder': False
        }

        self.quality_params = {
            'n_estimators': 100,
            'max_depth': 4,
            'learning_rate': 0.1,
            'objective': 'reg:squarederror'
        }

    def load_crypto_data(self) -> Dict[str, pd.DataFrame]:
        """Load all crypto data files."""
        data = {}

        # Find parquet files
        for file in os.listdir(self.data_dir):
            if file.endswith('_D1.parquet'):
                symbol = file.replace('_D1.parquet', '')
                filepath = os.path.join(self.data_dir, file)

                try:
                    df = pd.read_parquet(filepath)
                    if len(df) >= 200:  # Minimum bars needed
                        data[symbol] = df
                        logger.info(f"Loaded {symbol}: {len(df)} bars")
                except Exception as e:
                    logger.warning(f"Error loading {file}: {e}")

        return data

    def create_labels(self, df: pd.DataFrame, lookahead: int = 5) -> pd.DataFrame:
        """
        Create training labels for crypto.

        Labels:
        - direction: 0=SELL, 1=HOLD, 2=BUY
        - regime: 0=TREND_UP, 1=TREND_DOWN, 2=RANGE, 3=VOLATILE
        - quality: 0-100 score based on future return magnitude
        """
        labels = pd.DataFrame(index=df.index)

        # Future returns
        future_return = df['close'].shift(-lookahead) / df['close'] - 1

        # Direction labels (crypto has higher thresholds due to volatility)
        labels['direction'] = 1  # HOLD
        labels.loc[future_return > 0.02, 'direction'] = 2  # BUY (>2% move)
        labels.loc[future_return < -0.02, 'direction'] = 0  # SELL (<-2% move)

        # Regime labels
        volatility = df['close'].pct_change().rolling(20).std()
        trend_strength = abs(df['close'].rolling(20).apply(
            lambda x: (x.iloc[-1] - x.iloc[0]) / x.iloc[0] if len(x) > 0 else 0
        ))

        labels['regime'] = 2  # Default: RANGE
        labels.loc[(trend_strength > 0.1) & (future_return > 0), 'regime'] = 0  # TREND_UP
        labels.loc[(trend_strength > 0.1) & (future_return < 0), 'regime'] = 1  # TREND_DOWN
        labels.loc[volatility > volatility.rolling(50).mean() * 1.5, 'regime'] = 3  # VOLATILE

        # Quality score (based on absolute return magnitude and consistency)
        abs_return = abs(future_return)
        labels['quality'] = (abs_return / abs_return.rolling(50).max() * 100).clip(0, 100)

        # Remove rows with NaN
        labels = labels.dropna()

        return labels

    def prepare_training_data(self, data: Dict[str, pd.DataFrame]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Prepare features and labels from all symbols.
        """
        all_features = []
        all_labels = {'direction': [], 'regime': [], 'quality': []}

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

                if len(features_df) < 50:
                    logger.warning(f"Skipping {symbol}: not enough data")
                    continue

                all_features.append(features_df.values)
                all_labels['direction'].append(labels['direction'].values)
                all_labels['regime'].append(labels['regime'].values)
                all_labels['quality'].append(labels['quality'].values)

                logger.info(f"  {symbol}: {len(features_df)} samples")

            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")

        # Concatenate
        X = np.vstack(all_features)
        y = {
            'direction': np.concatenate(all_labels['direction']),
            'regime': np.concatenate(all_labels['regime']),
            'quality': np.concatenate(all_labels['quality'])
        }

        # Save feature names
        self.feature_names = feature_names

        return X, y

    def train_models(self, X: np.ndarray, y: Dict[str, np.ndarray]) -> Dict[str, any]:
        """
        Train all crypto models.
        """
        # Split data
        X_train, X_test, y_dir_train, y_dir_test = train_test_split(
            X, y['direction'], test_size=0.2, random_state=42
        )
        _, _, y_reg_train, y_reg_test = train_test_split(
            X, y['regime'], test_size=0.2, random_state=42
        )
        _, _, y_qual_train, y_qual_test = train_test_split(
            X, y['quality'], test_size=0.2, random_state=42
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        models = {}

        # 1. Direction Predictor
        logger.info("Training Direction Predictor...")
        direction_model = xgb.XGBClassifier(**self.direction_params)
        direction_model.fit(X_train_scaled, y_dir_train)

        dir_pred = direction_model.predict(X_test_scaled)
        dir_acc = accuracy_score(y_dir_test, dir_pred)
        logger.info(f"Direction Accuracy: {dir_acc:.2%}")
        models['direction'] = direction_model

        # 2. Regime Classifier
        logger.info("Training Regime Classifier...")
        regime_model = xgb.XGBClassifier(**self.regime_params)
        regime_model.fit(X_train_scaled, y_reg_train)

        reg_pred = regime_model.predict(X_test_scaled)
        reg_acc = accuracy_score(y_reg_test, reg_pred)
        logger.info(f"Regime Accuracy: {reg_acc:.2%}")
        models['regime'] = regime_model

        # 3. Quality Scorer
        logger.info("Training Quality Scorer...")
        quality_model = xgb.XGBRegressor(**self.quality_params)
        quality_model.fit(X_train_scaled, y_qual_train)

        qual_pred = quality_model.predict(X_test_scaled)
        qual_corr = np.corrcoef(y_qual_test, qual_pred)[0, 1]
        logger.info(f"Quality Correlation: {qual_corr:.3f}")
        models['quality'] = quality_model

        # Store metrics
        self.metrics = {
            'direction_accuracy': float(dir_acc),
            'regime_accuracy': float(reg_acc),
            'quality_correlation': float(qual_corr),
            'train_samples': int(len(X_train)),
            'test_samples': int(len(X_test)),
            'features_count': int(X.shape[1])
        }

        return models

    def save_models(self, models: Dict[str, any]):
        """Save trained models and metadata."""
        # Save models
        joblib.dump(models['direction'], os.path.join(self.output_dir, 'crypto_direction.joblib'))
        joblib.dump(models['regime'], os.path.join(self.output_dir, 'crypto_regime.joblib'))
        joblib.dump(models['quality'], os.path.join(self.output_dir, 'crypto_quality.joblib'))
        joblib.dump(self.scaler, os.path.join(self.output_dir, 'crypto_scaler.joblib'))

        # Save feature names
        with open(os.path.join(self.output_dir, 'crypto_feature_names.json'), 'w') as f:
            json.dump(self.feature_names, f, indent=2)

        # Save metrics
        self.metrics['timestamp'] = datetime.now().isoformat()
        self.metrics['feature_names'] = self.feature_names

        with open(os.path.join(self.output_dir, 'crypto_model_metrics.json'), 'w') as f:
            json.dump(self.metrics, f, indent=2)

        logger.info(f"Models saved to {self.output_dir}")

    def train(self):
        """Run full training pipeline."""
        print("=" * 70)
        print("CRYPTO MODEL TRAINING")
        print("=" * 70)

        # Load data
        logger.info("Loading crypto data...")
        data = self.load_crypto_data()
        logger.info(f"Loaded {len(data)} symbols")

        if not data:
            logger.error("No data found!")
            return

        # Prepare training data
        logger.info("Preparing training data...")
        X, y = self.prepare_training_data(data)
        logger.info(f"Total samples: {len(X)}, Features: {X.shape[1]}")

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
        print(f"Regime Accuracy: {self.metrics['regime_accuracy']:.2%}")
        print(f"Quality Correlation: {self.metrics['quality_correlation']:.3f}")


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    data_dir = os.path.join(base_dir, 'data', 'crypto')
    output_dir = os.path.join(base_dir, 'saved_models', 'crypto')

    trainer = CryptoModelTrainer(data_dir, output_dir)
    trainer.train()
