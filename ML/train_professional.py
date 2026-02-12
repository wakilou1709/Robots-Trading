"""
ProTrendEA ML - Professional Training Script
Train ML models using institutional trading strategies

Based on strategies from top performing traders:
- ICT (Inner Circle Trader) - Smart Money Concepts
- Wyckoff Method - Supply/Demand, Market Structure
- Professional risk management with minimum 1:2 RR
- Session-based filtering (London/NY)
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

# Add ML directory to path
ml_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ml_dir)

from training.data_collector import DataCollector
from training.professional_labeling import ProfessionalLabeler
from features.feature_engine import FeatureEngine
from ensemble_model import EnsemblePredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ProfessionalTrainer:
    """
    Professional training pipeline using institutional strategies.
    """

    # Smart Money feature columns
    SMC_FEATURES = [
        'market_structure', 'ms_bullish', 'ms_bearish',
        'bullish_ob', 'bearish_ob', 'ob_strength',
        'bullish_ob_zone', 'bearish_ob_zone',
        'bullish_fvg', 'bearish_fvg', 'fvg_size',
        'liquidity_above', 'liquidity_below',
        'session_quality', 'trend_quality',
        'volatility_ratio', 'volatility_ok',
        'momentum_consistency', 'setup_quality'
    ]

    def __init__(self, config_path: str = None):
        self.ml_dir = ml_dir
        self.data_path = os.path.join(ml_dir, 'data')
        self.models_path = os.path.join(ml_dir, 'saved_models')

        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)

        self.collector = DataCollector()
        self.labeler = ProfessionalLabeler(
            min_rr_ratio=2.0,
            swing_lookback=20,
            fvg_threshold=0.5
        )
        self.feature_engine = FeatureEngine()

        config_path = config_path or os.path.join(ml_dir, 'config', 'model_config.yaml')
        self.ensemble = EnsemblePredictor(config_path if os.path.exists(config_path) else None)

    def load_and_prepare_data(self) -> dict:
        """Load existing data and apply professional labeling."""
        logger.info("Loading historical data...")

        data = {}
        if os.path.exists(self.data_path) and os.listdir(self.data_path):
            data = self.collector.load_data(self.data_path)

        if not data:
            logger.error("No data found. Please collect data first.")
            return {}

        total_rows = sum(len(df) for df in data.values())
        logger.info(f"Loaded {total_rows} total rows across {len(data)} symbols")

        # Apply professional labeling to each symbol
        enhanced_data = {}
        for symbol, df in data.items():
            logger.info(f"Processing {symbol} with Smart Money analysis...")

            # Ensure we have required columns
            if 'close' not in df.columns:
                df['close'] = df['price_close'] if 'price_close' in df.columns else df.iloc[:, 0]
            if 'high' not in df.columns:
                df['high'] = df['price_high'] if 'price_high' in df.columns else df['close']
            if 'low' not in df.columns:
                df['low'] = df['price_low'] if 'price_low' in df.columns else df['close']
            if 'open' not in df.columns:
                df['open'] = df['price_open'] if 'price_open' in df.columns else df['close']

            # Apply professional labeling
            df = self.labeler.create_professional_labels(df, forward_periods=10)
            enhanced_data[symbol] = df

            # Log label distribution
            buy_count = (df['label'] == 2).sum()
            sell_count = (df['label'] == 0).sum()
            hold_count = (df['label'] == 1).sum()
            logger.info(f"  {symbol}: BUY={buy_count}, SELL={sell_count}, HOLD={hold_count}")

        return enhanced_data

    def prepare_training_sequences(self, data: dict,
                                   sequence_length: int = 60,
                                   train_ratio: float = 0.7,
                                   val_ratio: float = 0.15):
        """Prepare sequences for training with SMC features."""
        logger.info("Preparing training sequences...")

        # Get base features + SMC features
        base_features = self.feature_engine.RAW_FEATURES
        all_features = base_features + [f for f in self.SMC_FEATURES if f not in base_features]

        all_sequences = []
        all_labels = []

        for symbol, df in data.items():
            logger.info(f"Creating sequences for {symbol}...")

            # Extract feature matrix
            feature_matrix = []
            labels = []

            for i in range(len(df)):
                row = df.iloc[i]

                # Get all features
                feature_vector = []
                for col in all_features:
                    if col in df.columns:
                        val = row[col]
                        # Handle NaN
                        if pd.isna(val):
                            val = 0.0
                        feature_vector.append(float(val))
                    else:
                        feature_vector.append(0.0)

                feature_matrix.append(feature_vector)
                labels.append(int(row['label']))

            # Create sequences
            for i in range(sequence_length, len(feature_matrix)):
                sequence = np.array(feature_matrix[i-sequence_length:i])
                all_sequences.append(sequence)
                all_labels.append(labels[i-1])

        X = np.array(all_sequences)
        y = np.array(all_labels)

        # Handle NaN values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        logger.info(f"Total samples: {len(X)}")
        logger.info(f"Feature count: {X.shape[2]}")
        logger.info(f"Label distribution: SELL={np.sum(y==0)}, HOLD={np.sum(y==1)}, BUY={np.sum(y==2)}")

        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]

        # Split
        n_train = int(len(X) * train_ratio)
        n_val = int(len(X) * val_ratio)

        X_train = X[:n_train]
        y_train = y[:n_train]
        X_val = X[n_train:n_train+n_val]
        y_val = y[n_train:n_train+n_val]
        X_test = X[n_train+n_val:]
        y_test = y[n_train+n_val:]

        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        return X_train, y_train, X_val, y_val, X_test, y_test

    def train_models(self, X_train, y_train, X_val, y_val):
        """Train all ensemble models."""
        logger.info("Training ensemble models...")

        metrics = self.ensemble.train_all(X_train, y_train, X_val, y_val)

        for model_name, model_metrics in metrics.items():
            logger.info(f"{model_name}: {model_metrics}")

        return metrics

    def evaluate_models(self, X_test, y_test):
        """Evaluate models on test data."""
        logger.info("Evaluating on test data...")

        results = {
            'total': 0,
            'correct': 0,
            'by_class': {0: {'total': 0, 'correct': 0},
                        1: {'total': 0, 'correct': 0},
                        2: {'total': 0, 'correct': 0}}
        }

        labels_map = ['SELL', 'HOLD', 'BUY']

        for i in range(min(500, len(X_test))):  # Evaluate on up to 500 samples
            features = X_test[i, -1, :]
            raw_features = dict(zip(self.feature_engine.RAW_FEATURES,
                                   features[:len(self.feature_engine.RAW_FEATURES)]))

            pred, conf, _ = self.ensemble.predict(raw_features, 'TEST')

            actual_idx = y_test[i]
            actual = labels_map[actual_idx]

            results['total'] += 1
            results['by_class'][actual_idx]['total'] += 1

            if pred == actual:
                results['correct'] += 1
                results['by_class'][actual_idx]['correct'] += 1

        # Calculate metrics
        accuracy = results['correct'] / results['total'] if results['total'] > 0 else 0
        logger.info(f"Overall Accuracy: {accuracy:.2%}")

        for cls_idx, cls_results in results['by_class'].items():
            if cls_results['total'] > 0:
                cls_acc = cls_results['correct'] / cls_results['total']
                logger.info(f"{labels_map[cls_idx]} Accuracy: {cls_acc:.2%} ({cls_results['correct']}/{cls_results['total']})")

        return results

    def save_models(self):
        """Save trained models."""
        logger.info(f"Saving models to {self.models_path}...")
        self.ensemble.save_models(self.models_path)
        logger.info("Models saved successfully!")


def main():
    """Main training function."""
    print("""
    ================================================================
    |     ProTrendEA - Professional AI Training                    |
    |                                                              |
    |  Training based on institutional trading strategies:         |
    |  - ICT Smart Money Concepts (Order Blocks, FVG, Liquidity)   |
    |  - Wyckoff Market Structure Analysis                         |
    |  - Professional Risk Management (1:2 minimum RR)             |
    |  - London/NY Session Filtering                               |
    ================================================================
    """)

    trainer = ProfessionalTrainer()

    # Step 1: Load and enhance data
    print("\n[1/5] Loading and enhancing data with Smart Money analysis...")
    data = trainer.load_and_prepare_data()

    if not data:
        print("\n[ERROR] No data available. Please ensure data files exist in ML/data/")
        return

    # Step 2: Prepare training sequences
    print("\n[2/5] Preparing training sequences with SMC features...")
    X_train, y_train, X_val, y_val, X_test, y_test = trainer.prepare_training_sequences(data)

    # Step 3: Train models
    print("\n[3/5] Training ensemble models...")
    print("    This may take 10-30 minutes depending on your hardware...")
    metrics = trainer.train_models(X_train, y_train, X_val, y_val)

    # Step 4: Evaluate
    print("\n[4/5] Evaluating model performance...")
    results = trainer.evaluate_models(X_test, y_test)

    # Step 5: Save
    print("\n[5/5] Saving trained models...")
    trainer.save_models()

    print("""
    ================================================================
    |                  Training Complete!                          |
    |                                                              |
    |  Models trained with professional strategies:                |
    |  - LSTM (30%): Temporal pattern recognition                  |
    |  - XGBoost (30%): Feature importance & classification        |
    |  - Transformer (25%): Attention-based patterns               |
    |  - Random Forest (15%): Robust non-linear modeling           |
    |                                                              |
    |  Next steps:                                                 |
    |  1. Start the ML server: python run_server.py                |
    |  2. Compile ProTrendEA.mq5 in MetaTrader 5                   |
    |  3. Attach to chart and enable ML integration                |
    ================================================================
    """)


if __name__ == '__main__':
    main()
