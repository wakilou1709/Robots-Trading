"""
Smart Model Training Pipeline
Trains all components: Regime Classifier, Quality Scorer, No-Trade Detector
"""

import numpy as np
import pandas as pd
import os
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from sklearn.model_selection import train_test_split

from ..models import RegimeClassifier, QualityScorer, NoTradeDetector
from ..features import SmartFeatureEngine
from .create_labels import LabelGenerator, prepare_training_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SmartTrainer:
    """
    Training pipeline for Smart AI models.

    Trains:
    - RegimeClassifier (5-class GradientBoosting)
    - QualityScorer (XGBoost regression)
    - NoTradeDetector (RandomForest binary)
    """

    def __init__(self, data_path: Optional[str] = None,
                 save_path: Optional[str] = None):
        """
        Initialize trainer.

        Args:
            data_path: Path to training data directory
            save_path: Path to save trained models
        """
        self.data_path = data_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            '..', 'data'
        )
        self.save_path = save_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'saved_models'
        )

        # Initialize components
        self.feature_engine = SmartFeatureEngine()
        self.label_generator = LabelGenerator(lookforward_bars=10)

        # Models
        self.regime_classifier = RegimeClassifier()
        self.quality_scorer = QualityScorer()
        self.no_trade_detector = NoTradeDetector()

        # Training results
        self.results = {}

    def load_data(self, symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load training data from CSV files.

        Args:
            symbols: List of symbols to load (default: major pairs)

        Returns:
            Combined DataFrame
        """
        if symbols is None:
            symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD']

        all_data = []

        for symbol in symbols:
            # Try different file patterns
            patterns = [
                f'{symbol}_data.csv',
                f'{symbol}.csv',
                f'{symbol}_1h.csv',
                f'{symbol}_H1.csv'
            ]

            for pattern in patterns:
                file_path = os.path.join(self.data_path, pattern)
                if os.path.exists(file_path):
                    try:
                        df = pd.read_csv(file_path)
                        df['symbol'] = symbol
                        all_data.append(df)
                        logger.info(f"Loaded {len(df)} rows from {pattern}")
                        break
                    except Exception as e:
                        logger.warning(f"Error loading {pattern}: {e}")

        if not all_data:
            raise ValueError(f"No data found in {self.data_path}")

        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total data: {len(combined)} rows from {len(all_data)} symbols")

        return combined

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features from raw data.

        Args:
            df: DataFrame with OHLCV and indicator data

        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        features_list = []
        feature_names = self.feature_engine.get_feature_names()

        # Map column names (handle different naming conventions)
        column_mapping = {
            'open': ['open', 'Open', 'OPEN'],
            'high': ['high', 'High', 'HIGH'],
            'low': ['low', 'Low', 'LOW'],
            'close': ['close', 'Close', 'CLOSE'],
            'ema_fast': ['ema_fast', 'ema9', 'EMA_9', 'ema_21'],
            'ema_medium': ['ema_medium', 'ema21', 'EMA_21', 'ema_55'],
            'ema_slow': ['ema_slow', 'ema50', 'EMA_50', 'ema_200'],
            'adx_value': ['adx_value', 'adx', 'ADX'],
            'adx_plus_di': ['adx_plus_di', 'plus_di', 'DI_PLUS'],
            'adx_minus_di': ['adx_minus_di', 'minus_di', 'DI_MINUS'],
            'rsi_value': ['rsi_value', 'rsi', 'RSI'],
            'macd_main': ['macd_main', 'macd', 'MACD'],
            'macd_signal': ['macd_signal', 'signal', 'MACD_SIGNAL'],
            'macd_histogram': ['macd_histogram', 'macd_hist', 'MACD_HIST'],
            'bb_upper': ['bb_upper', 'upper_band', 'BB_UPPER'],
            'bb_middle': ['bb_middle', 'middle_band', 'BB_MIDDLE', 'sma20'],
            'bb_lower': ['bb_lower', 'lower_band', 'BB_LOWER'],
            'atr_value': ['atr_value', 'atr', 'ATR']
        }

        def find_column(df, candidates):
            for c in candidates:
                if c in df.columns:
                    return c
            return None

        for idx in range(len(df)):
            row = df.iloc[idx]

            # Build raw features dict
            raw_data = {}

            # Map each required feature
            for feature, candidates in column_mapping.items():
                col = find_column(df, candidates)
                if col:
                    raw_data[feature] = float(row[col]) if pd.notna(row[col]) else 0.0
                else:
                    raw_data[feature] = 0.0

            # Add price data
            raw_data['price_close'] = raw_data.get('close', row.get('close', 0))
            raw_data['price_high'] = raw_data.get('high', row.get('high', 0))
            raw_data['price_low'] = raw_data.get('low', row.get('low', 0))

            # Handle missing previous values
            if idx > 0:
                prev_row = df.iloc[idx-1]
                for feature in ['ema_fast', 'ema_medium', 'rsi_value', 'macd_histogram']:
                    prev_key = f"{feature}_prev" if 'prev' not in feature else feature
                    col = find_column(df, column_mapping.get(feature, [feature]))
                    if col:
                        raw_data[prev_key.replace('_value', '') + '_prev'] = float(prev_row[col]) if pd.notna(prev_row[col]) else raw_data.get(feature, 0)

            # Generate all features
            try:
                features = self.feature_engine.create_features(
                    raw_data=raw_data,
                    symbol=row.get('symbol', 'EURUSD')
                )
                features_list.append(features)
            except Exception as e:
                # Use zeros for problematic rows
                features_list.append(np.zeros(len(feature_names)))

        X = np.array(features_list)
        logger.info(f"Generated features: {X.shape}")

        return X, feature_names

    def train_all(self, df: pd.DataFrame = None,
                  test_size: float = 0.2,
                  random_state: int = 42) -> Dict:
        """
        Train all Smart AI models.

        Args:
            df: Training DataFrame (loads if None)
            test_size: Validation split ratio
            random_state: Random seed

        Returns:
            Training results dictionary
        """
        logger.info("=" * 60)
        logger.info("Starting Smart AI Model Training")
        logger.info("=" * 60)

        # Load data if not provided
        if df is None:
            df = self.load_data()

        # Prepare features
        X, feature_names = self.prepare_features(df)

        # Generate labels
        logger.info("\nGenerating labels...")
        y_regime = self.label_generator.generate_regime_labels(df)
        y_quality = self.label_generator.generate_quality_labels(df)
        y_no_trade = self.label_generator.generate_no_trade_labels(df)

        # Remove invalid samples
        valid_mask = ~np.any(np.isnan(X), axis=1)
        X = X[valid_mask]
        y_regime = y_regime[valid_mask]
        y_quality = y_quality[valid_mask]
        y_no_trade = y_no_trade[valid_mask]

        # Split data
        X_train, X_val, y_regime_train, y_regime_val = train_test_split(
            X, y_regime, test_size=test_size, random_state=random_state
        )
        _, _, y_quality_train, y_quality_val = train_test_split(
            X, y_quality, test_size=test_size, random_state=random_state
        )
        _, _, y_no_trade_train, y_no_trade_val = train_test_split(
            X, y_no_trade, test_size=test_size, random_state=random_state
        )

        logger.info(f"\nTraining set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")

        # Train Regime Classifier
        logger.info("\n" + "-" * 40)
        logger.info("Training Regime Classifier...")
        regime_results = self.regime_classifier.train(
            X_train, y_regime_train, feature_names
        )
        self.results['regime_classifier'] = regime_results

        # Validate
        if 'error' not in regime_results:
            val_accuracy = self._evaluate_classifier(
                self.regime_classifier, X_val, y_regime_val
            )
            self.results['regime_classifier']['val_accuracy'] = val_accuracy

        # Train Quality Scorer
        logger.info("\n" + "-" * 40)
        logger.info("Training Quality Scorer...")
        quality_results = self.quality_scorer.train(
            X_train, y_quality_train, feature_names
        )
        self.results['quality_scorer'] = quality_results

        # Validate
        if 'error' not in quality_results:
            val_mae = self._evaluate_regressor(
                self.quality_scorer, X_val, y_quality_val
            )
            self.results['quality_scorer']['val_mae'] = val_mae

        # Train No-Trade Detector
        logger.info("\n" + "-" * 40)
        logger.info("Training No-Trade Detector...")
        no_trade_results = self.no_trade_detector.train(
            X_train, y_no_trade_train, feature_names
        )
        self.results['no_trade_detector'] = no_trade_results

        # Validate
        if 'error' not in no_trade_results:
            val_metrics = self._evaluate_binary_classifier(
                self.no_trade_detector, X_val, y_no_trade_val
            )
            self.results['no_trade_detector'].update(val_metrics)

        # Save models
        self._save_models()

        # Print summary
        self._print_summary()

        return self.results

    def _evaluate_classifier(self, model, X_val, y_val) -> float:
        """Evaluate multi-class classifier."""
        from sklearn.metrics import accuracy_score

        if not model.is_trained:
            return 0.0

        predictions = []
        for i in range(len(X_val)):
            pred = model.predict(X_val[i:i+1])
            predictions.append(pred.regime.value)

        accuracy = accuracy_score(y_val, predictions)
        logger.info(f"Validation Accuracy: {accuracy:.2%}")

        return accuracy

    def _evaluate_regressor(self, model, X_val, y_val) -> float:
        """Evaluate regression model."""
        if not model.is_trained:
            return 100.0

        predictions = []
        for i in range(len(X_val)):
            score = model.score(X_val[i:i+1])
            predictions.append(score.total_score)

        mae = np.mean(np.abs(np.array(predictions) - y_val))
        logger.info(f"Validation MAE: {mae:.2f}")

        return mae

    def _evaluate_binary_classifier(self, model, X_val, y_val) -> Dict:
        """Evaluate binary classifier."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        if not model.is_trained:
            return {'val_accuracy': 0.0}

        predictions = []
        for i in range(len(X_val)):
            signal = model.detect(X_val[i:i+1])
            predictions.append(1 if signal.should_avoid else 0)

        predictions = np.array(predictions)

        metrics = {
            'val_accuracy': accuracy_score(y_val, predictions),
            'val_precision': precision_score(y_val, predictions, zero_division=0),
            'val_recall': recall_score(y_val, predictions, zero_division=0),
            'val_f1': f1_score(y_val, predictions, zero_division=0)
        }

        logger.info(f"Validation Accuracy: {metrics['val_accuracy']:.2%}")
        logger.info(f"Validation F1 Score: {metrics['val_f1']:.2%}")

        return metrics

    def _save_models(self):
        """Save all trained models."""
        os.makedirs(self.save_path, exist_ok=True)

        self.regime_classifier.save(os.path.join(self.save_path, 'regime'))
        self.quality_scorer.save(os.path.join(self.save_path, 'quality'))
        self.no_trade_detector.save(os.path.join(self.save_path, 'no_trade'))

        logger.info(f"\nModels saved to: {self.save_path}")

    def _print_summary(self):
        """Print training summary."""
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)

        for model_name, results in self.results.items():
            logger.info(f"\n{model_name}:")
            for key, value in results.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")
                elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], tuple):
                    logger.info(f"  {key}:")
                    for name, imp in value[:5]:
                        logger.info(f"    {name}: {imp:.4f}")
                else:
                    logger.info(f"  {key}: {value}")


def main():
    """Main training entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Train Smart AI Models')
    parser.add_argument('--data-path', help='Path to training data')
    parser.add_argument('--save-path', help='Path to save models')
    parser.add_argument('--symbols', nargs='+', help='Symbols to train on')

    args = parser.parse_args()

    trainer = SmartTrainer(
        data_path=args.data_path,
        save_path=args.save_path
    )

    if args.symbols:
        df = trainer.load_data(symbols=args.symbols)
    else:
        df = trainer.load_data()

    trainer.train_all(df)


if __name__ == '__main__':
    main()
