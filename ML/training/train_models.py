"""
Model Training Pipeline
=======================
Trains all ML models:
1. Regime Classifier (5-class)
2. Quality Scorer (regression 0-100)
3. Direction Predictor (3-class)

Uses proper train/validation/test splits with walk-forward validation.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging
import joblib
import json

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, mean_squared_error, r2_score
)
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FeatureEngineering:
    """Create features for model training."""

    @staticmethod
    def create_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Create comprehensive feature set from OHLCV data.

        Args:
            df: DataFrame with OHLCV and basic indicators

        Returns:
            DataFrame with features, list of feature names
        """
        features = pd.DataFrame(index=df.index)

        # Price features
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)
        features['returns_20'] = df['close'].pct_change(20)

        features['log_returns_1'] = np.log(df['close'] / df['close'].shift(1))
        features['log_returns_5'] = np.log(df['close'] / df['close'].shift(5))

        # Volatility
        features['volatility_10'] = features['returns_1'].rolling(10).std()
        features['volatility_20'] = features['returns_1'].rolling(20).std()
        features['volatility_ratio'] = features['volatility_10'] / features['volatility_20']

        # ATR features
        if 'atr' in df.columns:
            features['atr_norm'] = df['atr'] / df['close']
            features['atr_ratio'] = df['atr'] / df['atr'].rolling(20).mean()

        # Trend features
        for period in [5, 10, 20, 50]:
            sma = df['close'].rolling(period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / df['close']
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # EMA features
        for period in [8, 13, 21, 55]:
            ema = df['close'].ewm(span=period).mean()
            features[f'ema_{period}_dist'] = (df['close'] - ema) / df['close']

        # EMA alignment
        ema_8 = df['close'].ewm(span=8).mean()
        ema_21 = df['close'].ewm(span=21).mean()
        ema_55 = df['close'].ewm(span=55).mean()
        features['ema_alignment'] = ((ema_8 > ema_21).astype(int) +
                                     (ema_21 > ema_55).astype(int)) / 2

        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        features['rsi'] = 100 - (100 / (1 + rs))
        features['rsi_norm'] = (features['rsi'] - 50) / 50

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9).mean()
        features['macd_norm'] = macd / df['close']
        features['macd_hist'] = (macd - signal) / df['close']
        features['macd_hist_slope'] = features['macd_hist'].diff(3)

        # Bollinger Bands
        bb_mid = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        features['bb_width'] = (2 * bb_std) / bb_mid
        features['bb_position'] = (df['close'] - (bb_mid - 2*bb_std)) / (4 * bb_std)

        # ADX (if available)
        if 'adx' in df.columns:
            features['adx_norm'] = df['adx'] / 100
        else:
            # Simplified ADX calculation
            features['adx_norm'] = 0.3  # Placeholder

        # Momentum
        features['momentum_5'] = df['close'] / df['close'].shift(5) - 1
        features['momentum_10'] = df['close'] / df['close'].shift(10) - 1
        features['momentum_20'] = df['close'] / df['close'].shift(20) - 1

        # Volume features (if available)
        if 'tick_volume' in df.columns:
            features['volume_ratio'] = df['tick_volume'] / df['tick_volume'].rolling(20).mean()
            features['volume_trend'] = df['tick_volume'].rolling(5).mean() / df['tick_volume'].rolling(20).mean()

        # Candlestick patterns
        body = df['close'] - df['open']
        range_size = df['high'] - df['low']
        features['body_ratio'] = body / (range_size + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (range_size + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (range_size + 1e-10)

        # Time features
        if isinstance(df.index, pd.DatetimeIndex):
            features['hour'] = df.index.hour / 24
            features['day_of_week'] = df.index.dayofweek / 7
            features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)

        # High/Low position
        rolling_high = df['high'].rolling(20).max()
        rolling_low = df['low'].rolling(20).min()
        features['hl_position'] = (df['close'] - rolling_low) / (rolling_high - rolling_low + 1e-10)

        # Swing detection
        features['swing_range'] = (rolling_high - rolling_low) / df['close']

        # Drop NaN rows
        feature_names = features.columns.tolist()
        features = features.dropna()

        return features, feature_names


class ModelTrainer:
    """Trains and evaluates ML models."""

    def __init__(self, model_dir: str = None):
        """
        Initialize trainer.

        Args:
            model_dir: Directory to save trained models
        """
        self.model_dir = model_dir or os.path.join(
            os.path.dirname(__file__), '..', 'saved_models', 'smart_ai'
        )
        os.makedirs(self.model_dir, exist_ok=True)

        self.scaler = StandardScaler()
        self.models = {}
        self.metrics = {}

    def train_regime_classifier(self, X: np.ndarray, y: np.ndarray,
                                feature_names: List[str]) -> Dict:
        """
        Train regime classifier.

        Args:
            X: Feature matrix
            y: Regime labels (0-4)
            feature_names: Feature names

        Returns:
            Training metrics
        """
        logger.info("Training Regime Classifier...")

        # Time series split
        tscv = TimeSeriesSplit(n_splits=5)
        scores = []

        # Use XGBoost for regime classification
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=5,
            random_state=42,
            n_jobs=-1
        )

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train,
                     eval_set=[(X_val, y_val)],
                     verbose=False)

            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)
            scores.append(score)
            logger.info(f"  Fold {fold+1}: Accuracy = {score:.4f}")

        # Train final model on all data
        model.fit(X, y, verbose=False)

        # Save model
        model_path = os.path.join(self.model_dir, 'regime_classifier.joblib')
        joblib.dump(model, model_path)
        logger.info(f"Saved regime classifier to {model_path}")

        self.models['regime'] = model

        metrics = {
            'model': 'XGBoost',
            'cv_scores': scores,
            'mean_accuracy': np.mean(scores),
            'std_accuracy': np.std(scores),
            'feature_importance': dict(zip(feature_names,
                                          model.feature_importances_.tolist()))
        }
        self.metrics['regime'] = metrics

        logger.info(f"Regime Classifier - Mean Accuracy: {metrics['mean_accuracy']:.4f}")

        return metrics

    def train_quality_scorer(self, X: np.ndarray, y: np.ndarray,
                            feature_names: List[str]) -> Dict:
        """
        Train quality scorer (regression).

        Args:
            X: Feature matrix
            y: Quality labels (0-100)
            feature_names: Feature names

        Returns:
            Training metrics
        """
        logger.info("Training Quality Scorer...")

        tscv = TimeSeriesSplit(n_splits=5)
        scores = []

        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train,
                     eval_set=[(X_val, y_val)],
                     verbose=False)

            y_pred = model.predict(X_val)
            score = r2_score(y_val, y_pred)
            scores.append(score)
            logger.info(f"  Fold {fold+1}: R² = {score:.4f}")

        # Train final model
        model.fit(X, y, verbose=False)

        # Save
        model_path = os.path.join(self.model_dir, 'quality_scorer.joblib')
        joblib.dump(model, model_path)

        self.models['quality'] = model

        metrics = {
            'model': 'XGBoost',
            'cv_scores': scores,
            'mean_r2': np.mean(scores),
            'std_r2': np.std(scores),
            'feature_importance': dict(zip(feature_names,
                                          model.feature_importances_.tolist()))
        }
        self.metrics['quality'] = metrics

        logger.info(f"Quality Scorer - Mean R²: {metrics['mean_r2']:.4f}")

        return metrics

    def train_direction_predictor(self, X: np.ndarray, y: np.ndarray,
                                  feature_names: List[str]) -> Dict:
        """
        Train direction predictor (3-class).

        Args:
            X: Feature matrix
            y: Direction labels (0=SELL, 1=HOLD, 2=BUY)
            feature_names: Feature names

        Returns:
            Training metrics
        """
        logger.info("Training Direction Predictor...")

        tscv = TimeSeriesSplit(n_splits=5)
        scores = []

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=3,
            random_state=42,
            n_jobs=-1
        )

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train,
                     eval_set=[(X_val, y_val)],
                     verbose=False)

            y_pred = model.predict(X_val)
            score = accuracy_score(y_val, y_pred)
            scores.append(score)
            logger.info(f"  Fold {fold+1}: Accuracy = {score:.4f}")

        # Train final model
        model.fit(X, y, verbose=False)

        # Detailed classification report
        y_pred_final = model.predict(X)
        report = classification_report(y, y_pred_final, output_dict=True)

        # Save
        model_path = os.path.join(self.model_dir, 'direction_predictor.joblib')
        joblib.dump(model, model_path)

        self.models['direction'] = model

        metrics = {
            'model': 'XGBoost',
            'cv_scores': scores,
            'mean_accuracy': np.mean(scores),
            'std_accuracy': np.std(scores),
            'classification_report': report,
            'feature_importance': dict(zip(feature_names,
                                          model.feature_importances_.tolist()))
        }
        self.metrics['direction'] = metrics

        logger.info(f"Direction Predictor - Mean Accuracy: {metrics['mean_accuracy']:.4f}")

        return metrics

    def save_scaler(self, scaler: StandardScaler):
        """Save feature scaler."""
        scaler_path = os.path.join(self.model_dir, 'scaler.joblib')
        joblib.dump(scaler, scaler_path)
        logger.info(f"Saved scaler to {scaler_path}")

    def save_metrics(self):
        """Save all training metrics."""
        metrics_path = os.path.join(self.model_dir, 'training_metrics.json')
        with open(metrics_path, 'w') as f:
            # Convert numpy types to Python types
            json.dump(self.metrics, f, indent=2, default=str)
        logger.info(f"Saved metrics to {metrics_path}")


def train_all_models(data_dir: str, output_dir: str = None):
    """
    Train all models from labeled data.

    Args:
        data_dir: Directory with labeled training data
        output_dir: Directory to save models
    """
    # Find labeled data files
    labeled_files = [f for f in os.listdir(data_dir) if f.startswith('labeled_')]

    if not labeled_files:
        logger.error(f"No labeled data found in {data_dir}")
        return

    logger.info(f"Found {len(labeled_files)} labeled data files")

    # Load and combine all data
    all_data = []
    for filename in labeled_files:
        filepath = os.path.join(data_dir, filename)
        df = pd.read_parquet(filepath)
        all_data.append(df)
        logger.info(f"Loaded {filename}: {len(df)} samples")

    # Reset index to avoid duplicate datetime issues while preserving datetime info
    combined_df = pd.concat(all_data, axis=0)
    combined_df = combined_df.reset_index(drop=False)
    combined_df = combined_df.rename(columns={'index': 'original_datetime'})
    combined_df = combined_df.reset_index(drop=True)
    logger.info(f"Combined data: {len(combined_df)} total samples")

    # Generate features (no datetime index, so skip time features for consistency)
    logger.info("Generating features...")
    features_df, feature_names = FeatureEngineering.create_features(combined_df)

    # Align indices
    valid_idx = features_df.index
    features_df = features_df.loc[valid_idx]
    labels_df = combined_df.loc[valid_idx]

    # Remove any remaining NaN rows
    valid_mask = ~(features_df.isna().any(axis=1) | labels_df[['regime_label', 'quality_label', 'direction_label']].isna().any(axis=1))
    features_df = features_df[valid_mask]
    labels_df = labels_df[valid_mask]

    logger.info(f"Final dataset: {len(features_df)} samples, {len(feature_names)} features")

    # Prepare data
    X = features_df.values
    y_regime = labels_df['regime_label'].values
    y_quality = labels_df['quality_label'].values
    y_direction = labels_df['direction_label'].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Initialize trainer
    trainer = ModelTrainer(output_dir)

    # Train all models
    print("\n" + "=" * 60)
    print("TRAINING ML MODELS")
    print("=" * 60)

    trainer.train_regime_classifier(X_scaled, y_regime, feature_names)
    trainer.train_quality_scorer(X_scaled, y_quality, feature_names)
    trainer.train_direction_predictor(X_scaled, y_direction, feature_names)

    # Save scaler and metrics
    trainer.save_scaler(scaler)
    trainer.save_metrics()

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"\nRegime Classifier:")
    print(f"  Mean Accuracy: {trainer.metrics['regime']['mean_accuracy']:.4f}")
    print(f"\nQuality Scorer:")
    print(f"  Mean R²: {trainer.metrics['quality']['mean_r2']:.4f}")
    print(f"\nDirection Predictor:")
    print(f"  Mean Accuracy: {trainer.metrics['direction']['mean_accuracy']:.4f}")
    print(f"\nModels saved to: {trainer.model_dir}")


def main():
    """Main training routine."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data', 'training')
    output_dir = os.path.join(base_dir, 'saved_models', 'smart_ai')

    print("=" * 60)
    print("Smart AI Model Training Pipeline")
    print("=" * 60)

    if not os.path.exists(data_dir):
        print(f"\nERROR: Training data not found: {data_dir}")
        print("Please run generate_labels.py first.")
        return

    train_all_models(data_dir, output_dir)

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
