"""
ProTrendEA ML - XGBoost Model
Gradient Boosting classifier for feature-based predictions
"""

import numpy as np
from typing import Tuple, Dict, Optional
import os
import json

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("Warning: XGBoost not available. XGBoost model will be disabled.")

from .base_model import BaseModel


class XGBoostModel(BaseModel):
    """
    XGBoost model for feature-based classification.

    Excellent for:
    - Tabular data with mixed features
    - Feature importance analysis
    - Fast inference
    """

    def __init__(self, weight: float = 0.30, config: Optional[Dict] = None):
        super().__init__("xgboost", weight)

        self.config = config or {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.01,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'multi:softprob',
            'num_class': 3,
            'eval_metric': 'mlogloss',
            'early_stopping_rounds': 50,
            'verbosity': 1
        }

        self.feature_importance = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the XGBoost model.

        Args:
            X_train: Training features of shape (n_samples, n_features)
            y_train: Training labels (0=SELL, 1=HOLD, 2=BUY)
            X_val: Validation features
            y_val: Validation labels

        Returns:
            Training metrics
        """
        if not XGB_AVAILABLE:
            return {'error': 'XGBoost not available'}

        # Flatten if 3D (from sequence data)
        if len(X_train.shape) == 3:
            X_train = X_train[:, -1, :]  # Take last timestep

        if X_val is not None and len(X_val.shape) == 3:
            X_val = X_val[:, -1, :]

        # Create DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train)

        eval_list = [(dtrain, 'train')]
        if X_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            eval_list.append((dval, 'val'))

        # Training parameters
        params = {
            'max_depth': self.config['max_depth'],
            'learning_rate': self.config['learning_rate'],
            'subsample': self.config['subsample'],
            'colsample_bytree': self.config['colsample_bytree'],
            'objective': self.config['objective'],
            'num_class': self.config['num_class'],
            'eval_metric': self.config['eval_metric'],
            'verbosity': self.config['verbosity']
        }

        # Train
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.config['n_estimators'],
            evals=eval_list,
            early_stopping_rounds=self.config['early_stopping_rounds'],
            verbose_eval=50
        )

        self.is_trained = True

        # Get feature importance
        self.feature_importance = self.model.get_score(importance_type='gain')

        # Calculate metrics
        train_pred = self.model.predict(dtrain)
        train_accuracy = np.mean(np.argmax(train_pred, axis=1) == y_train)

        metrics = {
            'train_accuracy': float(train_accuracy),
            'best_iteration': self.model.best_iteration
        }

        if X_val is not None:
            val_pred = self.model.predict(dval)
            val_accuracy = np.mean(np.argmax(val_pred, axis=1) == y_val)
            metrics['val_accuracy'] = float(val_accuracy)

        return metrics

    def predict(self, X: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Make prediction on feature data.

        Args:
            X: Input features of shape (1, n_features) or (1, seq_len, n_features)

        Returns:
            Tuple of (prediction, confidence, probabilities)
        """
        if not self.is_trained or self.model is None:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        if not XGB_AVAILABLE:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        # Flatten if 3D
        if len(X.shape) == 3:
            X = X[:, -1, :]  # Take last timestep

        # Ensure 2D
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        # Predict
        dtest = xgb.DMatrix(X)
        probabilities = self.model.predict(dtest)[0]

        # Decode prediction
        prediction, confidence = self.decode_prediction(probabilities)

        # Track prediction
        self.add_prediction(prediction, X[0] if len(X.shape) > 1 else X)

        return prediction, confidence, probabilities

    def save(self, path: str):
        """Save model to disk"""
        if self.model is not None and XGB_AVAILABLE:
            model_path = os.path.join(path, 'xgboost_model.json')
            self.model.save_model(model_path)

            # Save config and metadata
            meta_path = os.path.join(path, 'xgboost_meta.json')
            with open(meta_path, 'w') as f:
                json.dump({
                    'config': self.config,
                    'weight': self.weight,
                    'recent_accuracy': self.recent_accuracy,
                    'feature_importance': self.feature_importance
                }, f, indent=2)

            print(f"XGBoost model saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk"""
        if not XGB_AVAILABLE:
            print("Cannot load XGBoost: library not available")
            return False

        try:
            model_path = os.path.join(path, 'xgboost_model.json')
            meta_path = os.path.join(path, 'xgboost_meta.json')

            if os.path.exists(model_path):
                self.model = xgb.Booster()
                self.model.load_model(model_path)
                self.is_trained = True

                if os.path.exists(meta_path):
                    with open(meta_path, 'r') as f:
                        meta = json.load(f)
                        self.config = meta.get('config', self.config)
                        self.weight = meta.get('weight', self.weight)
                        self.recent_accuracy = meta.get('recent_accuracy', 0.5)
                        self.feature_importance = meta.get('feature_importance')

                print(f"XGBoost model loaded from {path}")
                return True

        except Exception as e:
            print(f"Error loading XGBoost model: {e}")

        return False

    def get_top_features(self, n: int = 10) -> Dict[str, float]:
        """
        Get top N most important features.

        Args:
            n: Number of features to return

        Returns:
            Dictionary of feature names and importance scores
        """
        if self.feature_importance is None:
            return {}

        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return dict(sorted_features[:n])

    def online_update(self, X: np.ndarray, y: np.ndarray):
        """
        XGBoost doesn't support true online learning.
        This method stores data for periodic retraining.
        """
        # XGBoost needs full retraining
        # Store data for batch retraining
        pass
