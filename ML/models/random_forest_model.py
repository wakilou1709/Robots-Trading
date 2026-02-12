"""
ProTrendEA ML - Random Forest Model
Ensemble of decision trees for robust predictions
"""

import numpy as np
from typing import Tuple, Dict, Optional
import os
import pickle

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Random Forest model will be disabled.")

from .base_model import BaseModel


class RandomForestModel(BaseModel):
    """
    Random Forest model for stable, robust predictions.

    Advantages:
    - Less prone to overfitting
    - Handles non-linear relationships
    - Provides uncertainty estimates via tree variance
    - Fast inference
    """

    def __init__(self, weight: float = 0.15, config: Optional[Dict] = None):
        super().__init__("random_forest", weight)

        self.config = config or {
            'n_estimators': 300,
            'max_depth': 10,
            'min_samples_leaf': 20,
            'min_samples_split': 10,
            'bootstrap': True,
            'n_jobs': -1,
            'random_state': 42,
            'class_weight': 'balanced'
        }

        self.scaler = None
        self.feature_importance = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the Random Forest model.

        Args:
            X_train: Training features of shape (n_samples, n_features)
            y_train: Training labels (0=SELL, 1=HOLD, 2=BUY)
            X_val: Validation features
            y_val: Validation labels

        Returns:
            Training metrics
        """
        if not SKLEARN_AVAILABLE:
            return {'error': 'scikit-learn not available'}

        # Flatten if 3D (from sequence data)
        if len(X_train.shape) == 3:
            X_train = X_train[:, -1, :]  # Take last timestep

        if X_val is not None and len(X_val.shape) == 3:
            X_val = X_val[:, -1, :]

        # Standardize features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Create and train model
        self.model = RandomForestClassifier(
            n_estimators=self.config['n_estimators'],
            max_depth=self.config['max_depth'],
            min_samples_leaf=self.config['min_samples_leaf'],
            min_samples_split=self.config['min_samples_split'],
            bootstrap=self.config['bootstrap'],
            n_jobs=self.config['n_jobs'],
            random_state=self.config['random_state'],
            class_weight=self.config['class_weight'],
            oob_score=True
        )

        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        # Get feature importance
        self.feature_importance = self.model.feature_importances_

        # Calculate metrics
        train_accuracy = self.model.score(X_train_scaled, y_train)
        oob_score = self.model.oob_score_

        metrics = {
            'train_accuracy': float(train_accuracy),
            'oob_score': float(oob_score)
        }

        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_accuracy = self.model.score(X_val_scaled, y_val)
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

        if not SKLEARN_AVAILABLE:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        # Flatten if 3D
        if len(X.shape) == 3:
            X = X[:, -1, :]  # Take last timestep

        # Ensure 2D
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Get probabilities
        probabilities = self.model.predict_proba(X_scaled)[0]

        # Decode prediction
        prediction, confidence = self.decode_prediction(probabilities)

        # Calculate uncertainty (variance across trees)
        tree_predictions = np.array([
            tree.predict_proba(X_scaled)[0]
            for tree in self.model.estimators_
        ])
        uncertainty = np.mean(np.std(tree_predictions, axis=0))

        # Adjust confidence by uncertainty (lower uncertainty = higher confidence)
        adjusted_confidence = confidence * (1 - uncertainty)

        # Track prediction
        self.add_prediction(prediction, X[0] if len(X.shape) > 1 else X)

        return prediction, adjusted_confidence, probabilities

    def get_prediction_uncertainty(self, X: np.ndarray) -> float:
        """
        Get prediction uncertainty (variance across trees).

        Args:
            X: Input features

        Returns:
            Uncertainty score (0-1, lower is more certain)
        """
        if not self.is_trained or self.model is None or not SKLEARN_AVAILABLE:
            return 1.0

        if len(X.shape) == 3:
            X = X[:, -1, :]
        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        X_scaled = self.scaler.transform(X)

        tree_predictions = np.array([
            tree.predict_proba(X_scaled)[0]
            for tree in self.model.estimators_
        ])

        return float(np.mean(np.std(tree_predictions, axis=0)))

    def save(self, path: str):
        """Save model to disk"""
        if self.model is not None and SKLEARN_AVAILABLE:
            model_path = os.path.join(path, 'random_forest_model.pkl')
            scaler_path = os.path.join(path, 'rf_scaler.pkl')

            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)

            if self.scaler is not None:
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scaler, f)

            # Save metadata
            meta_path = os.path.join(path, 'rf_meta.pkl')
            with open(meta_path, 'wb') as f:
                pickle.dump({
                    'config': self.config,
                    'weight': self.weight,
                    'recent_accuracy': self.recent_accuracy,
                    'feature_importance': self.feature_importance
                }, f)

            print(f"Random Forest model saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk"""
        if not SKLEARN_AVAILABLE:
            print("Cannot load Random Forest: scikit-learn not available")
            return False

        try:
            model_path = os.path.join(path, 'random_forest_model.pkl')
            scaler_path = os.path.join(path, 'rf_scaler.pkl')
            meta_path = os.path.join(path, 'rf_meta.pkl')

            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                self.is_trained = True

                if os.path.exists(scaler_path):
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f)

                if os.path.exists(meta_path):
                    with open(meta_path, 'rb') as f:
                        meta = pickle.load(f)
                        self.config = meta.get('config', self.config)
                        self.weight = meta.get('weight', self.weight)
                        self.recent_accuracy = meta.get('recent_accuracy', 0.5)
                        self.feature_importance = meta.get('feature_importance')

                print(f"Random Forest model loaded from {path}")
                return True

        except Exception as e:
            print(f"Error loading Random Forest model: {e}")

        return False

    def get_feature_importance_ranked(self, feature_names: list = None) -> list:
        """
        Get ranked feature importance.

        Args:
            feature_names: List of feature names

        Returns:
            List of (feature_name/index, importance) tuples
        """
        if self.feature_importance is None:
            return []

        indices = np.argsort(self.feature_importance)[::-1]

        if feature_names is not None:
            return [(feature_names[i], self.feature_importance[i]) for i in indices]
        else:
            return [(i, self.feature_importance[i]) for i in indices]
