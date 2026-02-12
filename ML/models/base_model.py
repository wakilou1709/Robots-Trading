"""
ProTrendEA ML - Base Model Class
Abstract base class for all ML models in the ensemble
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Dict, Any, Optional
import os
import pickle


class BaseModel(ABC):
    """
    Abstract base class for ML models.
    All models in the ensemble must inherit from this class.
    """

    def __init__(self, name: str, weight: float = 0.25):
        """
        Initialize base model.

        Args:
            name: Model name for identification
            weight: Weight in ensemble voting (0-1)
        """
        self.name = name
        self.weight = weight
        self.is_trained = False
        self.model = None
        self.recent_accuracy = 0.5  # Default to random
        self.prediction_history = []

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels (0=SELL, 1=HOLD, 2=BUY)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)

        Returns:
            Dictionary of training metrics
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Make prediction.

        Args:
            X: Input features (2D for tabular, 3D for sequence)

        Returns:
            Tuple of (prediction: str, confidence: float, probabilities: np.ndarray)
            prediction: 'BUY', 'SELL', or 'HOLD'
            confidence: 0-1 confidence score
            probabilities: array of [sell_prob, hold_prob, buy_prob]
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """
        Save model to disk.

        Args:
            path: Directory path to save model
        """
        pass

    @abstractmethod
    def load(self, path: str) -> bool:
        """
        Load model from disk.

        Args:
            path: Directory path to load model from

        Returns:
            True if loaded successfully
        """
        pass

    def decode_prediction(self, probabilities: np.ndarray) -> Tuple[str, float]:
        """
        Decode probability array to prediction and confidence.

        Args:
            probabilities: Array of [sell_prob, hold_prob, buy_prob]

        Returns:
            Tuple of (prediction, confidence)
        """
        pred_idx = np.argmax(probabilities)
        confidence = probabilities[pred_idx]

        labels = ['SELL', 'HOLD', 'BUY']
        return labels[pred_idx], float(confidence)

    def update_accuracy(self, predictions: list, outcomes: list):
        """
        Update recent accuracy based on prediction history.

        Args:
            predictions: List of predictions made
            outcomes: List of actual outcomes
        """
        if len(predictions) == 0:
            return

        correct = sum(1 for p, o in zip(predictions, outcomes) if p == o)
        self.recent_accuracy = correct / len(predictions)

    def add_prediction(self, prediction: str, features: np.ndarray):
        """
        Add prediction to history for tracking.

        Args:
            prediction: Prediction made
            features: Features used for prediction
        """
        self.prediction_history.append({
            'prediction': prediction,
            'features': features.copy() if features is not None else None
        })

        # Keep only last 100
        if len(self.prediction_history) > 100:
            self.prediction_history = self.prediction_history[-100:]

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.

        Returns:
            Dictionary with model info
        """
        return {
            'name': self.name,
            'weight': self.weight,
            'is_trained': self.is_trained,
            'recent_accuracy': self.recent_accuracy,
            'prediction_count': len(self.prediction_history)
        }


class ModelRegistry:
    """
    Registry for managing multiple models.
    """

    def __init__(self):
        self.models: Dict[str, BaseModel] = {}

    def register(self, model: BaseModel):
        """Register a model"""
        self.models[model.name] = model

    def get(self, name: str) -> Optional[BaseModel]:
        """Get model by name"""
        return self.models.get(name)

    def get_all(self) -> Dict[str, BaseModel]:
        """Get all models"""
        return self.models

    def save_all(self, path: str):
        """Save all models to disk"""
        for name, model in self.models.items():
            model_path = os.path.join(path, name)
            os.makedirs(model_path, exist_ok=True)
            model.save(model_path)

    def load_all(self, path: str) -> bool:
        """Load all models from disk"""
        success = True
        for name, model in self.models.items():
            model_path = os.path.join(path, name)
            if os.path.exists(model_path):
                if not model.load(model_path):
                    print(f"Failed to load model: {name}")
                    success = False
            else:
                print(f"Model path not found: {model_path}")
                success = False
        return success
