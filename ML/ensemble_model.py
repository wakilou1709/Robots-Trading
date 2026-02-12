"""
ProTrendEA ML - Ensemble Model
Combines multiple ML models for robust predictions
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import os
import yaml
import logging

from models.base_model import BaseModel, ModelRegistry
from models.lstm_model import LSTMModel
from models.xgboost_model import XGBoostModel
from models.transformer_model import TransformerModel
from models.random_forest_model import RandomForestModel
from features.feature_engine import FeatureEngine, SequenceBuilder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Ensemble predictor that combines predictions from multiple ML models.

    Uses weighted voting with dynamic weight adjustment based on recent performance.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize ensemble predictor.

        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)

        # Initialize models
        self.models: Dict[str, BaseModel] = {}
        self._initialize_models()

        # Feature processing
        self.feature_engine = FeatureEngine()
        self.sequence_builder = SequenceBuilder(
            sequence_length=self.config['ensemble'].get('min_bars_for_prediction', 60)
        )

        # Feedback storage for online learning
        self.feedback_buffer: List[Dict] = []

        # Performance tracking
        self.prediction_history: List[Dict] = []

        logger.info("Ensemble predictor initialized")

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from file or use defaults"""
        default_config = {
            'ensemble': {
                'weights': {
                    'lstm': 0.30,
                    'xgboost': 0.30,
                    'transformer': 0.25,
                    'random_forest': 0.15
                },
                'confidence_threshold': 0.65,
                'score_adjustment_max': 15,
                'min_bars_for_prediction': 60
            }
        }

        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                    # Merge with defaults
                    for key, value in default_config.items():
                        if key not in config:
                            config[key] = value
                    return config
            except Exception as e:
                logger.warning(f"Failed to load config: {e}. Using defaults.")

        return default_config

    def _initialize_models(self):
        """Initialize all models in the ensemble"""
        weights = self.config['ensemble']['weights']

        self.models['lstm'] = LSTMModel(weight=weights.get('lstm', 0.30))
        self.models['xgboost'] = XGBoostModel(weight=weights.get('xgboost', 0.30))
        self.models['transformer'] = TransformerModel(weight=weights.get('transformer', 0.25))
        self.models['random_forest'] = RandomForestModel(weight=weights.get('random_forest', 0.15))

        logger.info(f"Initialized {len(self.models)} models")

    def predict(self, raw_features: Dict[str, float],
                symbol: str) -> Tuple[str, float, Dict]:
        """
        Make ensemble prediction.

        Args:
            raw_features: Dictionary of raw indicator values from MQL5
            symbol: Trading symbol

        Returns:
            Tuple of (prediction, confidence, details)
        """
        # Process features
        features = self.feature_engine.create_features(raw_features)

        # Add to sequence buffer
        sequence_ready = self.sequence_builder.add_features(symbol, features)

        # Get current features (for tabular models)
        current_features = features.reshape(1, -1)

        # Collect predictions from all models
        predictions = {}
        confidences = {}
        probabilities = {}

        # XGBoost and Random Forest (use current features)
        for model_name in ['xgboost', 'random_forest']:
            model = self.models[model_name]
            if model.is_trained:
                try:
                    pred, conf, probs = model.predict(current_features)
                    predictions[model_name] = pred
                    confidences[model_name] = conf
                    probabilities[model_name] = probs
                except Exception as e:
                    logger.warning(f"{model_name} prediction failed: {e}")

        # LSTM and Transformer (need sequences)
        if sequence_ready:
            sequence = self.sequence_builder.get_sequence(symbol)

            for model_name in ['lstm', 'transformer']:
                model = self.models[model_name]
                if model.is_trained:
                    try:
                        pred, conf, probs = model.predict(sequence)
                        predictions[model_name] = pred
                        confidences[model_name] = conf
                        probabilities[model_name] = probs
                    except Exception as e:
                        logger.warning(f"{model_name} prediction failed: {e}")
        else:
            # Not enough data for sequence models
            logger.debug(f"Buffering data for {symbol}, need more bars")

        # If no models predicted, return hold
        if not predictions:
            return 'HOLD', 0.0, {
                'status': 'BUFFERING',
                'message': 'Models not ready or insufficient data',
                'model_scores': {}
            }

        # Combine predictions using weighted voting
        final_prediction, final_confidence = self._weighted_voting(
            predictions, confidences, probabilities
        )

        # Calculate score adjustment for MQL5
        score_adjustment = self._calculate_score_adjustment(
            final_prediction, final_confidence
        )

        # Build response details
        details = {
            'status': 'OK',
            'model_scores': {
                name: {
                    'prediction': predictions.get(name, 'N/A'),
                    'confidence': confidences.get(name, 0),
                    'probabilities': probabilities.get(name, []).tolist() if name in probabilities else []
                }
                for name in self.models.keys()
            },
            'suggested_score_adjustment': score_adjustment,
            'models_active': len(predictions)
        }

        # Track prediction
        self.prediction_history.append({
            'symbol': symbol,
            'prediction': final_prediction,
            'confidence': final_confidence,
            'model_predictions': predictions.copy()
        })

        # Keep only last 1000 predictions
        if len(self.prediction_history) > 1000:
            self.prediction_history = self.prediction_history[-1000:]

        return final_prediction, final_confidence, details

    def _weighted_voting(self, predictions: Dict[str, str],
                         confidences: Dict[str, float],
                         probabilities: Dict[str, np.ndarray]) -> Tuple[str, float]:
        """
        Combine predictions using weighted voting.

        Args:
            predictions: Dict of model predictions
            confidences: Dict of model confidences
            probabilities: Dict of model probability arrays

        Returns:
            Tuple of (final_prediction, final_confidence)
        """
        # Initialize vote counts
        vote_probs = np.zeros(3)  # SELL, HOLD, BUY

        total_weight = 0

        for model_name, probs in probabilities.items():
            model = self.models[model_name]

            # Dynamic weight based on base weight and recent accuracy
            base_weight = model.weight
            accuracy_mult = model.recent_accuracy / 0.5  # Relative to random
            confidence_mult = confidences[model_name]

            # Final weight
            weight = base_weight * accuracy_mult * confidence_mult
            total_weight += weight

            # Add weighted probabilities
            vote_probs += weight * np.array(probs)

        # Normalize
        if total_weight > 0:
            vote_probs /= total_weight

        # Get final prediction
        pred_idx = np.argmax(vote_probs)
        labels = ['SELL', 'HOLD', 'BUY']
        final_prediction = labels[pred_idx]
        final_confidence = vote_probs[pred_idx]

        return final_prediction, float(final_confidence)

    def _calculate_score_adjustment(self, prediction: str,
                                    confidence: float) -> int:
        """
        Calculate score adjustment for MQL5 confluence system.

        Args:
            prediction: Final prediction
            confidence: Prediction confidence

        Returns:
            Score adjustment (-15 to +15)
        """
        max_adjustment = self.config['ensemble']['score_adjustment_max']
        threshold = self.config['ensemble']['confidence_threshold']

        if prediction == 'HOLD':
            # Reduce score for uncertain signals
            return -int(max_adjustment * 0.5)

        # Scale adjustment by confidence
        if confidence > 0.85:
            adjustment = max_adjustment
        elif confidence > 0.75:
            adjustment = int(max_adjustment * 0.75)
        elif confidence > threshold:
            adjustment = int(max_adjustment * 0.5)
        else:
            adjustment = 0

        return adjustment

    def add_feedback(self, symbol: str, features: Dict, prediction: str,
                     outcome: str, profit: float):
        """
        Add trade feedback for online learning.

        Args:
            symbol: Trading symbol
            features: Features at entry
            prediction: ML prediction made
            outcome: 'WIN' or 'LOSS'
            profit: Trade profit
        """
        self.feedback_buffer.append({
            'symbol': symbol,
            'features': features,
            'prediction': prediction,
            'outcome': outcome,
            'profit': profit
        })

        # Update model accuracies based on feedback
        self._update_model_accuracies()

        logger.info(f"Feedback added: {symbol} {prediction} -> {outcome}")

    def _update_model_accuracies(self):
        """Update model accuracies based on recent feedback"""
        if len(self.feedback_buffer) < 10:
            return

        recent = self.feedback_buffer[-100:]

        for model_name, model in self.models.items():
            correct = 0
            total = 0

            for fb in recent:
                # Check if this model's prediction would have been correct
                # This is a simplified check
                if fb['outcome'] == 'WIN':
                    correct += 1
                total += 1

            if total > 0:
                model.recent_accuracy = correct / total

    def train_all(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: Optional[np.ndarray] = None,
                  y_val: Optional[np.ndarray] = None) -> Dict[str, Dict]:
        """
        Train all models in the ensemble.

        Args:
            X_train: Training data of shape (n_samples, seq_length, n_features)
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels

        Returns:
            Dictionary of training metrics per model
        """
        metrics = {}

        logger.info("Training ensemble models...")

        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            try:
                model_metrics = model.train(X_train, y_train, X_val, y_val)
                metrics[model_name] = model_metrics
                logger.info(f"{model_name} trained: {model_metrics}")
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                metrics[model_name] = {'error': str(e)}

        return metrics

    def save_models(self, path: str):
        """Save all models to disk"""
        os.makedirs(path, exist_ok=True)

        for model_name, model in self.models.items():
            model_path = os.path.join(path, model_name)
            os.makedirs(model_path, exist_ok=True)
            model.save(model_path)

        logger.info(f"All models saved to {path}")

    def load_models(self, path: str) -> bool:
        """Load all models from disk"""
        success = True

        for model_name, model in self.models.items():
            model_path = os.path.join(path, model_name)
            if os.path.exists(model_path):
                if not model.load(model_path):
                    logger.warning(f"Failed to load {model_name}")
                    success = False
            else:
                logger.warning(f"Model path not found: {model_path}")
                success = False

        return success

    def get_model_status(self) -> Dict:
        """Get status of all models"""
        return {
            name: model.get_model_info()
            for name, model in self.models.items()
        }

    def is_ready(self) -> bool:
        """Check if ensemble is ready for predictions"""
        # At least one model should be trained
        return any(model.is_trained for model in self.models.values())
