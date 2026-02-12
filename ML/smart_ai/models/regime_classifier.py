"""
Regime Classifier - Classifies market into 5 regime types
TREND_STRONG, TREND_WEAK, RANGING, HIGH_VOLATILITY, CHOPPY
"""

import numpy as np
import os
import pickle
import logging
from typing import Dict, Tuple, Optional, List
from enum import Enum
from dataclasses import dataclass

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

logger = logging.getLogger(__name__)


class MarketRegime(Enum):
    """Market regime types."""
    TREND_STRONG = 0    # ADX > 40, clear direction
    TREND_WEAK = 1      # 25 < ADX < 40
    RANGING = 2         # ADX < 20, BB squeeze
    HIGH_VOLATILITY = 3 # ATR > 2x average
    CHOPPY = 4          # Whipsaws, conflicting signals


@dataclass
class RegimeInfo:
    """Information about current market regime."""
    regime: MarketRegime
    confidence: float
    probabilities: Dict[str, float]
    tradeable: bool
    action: str
    description: str


# Regime-based trading actions
REGIME_ACTIONS = {
    MarketRegime.TREND_STRONG: {
        'tradeable': True,
        'action': 'AGGRESSIVE',
        'description': 'Strong trend - trade aggressively with trend'
    },
    MarketRegime.TREND_WEAK: {
        'tradeable': True,
        'action': 'CAUTIOUS',
        'description': 'Weak trend - trade cautiously, reduce size'
    },
    MarketRegime.RANGING: {
        'tradeable': True,
        'action': 'RANGE',
        'description': 'Range market - mean reversion strategies'
    },
    MarketRegime.HIGH_VOLATILITY: {
        'tradeable': True,
        'action': 'REDUCE_SIZE',
        'description': 'High volatility - reduce position size'
    },
    MarketRegime.CHOPPY: {
        'tradeable': False,
        'action': 'NO_TRADE',
        'description': 'Choppy market - avoid trading'
    }
}


class RegimeClassifier:
    """
    5-class market regime classifier using Gradient Boosting.
    """

    def __init__(self):
        """Initialize regime classifier."""
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names = []
        self.classes = list(MarketRegime)

        # Rule-based fallback thresholds
        self.thresholds = {
            'adx_strong': 40,
            'adx_weak': 25,
            'adx_range': 20,
            'volatility_high': 2.0,  # ATR ratio
            'volatility_extreme': 3.0,
            'whipsaw_threshold': 0.6  # Conflicting signal ratio
        }

        if HAS_SKLEARN:
            self._init_model()

    def _init_model(self):
        """Initialize the ML model."""
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
        self.scaler = StandardScaler()
        logger.info("RegimeClassifier model initialized")

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        Train the regime classifier.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Regime labels (0-4)
            feature_names: Optional feature names

        Returns:
            Training metrics
        """
        if not HAS_SKLEARN:
            logger.warning("sklearn not available - using rule-based only")
            return {'error': 'sklearn not installed'}

        try:
            # Scale features
            X_scaled = self.scaler.fit_transform(X)

            # Train model
            self.model.fit(X_scaled, y)
            self.is_trained = True

            if feature_names:
                self.feature_names = feature_names

            # Calculate training metrics
            train_score = self.model.score(X_scaled, y)
            feature_importance = self.model.feature_importances_

            # Get top important features
            if feature_names and len(feature_names) == X.shape[1]:
                importance_pairs = list(zip(feature_names, feature_importance))
                importance_pairs.sort(key=lambda x: x[1], reverse=True)
                top_features = importance_pairs[:10]
            else:
                top_features = []

            logger.info(f"RegimeClassifier trained with accuracy: {train_score:.2%}")

            return {
                'train_accuracy': train_score,
                'n_samples': len(y),
                'n_features': X.shape[1],
                'top_features': top_features
            }

        except Exception as e:
            logger.error(f"Training error: {e}")
            return {'error': str(e)}

    def predict(self, features: np.ndarray) -> RegimeInfo:
        """
        Predict market regime.

        Args:
            features: Feature vector (1, n_features) or (n_features,)

        Returns:
            RegimeInfo with regime, confidence, and recommendations
        """
        # Ensure 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Use ML model if trained
        if self.is_trained and HAS_SKLEARN:
            return self._predict_ml(features)
        else:
            return self._predict_rules(features)

    def _predict_ml(self, features: np.ndarray) -> RegimeInfo:
        """ML-based prediction."""
        try:
            # Scale features
            features_scaled = self.scaler.transform(features)

            # Get prediction and probabilities
            pred = self.model.predict(features_scaled)[0]
            probs = self.model.predict_proba(features_scaled)[0]

            regime = MarketRegime(pred)
            confidence = float(max(probs))

            # Build probability dict
            prob_dict = {r.name: float(probs[i]) for i, r in enumerate(self.classes)}

            # Get regime info
            regime_action = REGIME_ACTIONS[regime]

            return RegimeInfo(
                regime=regime,
                confidence=confidence,
                probabilities=prob_dict,
                tradeable=regime_action['tradeable'],
                action=regime_action['action'],
                description=regime_action['description']
            )

        except Exception as e:
            logger.warning(f"ML prediction failed: {e}, using rules")
            return self._predict_rules(features)

    def _predict_rules(self, features: np.ndarray) -> RegimeInfo:
        """Rule-based prediction when ML not available."""
        # Extract key features (assuming specific indices)
        # This maps to common feature positions
        try:
            # Try to find features by name or position
            adx = self._get_feature(features, 'adx_normalized', 5) * 100
            di_spread = abs(self._get_feature(features, 'di_spread', 6))
            volatility_ratio = self._get_feature(features, 'relative_volatility', 50)
            bb_squeeze = self._get_feature(features, 'bb_squeeze', 55)
            indicator_agreement = self._get_feature(features, 'indicator_agreement', 100)
            ema_alignment = abs(self._get_feature(features, 'ema_alignment_score', 30))

            # Determine regime
            regime = self._classify_by_rules(
                adx, di_spread, volatility_ratio, bb_squeeze,
                indicator_agreement, ema_alignment
            )

            regime_action = REGIME_ACTIONS[regime]

            # Calculate confidence based on how clearly conditions are met
            confidence = self._calculate_rule_confidence(
                regime, adx, di_spread, volatility_ratio,
                bb_squeeze, indicator_agreement
            )

            # Build probabilities (simplified for rules)
            probs = {r.name: 0.1 for r in self.classes}
            probs[regime.name] = confidence

            return RegimeInfo(
                regime=regime,
                confidence=confidence,
                probabilities=probs,
                tradeable=regime_action['tradeable'],
                action=regime_action['action'],
                description=regime_action['description']
            )

        except Exception as e:
            logger.warning(f"Rule prediction error: {e}")
            # Default to cautious
            return RegimeInfo(
                regime=MarketRegime.TREND_WEAK,
                confidence=0.3,
                probabilities={r.name: 0.2 for r in self.classes},
                tradeable=True,
                action='CAUTIOUS',
                description='Unable to determine regime - trade cautiously'
            )

    def _get_feature(self, features: np.ndarray, name: str, default_idx: int) -> float:
        """Get feature value by name or index."""
        if hasattr(self, 'feature_names') and name in self.feature_names:
            idx = self.feature_names.index(name)
            return float(features[0, idx])
        elif features.shape[1] > default_idx:
            return float(features[0, default_idx])
        return 0.0

    def _classify_by_rules(self, adx: float, di_spread: float,
                          volatility_ratio: float, bb_squeeze: float,
                          indicator_agreement: float, ema_alignment: float) -> MarketRegime:
        """Classify regime using rules."""

        # Check for extreme volatility first
        if volatility_ratio > self.thresholds['volatility_extreme']:
            return MarketRegime.HIGH_VOLATILITY

        # Check for choppy market
        if indicator_agreement < self.thresholds['whipsaw_threshold'] and adx < 30:
            return MarketRegime.CHOPPY

        # Check for strong trend
        if adx > self.thresholds['adx_strong'] and ema_alignment > 0.6:
            return MarketRegime.TREND_STRONG

        # Check for weak trend
        if adx > self.thresholds['adx_weak']:
            return MarketRegime.TREND_WEAK

        # Check for ranging
        if adx < self.thresholds['adx_range'] or bb_squeeze > 0.5:
            return MarketRegime.RANGING

        # Check for high volatility (less extreme)
        if volatility_ratio > self.thresholds['volatility_high']:
            return MarketRegime.HIGH_VOLATILITY

        # Default to weak trend
        return MarketRegime.TREND_WEAK

    def _calculate_rule_confidence(self, regime: MarketRegime, adx: float,
                                   di_spread: float, volatility_ratio: float,
                                   bb_squeeze: float, indicator_agreement: float) -> float:
        """Calculate confidence for rule-based prediction."""
        confidence = 0.5  # Base confidence

        if regime == MarketRegime.TREND_STRONG:
            # Higher ADX = higher confidence
            confidence = min(0.95, 0.5 + (adx - 40) / 60)

        elif regime == MarketRegime.TREND_WEAK:
            confidence = min(0.8, 0.5 + (adx - 25) / 30)

        elif regime == MarketRegime.RANGING:
            # Lower ADX and BB squeeze = higher confidence
            confidence = min(0.85, 0.5 + (25 - adx) / 50 + bb_squeeze * 0.2)

        elif regime == MarketRegime.HIGH_VOLATILITY:
            confidence = min(0.9, 0.5 + (volatility_ratio - 2) / 4)

        elif regime == MarketRegime.CHOPPY:
            confidence = min(0.85, 0.5 + (0.6 - indicator_agreement))

        return max(0.3, confidence)

    def save(self, path: str):
        """Save model to disk."""
        os.makedirs(path, exist_ok=True)

        if self.is_trained and self.model is not None:
            model_path = os.path.join(path, 'regime_classifier.pkl')
            scaler_path = os.path.join(path, 'regime_scaler.pkl')

            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)

            # Save metadata
            meta = {
                'feature_names': self.feature_names,
                'thresholds': self.thresholds
            }
            meta_path = os.path.join(path, 'regime_meta.pkl')
            with open(meta_path, 'wb') as f:
                pickle.dump(meta, f)

            logger.info(f"RegimeClassifier saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk."""
        try:
            model_path = os.path.join(path, 'regime_classifier.pkl')
            scaler_path = os.path.join(path, 'regime_scaler.pkl')
            meta_path = os.path.join(path, 'regime_meta.pkl')

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)

                if os.path.exists(meta_path):
                    with open(meta_path, 'rb') as f:
                        meta = pickle.load(f)
                        self.feature_names = meta.get('feature_names', [])
                        self.thresholds.update(meta.get('thresholds', {}))

                self.is_trained = True
                logger.info(f"RegimeClassifier loaded from {path}")
                return True

        except Exception as e:
            logger.error(f"Failed to load RegimeClassifier: {e}")

        return False

    def get_regime_name(self, regime: MarketRegime) -> str:
        """Get human-readable regime name."""
        return regime.name.replace('_', ' ').title()

    def get_trading_recommendation(self, regime_info: RegimeInfo) -> Dict:
        """Get detailed trading recommendation based on regime."""
        recommendations = {
            MarketRegime.TREND_STRONG: {
                'position_size_mult': 1.0,
                'take_profit_mult': 1.2,
                'stop_loss_mult': 1.0,
                'strategy': 'trend_following',
                'notes': 'Full size positions, let winners run'
            },
            MarketRegime.TREND_WEAK: {
                'position_size_mult': 0.7,
                'take_profit_mult': 1.0,
                'stop_loss_mult': 0.8,
                'strategy': 'trend_following',
                'notes': 'Reduced size, tighter targets'
            },
            MarketRegime.RANGING: {
                'position_size_mult': 0.5,
                'take_profit_mult': 0.7,
                'stop_loss_mult': 0.7,
                'strategy': 'mean_reversion',
                'notes': 'Fade extremes, quick profits'
            },
            MarketRegime.HIGH_VOLATILITY: {
                'position_size_mult': 0.4,
                'take_profit_mult': 1.5,
                'stop_loss_mult': 1.5,
                'strategy': 'breakout',
                'notes': 'Small size, wide stops'
            },
            MarketRegime.CHOPPY: {
                'position_size_mult': 0.0,
                'take_profit_mult': 0.0,
                'stop_loss_mult': 0.0,
                'strategy': 'no_trade',
                'notes': 'Wait for better conditions'
            }
        }

        rec = recommendations.get(regime_info.regime, recommendations[MarketRegime.TREND_WEAK])
        rec['confidence'] = regime_info.confidence
        rec['regime'] = regime_info.regime.name

        return rec
