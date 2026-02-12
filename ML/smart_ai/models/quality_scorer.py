"""
Quality Scorer - Scores trade quality from 0-100
Combines technical confluence, regime, sentiment, calendar, and session factors
"""

import numpy as np
import os
import pickle
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

try:
    from xgboost import XGBRegressor
    from sklearn.preprocessing import StandardScaler
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

logger = logging.getLogger(__name__)


@dataclass
class QualityScore:
    """Trade quality score breakdown."""
    total_score: int                    # 0-100
    confluence_score: int               # 0-40
    regime_score: int                   # 0-20
    sentiment_score: int                # 0-15
    calendar_score: int                 # 0-10
    session_score: int                  # 0-10
    spread_score: int                   # 0-5
    tradeable: bool                     # score >= 50
    confidence: float                   # ML confidence
    breakdown: Dict[str, int]


class QualityScorer:
    """
    Scores trade quality on a 0-100 scale using XGBoost regression.

    Score Components:
    - Technical Confluence: 0-40 points
    - Market Regime: 0-20 points
    - Sentiment Alignment: 0-15 points
    - Calendar Risk: 0-10 points
    - Session Quality: 0-10 points
    - Spread Normal: 0-5 points

    Rule: Only trade if quality >= 50
    """

    def __init__(self, min_score: int = 50):
        """
        Initialize quality scorer.

        Args:
            min_score: Minimum score to consider tradeable
        """
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.min_score = min_score
        self.feature_names = []

        # Score weights for rule-based calculation
        self.weights = {
            'confluence': 40,
            'regime': 20,
            'sentiment': 15,
            'calendar': 10,
            'session': 10,
            'spread': 5
        }

        if HAS_XGBOOST:
            self._init_model()

    def _init_model(self):
        """Initialize XGBoost regressor."""
        self.model = XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        logger.info("QualityScorer model initialized")

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        Train the quality scorer.

        Args:
            X: Feature matrix
            y: Quality scores (0-100)
            feature_names: Optional feature names

        Returns:
            Training metrics
        """
        if not HAS_XGBOOST:
            logger.warning("xgboost not available - using rule-based only")
            return {'error': 'xgboost not installed'}

        try:
            # Ensure labels are in valid range
            y = np.clip(y, 0, 100)

            # Scale features
            X_scaled = self.scaler.fit_transform(X)

            # Train model
            self.model.fit(X_scaled, y)
            self.is_trained = True

            if feature_names:
                self.feature_names = feature_names

            # Calculate metrics
            predictions = self.model.predict(X_scaled)
            mse = np.mean((predictions - y) ** 2)
            mae = np.mean(np.abs(predictions - y))

            # Feature importance
            importance = self.model.feature_importances_
            if feature_names and len(feature_names) == X.shape[1]:
                importance_pairs = list(zip(feature_names, importance))
                importance_pairs.sort(key=lambda x: x[1], reverse=True)
                top_features = importance_pairs[:10]
            else:
                top_features = []

            logger.info(f"QualityScorer trained - MAE: {mae:.2f}")

            return {
                'mse': float(mse),
                'mae': float(mae),
                'rmse': float(np.sqrt(mse)),
                'n_samples': len(y),
                'top_features': top_features
            }

        except Exception as e:
            logger.error(f"Training error: {e}")
            return {'error': str(e)}

    def score(self, features: np.ndarray,
              regime_tradeable: bool = True,
              regime_name: str = 'TREND_WEAK') -> QualityScore:
        """
        Calculate quality score for a potential trade.

        Args:
            features: Feature vector (1, n_features) or (n_features,)
            regime_tradeable: Whether regime allows trading
            regime_name: Current market regime name

        Returns:
            QualityScore with detailed breakdown
        """
        # Ensure 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Use ML model if trained
        if self.is_trained and HAS_XGBOOST:
            ml_score, ml_confidence = self._predict_ml(features)
        else:
            ml_score, ml_confidence = None, 0.0

        # Always calculate rule-based components for breakdown
        breakdown = self._calculate_breakdown(features, regime_tradeable, regime_name)

        # Use ML score if available, otherwise sum breakdown
        if ml_score is not None:
            total_score = int(np.clip(ml_score, 0, 100))
        else:
            total_score = sum(breakdown.values())

        # If regime is not tradeable, cap score
        if not regime_tradeable:
            total_score = min(total_score, 40)

        return QualityScore(
            total_score=total_score,
            confluence_score=breakdown['confluence'],
            regime_score=breakdown['regime'],
            sentiment_score=breakdown['sentiment'],
            calendar_score=breakdown['calendar'],
            session_score=breakdown['session'],
            spread_score=breakdown['spread'],
            tradeable=total_score >= self.min_score and regime_tradeable,
            confidence=ml_confidence,
            breakdown=breakdown
        )

    def _predict_ml(self, features: np.ndarray) -> Tuple[float, float]:
        """Get ML prediction."""
        try:
            features_scaled = self.scaler.transform(features)
            prediction = self.model.predict(features_scaled)[0]

            # Estimate confidence from prediction variance
            # XGBoost doesn't have built-in uncertainty, so we use a heuristic
            confidence = min(1.0, 0.5 + abs(prediction - 50) / 100)

            return float(prediction), confidence

        except Exception as e:
            logger.warning(f"ML prediction failed: {e}")
            return None, 0.0

    def _calculate_breakdown(self, features: np.ndarray,
                            regime_tradeable: bool,
                            regime_name: str) -> Dict[str, int]:
        """Calculate score breakdown by component."""
        breakdown = {}

        # 1. Technical Confluence (0-40)
        breakdown['confluence'] = self._score_confluence(features)

        # 2. Regime Score (0-20)
        breakdown['regime'] = self._score_regime(features, regime_tradeable, regime_name)

        # 3. Sentiment Score (0-15)
        breakdown['sentiment'] = self._score_sentiment(features)

        # 4. Calendar Score (0-10)
        breakdown['calendar'] = self._score_calendar(features)

        # 5. Session Score (0-10)
        breakdown['session'] = self._score_session(features)

        # 6. Spread Score (0-5)
        breakdown['spread'] = self._score_spread(features)

        return breakdown

    def _score_confluence(self, features: np.ndarray) -> int:
        """Score technical confluence (0-40)."""
        score = 0

        # Get relevant features
        confluence_total = self._get_feature(features, 'confluence_total', -1)
        indicator_agreement = self._get_feature(features, 'indicator_agreement', -1)
        signal_alignment = self._get_feature(features, 'signal_alignment', -1)

        # EMA alignment
        ema_alignment = abs(self._get_feature(features, 'ema_alignment_score', -1))
        if ema_alignment > 0.8:
            score += 10
        elif ema_alignment > 0.5:
            score += 6
        elif ema_alignment > 0.2:
            score += 3

        # ADX trend strength
        adx_trend = self._get_feature(features, 'trend_quality', -1)
        score += int(min(10, adx_trend * 15))

        # Indicator agreement
        if indicator_agreement > 0:
            score += int(min(10, indicator_agreement * 12))

        # MACD momentum
        macd_confirm = self._get_feature(features, 'macd_trend_confirm', -1)
        if macd_confirm > 0.5:
            score += 5
        elif macd_confirm > 0:
            score += 2

        # RSI not extreme
        rsi_extreme = self._get_feature(features, 'rsi_extreme', -1)
        if rsi_extreme < 0.5:
            score += 5

        return min(40, score)

    def _score_regime(self, features: np.ndarray,
                     regime_tradeable: bool, regime_name: str) -> int:
        """Score market regime (0-20)."""
        if not regime_tradeable:
            return 0

        score = 10  # Base score for tradeable regime

        # Bonus for strong trend
        if regime_name == 'TREND_STRONG':
            score += 10
        elif regime_name == 'TREND_WEAK':
            score += 5
        elif regime_name == 'RANGING':
            score += 3  # Okay for mean reversion
        elif regime_name == 'HIGH_VOLATILITY':
            score += 0  # No bonus

        # Regime quality
        regime_quality = self._get_feature(features, 'regime_quality', -1)
        if regime_quality > 0:
            score = int(score * (0.5 + regime_quality * 0.5))

        return min(20, score)

    def _score_sentiment(self, features: np.ndarray) -> int:
        """Score sentiment alignment (0-15)."""
        score = 7  # Neutral base

        sentiment_combined = self._get_feature(features, 'news_sentiment_combined', -1)
        news_confidence = self._get_feature(features, 'news_confidence', -1)
        confluence_total = self._get_feature(features, 'confluence_total', -1)

        # Check alignment between sentiment and technical
        if sentiment_combined != 0 and confluence_total != 0:
            # Same direction
            if sentiment_combined * confluence_total > 0:
                alignment_bonus = min(8, abs(sentiment_combined * news_confidence) * 10)
                score += int(alignment_bonus)
            # Opposite direction
            else:
                score -= 3

        # News impact penalty
        news_impact = self._get_feature(features, 'news_impact_avg', -1)
        if news_impact > 0.7:
            score -= 2  # High impact news, be cautious

        return max(0, min(15, score))

    def _score_calendar(self, features: np.ndarray) -> int:
        """Score calendar risk (0-10)."""
        score = 10  # Start with full score

        event_risk = self._get_feature(features, 'event_risk_score', -1)
        is_pre_event = self._get_feature(features, 'is_pre_event', -1)
        is_post_event = self._get_feature(features, 'is_post_event', -1)
        high_impact_count = self._get_feature(features, 'high_impact_count_24h', -1)

        # Deduct for event risk
        if event_risk > 0:
            score -= int(event_risk * 8)

        # Heavy penalty for imminent high-impact event
        if is_pre_event > 0.5:
            score -= 5

        # Smaller penalty for post-event
        if is_post_event > 0.5:
            score -= 2

        # Multiple events
        if high_impact_count > 2:
            score -= 2

        return max(0, score)

    def _score_session(self, features: np.ndarray) -> int:
        """Score session quality (0-10)."""
        session_quality = self._get_feature(features, 'session_quality', -1)
        liquidity_score = self._get_feature(features, 'liquidity_score', -1)
        optimal_time = self._get_feature(features, 'optimal_trading_time', -1)

        if session_quality > 0:
            base_score = int(session_quality * 6)
        else:
            base_score = 3

        if liquidity_score > 0:
            base_score += int(liquidity_score * 4)

        # Weekend penalty
        is_week_end = self._get_feature(features, 'is_week_end', -1)
        if is_week_end > 0.5:
            base_score -= 3

        return max(0, min(10, base_score))

    def _score_spread(self, features: np.ndarray) -> int:
        """Score spread quality (0-5)."""
        spread_quality = self._get_feature(features, 'spread_quality', -1)
        spread_widening = self._get_feature(features, 'spread_widening', -1)

        if spread_quality > 0:
            score = int(spread_quality * 5)
        else:
            score = 3  # Default

        if spread_widening > 0.5:
            score -= 3

        return max(0, min(5, score))

    def _get_feature(self, features: np.ndarray, name: str, default_idx: int = -1) -> float:
        """Get feature value by name or index."""
        if hasattr(self, 'feature_names') and name in self.feature_names:
            idx = self.feature_names.index(name)
            return float(features[0, idx])
        elif default_idx >= 0 and features.shape[1] > default_idx:
            return float(features[0, default_idx])
        return 0.0

    def set_feature_names(self, names: List[str]):
        """Set feature names for lookup."""
        self.feature_names = names

    def save(self, path: str):
        """Save model to disk."""
        os.makedirs(path, exist_ok=True)

        if self.is_trained and self.model is not None:
            model_path = os.path.join(path, 'quality_scorer.pkl')
            scaler_path = os.path.join(path, 'quality_scaler.pkl')

            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)

            meta = {
                'feature_names': self.feature_names,
                'weights': self.weights,
                'min_score': self.min_score
            }
            meta_path = os.path.join(path, 'quality_meta.pkl')
            with open(meta_path, 'wb') as f:
                pickle.dump(meta, f)

            logger.info(f"QualityScorer saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk."""
        try:
            model_path = os.path.join(path, 'quality_scorer.pkl')
            scaler_path = os.path.join(path, 'quality_scaler.pkl')
            meta_path = os.path.join(path, 'quality_meta.pkl')

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)

                if os.path.exists(meta_path):
                    with open(meta_path, 'rb') as f:
                        meta = pickle.load(f)
                        self.feature_names = meta.get('feature_names', [])
                        self.weights.update(meta.get('weights', {}))
                        self.min_score = meta.get('min_score', 50)

                self.is_trained = True
                logger.info(f"QualityScorer loaded from {path}")
                return True

        except Exception as e:
            logger.error(f"Failed to load QualityScorer: {e}")

        return False

    def get_quality_label(self, score: int) -> str:
        """Get human-readable quality label."""
        if score >= 80:
            return "EXCELLENT"
        elif score >= 65:
            return "GOOD"
        elif score >= 50:
            return "ACCEPTABLE"
        elif score >= 35:
            return "POOR"
        else:
            return "AVOID"
