"""
No Trade Detector - Detects conditions when trading should be avoided
Combines ML classification with rule-based safeguards
"""

import numpy as np
import os
import pickle
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

logger = logging.getLogger(__name__)


class NoTradeReason(Enum):
    """Reasons for avoiding trading."""
    NONE = 0                    # OK to trade
    HIGH_IMPACT_NEWS = 1        # High-impact news < 1 hour
    CHOPPY_MARKET = 2           # Market is choppy/ranging poorly
    SPREAD_TOO_WIDE = 3         # Spread > 2x normal
    BAD_SESSION = 4             # Unfavorable trading session
    EXTREME_VOLATILITY = 5      # ATR spike > 3x average
    CONFLICTING_SIGNALS = 6     # Timeframes/indicators conflict
    LOW_QUALITY_SCORE = 7       # Quality score too low
    WEEKEND_CLOSE = 8           # Close to market close
    POST_NEWS_VOLATILITY = 9    # Just after major news
    MULTIPLE_REASONS = 10       # Multiple conditions triggered


@dataclass
class NoTradeSignal:
    """No-trade detection result."""
    should_avoid: bool
    primary_reason: NoTradeReason
    all_reasons: List[NoTradeReason]
    confidence: float
    risk_level: str             # LOW, MEDIUM, HIGH, EXTREME
    details: Dict[str, any]
    recommendation: str


class NoTradeDetector:
    """
    Detects unfavorable trading conditions using ML + rules.

    The AI will say "don't trade" when:
    1. High-impact news < 1 hour away
    2. Market regime is CHOPPY
    3. Spread > 2x normal
    4. Unfavorable session (e.g., Asia for EUR pairs)
    5. Extreme volatility (ATR spike > 3x)
    6. Conflicting signals between timeframes
    """

    def __init__(self):
        """Initialize no-trade detector."""
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names = []

        # Thresholds for rule-based detection
        self.thresholds = {
            'news_hours_threshold': 1.0,        # Hours before news
            'spread_multiplier': 2.0,           # Max spread vs normal
            'volatility_spike': 3.0,            # ATR spike threshold
            'signal_conflict_threshold': 0.4,   # Min agreement for trade
            'quality_min': 50,                  # Min quality score
            'session_quality_min': 0.4,         # Min session quality
            'event_risk_max': 0.8,              # Max event risk
            'post_news_hours': 2.0              # Hours after news
        }

        # Pair-session rules (pairs that shouldn't trade in certain sessions)
        self.bad_sessions = {
            'EURUSD': ['ASIA'],
            'GBPUSD': ['ASIA'],
            'EURGBP': ['ASIA', 'NEW_YORK'],
            'USDJPY': [],  # OK in all sessions
            'AUDUSD': ['LONDON'],
            'NZDUSD': ['LONDON']
        }

        if HAS_SKLEARN:
            self._init_model()

    def _init_model(self):
        """Initialize RandomForest classifier."""
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=3,
            class_weight='balanced',  # Handle imbalanced data
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        logger.info("NoTradeDetector model initialized")

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[List[str]] = None) -> Dict:
        """
        Train the no-trade detector.

        Args:
            X: Feature matrix
            y: Binary labels (0 = trade OK, 1 = avoid trade)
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

            # Calculate metrics
            train_accuracy = self.model.score(X_scaled, y)

            # Get feature importance
            importance = self.model.feature_importances_
            if feature_names and len(feature_names) == X.shape[1]:
                importance_pairs = list(zip(feature_names, importance))
                importance_pairs.sort(key=lambda x: x[1], reverse=True)
                top_features = importance_pairs[:10]
            else:
                top_features = []

            # Class distribution
            unique, counts = np.unique(y, return_counts=True)
            class_dist = dict(zip(unique.astype(int).tolist(), counts.tolist()))

            logger.info(f"NoTradeDetector trained - Accuracy: {train_accuracy:.2%}")

            return {
                'accuracy': float(train_accuracy),
                'n_samples': len(y),
                'class_distribution': class_dist,
                'top_features': top_features
            }

        except Exception as e:
            logger.error(f"Training error: {e}")
            return {'error': str(e)}

    def detect(self, features: np.ndarray,
               symbol: str = 'EURUSD',
               quality_score: int = 50,
               regime_tradeable: bool = True,
               regime_name: str = 'TREND_WEAK') -> NoTradeSignal:
        """
        Detect if trading should be avoided.

        Args:
            features: Feature vector
            symbol: Trading symbol
            quality_score: Quality score from QualityScorer
            regime_tradeable: Whether regime allows trading
            regime_name: Current market regime

        Returns:
            NoTradeSignal with detection result
        """
        # Ensure 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Collect all reasons
        reasons = []
        details = {}

        # 1. ML-based detection
        ml_avoid = False
        ml_confidence = 0.0
        if self.is_trained and HAS_SKLEARN:
            ml_avoid, ml_confidence = self._predict_ml(features)
            if ml_avoid:
                reasons.append(NoTradeReason.MULTIPLE_REASONS)
                details['ml_confidence'] = ml_confidence

        # 2. Rule-based detection
        rule_reasons = self._detect_by_rules(features, symbol, quality_score,
                                            regime_tradeable, regime_name)
        reasons.extend(rule_reasons['reasons'])
        details.update(rule_reasons['details'])

        # Determine final decision
        should_avoid = len(reasons) > 0

        # Get primary reason (most critical)
        if reasons:
            primary_reason = self._get_primary_reason(reasons)
        else:
            primary_reason = NoTradeReason.NONE

        # Calculate overall confidence
        if ml_confidence > 0:
            confidence = ml_confidence
        else:
            confidence = min(0.95, 0.3 + len(reasons) * 0.2)

        # Determine risk level
        risk_level = self._determine_risk_level(reasons, details)

        # Generate recommendation
        recommendation = self._generate_recommendation(
            should_avoid, primary_reason, reasons, details
        )

        return NoTradeSignal(
            should_avoid=should_avoid,
            primary_reason=primary_reason,
            all_reasons=list(set(reasons)),
            confidence=confidence,
            risk_level=risk_level,
            details=details,
            recommendation=recommendation
        )

    def _predict_ml(self, features: np.ndarray) -> Tuple[bool, float]:
        """ML-based prediction."""
        try:
            features_scaled = self.scaler.transform(features)
            prediction = self.model.predict(features_scaled)[0]
            proba = self.model.predict_proba(features_scaled)[0]

            return bool(prediction), float(max(proba))

        except Exception as e:
            logger.warning(f"ML prediction failed: {e}")
            return False, 0.0

    def _detect_by_rules(self, features: np.ndarray, symbol: str,
                        quality_score: int, regime_tradeable: bool,
                        regime_name: str) -> Dict:
        """Rule-based detection."""
        reasons = []
        details = {}

        # 1. Check high-impact news
        hours_to_news = min(
            self._get_feature(features, 'hours_to_high_impact_base', 168),
            self._get_feature(features, 'hours_to_high_impact_quote', 168)
        )
        if hours_to_news < self.thresholds['news_hours_threshold']:
            reasons.append(NoTradeReason.HIGH_IMPACT_NEWS)
            details['hours_to_news'] = hours_to_news

        # 2. Check for choppy market
        if not regime_tradeable or regime_name == 'CHOPPY':
            reasons.append(NoTradeReason.CHOPPY_MARKET)
            details['regime'] = regime_name

        # 3. Check spread
        spread_widening = self._get_feature(features, 'spread_widening', 0)
        spread_quality = self._get_feature(features, 'spread_quality', 1)
        if spread_widening > 0.5 or spread_quality < 0.3:
            reasons.append(NoTradeReason.SPREAD_TOO_WIDE)
            details['spread_quality'] = spread_quality

        # 4. Check session
        session_quality = self._get_feature(features, 'session_quality', 0.5)
        current_session = self._get_current_session(features)
        pair_base = symbol[:6] if len(symbol) >= 6 else symbol

        if session_quality < self.thresholds['session_quality_min']:
            if pair_base in self.bad_sessions:
                if current_session in self.bad_sessions[pair_base]:
                    reasons.append(NoTradeReason.BAD_SESSION)
                    details['session'] = current_session
                    details['session_quality'] = session_quality

        # 5. Check extreme volatility
        volatility_ratio = self._get_feature(features, 'relative_volatility', 1)
        volatility_spike = self._get_feature(features, 'volatility_spike', 0)
        if volatility_ratio > self.thresholds['volatility_spike'] or volatility_spike > 0.5:
            reasons.append(NoTradeReason.EXTREME_VOLATILITY)
            details['volatility_ratio'] = volatility_ratio

        # 6. Check signal conflicts
        indicator_agreement = self._get_feature(features, 'indicator_agreement', 0.5)
        signal_alignment = self._get_feature(features, 'signal_alignment', 0)
        if indicator_agreement < self.thresholds['signal_conflict_threshold']:
            reasons.append(NoTradeReason.CONFLICTING_SIGNALS)
            details['indicator_agreement'] = indicator_agreement

        # 7. Check quality score
        if quality_score < self.thresholds['quality_min']:
            reasons.append(NoTradeReason.LOW_QUALITY_SCORE)
            details['quality_score'] = quality_score

        # 8. Check weekend close
        is_week_end = self._get_feature(features, 'is_week_end', 0)
        time_to_close = self._get_feature(features, 'time_to_session_close', 1)
        if is_week_end > 0.5 and time_to_close < 0.1:
            reasons.append(NoTradeReason.WEEKEND_CLOSE)
            details['time_to_close'] = time_to_close

        # 9. Check post-news volatility
        is_post_event = self._get_feature(features, 'is_post_event', 0)
        if is_post_event > 0.5:
            reasons.append(NoTradeReason.POST_NEWS_VOLATILITY)
            details['is_post_event'] = is_post_event

        return {'reasons': reasons, 'details': details}

    def _get_feature(self, features: np.ndarray, name: str, default: float) -> float:
        """Get feature value by name or return default."""
        if hasattr(self, 'feature_names') and name in self.feature_names:
            idx = self.feature_names.index(name)
            return float(features[0, idx])
        return default

    def _get_current_session(self, features: np.ndarray) -> str:
        """Determine current trading session from features."""
        is_asian = self._get_feature(features, 'is_asian_session', 0)
        is_london = self._get_feature(features, 'is_london_session', 0)
        is_newyork = self._get_feature(features, 'is_newyork_session', 0)
        is_overlap = self._get_feature(features, 'is_session_overlap', 0)

        if is_overlap > 0.5:
            return 'OVERLAP'
        elif is_london > 0.5:
            return 'LONDON'
        elif is_newyork > 0.5:
            return 'NEW_YORK'
        elif is_asian > 0.5:
            return 'ASIA'
        return 'OFF_HOURS'

    def _get_primary_reason(self, reasons: List[NoTradeReason]) -> NoTradeReason:
        """Get the most important reason."""
        # Priority order (most critical first)
        priority = [
            NoTradeReason.HIGH_IMPACT_NEWS,
            NoTradeReason.EXTREME_VOLATILITY,
            NoTradeReason.CHOPPY_MARKET,
            NoTradeReason.SPREAD_TOO_WIDE,
            NoTradeReason.CONFLICTING_SIGNALS,
            NoTradeReason.POST_NEWS_VOLATILITY,
            NoTradeReason.BAD_SESSION,
            NoTradeReason.LOW_QUALITY_SCORE,
            NoTradeReason.WEEKEND_CLOSE,
            NoTradeReason.MULTIPLE_REASONS
        ]

        for reason in priority:
            if reason in reasons:
                return reason

        return reasons[0] if reasons else NoTradeReason.NONE

    def _determine_risk_level(self, reasons: List[NoTradeReason],
                             details: Dict) -> str:
        """Determine overall risk level."""
        if not reasons:
            return 'LOW'

        high_risk_reasons = [
            NoTradeReason.HIGH_IMPACT_NEWS,
            NoTradeReason.EXTREME_VOLATILITY,
            NoTradeReason.CHOPPY_MARKET
        ]

        high_risk_count = sum(1 for r in reasons if r in high_risk_reasons)

        if high_risk_count >= 2 or len(reasons) >= 4:
            return 'EXTREME'
        elif high_risk_count >= 1 or len(reasons) >= 2:
            return 'HIGH'
        elif len(reasons) >= 1:
            return 'MEDIUM'
        return 'LOW'

    def _generate_recommendation(self, should_avoid: bool,
                                primary_reason: NoTradeReason,
                                reasons: List[NoTradeReason],
                                details: Dict) -> str:
        """Generate human-readable recommendation."""
        if not should_avoid:
            return "Market conditions favorable for trading"

        # Format hours safely
        hours_to_news = details.get('hours_to_news', 0)
        hours_str = f"{hours_to_news:.1f}" if isinstance(hours_to_news, (int, float)) else str(hours_to_news)

        # Format quality score safely
        quality_score = details.get('quality_score', 0)
        quality_str = f"{quality_score}" if isinstance(quality_score, (int, float)) else str(quality_score)

        recommendations = {
            NoTradeReason.HIGH_IMPACT_NEWS: f"Wait until after news release (in {hours_str}h)",
            NoTradeReason.CHOPPY_MARKET: "Market is choppy - wait for clearer trend",
            NoTradeReason.SPREAD_TOO_WIDE: "Spread is abnormally wide - wait for normalization",
            NoTradeReason.BAD_SESSION: f"Avoid trading {details.get('session', 'this session')} for this pair",
            NoTradeReason.EXTREME_VOLATILITY: "Extreme volatility - reduce size or wait",
            NoTradeReason.CONFLICTING_SIGNALS: "Indicators are conflicting - wait for alignment",
            NoTradeReason.LOW_QUALITY_SCORE: f"Setup quality too low ({quality_str}/100)",
            NoTradeReason.WEEKEND_CLOSE: "Market closing soon - avoid new positions",
            NoTradeReason.POST_NEWS_VOLATILITY: "Recent news event - wait for volatility to settle",
            NoTradeReason.MULTIPLE_REASONS: f"Multiple risk factors present ({len(reasons)})"
        }

        return recommendations.get(primary_reason, "Trading not recommended")

    def set_feature_names(self, names: List[str]):
        """Set feature names for lookup."""
        self.feature_names = names

    def save(self, path: str):
        """Save model to disk."""
        os.makedirs(path, exist_ok=True)

        if self.is_trained and self.model is not None:
            model_path = os.path.join(path, 'no_trade_detector.pkl')
            scaler_path = os.path.join(path, 'no_trade_scaler.pkl')

            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)

            meta = {
                'feature_names': self.feature_names,
                'thresholds': self.thresholds,
                'bad_sessions': self.bad_sessions
            }
            meta_path = os.path.join(path, 'no_trade_meta.pkl')
            with open(meta_path, 'wb') as f:
                pickle.dump(meta, f)

            logger.info(f"NoTradeDetector saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk."""
        try:
            model_path = os.path.join(path, 'no_trade_detector.pkl')
            scaler_path = os.path.join(path, 'no_trade_scaler.pkl')
            meta_path = os.path.join(path, 'no_trade_meta.pkl')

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
                        self.bad_sessions.update(meta.get('bad_sessions', {}))

                self.is_trained = True
                logger.info(f"NoTradeDetector loaded from {path}")
                return True

        except Exception as e:
            logger.error(f"Failed to load NoTradeDetector: {e}")

        return False
