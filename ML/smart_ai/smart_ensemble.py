"""
Smart Ensemble - Combines all smart AI components for trading decisions
Integrates regime classification, quality scoring, no-trade detection, and direction prediction
"""

import numpy as np
import os
import logging
from typing import Dict, Tuple, Optional, List, Any
from datetime import datetime
from dataclasses import dataclass

from .collectors import NewsCollector, CalendarCollector, FundamentalCollector
from .features import SmartFeatureEngine
from .models import RegimeClassifier, QualityScorer, NoTradeDetector
from .models.regime_classifier import MarketRegime

# Import existing direction predictor if available
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from ensemble_model import EnsemblePredictor
    HAS_DIRECTION_MODEL = True
except ImportError:
    HAS_DIRECTION_MODEL = False

logger = logging.getLogger(__name__)


@dataclass
class SmartPrediction:
    """Complete smart prediction result."""
    # Direction prediction
    direction: str              # BUY, SELL, HOLD
    direction_confidence: float

    # Market regime
    market_regime: str          # TREND_STRONG, TREND_WEAK, RANGING, HIGH_VOLATILITY, CHOPPY
    regime_confidence: float

    # Trade quality
    trade_quality: int          # 0-100
    risk_level: str             # LOW, MEDIUM, HIGH, EXTREME

    # No-trade signal
    no_trade: bool
    no_trade_reason: str

    # Additional context
    sentiment_score: float      # -1 to 1
    event_risk: float          # 0 to 1
    suggested_score_adjustment: int  # -15 to +15

    # Raw scores
    quality_breakdown: Dict[str, int]
    model_scores: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'status': 'OK',
            'direction': self.direction,
            'direction_confidence': round(self.direction_confidence, 4),
            'market_regime': self.market_regime,
            'regime_confidence': round(self.regime_confidence, 4),
            'trade_quality': self.trade_quality,
            'risk_level': self.risk_level,
            'no_trade': self.no_trade,
            'no_trade_reason': self.no_trade_reason,
            'sentiment_score': round(self.sentiment_score, 4),
            'event_risk': round(self.event_risk, 4),
            'suggested_score_adjustment': self.suggested_score_adjustment,
            'quality_breakdown': self.quality_breakdown,
            'model_scores': {k: round(v, 4) for k, v in self.model_scores.items()}
        }


class SmartEnsemble:
    """
    Smart ensemble combining all AI components for professional trading decisions.

    Components:
    - Data Collectors: News, Calendar, Fundamental
    - Feature Engine: 150+ features
    - Regime Classifier: 5-class market regime
    - Quality Scorer: 0-100 trade quality
    - No-Trade Detector: When to avoid trading
    - Direction Predictor: BUY/SELL/HOLD (existing model)
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize smart ensemble.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}

        # Initialize collectors
        self.news_collector = NewsCollector(
            api_key=self.config.get('newsapi_key'),
            update_interval=self.config.get('news_update_interval', 300)
        )
        self.calendar_collector = CalendarCollector(
            update_interval=self.config.get('calendar_update_interval', 1800)
        )
        self.fundamental_collector = FundamentalCollector(
            api_key=self.config.get('fred_api_key'),
            update_interval=self.config.get('fundamental_update_interval', 3600)
        )

        # Initialize feature engine
        self.feature_engine = SmartFeatureEngine()

        # Initialize models
        self.regime_classifier = RegimeClassifier()
        self.quality_scorer = QualityScorer(min_score=self.config.get('min_quality', 50))
        self.no_trade_detector = NoTradeDetector()

        # Set feature names for all models
        feature_names = self.feature_engine.get_feature_names()
        self.regime_classifier.feature_names = feature_names
        self.quality_scorer.set_feature_names(feature_names)
        self.no_trade_detector.set_feature_names(feature_names)

        # Initialize direction predictor (existing model)
        self.direction_predictor = None
        if HAS_DIRECTION_MODEL:
            try:
                self.direction_predictor = EnsemblePredictor(
                    self.config.get('direction_model_config')
                )
            except Exception as e:
                logger.warning(f"Could not initialize direction predictor: {e}")

        # Statistics
        self.stats = {
            'predictions_made': 0,
            'no_trade_signals': 0,
            'regime_distribution': {r.name: 0 for r in MarketRegime},
            'avg_quality_score': 0,
            'start_time': datetime.now().isoformat()
        }

        logger.info("SmartEnsemble initialized")

    def start_collectors(self):
        """Start background data collection."""
        self.news_collector.start_background_updates()
        self.calendar_collector.start_background_updates()
        self.fundamental_collector.start_background_updates()
        logger.info("Data collectors started")

    def stop_collectors(self):
        """Stop background data collection."""
        self.news_collector.stop_background_updates()
        self.calendar_collector.stop_background_updates()
        self.fundamental_collector.stop_background_updates()
        logger.info("Data collectors stopped")

    def predict(self, raw_features: Dict[str, float],
                symbol: str,
                spread: float = 0.0) -> SmartPrediction:
        """
        Make smart prediction for trading.

        Args:
            raw_features: Raw indicator data from MQL5
            symbol: Trading symbol (e.g., 'EURUSD')
            spread: Current spread in points

        Returns:
            SmartPrediction with comprehensive analysis
        """
        timestamp = datetime.now()

        # 1. Get external data
        sentiment_features = self.news_collector.get_features(symbol)
        calendar_features = self.calendar_collector.get_features(symbol)
        fundamental_features = self.fundamental_collector.get_features(symbol)

        # 2. Create comprehensive features
        features = self.feature_engine.create_features(
            raw_data=raw_features,
            sentiment_features=sentiment_features,
            calendar_features=calendar_features,
            fundamental_features=fundamental_features,
            symbol=symbol,
            spread=spread,
            timestamp=timestamp
        )

        # 3. Get regime classification
        regime_info = self.regime_classifier.predict(features)

        # 4. Get quality score
        quality_score = self.quality_scorer.score(
            features,
            regime_tradeable=regime_info.tradeable,
            regime_name=regime_info.regime.name
        )

        # 5. Get no-trade detection
        no_trade_signal = self.no_trade_detector.detect(
            features,
            symbol=symbol,
            quality_score=quality_score.total_score,
            regime_tradeable=regime_info.tradeable,
            regime_name=regime_info.regime.name
        )

        # 6. Get direction prediction
        direction, direction_conf, model_scores = self._predict_direction(
            raw_features, symbol, features
        )

        # 7. Calculate suggested score adjustment
        score_adjustment = self._calculate_score_adjustment(
            direction=direction,
            direction_confidence=direction_conf,
            regime_info=regime_info,
            quality_score=quality_score,
            no_trade=no_trade_signal.should_avoid
        )

        # 8. Override direction if no-trade signal
        if no_trade_signal.should_avoid:
            direction = 'HOLD'
            score_adjustment = min(score_adjustment, -10)

        # Update statistics
        self._update_stats(regime_info, quality_score, no_trade_signal)

        # Build prediction
        return SmartPrediction(
            direction=direction,
            direction_confidence=direction_conf,
            market_regime=regime_info.regime.name,
            regime_confidence=regime_info.confidence,
            trade_quality=quality_score.total_score,
            risk_level=no_trade_signal.risk_level,
            no_trade=no_trade_signal.should_avoid,
            no_trade_reason=no_trade_signal.recommendation if no_trade_signal.should_avoid else "",
            sentiment_score=sentiment_features.get('news_sentiment_combined', 0),
            event_risk=calendar_features.get('event_risk_score', 0),
            suggested_score_adjustment=score_adjustment,
            quality_breakdown=quality_score.breakdown,
            model_scores=model_scores
        )

    def _predict_direction(self, raw_features: Dict[str, float],
                          symbol: str,
                          features: np.ndarray) -> Tuple[str, float, Dict]:
        """Get direction prediction from existing model or features."""
        model_scores = {}

        # Use existing direction predictor if available
        if self.direction_predictor is not None:
            try:
                direction, confidence, details = self.direction_predictor.predict(
                    raw_features, symbol
                )
                model_scores = details.get('model_scores', {})
                return direction, confidence, model_scores
            except Exception as e:
                logger.warning(f"Direction predictor error: {e}")

        # Fallback to feature-based direction
        return self._direction_from_features(features)

    def _direction_from_features(self, features: np.ndarray) -> Tuple[str, float, Dict]:
        """Calculate direction from features when no ML model available."""
        if features.ndim == 1:
            features = features.reshape(1, -1)

        feature_names = self.feature_engine.get_feature_names()

        # Get relevant features
        def get_feat(name):
            if name in feature_names:
                return features[0, feature_names.index(name)]
            return 0.0

        # Collect signals
        signals = []

        # EMA signal
        ema_align = get_feat('ema_alignment_score')
        if ema_align > 0.5:
            signals.append(1)
        elif ema_align < -0.5:
            signals.append(-1)
        else:
            signals.append(0)

        # ADX/DI signal
        di_spread = get_feat('di_spread')
        adx_norm = get_feat('adx_normalized')
        if adx_norm > 0.2 and di_spread > 0.1:
            signals.append(1)
        elif adx_norm > 0.2 and di_spread < -0.1:
            signals.append(-1)
        else:
            signals.append(0)

        # MACD signal
        macd_hist = get_feat('macd_histogram_positive')
        if macd_hist > 0.5:
            signals.append(1)
        elif macd_hist < 0.5:
            signals.append(-1)
        else:
            signals.append(0)

        # RSI signal
        rsi_norm = get_feat('rsi_normalized')
        if 0.1 < rsi_norm < 0.4:
            signals.append(1)  # Bullish but not overbought
        elif -0.4 < rsi_norm < -0.1:
            signals.append(-1)  # Bearish but not oversold
        else:
            signals.append(0)

        # Calculate consensus
        avg_signal = np.mean(signals)
        agreement = sum(1 for s in signals if s == np.sign(avg_signal)) / len(signals)

        if avg_signal > 0.3:
            direction = 'BUY'
        elif avg_signal < -0.3:
            direction = 'SELL'
        else:
            direction = 'HOLD'

        confidence = abs(avg_signal) * agreement

        return direction, min(0.9, confidence), {'feature_based': True}

    def _calculate_score_adjustment(self, direction: str, direction_confidence: float,
                                   regime_info, quality_score, no_trade: bool) -> int:
        """Calculate score adjustment for MQL5 confluence system."""
        max_boost = 15

        if no_trade:
            return -max_boost

        if direction == 'HOLD':
            return -int(max_boost * 0.5)

        # Base adjustment from direction confidence
        if direction_confidence > 0.85:
            adjustment = max_boost
        elif direction_confidence > 0.75:
            adjustment = int(max_boost * 0.75)
        elif direction_confidence > 0.65:
            adjustment = int(max_boost * 0.5)
        else:
            adjustment = 0

        # Modify based on regime
        if regime_info.regime == MarketRegime.TREND_STRONG:
            adjustment = int(adjustment * 1.2)
        elif regime_info.regime == MarketRegime.CHOPPY:
            adjustment = -max_boost
        elif regime_info.regime == MarketRegime.HIGH_VOLATILITY:
            adjustment = int(adjustment * 0.7)

        # Modify based on quality
        quality_ratio = quality_score.total_score / 100
        adjustment = int(adjustment * quality_ratio)

        return max(-max_boost, min(max_boost, adjustment))

    def _update_stats(self, regime_info, quality_score, no_trade_signal):
        """Update internal statistics."""
        self.stats['predictions_made'] += 1

        if no_trade_signal.should_avoid:
            self.stats['no_trade_signals'] += 1

        self.stats['regime_distribution'][regime_info.regime.name] += 1

        # Running average of quality
        n = self.stats['predictions_made']
        old_avg = self.stats['avg_quality_score']
        self.stats['avg_quality_score'] = old_avg + (quality_score.total_score - old_avg) / n

    def load_models(self, path: str) -> bool:
        """Load all models from disk."""
        success = True

        regime_path = os.path.join(path, 'regime')
        if os.path.exists(regime_path):
            if not self.regime_classifier.load(regime_path):
                logger.warning("Failed to load regime classifier")
                success = False

        quality_path = os.path.join(path, 'quality')
        if os.path.exists(quality_path):
            if not self.quality_scorer.load(quality_path):
                logger.warning("Failed to load quality scorer")
                success = False

        no_trade_path = os.path.join(path, 'no_trade')
        if os.path.exists(no_trade_path):
            if not self.no_trade_detector.load(no_trade_path):
                logger.warning("Failed to load no-trade detector")
                success = False

        # Load direction predictor
        if self.direction_predictor is not None:
            direction_path = os.path.join(path, '..', 'saved_models')
            if os.path.exists(direction_path):
                self.direction_predictor.load_models(direction_path)

        return success

    def save_models(self, path: str):
        """Save all models to disk."""
        os.makedirs(path, exist_ok=True)

        self.regime_classifier.save(os.path.join(path, 'regime'))
        self.quality_scorer.save(os.path.join(path, 'quality'))
        self.no_trade_detector.save(os.path.join(path, 'no_trade'))

        logger.info(f"Smart models saved to {path}")

    def get_status(self) -> Dict[str, Any]:
        """Get ensemble status."""
        return {
            'stats': self.stats,
            'collectors': {
                'news': self.news_collector.get_stats(),
                'calendar': self.calendar_collector.get_stats(),
                'fundamental': self.fundamental_collector.get_stats()
            },
            'models': {
                'regime_classifier': self.regime_classifier.is_trained,
                'quality_scorer': self.quality_scorer.is_trained,
                'no_trade_detector': self.no_trade_detector.is_trained,
                'direction_predictor': self.direction_predictor is not None
            },
            'feature_count': self.feature_engine.get_feature_count()
        }

    def get_market_overview(self, symbol: str) -> Dict[str, Any]:
        """Get current market overview for a symbol."""
        return {
            'sentiment': self.news_collector.get_sentiment_summary(),
            'calendar': self.calendar_collector.get_calendar_summary(),
            'fundamentals': self.fundamental_collector.get_fundamental_summary(),
            'next_event': self.calendar_collector.get_next_high_impact(symbol)
        }
