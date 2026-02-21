"""
Smart Ensemble - Combines all smart AI components for trading decisions
Integrates regime classification, quality scoring, no-trade detection, direction prediction,
and expert trading modules (SMC, Order Flow, COT, Correlations, etc.)
"""

import numpy as np
import pandas as pd
import os
import logging
from typing import Dict, Tuple, Optional, List, Any
from datetime import datetime
from dataclasses import dataclass, field

from .collectors import NewsCollector, CalendarCollector, FundamentalCollector
from .features import SmartFeatureEngine
from .models import RegimeClassifier, QualityScorer, NoTradeDetector
from .models.regime_classifier import MarketRegime

# Import expert modules
try:
    from .experts import ExpertFeatureEngine
    EXPERT_AVAILABLE = True
except ImportError:
    EXPERT_AVAILABLE = False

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

    # Expert analysis (optional)
    expert_consensus: str = 'neutral'  # bullish, bearish, neutral
    expert_confidence: float = 0.0
    smc_bias: str = 'neutral'
    orderflow_bias: str = 'neutral'
    cot_bias: str = 'neutral'
    correlation_bias: str = 'neutral'
    retail_contrarian: str = 'neutral'
    execution_quality: float = 0.5
    expert_no_trade_signals: List[str] = field(default_factory=list)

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
            'model_scores': {k: round(v, 4) for k, v in self.model_scores.items()},
            # Expert analysis
            'expert_consensus': self.expert_consensus,
            'expert_confidence': round(self.expert_confidence, 4),
            'smc_bias': self.smc_bias,
            'orderflow_bias': self.orderflow_bias,
            'cot_bias': self.cot_bias,
            'correlation_bias': self.correlation_bias,
            'retail_contrarian': self.retail_contrarian,
            'execution_quality': round(self.execution_quality, 4),
            'expert_no_trade_signals': self.expert_no_trade_signals
        }


class SmartEnsemble:
    """
    Smart ensemble combining all AI components for professional trading decisions.

    Components:
    - Data Collectors: News, Calendar, Fundamental
    - Feature Engine: 250+ features (150 base + 100+ expert)
    - Regime Classifier: 5-class market regime
    - Quality Scorer: 0-100 trade quality
    - No-Trade Detector: When to avoid trading
    - Direction Predictor: BUY/SELL/HOLD (existing model)
    - Expert Modules: SMC, Order Flow, COT, Correlations, Seasonality,
                      Retail Sentiment, Position Management, Execution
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

        # Initialize feature engine with expert features
        account_balance = self.config.get('account_balance', 10000.0)
        self.feature_engine = SmartFeatureEngine(
            enable_expert_features=self.config.get('enable_expert', True),
            account_balance=account_balance
        )

        # Initialize expert engine directly for analysis
        self.expert_engine = None
        if EXPERT_AVAILABLE and self.config.get('enable_expert', True):
            try:
                self.expert_engine = ExpertFeatureEngine(account_balance=account_balance)
                logger.info("Expert modules enabled (SMC, Order Flow, COT, etc.)")
            except Exception as e:
                logger.warning(f"Could not initialize expert engine: {e}")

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

        # OHLCV cache for expert analysis
        self._ohlcv_cache: Dict[str, pd.DataFrame] = {}

        # Statistics
        self.stats = {
            'predictions_made': 0,
            'no_trade_signals': 0,
            'regime_distribution': {r.name: 0 for r in MarketRegime},
            'avg_quality_score': 0,
            'start_time': datetime.now().isoformat(),
            'expert_consensus_distribution': {'bullish': 0, 'bearish': 0, 'neutral': 0}
        }

        logger.info("SmartEnsemble initialized with expert trading modules")

    def start_collectors(self, symbols: Optional[List[str]] = None):
        """Start background data collection."""
        if symbols is None:
            symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']

        self.news_collector.start_background_updates()
        self.calendar_collector.start_background_updates()
        self.fundamental_collector.start_background_updates()

        # Start expert updates
        if self.expert_engine:
            self.expert_engine.start_background_updates(symbols)
        if self.feature_engine.expert_features_enabled:
            self.feature_engine.start_expert_updates(symbols)

        logger.info("Data collectors and expert modules started")

    def stop_collectors(self):
        """Stop background data collection."""
        self.news_collector.stop_background_updates()
        self.calendar_collector.stop_background_updates()
        self.fundamental_collector.stop_background_updates()

        # Stop expert updates
        if self.expert_engine:
            self.expert_engine.stop_background_updates()
        if self.feature_engine.expert_features_enabled:
            self.feature_engine.stop_expert_updates()

        logger.info("Data collectors and expert modules stopped")

    def predict(self, raw_features: Dict[str, float],
                symbol: str,
                spread: float = 0.0,
                ohlcv: Optional[pd.DataFrame] = None) -> SmartPrediction:
        """
        Make smart prediction for trading.

        Args:
            raw_features: Raw indicator data from MQL5
            symbol: Trading symbol (e.g., 'EURUSD')
            spread: Current spread in points
            ohlcv: Optional OHLCV DataFrame for expert analysis

        Returns:
            SmartPrediction with comprehensive analysis
        """
        timestamp = datetime.now()

        # 1. Get external data
        sentiment_features = self.news_collector.get_features(symbol)
        calendar_features = self.calendar_collector.get_features(symbol)
        fundamental_features = self.fundamental_collector.get_features(symbol)

        # Update OHLCV cache if provided
        if ohlcv is not None:
            self._ohlcv_cache[symbol] = ohlcv
        elif symbol not in self._ohlcv_cache:
            # Create minimal OHLCV from raw features
            self._ohlcv_cache[symbol] = pd.DataFrame({
                'open': [raw_features.get('price_open', raw_features.get('price_close', 0))],
                'high': [raw_features.get('price_high', raw_features.get('price_close', 0))],
                'low': [raw_features.get('price_low', raw_features.get('price_close', 0))],
                'close': [raw_features.get('price_close', 0)],
                'volume': [raw_features.get('volume', 1000)]
            })

        # 2. Create comprehensive features (including expert features)
        features = self.feature_engine.create_features(
            raw_data=raw_features,
            sentiment_features=sentiment_features,
            calendar_features=calendar_features,
            fundamental_features=fundamental_features,
            symbol=symbol,
            spread=spread,
            timestamp=timestamp,
            ohlcv=self._ohlcv_cache.get(symbol),
            include_expert=True
        )

        # 3. Get expert analysis
        expert_analysis = self._get_expert_analysis(
            symbol, raw_features, spread
        )

        # 4. Get regime classification
        regime_info = self.regime_classifier.predict(features)

        # 5. Get quality score
        quality_score = self.quality_scorer.score(
            features,
            regime_tradeable=regime_info.tradeable,
            regime_name=regime_info.regime.name
        )

        # 6. Get no-trade detection
        no_trade_signal = self.no_trade_detector.detect(
            features,
            symbol=symbol,
            quality_score=quality_score.total_score,
            regime_tradeable=regime_info.tradeable,
            regime_name=regime_info.regime.name
        )

        # 7. Get direction prediction
        direction, direction_conf, model_scores = self._predict_direction(
            raw_features, symbol, features, expert_analysis
        )

        # 8. Calculate suggested score adjustment
        score_adjustment = self._calculate_score_adjustment(
            direction=direction,
            direction_confidence=direction_conf,
            regime_info=regime_info,
            quality_score=quality_score,
            no_trade=no_trade_signal.should_avoid,
            expert_analysis=expert_analysis
        )

        # 9. Check expert no-trade signals
        expert_no_trade = []
        if expert_analysis:
            expert_no_trade = expert_analysis.get('no_trade_signals', [])
            if expert_no_trade and not no_trade_signal.should_avoid:
                # Expert signals override
                no_trade_signal.should_avoid = True
                no_trade_signal.recommendation = "; ".join(expert_no_trade[:2])

        # 10. Override direction if no-trade signal
        if no_trade_signal.should_avoid:
            direction = 'HOLD'
            score_adjustment = min(score_adjustment, -10)

        # Update statistics
        self._update_stats(regime_info, quality_score, no_trade_signal, expert_analysis)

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
            model_scores=model_scores,
            # Expert fields
            expert_consensus=expert_analysis.get('consensus', 'neutral') if expert_analysis else 'neutral',
            expert_confidence=expert_analysis.get('confidence', 0) if expert_analysis else 0,
            smc_bias=expert_analysis.get('smc_bias', 'neutral') if expert_analysis else 'neutral',
            orderflow_bias=expert_analysis.get('orderflow_bias', 'neutral') if expert_analysis else 'neutral',
            cot_bias=expert_analysis.get('cot_bias', 'neutral') if expert_analysis else 'neutral',
            correlation_bias=expert_analysis.get('correlation_bias', 'neutral') if expert_analysis else 'neutral',
            retail_contrarian=expert_analysis.get('contrarian_signal', 'neutral') if expert_analysis else 'neutral',
            execution_quality=expert_analysis.get('execution_quality', 0.5) if expert_analysis else 0.5,
            expert_no_trade_signals=expert_no_trade
        )

    def _get_expert_analysis(self, symbol: str, raw_features: Dict[str, float],
                            spread: float) -> Optional[Dict[str, Any]]:
        """Get expert analysis if available."""
        if not self.expert_engine:
            return None

        try:
            ohlcv = self._ohlcv_cache.get(symbol)
            if ohlcv is None:
                return None

            analysis = self.expert_engine.analyze(
                symbol=symbol,
                ohlcv=ohlcv,
                current_price=raw_features.get('price_close', 0),
                current_spread=spread,
                current_volume=raw_features.get('volume', 1.0),
                avg_volume=raw_features.get('avg_volume', 1.0),
                atr=raw_features.get('atr_value', 0.001),
                avg_atr=raw_features.get('avg_atr', 0.001)
            )

            return {
                'consensus': analysis.expert_consensus,
                'confidence': analysis.expert_confidence,
                'smc_bias': analysis.smc_bias,
                'orderflow_bias': analysis.orderflow_bias,
                'cot_bias': analysis.cot_bias,
                'correlation_bias': analysis.correlation_bias,
                'contrarian_signal': analysis.contrarian_signal,
                'execution_quality': analysis.execution_quality,
                'session_quality': analysis.session_quality,
                'no_trade_signals': analysis.no_trade_signals
            }

        except Exception as e:
            logger.warning(f"Expert analysis error: {e}")
            return None

    def _predict_direction(self, raw_features: Dict[str, float],
                          symbol: str,
                          features: np.ndarray,
                          expert_analysis: Optional[Dict] = None) -> Tuple[str, float, Dict]:
        """Get direction prediction from existing model or features."""
        model_scores = {}

        # Use existing direction predictor if available
        if self.direction_predictor is not None:
            try:
                direction, confidence, details = self.direction_predictor.predict(
                    raw_features, symbol
                )
                model_scores = details.get('model_scores', {})

                # Adjust confidence based on expert consensus
                if expert_analysis:
                    expert_consensus = expert_analysis.get('consensus', 'neutral')
                    expert_conf = expert_analysis.get('confidence', 0)

                    # If expert agrees, boost confidence
                    if (direction == 'BUY' and expert_consensus == 'bullish') or \
                       (direction == 'SELL' and expert_consensus == 'bearish'):
                        confidence = min(0.95, confidence + expert_conf * 0.1)
                        model_scores['expert_boost'] = expert_conf * 0.1
                    # If expert disagrees, reduce confidence
                    elif (direction == 'BUY' and expert_consensus == 'bearish') or \
                         (direction == 'SELL' and expert_consensus == 'bullish'):
                        confidence = max(0.3, confidence - expert_conf * 0.15)
                        model_scores['expert_penalty'] = -expert_conf * 0.15

                return direction, confidence, model_scores
            except Exception as e:
                logger.warning(f"Direction predictor error: {e}")

        # Fallback to feature-based direction with expert input
        return self._direction_from_features(features, expert_analysis)

    def _direction_from_features(self, features: np.ndarray,
                                  expert_analysis: Optional[Dict] = None) -> Tuple[str, float, Dict]:
        """Calculate direction from features when no ML model available."""
        if features.ndim == 1:
            features = features.reshape(1, -1)

        feature_names = self.feature_engine.get_feature_names()

        # Get relevant features
        def get_feat(name):
            if name in feature_names:
                idx = feature_names.index(name)
                if idx < features.shape[1]:
                    return features[0, idx]
            return 0.0

        # Collect signals
        signals = []
        weights = []

        # EMA signal (weight: 1.0)
        ema_align = get_feat('ema_alignment_score')
        if ema_align > 0.5:
            signals.append(1)
        elif ema_align < -0.5:
            signals.append(-1)
        else:
            signals.append(0)
        weights.append(1.0)

        # ADX/DI signal (weight: 1.0)
        di_spread = get_feat('di_spread')
        adx_norm = get_feat('adx_normalized')
        if adx_norm > 0.2 and di_spread > 0.1:
            signals.append(1)
        elif adx_norm > 0.2 and di_spread < -0.1:
            signals.append(-1)
        else:
            signals.append(0)
        weights.append(1.0)

        # MACD signal (weight: 0.8)
        macd_hist = get_feat('macd_histogram_positive')
        if macd_hist > 0.5:
            signals.append(1)
        elif macd_hist < 0.5:
            signals.append(-1)
        else:
            signals.append(0)
        weights.append(0.8)

        # RSI signal (weight: 0.6)
        rsi_norm = get_feat('rsi_normalized')
        if 0.1 < rsi_norm < 0.4:
            signals.append(1)  # Bullish but not overbought
        elif -0.4 < rsi_norm < -0.1:
            signals.append(-1)  # Bearish but not oversold
        else:
            signals.append(0)
        weights.append(0.6)

        # Add expert signals if available (weight: 1.5)
        if expert_analysis:
            expert_consensus = expert_analysis.get('consensus', 'neutral')
            if expert_consensus == 'bullish':
                signals.append(1)
                weights.append(1.5)
            elif expert_consensus == 'bearish':
                signals.append(-1)
                weights.append(1.5)
            else:
                signals.append(0)
                weights.append(0.5)

        # Calculate weighted consensus
        weighted_sum = sum(s * w for s, w in zip(signals, weights))
        total_weight = sum(weights)
        avg_signal = weighted_sum / total_weight if total_weight > 0 else 0

        # Calculate agreement
        direction_sign = np.sign(avg_signal) if avg_signal != 0 else 0
        agreement = sum(w for s, w in zip(signals, weights) if np.sign(s) == direction_sign) / total_weight

        if avg_signal > 0.3:
            direction = 'BUY'
        elif avg_signal < -0.3:
            direction = 'SELL'
        else:
            direction = 'HOLD'

        confidence = abs(avg_signal) * agreement

        model_scores = {'feature_based': True}
        if expert_analysis:
            model_scores['expert_consensus'] = expert_analysis.get('consensus', 'neutral')
            model_scores['expert_confidence'] = expert_analysis.get('confidence', 0)

        return direction, min(0.9, confidence), model_scores

    def _calculate_score_adjustment(self, direction: str, direction_confidence: float,
                                   regime_info, quality_score, no_trade: bool,
                                   expert_analysis: Optional[Dict] = None) -> int:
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

        # Expert analysis boost/penalty
        if expert_analysis:
            expert_consensus = expert_analysis.get('consensus', 'neutral')
            expert_conf = expert_analysis.get('confidence', 0)
            execution_quality = expert_analysis.get('execution_quality', 0.5)
            session_quality = expert_analysis.get('session_quality', 0.5)

            # Expert consensus alignment
            if (direction == 'BUY' and expert_consensus == 'bullish') or \
               (direction == 'SELL' and expert_consensus == 'bearish'):
                adjustment += int(3 * expert_conf)  # Up to +3
            elif (direction == 'BUY' and expert_consensus == 'bearish') or \
                 (direction == 'SELL' and expert_consensus == 'bullish'):
                adjustment -= int(4 * expert_conf)  # Up to -4

            # Execution quality modifier
            if execution_quality < 0.4:
                adjustment = int(adjustment * 0.8)
            elif execution_quality > 0.7:
                adjustment = int(adjustment * 1.1)

            # Session quality modifier
            if session_quality < 0.4:
                adjustment = int(adjustment * 0.85)

        return max(-max_boost, min(max_boost, adjustment))

    def _update_stats(self, regime_info, quality_score, no_trade_signal,
                      expert_analysis: Optional[Dict] = None):
        """Update internal statistics."""
        self.stats['predictions_made'] += 1

        if no_trade_signal.should_avoid:
            self.stats['no_trade_signals'] += 1

        self.stats['regime_distribution'][regime_info.regime.name] += 1

        # Running average of quality
        n = self.stats['predictions_made']
        old_avg = self.stats['avg_quality_score']
        self.stats['avg_quality_score'] = old_avg + (quality_score.total_score - old_avg) / n

        # Expert consensus distribution
        if expert_analysis:
            consensus = expert_analysis.get('consensus', 'neutral')
            if consensus in self.stats['expert_consensus_distribution']:
                self.stats['expert_consensus_distribution'][consensus] += 1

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
            'feature_count': self.feature_engine.get_feature_count(),
            'expert_modules': {
                'enabled': self.expert_engine is not None,
                'modules': [
                    'Smart Money Concepts',
                    'Order Flow Analysis',
                    'COT Data',
                    'Inter-Market Correlations',
                    'Seasonality',
                    'Retail Sentiment',
                    'Position Management',
                    'Execution Optimizer'
                ] if self.expert_engine else []
            }
        }

    def get_market_overview(self, symbol: str) -> Dict[str, Any]:
        """Get current market overview for a symbol."""
        return {
            'sentiment': self.news_collector.get_sentiment_summary(),
            'calendar': self.calendar_collector.get_calendar_summary(),
            'fundamentals': self.fundamental_collector.get_fundamental_summary(),
            'next_event': self.calendar_collector.get_next_high_impact(symbol)
        }
