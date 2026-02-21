"""
Expert Feature Engine
======================
Combines all expert trading modules into a unified feature extraction system.
Provides 100+ expert-level features for ML models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import logging
import threading

from .smart_money_concepts import SmartMoneyConcepts
from .order_flow import OrderFlowAnalyzer
from .cot_collector import COTCollector
from .correlations import InterMarketCorrelations
from .seasonality import SeasonalityAnalyzer
from .retail_sentiment import RetailSentimentCollector
from .position_manager import AdvancedPositionManager
from .execution_optimizer import ExecutionOptimizer, MarketConditions

logger = logging.getLogger(__name__)


@dataclass
class ExpertAnalysis:
    """Complete expert analysis results."""
    # SMC
    smc_bias: str
    smc_score: float
    smc_zones_count: int

    # Order Flow
    orderflow_bias: str
    orderflow_score: float
    delta_signal: str

    # COT
    cot_bias: str
    cot_score: float
    commercial_position: str

    # Correlations
    correlation_bias: str
    correlation_score: float
    dxy_aligned: bool
    risk_sentiment: str

    # Seasonality
    seasonality_score: float
    session_quality: float
    timing_quality: float

    # Retail Sentiment
    retail_position: str
    contrarian_signal: str
    contrarian_strength: float

    # Execution
    execution_quality: float
    spread_quality: float
    liquidity_score: float

    # Composite
    expert_consensus: str  # bullish, bearish, neutral
    expert_confidence: float  # 0-1
    no_trade_signals: List[str]  # Reasons to avoid trading


class ExpertFeatureEngine:
    """
    Unified expert feature extraction engine.
    Combines all expert modules for comprehensive market analysis.
    """

    def __init__(self, account_balance: float = 10000.0):
        """
        Initialize expert feature engine.

        Args:
            account_balance: Account balance for position sizing
        """
        # Initialize all expert modules
        self.smc = SmartMoneyConcepts()
        self.order_flow = OrderFlowAnalyzer()
        self.cot = COTCollector()
        self.correlations = InterMarketCorrelations()
        self.seasonality = SeasonalityAnalyzer()
        self.retail_sentiment = RetailSentimentCollector()
        self.position_manager = AdvancedPositionManager(account_balance=account_balance)
        self.execution = ExecutionOptimizer()

        # Cache for expensive computations
        self._feature_cache: Dict[str, Dict] = {}
        self._cache_lock = threading.Lock()
        self._cache_ttl = 60  # seconds

        # Background update control
        self._running = False

        logger.info("ExpertFeatureEngine initialized with all 8 expert modules")

    def get_all_features(self, symbol: str,
                        ohlcv: pd.DataFrame,
                        current_price: float,
                        current_spread: float,
                        current_volume: float = 1.0,
                        avg_volume: float = 1.0,
                        atr: float = 0.001,
                        avg_atr: float = 0.001,
                        tick_data: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Extract all expert features for ML model.

        Args:
            symbol: Trading pair
            ohlcv: OHLCV DataFrame (must have columns: open, high, low, close, volume)
            current_price: Current market price
            current_spread: Current spread in pips
            current_volume: Current volume
            avg_volume: Average volume
            atr: Current ATR
            avg_atr: Average ATR
            tick_data: Optional tick data for order flow

        Returns:
            Dict with 100+ expert features
        """
        features = {}

        try:
            # 1. Smart Money Concepts features (~25 features)
            smc_features = self._get_smc_features(symbol, ohlcv, current_price)
            features.update(smc_features)
        except Exception as e:
            logger.warning(f"SMC features error: {e}")
            features.update(self._default_smc_features())

        try:
            # 2. Order Flow features (~20 features)
            of_features = self._get_orderflow_features(symbol, ohlcv, tick_data)
            features.update(of_features)
        except Exception as e:
            logger.warning(f"Order Flow features error: {e}")
            features.update(self._default_orderflow_features())

        try:
            # 3. COT features (~15 features)
            cot_features = self.cot.get_features(symbol)
            features.update(cot_features)
        except Exception as e:
            logger.warning(f"COT features error: {e}")
            features.update(self._default_cot_features())

        try:
            # 4. Correlation features (~15 features)
            corr_features = self.correlations.get_features(symbol)
            features.update(corr_features)
        except Exception as e:
            logger.warning(f"Correlation features error: {e}")
            features.update(self._default_correlation_features())

        try:
            # 5. Seasonality features (~20 features)
            season_features = self.seasonality.get_features(symbol)
            features.update(season_features)
        except Exception as e:
            logger.warning(f"Seasonality features error: {e}")
            features.update(self._default_seasonality_features())

        try:
            # 6. Retail Sentiment features (~15 features)
            sentiment_features = self.retail_sentiment.get_features(symbol)
            features.update(sentiment_features)
        except Exception as e:
            logger.warning(f"Retail Sentiment features error: {e}")
            features.update(self._default_sentiment_features())

        try:
            # 7. Execution quality features (~12 features)
            conditions = self.execution.analyze_market_conditions(
                symbol, current_spread, current_volume, avg_volume, atr, avg_atr
            )
            exec_features = self.execution.get_features(symbol, conditions)
            features.update(exec_features)
        except Exception as e:
            logger.warning(f"Execution features error: {e}")
            features.update(self._default_execution_features())

        try:
            # 8. Position Management features (~10 features)
            # Use dummy values for position features when not in trade
            pm_features = self.position_manager.get_features(
                symbol,
                entry_price=current_price,
                current_price=current_price,
                stop_loss=current_price - (atr * 2),
                confidence=0.5
            )
            features.update(pm_features)
        except Exception as e:
            logger.warning(f"Position Management features error: {e}")
            features.update(self._default_pm_features())

        # Add composite features
        features.update(self._calculate_composite_features(features))

        return features

    def analyze(self, symbol: str,
                ohlcv: pd.DataFrame,
                current_price: float,
                current_spread: float,
                current_volume: float = 1.0,
                avg_volume: float = 1.0,
                atr: float = 0.001,
                avg_atr: float = 0.001) -> ExpertAnalysis:
        """
        Perform complete expert analysis.

        Returns:
            ExpertAnalysis with all insights
        """
        no_trade_signals = []

        # SMC Analysis
        try:
            smc_analysis = self.smc.analyze(ohlcv, symbol)
            # Derive bias from structure and last BOS/CHOCH
            if smc_analysis.last_bos == 'bullish' or smc_analysis.in_discount:
                smc_bias = 'bullish'
            elif smc_analysis.last_bos == 'bearish' or smc_analysis.in_premium:
                smc_bias = 'bearish'
            else:
                smc_bias = 'neutral'
            # Calculate score from various factors
            smc_score = smc_analysis.structure_confidence
            smc_zones = len(smc_analysis.active_order_blocks) + len(smc_analysis.active_fvgs)
        except Exception as e:
            logger.warning(f"SMC analysis error: {e}")
            smc_bias, smc_score, smc_zones = 'neutral', 0.0, 0

        # Order Flow
        try:
            of_analysis = self.order_flow.analyze(ohlcv, symbol)
            # Use delta_trend as bias
            of_bias = of_analysis.delta_trend
            # Calculate flow score from various factors
            of_score = (1.0 if of_analysis.buy_imbalance else 0.0) - (1.0 if of_analysis.sell_imbalance else 0.0)
            delta_signal = of_analysis.delta_trend
        except Exception as e:
            logger.warning(f"Order Flow analysis error: {e}")
            of_bias, of_score, delta_signal = 'neutral', 0.0, 'neutral'

        # COT
        try:
            cot_analysis = self.cot.analyze(symbol)
            # Use positioning_bias
            if cot_analysis.positioning_bias == 'long_base':
                cot_bias = 'bullish'
            elif cot_analysis.positioning_bias == 'short_base':
                cot_bias = 'bearish'
            else:
                cot_bias = 'neutral'
            cot_score = cot_analysis.cot_score
            # Derive commercial position from base COT data
            if cot_analysis.base_cot and cot_analysis.base_cot.commercial_net > 0:
                commercial_pos = 'long'
            elif cot_analysis.base_cot and cot_analysis.base_cot.commercial_net < 0:
                commercial_pos = 'short'
            else:
                commercial_pos = 'neutral'
        except Exception as e:
            logger.warning(f"COT analysis error: {e}")
            cot_bias, cot_score, commercial_pos = 'neutral', 0.0, 'neutral'

        # Correlations
        try:
            corr_analysis = self.correlations.analyze(symbol)
            # Use bullish_for_pair instead of implied_direction
            corr_bias = 'bullish' if corr_analysis.bullish_for_pair else 'bearish'
            corr_score = corr_analysis.confidence
            # Check dollar alignment
            dxy_aligned = (corr_analysis.dollar_trend == 'down' and 'USD' in symbol[:3]) or \
                         (corr_analysis.dollar_trend == 'up' and 'USD' in symbol[3:6])
            risk_sentiment = corr_analysis.risk_sentiment
        except Exception as e:
            logger.warning(f"Correlation analysis error: {e}")
            corr_bias, corr_score = 'neutral', 0.0
            dxy_aligned, risk_sentiment = True, 'neutral'

        # Seasonality
        try:
            season_analysis = self.seasonality.analyze(symbol)
            season_score = season_analysis.seasonality_score
            session_quality = season_analysis.session_quality
            timing_quality = season_analysis.trade_timing_quality

            if season_analysis.near_holiday:
                no_trade_signals.append("Near major holiday")
            if season_analysis.current_session == 'off_hours':
                no_trade_signals.append("Off-hours session")
        except Exception as e:
            logger.warning(f"Seasonality analysis error: {e}")
            season_score, session_quality, timing_quality = 0.0, 0.5, 0.5

        # Retail Sentiment
        try:
            sentiment_analysis = self.retail_sentiment.analyze(symbol)
            retail_pos = 'long' if sentiment_analysis.net_retail_position > 10 else (
                'short' if sentiment_analysis.net_retail_position < -10 else 'neutral'
            )
            contrarian_signal = sentiment_analysis.contrarian_signal
            contrarian_strength = sentiment_analysis.contrarian_strength

            if sentiment_analysis.is_extreme_long or sentiment_analysis.is_extreme_short:
                no_trade_signals.append("Extreme retail positioning")
        except Exception as e:
            logger.warning(f"Retail sentiment error: {e}")
            retail_pos, contrarian_signal, contrarian_strength = 'neutral', 'neutral', 0.0

        # Execution
        try:
            conditions = self.execution.analyze_market_conditions(
                symbol, current_spread, current_volume, avg_volume, atr, avg_atr
            )
            exec_quality = conditions.liquidity_score
            spread_quality = 1.0 - min((conditions.spread_ratio - 1.0) / 2.0, 1.0)
            liquidity_score = conditions.liquidity_score

            if conditions.spread_ratio > 2.0:
                no_trade_signals.append("Spread too wide")
            if conditions.liquidity_score < 0.3:
                no_trade_signals.append("Low liquidity")
        except Exception as e:
            logger.warning(f"Execution analysis error: {e}")
            exec_quality, spread_quality, liquidity_score = 0.5, 0.5, 0.5

        # Calculate consensus
        biases = [smc_bias, of_bias, cot_bias, corr_bias, contrarian_signal]
        bullish_count = sum(1 for b in biases if b == 'bullish')
        bearish_count = sum(1 for b in biases if b == 'bearish')

        if bullish_count >= 3:
            consensus = 'bullish'
            confidence = bullish_count / len(biases)
        elif bearish_count >= 3:
            consensus = 'bearish'
            confidence = bearish_count / len(biases)
        else:
            consensus = 'neutral'
            confidence = 0.3

        # Adjust confidence by quality factors
        confidence *= (session_quality + timing_quality + exec_quality) / 3

        return ExpertAnalysis(
            smc_bias=smc_bias,
            smc_score=smc_score,
            smc_zones_count=smc_zones,
            orderflow_bias=of_bias,
            orderflow_score=of_score,
            delta_signal=delta_signal,
            cot_bias=cot_bias,
            cot_score=cot_score,
            commercial_position=commercial_pos,
            correlation_bias=corr_bias,
            correlation_score=corr_score,
            dxy_aligned=dxy_aligned,
            risk_sentiment=risk_sentiment,
            seasonality_score=season_score,
            session_quality=session_quality,
            timing_quality=timing_quality,
            retail_position=retail_pos,
            contrarian_signal=contrarian_signal,
            contrarian_strength=contrarian_strength,
            execution_quality=exec_quality,
            spread_quality=spread_quality,
            liquidity_score=liquidity_score,
            expert_consensus=consensus,
            expert_confidence=confidence,
            no_trade_signals=no_trade_signals
        )

    def _get_smc_features(self, symbol: str,
                         ohlcv: pd.DataFrame,
                         current_price: float) -> Dict[str, float]:
        """Extract SMC features."""
        return self.smc.get_features(ohlcv, symbol)

    def _get_orderflow_features(self, symbol: str,
                               ohlcv: pd.DataFrame,
                               tick_data: Optional[pd.DataFrame]) -> Dict[str, float]:
        """Extract order flow features."""
        return self.order_flow.get_features(ohlcv, symbol)

    def _calculate_composite_features(self, features: Dict[str, float]) -> Dict[str, float]:
        """Calculate composite features from all expert inputs."""
        composite = {}

        # Expert agreement score
        bullish_signals = sum([
            features.get('smc_bullish_bias', 0),
            features.get('of_bullish_bias', 0),
            features.get('cot_bullish_bias', 0),
            features.get('corr_bullish_bias', 0),
            features.get('retail_contrarian_bullish', 0),
        ])

        bearish_signals = sum([
            features.get('smc_bearish_bias', 0),
            features.get('of_bearish_bias', 0),
            features.get('cot_bearish_bias', 0),
            features.get('corr_bearish_bias', 0),
            features.get('retail_contrarian_bearish', 0),
        ])

        composite['expert_bullish_count'] = bullish_signals / 5.0
        composite['expert_bearish_count'] = bearish_signals / 5.0
        composite['expert_agreement'] = abs(bullish_signals - bearish_signals) / 5.0

        # Quality composite
        quality_factors = [
            features.get('season_session_quality', 0.5),
            features.get('exec_quality_score', 0.5),
            features.get('retail_sources_agreement', 0.5),
        ]
        composite['expert_quality_score'] = np.mean(quality_factors)

        # Risk composite
        composite['expert_risk_level'] = 1.0 - composite['expert_quality_score']

        # Timing composite
        timing_factors = [
            features.get('season_timing_quality', 0.5),
            features.get('exec_timing_immediate', 1.0),
            1.0 - features.get('season_near_holiday', 0.0),
        ]
        composite['expert_timing_score'] = np.mean(timing_factors)

        return composite

    # Default feature methods for error handling
    def _default_smc_features(self) -> Dict[str, float]:
        return {f'smc_{k}': 0.0 for k in [
            'bullish_bias', 'bearish_bias', 'near_ob', 'near_fvg',
            'liquidity_above', 'liquidity_below', 'bos_bullish', 'bos_bearish',
            'score', 'zones_count'
        ]}

    def _default_orderflow_features(self) -> Dict[str, float]:
        return {f'of_{k}': 0.0 for k in [
            'bullish_bias', 'bearish_bias', 'delta_positive', 'delta_negative',
            'at_poc', 'above_vah', 'below_val', 'imbalance', 'absorption',
            'flow_score'
        ]}

    def _default_cot_features(self) -> Dict[str, float]:
        return {f'cot_{k}': 0.0 for k in [
            'commercial_long', 'commercial_short', 'noncomm_long', 'noncomm_short',
            'net_change', 'extreme_long', 'extreme_short', 'divergence', 'score'
        ]}

    def _default_correlation_features(self) -> Dict[str, float]:
        return {f'corr_{k}': 0.0 for k in [
            'dxy_aligned', 'vix_low', 'risk_on', 'bonds_supportive',
            'commodities_aligned', 'score'
        ]}

    def _default_seasonality_features(self) -> Dict[str, float]:
        return {f'season_{k}': 0.5 for k in [
            'day_of_week', 'month', 'is_month_end', 'is_quarter_end',
            'day_pattern', 'month_pattern', 'near_holiday', 'session_quality',
            'timing_quality', 'score'
        ]}

    def _default_sentiment_features(self) -> Dict[str, float]:
        return {f'retail_{k}': 0.0 for k in [
            'long_pct', 'short_pct', 'net_position', 'contrarian_bullish',
            'contrarian_bearish', 'contrarian_strength', 'extreme_long',
            'extreme_short', 'sentiment_score'
        ]}

    def _default_execution_features(self) -> Dict[str, float]:
        return {f'exec_{k}': 0.5 for k in [
            'spread_ratio', 'spread_quality', 'volume_ratio', 'volatility_ratio',
            'session_quality', 'liquidity_score', 'timing_immediate', 'quality_score'
        ]}

    def _default_pm_features(self) -> Dict[str, float]:
        return {f'pm_{k}': 0.0 for k in [
            'risk_pct', 'risk_reward_current', 'size_lots', 'confidence_adjusted',
            'portfolio_heat', 'available_risk', 'profit_pips', 'at_breakeven',
            'trailing_active', 'pyramid_potential'
        ]}

    def start_background_updates(self, symbols: List[str]):
        """Start background data collection for all modules."""
        if self._running:
            return

        self._running = True

        # Start COT updates (daily)
        self.cot.start_background_updates()

        # Start correlation updates
        self.correlations.start_background_updates(symbols)

        # Start retail sentiment updates
        self.retail_sentiment.start_background_updates(symbols)

        logger.info("ExpertFeatureEngine background updates started")

    def stop_background_updates(self):
        """Stop all background updates."""
        self._running = False
        self.cot.stop_background_updates()
        self.correlations.stop_background_updates()
        self.retail_sentiment.stop_background_updates()
        logger.info("ExpertFeatureEngine background updates stopped")

    def update_account_balance(self, balance: float):
        """Update account balance for position sizing."""
        self.position_manager.update_account_balance(balance)
