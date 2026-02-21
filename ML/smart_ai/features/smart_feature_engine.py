"""
Smart Feature Engine - 275+ features for expert trading AI
Combines technical, sentiment, calendar, fundamental, social, and expert features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# Try to import expert module (optional)
try:
    from ..experts import ExpertFeatureEngine
    EXPERT_AVAILABLE = True
except ImportError:
    EXPERT_AVAILABLE = False
    logger.info("Expert modules not available - using base features only")

# Try to import social sentiment (optional)
try:
    from ..collectors.social import SocialSentimentAggregator
    SOCIAL_AVAILABLE = True
except ImportError:
    SOCIAL_AVAILABLE = False
    logger.info("Social sentiment not available")


class SmartFeatureEngine:
    """
    Advanced feature engineering combining multiple data sources.
    Generates 150+ features for ML models.
    """

    # Raw MQL5 features (21 base features)
    RAW_FEATURES = [
        'ema_fast', 'ema_medium', 'ema_slow', 'ema_fast_prev', 'ema_medium_prev',
        'adx_value', 'adx_plus_di', 'adx_minus_di',
        'rsi_value', 'rsi_prev',
        'macd_main', 'macd_signal', 'macd_histogram', 'macd_hist_prev',
        'bb_upper', 'bb_middle', 'bb_lower',
        'atr_value', 'price_close', 'price_high', 'price_low'
    ]

    # Market sessions (UTC hours)
    SESSIONS = {
        'ASIA': (0, 8),
        'LONDON': (7, 16),
        'NEW_YORK': (13, 22),
        'OVERLAP_LONDON_NY': (13, 16)
    }

    # Session quality by pair
    PAIR_BEST_SESSIONS = {
        'EURUSD': ['LONDON', 'NEW_YORK', 'OVERLAP_LONDON_NY'],
        'GBPUSD': ['LONDON', 'OVERLAP_LONDON_NY'],
        'USDJPY': ['ASIA', 'NEW_YORK'],
        'USDCHF': ['LONDON', 'NEW_YORK'],
        'AUDUSD': ['ASIA', 'OVERLAP_LONDON_NY'],
        'USDCAD': ['NEW_YORK'],
        'NZDUSD': ['ASIA', 'OVERLAP_LONDON_NY'],
        'EURJPY': ['ASIA', 'LONDON'],
        'GBPJPY': ['ASIA', 'LONDON'],
        'EURGBP': ['LONDON']
    }

    def __init__(self, enable_expert_features: bool = True,
                 enable_social_features: bool = True,
                 account_balance: float = 10000.0):
        """
        Initialize smart feature engine.

        Args:
            enable_expert_features: Enable advanced expert trading features
            enable_social_features: Enable social media sentiment features
            account_balance: Account balance for position sizing calculations
        """
        self.feature_names = []
        self._build_feature_names()
        self._historical_atr: Dict[str, List[float]] = {}
        self._historical_spread: Dict[str, List[float]] = {}

        # Initialize expert feature engine if available
        self.expert_engine = None
        self.expert_features_enabled = False
        if enable_expert_features and EXPERT_AVAILABLE:
            try:
                self.expert_engine = ExpertFeatureEngine(account_balance=account_balance)
                self.expert_features_enabled = True
                logger.info("ExpertFeatureEngine enabled - 250+ features available")
            except Exception as e:
                logger.warning(f"Failed to initialize ExpertFeatureEngine: {e}")

        # Initialize social sentiment collector if available
        self.social_collector = None
        self.social_features_enabled = False
        if enable_social_features and SOCIAL_AVAILABLE:
            try:
                self.social_collector = SocialSentimentAggregator()
                self.social_features_enabled = True
                logger.info("Social sentiment enabled - +25 features available")
            except Exception as e:
                logger.warning(f"Failed to initialize SocialSentimentAggregator: {e}")

    def _build_feature_names(self):
        """Build comprehensive list of 150+ feature names."""
        self.feature_names = []

        # 1. Raw features (21)
        self.feature_names.extend(self.RAW_FEATURES)

        # 2. EMA derived features (15)
        self.feature_names.extend([
            'ema_fast_medium_diff', 'ema_medium_slow_diff', 'ema_fast_slow_diff',
            'price_above_ema_fast', 'price_above_ema_medium', 'price_above_ema_slow',
            'ema_alignment_score', 'ema_fast_slope', 'ema_medium_slope',
            'ema_fast_distance', 'ema_medium_distance', 'ema_slow_distance',
            'ema_ribbon_width', 'ema_trend_strength', 'ema_convergence'
        ])

        # 3. ADX derived features (10)
        self.feature_names.extend([
            'adx_normalized', 'di_spread', 'di_ratio', 'adx_trend_strength',
            'adx_rising', 'adx_above_25', 'adx_above_40', 'di_cross_bullish',
            'di_cross_bearish', 'trend_quality'
        ])

        # 4. RSI derived features (12)
        self.feature_names.extend([
            'rsi_normalized', 'rsi_momentum', 'rsi_zone', 'rsi_oversold',
            'rsi_overbought', 'rsi_neutral', 'rsi_divergence_potential',
            'rsi_extreme', 'rsi_mid_zone', 'rsi_bullish_zone', 'rsi_bearish_zone',
            'rsi_momentum_strength'
        ])

        # 5. MACD derived features (12)
        self.feature_names.extend([
            'macd_normalized', 'macd_histogram_momentum', 'macd_above_zero',
            'macd_cross_up', 'macd_cross_down', 'macd_histogram_positive',
            'macd_divergence', 'macd_strength', 'macd_acceleration',
            'macd_signal_distance', 'macd_trend_confirm', 'macd_momentum_quality'
        ])

        # 6. Bollinger derived features (12)
        self.feature_names.extend([
            'bb_width', 'bb_position', 'bb_squeeze', 'price_bb_upper_dist',
            'price_bb_lower_dist', 'bb_expansion', 'bb_breakout_up',
            'bb_breakout_down', 'bb_mean_reversion', 'bb_volatility_state',
            'bb_position_normalized', 'bb_squeeze_duration'
        ])

        # 7. Volatility features (10)
        self.feature_names.extend([
            'atr_normalized', 'volatility_regime', 'atr_percentile',
            'volatility_spike', 'volatility_compression', 'atr_expanding',
            'atr_contracting', 'relative_volatility', 'volatility_breakout',
            'volatility_quality'
        ])

        # 8. Price action features (15)
        self.feature_names.extend([
            'candle_body', 'candle_range', 'candle_upper_wick', 'candle_lower_wick',
            'candle_body_ratio', 'candle_direction', 'price_momentum',
            'high_low_position', 'close_position', 'price_velocity',
            'price_acceleration', 'swing_high', 'swing_low', 'breakout_strength',
            'range_position'
        ])

        # 9. Time/Session features (15)
        self.feature_names.extend([
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'is_asian_session', 'is_london_session', 'is_newyork_session',
            'is_session_overlap', 'session_quality', 'time_to_session_close',
            'is_week_start', 'is_week_end', 'is_month_end', 'liquidity_score',
            'optimal_trading_time'
        ])

        # 10. Confluence features (10)
        self.feature_names.extend([
            'confluence_ema', 'confluence_adx', 'confluence_rsi', 'confluence_macd',
            'confluence_bb', 'confluence_total', 'signal_alignment',
            'indicator_agreement', 'trend_confluence', 'momentum_confluence'
        ])

        # 11. Sentiment features (6)
        self.feature_names.extend([
            'news_sentiment_base', 'news_sentiment_quote', 'news_sentiment_combined',
            'news_confidence', 'news_count_1h', 'news_impact_avg'
        ])

        # 12. Calendar features (8)
        self.feature_names.extend([
            'hours_to_high_impact_base', 'hours_to_high_impact_quote',
            'hours_to_any_event_base', 'hours_to_any_event_quote',
            'high_impact_count_24h', 'event_risk_score', 'is_pre_event',
            'is_post_event'
        ])

        # 13. Fundamental features (12)
        self.feature_names.extend([
            'rate_differential', 'rate_base', 'rate_quote', 'gdp_diff',
            'cpi_diff', 'unemp_diff', 'vix_level', 'vix_normalized',
            'yield_spread', 'dxy_index', 'fundamental_score', 'macro_alignment'
        ])

        # 14. Spread features (5)
        self.feature_names.extend([
            'spread_current', 'spread_normalized', 'spread_percentile',
            'spread_widening', 'spread_quality'
        ])

        # 15. Regime features (8)
        self.feature_names.extend([
            'regime_trend', 'regime_range', 'regime_volatility', 'regime_momentum',
            'regime_quality', 'regime_confidence', 'regime_change_probability',
            'regime_duration'
        ])

        logger.info(f"SmartFeatureEngine: {len(self.feature_names)} features defined")

    def create_features(self, raw_data: Dict[str, float],
                       sentiment_features: Optional[Dict[str, float]] = None,
                       calendar_features: Optional[Dict[str, float]] = None,
                       fundamental_features: Optional[Dict[str, float]] = None,
                       social_features: Optional[Dict[str, float]] = None,
                       symbol: str = 'EURUSD',
                       spread: float = 0.0,
                       timestamp: Optional[datetime] = None,
                       ohlcv: Optional[pd.DataFrame] = None,
                       include_expert: bool = True,
                       include_social: bool = True) -> np.ndarray:
        """
        Create comprehensive feature vector from multiple data sources.

        Args:
            raw_data: Raw indicator data from MQL5
            sentiment_features: Features from NewsCollector
            calendar_features: Features from CalendarCollector
            fundamental_features: Features from FundamentalCollector
            social_features: Features from SocialSentimentAggregator (NEW)
            symbol: Trading symbol
            spread: Current spread in points
            timestamp: Current timestamp
            ohlcv: Optional OHLCV DataFrame for expert features
            include_expert: Include expert features (SMC, Order Flow, etc.)
            include_social: Include social media sentiment features (NEW)

        Returns:
            numpy array with 275+ features (150 base + 100+ expert + 25 social)
        """
        features = {}

        # Use defaults if not provided
        if sentiment_features is None:
            sentiment_features = self._get_default_sentiment_features()
        if calendar_features is None:
            calendar_features = self._get_default_calendar_features()
        if fundamental_features is None:
            fundamental_features = self._get_default_fundamental_features()
        if social_features is None:
            social_features = self._get_social_features(symbol) if include_social else {}
        if timestamp is None:
            timestamp = datetime.now()

        # 1. Copy raw features
        for name in self.RAW_FEATURES:
            features[name] = raw_data.get(name, 0.0)

        # Extract commonly used values
        ema_fast = features['ema_fast']
        ema_medium = features['ema_medium']
        ema_slow = features['ema_slow']
        ema_fast_prev = features['ema_fast_prev']
        ema_medium_prev = features['ema_medium_prev']
        adx = features['adx_value']
        plus_di = features['adx_plus_di']
        minus_di = features['adx_minus_di']
        rsi = features['rsi_value']
        rsi_prev = features['rsi_prev']
        macd_main = features['macd_main']
        macd_signal = features['macd_signal']
        macd_hist = features['macd_histogram']
        macd_hist_prev = features['macd_hist_prev']
        bb_upper = features['bb_upper']
        bb_middle = features['bb_middle']
        bb_lower = features['bb_lower']
        atr = max(features['atr_value'], 1e-10)
        price = max(features['price_close'], 1e-10)
        high = features['price_high']
        low = features['price_low']
        bb_range = max(bb_upper - bb_lower, 1e-10)

        # 2. EMA derived features
        features.update(self._create_ema_features(
            ema_fast, ema_medium, ema_slow, ema_fast_prev, ema_medium_prev, price, atr
        ))

        # 3. ADX derived features
        features.update(self._create_adx_features(adx, plus_di, minus_di))

        # 4. RSI derived features
        features.update(self._create_rsi_features(rsi, rsi_prev))

        # 5. MACD derived features
        features.update(self._create_macd_features(
            macd_main, macd_signal, macd_hist, macd_hist_prev, atr
        ))

        # 6. Bollinger derived features
        features.update(self._create_bb_features(
            bb_upper, bb_middle, bb_lower, price, atr
        ))

        # 7. Volatility features
        features.update(self._create_volatility_features(atr, price, symbol))

        # 8. Price action features
        features.update(self._create_price_action_features(
            price, high, low, raw_data.get('price_open', price), atr
        ))

        # 9. Time/Session features
        features.update(self._create_time_features(timestamp, symbol))

        # 10. Confluence features
        features.update(self._create_confluence_features(features))

        # 11. Sentiment features
        features.update(sentiment_features)

        # 12. Calendar features
        features.update(calendar_features)

        # 13. Fundamental features
        features.update(fundamental_features)
        features['macro_alignment'] = self._calculate_macro_alignment(
            fundamental_features, features
        )

        # 14. Spread features
        features.update(self._create_spread_features(spread, atr, symbol))

        # 15. Regime features
        features.update(self._create_regime_features(features))

        # 16. Social sentiment features (NEW)
        if social_features:
            features.update(social_features)

        # Build feature vector in correct order
        feature_vector = [features.get(name, 0.0) for name in self.feature_names]

        # Add expert features if available
        expert_features = {}
        if include_expert and self.expert_features_enabled and self.expert_engine:
            try:
                # Create OHLCV from raw data if not provided
                if ohlcv is None and 'price_close' in raw_data:
                    # Create minimal OHLCV data
                    ohlcv = pd.DataFrame({
                        'open': [raw_data.get('price_open', raw_data['price_close'])],
                        'high': [raw_data.get('price_high', raw_data['price_close'])],
                        'low': [raw_data.get('price_low', raw_data['price_close'])],
                        'close': [raw_data['price_close']],
                        'volume': [raw_data.get('volume', 1000)]
                    })

                if ohlcv is not None:
                    expert_features = self.expert_engine.get_all_features(
                        symbol=symbol,
                        ohlcv=ohlcv,
                        current_price=raw_data.get('price_close', 0),
                        current_spread=spread,
                        current_volume=raw_data.get('volume', 1.0),
                        avg_volume=raw_data.get('avg_volume', 1.0),
                        atr=raw_data.get('atr_value', 0.001),
                        avg_atr=raw_data.get('avg_atr', 0.001)
                    )
                    # Append expert features to vector
                    feature_vector.extend(list(expert_features.values()))

            except Exception as e:
                logger.warning(f"Error getting expert features: {e}")

        return np.array(feature_vector, dtype=np.float32)

    def _create_ema_features(self, ema_fast, ema_medium, ema_slow,
                             ema_fast_prev, ema_medium_prev, price, atr) -> Dict:
        """Create EMA-derived features."""
        features = {}

        # Differences normalized by ATR
        features['ema_fast_medium_diff'] = (ema_fast - ema_medium) / atr
        features['ema_medium_slow_diff'] = (ema_medium - ema_slow) / atr
        features['ema_fast_slow_diff'] = (ema_fast - ema_slow) / atr

        # Price position
        features['price_above_ema_fast'] = 1.0 if price > ema_fast else 0.0
        features['price_above_ema_medium'] = 1.0 if price > ema_medium else 0.0
        features['price_above_ema_slow'] = 1.0 if price > ema_slow else 0.0

        # Alignment score (-1 to 1)
        alignment = 0
        if ema_fast > ema_medium:
            alignment += 1
        if ema_medium > ema_slow:
            alignment += 1
        if price > ema_fast:
            alignment += 1
        if ema_fast < ema_medium:
            alignment -= 1
        if ema_medium < ema_slow:
            alignment -= 1
        if price < ema_fast:
            alignment -= 1
        features['ema_alignment_score'] = alignment / 3.0

        # Slopes
        features['ema_fast_slope'] = (ema_fast - ema_fast_prev) / atr
        features['ema_medium_slope'] = (ema_medium - ema_medium_prev) / atr

        # Distances
        features['ema_fast_distance'] = (price - ema_fast) / atr
        features['ema_medium_distance'] = (price - ema_medium) / atr
        features['ema_slow_distance'] = (price - ema_slow) / atr

        # Ribbon width
        features['ema_ribbon_width'] = abs(ema_fast - ema_slow) / atr

        # Trend strength
        if ema_fast > ema_medium > ema_slow or ema_fast < ema_medium < ema_slow:
            features['ema_trend_strength'] = min(1.0, features['ema_ribbon_width'] / 3.0)
        else:
            features['ema_trend_strength'] = 0.0

        # Convergence (EMAs coming together)
        current_spread = abs(ema_fast - ema_slow)
        prev_spread = abs(ema_fast_prev - ema_medium_prev) + abs(ema_medium_prev - ema_slow)
        features['ema_convergence'] = 1.0 if current_spread < prev_spread else -1.0

        return features

    def _create_adx_features(self, adx, plus_di, minus_di) -> Dict:
        """Create ADX-derived features."""
        features = {}

        features['adx_normalized'] = adx / 100.0
        features['di_spread'] = (plus_di - minus_di) / 100.0
        features['di_ratio'] = np.clip(
            plus_di / max(minus_di, 1) if plus_di > minus_di else -minus_di / max(plus_di, 1),
            -5, 5
        ) / 5.0
        features['adx_trend_strength'] = adx / 50.0
        features['adx_rising'] = 1.0 if adx > 20 else 0.0  # Simplified
        features['adx_above_25'] = 1.0 if adx > 25 else 0.0
        features['adx_above_40'] = 1.0 if adx > 40 else 0.0
        features['di_cross_bullish'] = 1.0 if plus_di > minus_di else 0.0
        features['di_cross_bearish'] = 1.0 if minus_di > plus_di else 0.0
        features['trend_quality'] = min(1.0, adx / 40.0 * abs(features['di_spread']) * 2)

        return features

    def _create_rsi_features(self, rsi, rsi_prev) -> Dict:
        """Create RSI-derived features."""
        features = {}

        features['rsi_normalized'] = (rsi - 50) / 50.0
        features['rsi_momentum'] = (rsi - rsi_prev) / 100.0
        features['rsi_oversold'] = 1.0 if rsi < 30 else 0.0
        features['rsi_overbought'] = 1.0 if rsi > 70 else 0.0
        features['rsi_neutral'] = 1.0 if 40 <= rsi <= 60 else 0.0

        # RSI zone
        if rsi < 30:
            features['rsi_zone'] = -1.0
        elif rsi > 70:
            features['rsi_zone'] = 1.0
        else:
            features['rsi_zone'] = (rsi - 50) / 20.0

        features['rsi_divergence_potential'] = abs(features['rsi_momentum']) > 0.05
        features['rsi_extreme'] = 1.0 if rsi < 20 or rsi > 80 else 0.0
        features['rsi_mid_zone'] = 1.0 if 45 <= rsi <= 55 else 0.0
        features['rsi_bullish_zone'] = 1.0 if 50 < rsi < 70 else 0.0
        features['rsi_bearish_zone'] = 1.0 if 30 < rsi < 50 else 0.0
        features['rsi_momentum_strength'] = abs(features['rsi_momentum']) * 10

        return features

    def _create_macd_features(self, macd_main, macd_signal, macd_hist,
                              macd_hist_prev, atr) -> Dict:
        """Create MACD-derived features."""
        features = {}

        features['macd_normalized'] = macd_main / atr if atr > 0 else 0
        features['macd_histogram_momentum'] = (macd_hist - macd_hist_prev) / atr if atr > 0 else 0
        features['macd_above_zero'] = 1.0 if macd_main > 0 else 0.0
        features['macd_cross_up'] = 1.0 if macd_hist > 0 and macd_hist_prev <= 0 else 0.0
        features['macd_cross_down'] = 1.0 if macd_hist < 0 and macd_hist_prev >= 0 else 0.0
        features['macd_histogram_positive'] = 1.0 if macd_hist > 0 else 0.0
        features['macd_divergence'] = 0.0  # Would need price history
        features['macd_strength'] = abs(macd_main) / atr if atr > 0 else 0
        features['macd_acceleration'] = features['macd_histogram_momentum']
        features['macd_signal_distance'] = (macd_main - macd_signal) / atr if atr > 0 else 0
        features['macd_trend_confirm'] = 1.0 if (
            (macd_main > 0 and macd_hist > 0) or (macd_main < 0 and macd_hist < 0)
        ) else 0.0
        features['macd_momentum_quality'] = min(1.0, abs(features['macd_histogram_momentum']) * 5)

        return features

    def _create_bb_features(self, bb_upper, bb_middle, bb_lower, price, atr) -> Dict:
        """Create Bollinger Band-derived features."""
        features = {}
        bb_range = max(bb_upper - bb_lower, 1e-10)

        features['bb_width'] = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0
        features['bb_position'] = (price - bb_lower) / bb_range
        features['bb_squeeze'] = 1.0 if features['bb_width'] < 0.02 else 0.0
        features['price_bb_upper_dist'] = (bb_upper - price) / atr
        features['price_bb_lower_dist'] = (price - bb_lower) / atr
        features['bb_expansion'] = 1.0 if features['bb_width'] > 0.03 else 0.0
        features['bb_breakout_up'] = 1.0 if price > bb_upper else 0.0
        features['bb_breakout_down'] = 1.0 if price < bb_lower else 0.0
        features['bb_mean_reversion'] = 1.0 if 0.3 < features['bb_position'] < 0.7 else 0.0

        # Volatility state
        if features['bb_width'] < 0.015:
            features['bb_volatility_state'] = -1.0  # Compressed
        elif features['bb_width'] > 0.04:
            features['bb_volatility_state'] = 1.0  # Expanded
        else:
            features['bb_volatility_state'] = 0.0  # Normal

        features['bb_position_normalized'] = (features['bb_position'] - 0.5) * 2
        features['bb_squeeze_duration'] = 0.0  # Would need history

        return features

    def _create_volatility_features(self, atr, price, symbol) -> Dict:
        """Create volatility-derived features."""
        features = {}

        # Update historical ATR
        if symbol not in self._historical_atr:
            self._historical_atr[symbol] = []
        self._historical_atr[symbol].append(atr)
        if len(self._historical_atr[symbol]) > 100:
            self._historical_atr[symbol] = self._historical_atr[symbol][-100:]

        hist_atr = self._historical_atr[symbol]
        avg_atr = np.mean(hist_atr) if hist_atr else atr

        features['atr_normalized'] = atr / price
        features['relative_volatility'] = atr / avg_atr if avg_atr > 0 else 1.0

        # Volatility regime
        if features['relative_volatility'] > 2.0:
            features['volatility_regime'] = 1.0  # High
        elif features['relative_volatility'] < 0.5:
            features['volatility_regime'] = -1.0  # Low
        else:
            features['volatility_regime'] = 0.0  # Normal

        # Percentile
        if len(hist_atr) > 10:
            features['atr_percentile'] = sum(1 for x in hist_atr if x < atr) / len(hist_atr)
        else:
            features['atr_percentile'] = 0.5

        features['volatility_spike'] = 1.0 if features['relative_volatility'] > 2.5 else 0.0
        features['volatility_compression'] = 1.0 if features['relative_volatility'] < 0.5 else 0.0
        features['atr_expanding'] = 1.0 if len(hist_atr) > 1 and atr > hist_atr[-2] else 0.0
        features['atr_contracting'] = 1.0 if len(hist_atr) > 1 and atr < hist_atr[-2] else 0.0
        features['volatility_breakout'] = 1.0 if features['atr_percentile'] > 0.9 else 0.0
        features['volatility_quality'] = 1.0 - abs(features['relative_volatility'] - 1.0)

        return features

    def _create_price_action_features(self, close, high, low, open_price, atr) -> Dict:
        """Create price action features."""
        features = {}

        body = close - open_price
        range_size = high - low

        features['candle_body'] = body / atr
        features['candle_range'] = range_size / atr
        features['candle_upper_wick'] = (high - max(close, open_price)) / atr
        features['candle_lower_wick'] = (min(close, open_price) - low) / atr
        features['candle_body_ratio'] = abs(body) / range_size if range_size > 0 else 0
        features['candle_direction'] = 1.0 if close > open_price else -1.0 if close < open_price else 0.0
        features['price_momentum'] = body / atr
        features['high_low_position'] = (close - low) / range_size if range_size > 0 else 0.5
        features['close_position'] = features['high_low_position']
        features['price_velocity'] = abs(body) / atr
        features['price_acceleration'] = 0.0  # Would need history
        features['swing_high'] = 0.0  # Would need history
        features['swing_low'] = 0.0  # Would need history
        features['breakout_strength'] = features['price_velocity'] * features['candle_body_ratio']
        features['range_position'] = features['high_low_position']

        return features

    def _create_time_features(self, timestamp: datetime, symbol: str) -> Dict:
        """Create time and session features."""
        features = {}

        hour = timestamp.hour
        day = timestamp.weekday()

        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['day_sin'] = np.sin(2 * np.pi * day / 7)
        features['day_cos'] = np.cos(2 * np.pi * day / 7)

        # Session detection
        features['is_asian_session'] = 1.0 if self.SESSIONS['ASIA'][0] <= hour < self.SESSIONS['ASIA'][1] else 0.0
        features['is_london_session'] = 1.0 if self.SESSIONS['LONDON'][0] <= hour < self.SESSIONS['LONDON'][1] else 0.0
        features['is_newyork_session'] = 1.0 if self.SESSIONS['NEW_YORK'][0] <= hour < self.SESSIONS['NEW_YORK'][1] else 0.0
        features['is_session_overlap'] = 1.0 if self.SESSIONS['OVERLAP_LONDON_NY'][0] <= hour < self.SESSIONS['OVERLAP_LONDON_NY'][1] else 0.0

        # Session quality for this pair
        best_sessions = self.PAIR_BEST_SESSIONS.get(symbol[:6], ['LONDON', 'NEW_YORK'])
        current_session = None
        if features['is_session_overlap']:
            current_session = 'OVERLAP_LONDON_NY'
        elif features['is_london_session']:
            current_session = 'LONDON'
        elif features['is_newyork_session']:
            current_session = 'NEW_YORK'
        elif features['is_asian_session']:
            current_session = 'ASIA'

        features['session_quality'] = 1.0 if current_session in best_sessions else 0.5
        features['optimal_trading_time'] = features['session_quality']

        # Time to session close (hours)
        if current_session:
            session_end = self.SESSIONS.get(current_session, (0, 24))[1]
            features['time_to_session_close'] = (session_end - hour) / 24.0
        else:
            features['time_to_session_close'] = 0.0

        # Week position
        features['is_week_start'] = 1.0 if day == 0 else 0.0
        features['is_week_end'] = 1.0 if day == 4 else 0.0
        features['is_month_end'] = 1.0 if timestamp.day > 25 else 0.0

        # Liquidity score
        features['liquidity_score'] = (
            features['is_london_session'] * 0.4 +
            features['is_newyork_session'] * 0.4 +
            features['is_session_overlap'] * 0.2
        )

        return features

    def _create_confluence_features(self, features: Dict) -> Dict:
        """Create confluence features combining multiple indicators."""
        conf = {}

        # EMA confluence
        if features.get('ema_alignment_score', 0) > 0.5:
            conf['confluence_ema'] = 1.0
        elif features.get('ema_alignment_score', 0) < -0.5:
            conf['confluence_ema'] = -1.0
        else:
            conf['confluence_ema'] = features.get('ema_alignment_score', 0)

        # ADX confluence
        adx_norm = features.get('adx_normalized', 0)
        di_spread = features.get('di_spread', 0)
        if adx_norm > 0.25 and di_spread > 0.1:
            conf['confluence_adx'] = 1.0
        elif adx_norm > 0.25 and di_spread < -0.1:
            conf['confluence_adx'] = -1.0
        else:
            conf['confluence_adx'] = di_spread

        # RSI confluence
        conf['confluence_rsi'] = features.get('rsi_normalized', 0) * 0.5

        # MACD confluence
        macd_pos = features.get('macd_histogram_positive', 0.5)
        conf['confluence_macd'] = 1.0 if macd_pos > 0.5 else -1.0

        # BB confluence
        bb_pos = features.get('bb_position_normalized', 0)
        conf['confluence_bb'] = -bb_pos * 0.5  # Mean reversion tendency

        # Total confluence
        conf['confluence_total'] = (
            conf['confluence_ema'] * 0.25 +
            conf['confluence_adx'] * 0.25 +
            conf['confluence_rsi'] * 0.15 +
            conf['confluence_macd'] * 0.20 +
            conf['confluence_bb'] * 0.15
        )

        # Signal alignment (all pointing same direction)
        signals = [conf['confluence_ema'], conf['confluence_adx'], conf['confluence_macd']]
        if all(s > 0.3 for s in signals):
            conf['signal_alignment'] = 1.0
        elif all(s < -0.3 for s in signals):
            conf['signal_alignment'] = -1.0
        else:
            conf['signal_alignment'] = 0.0

        # Indicator agreement ratio
        positive = sum(1 for s in signals if s > 0)
        conf['indicator_agreement'] = positive / len(signals)

        # Trend vs momentum confluence
        conf['trend_confluence'] = (conf['confluence_ema'] + conf['confluence_adx']) / 2
        conf['momentum_confluence'] = (conf['confluence_rsi'] + conf['confluence_macd']) / 2

        return conf

    def _create_spread_features(self, spread: float, atr: float, symbol: str) -> Dict:
        """Create spread-related features."""
        features = {}

        # Update historical spread
        if symbol not in self._historical_spread:
            self._historical_spread[symbol] = []
        if spread > 0:
            self._historical_spread[symbol].append(spread)
        if len(self._historical_spread[symbol]) > 100:
            self._historical_spread[symbol] = self._historical_spread[symbol][-100:]

        hist_spread = self._historical_spread[symbol]
        avg_spread = np.mean(hist_spread) if hist_spread else spread

        features['spread_current'] = spread
        features['spread_normalized'] = spread / atr if atr > 0 else 0

        if avg_spread > 0:
            features['spread_percentile'] = sum(1 for x in hist_spread if x < spread) / max(len(hist_spread), 1)
            features['spread_widening'] = 1.0 if spread > avg_spread * 1.5 else 0.0
        else:
            features['spread_percentile'] = 0.5
            features['spread_widening'] = 0.0

        # Spread quality (lower is better)
        features['spread_quality'] = 1.0 - min(1.0, features['spread_normalized'] * 2)

        return features

    def _create_regime_features(self, features: Dict) -> Dict:
        """Create market regime features."""
        regime = {}

        # Trend regime
        adx = features.get('adx_normalized', 0) * 100
        ema_trend = features.get('ema_trend_strength', 0)
        if adx > 40 and ema_trend > 0.5:
            regime['regime_trend'] = 1.0
        elif adx > 25:
            regime['regime_trend'] = 0.5
        else:
            regime['regime_trend'] = 0.0

        # Range regime
        bb_squeeze = features.get('bb_squeeze', 0)
        regime['regime_range'] = 1.0 if adx < 20 and bb_squeeze else 0.0

        # Volatility regime
        vol_regime = features.get('volatility_regime', 0)
        regime['regime_volatility'] = (vol_regime + 1) / 2  # Normalize to 0-1

        # Momentum regime
        macd_strength = features.get('macd_strength', 0)
        rsi_momentum = abs(features.get('rsi_momentum_strength', 0))
        regime['regime_momentum'] = min(1.0, (macd_strength + rsi_momentum) / 2)

        # Overall regime quality (higher = more tradeable)
        regime['regime_quality'] = (
            regime['regime_trend'] * 0.4 +
            (1 - regime['regime_range']) * 0.2 +
            (1 - abs(regime['regime_volatility'] - 0.5) * 2) * 0.2 +
            regime['regime_momentum'] * 0.2
        )

        # Confidence in regime assessment
        regime['regime_confidence'] = min(1.0, adx / 30)

        # Regime change probability (when indicators conflict)
        agreement = features.get('indicator_agreement', 0.5)
        regime['regime_change_probability'] = 1.0 - agreement

        # Regime duration (would need history)
        regime['regime_duration'] = 0.5

        return regime

    def _calculate_macro_alignment(self, fundamental: Dict, features: Dict) -> float:
        """Calculate alignment between fundamental and technical signals."""
        fund_score = fundamental.get('fundamental_score', 0)
        tech_score = features.get('confluence_total', 0)

        # Same direction = aligned
        if fund_score * tech_score > 0:
            return min(1.0, abs(fund_score) + abs(tech_score))
        else:
            return 0.0

    def _get_default_sentiment_features(self) -> Dict[str, float]:
        """Return default sentiment features when collector unavailable."""
        return {
            'news_sentiment_base': 0.0,
            'news_sentiment_quote': 0.0,
            'news_sentiment_combined': 0.0,
            'news_confidence': 0.0,
            'news_count_1h': 0,
            'news_impact_avg': 0.0
        }

    def _get_default_calendar_features(self) -> Dict[str, float]:
        """Return default calendar features when collector unavailable."""
        return {
            'hours_to_high_impact_base': 168.0,
            'hours_to_high_impact_quote': 168.0,
            'hours_to_any_event_base': 168.0,
            'hours_to_any_event_quote': 168.0,
            'high_impact_count_24h': 0,
            'event_risk_score': 0.0,
            'is_pre_event': 0.0,
            'is_post_event': 0.0
        }

    def _get_default_fundamental_features(self) -> Dict[str, float]:
        """Return default fundamental features when collector unavailable."""
        return {
            'rate_differential': 0.0,
            'rate_base': 0.0,
            'rate_quote': 0.0,
            'gdp_diff': 0.0,
            'cpi_diff': 0.0,
            'unemp_diff': 0.0,
            'vix_level': 15.0,
            'vix_normalized': 0.1,
            'yield_spread': 0.0,
            'dxy_index': 100.0,
            'fundamental_score': 0.0
        }

    def _get_social_features(self, symbol: str) -> Dict[str, float]:
        """
        Get social media sentiment features for symbol.

        NEW: Real-time sentiment from Twitter/Reddit.

        Args:
            symbol: Trading symbol (e.g., 'EURUSD')

        Returns:
            Dict of social sentiment features
        """
        if not self.social_features_enabled or not self.social_collector:
            return self._get_default_social_features()

        try:
            # Determine market type (forex by default for this engine)
            return self.social_collector.generate_features(symbol, market='forex')
        except Exception as e:
            logger.warning(f"Social features error for {symbol}: {e}")
            return self._get_default_social_features()

    def _get_default_social_features(self) -> Dict[str, float]:
        """Return default social features when collector unavailable."""
        return {
            'social_sentiment_score': 0.0,
            'social_confidence': 0.0,
            'social_volume_norm': 0.0,
            'social_bullish_ratio': 0.5,
            'social_bearish_ratio': 0.5,
            'twitter_sentiment': 0.0,
            'reddit_sentiment': 0.0,
            'twitter_volume_norm': 0.0,
            'reddit_mentions_norm': 0.0,
            'social_signals_agree': 0,
            'social_signal_bullish': 0,
            'social_signal_bearish': 0,
            'social_signal_strong': 0,
            'social_momentum': 0.0,
            'social_acceleration': 0.0,
            'social_volume_change': 0.0,
            'social_extreme_bullish': 0,
            'social_extreme_bearish': 0,
            'social_bullish_exhaustion': 0,
            'social_bearish_exhaustion': 0,
            'social_divergence': 0.0,
            'social_same_direction': 0,
            'social_high_divergence': 0,
            'social_contrarian_buy': 0,
            'social_contrarian_sell': 0
        }

    def parse_mql5_features(self, feature_array: List[float]) -> Dict[str, float]:
        """Parse feature array from MQL5 into dictionary."""
        if len(feature_array) != len(self.RAW_FEATURES):
            raise ValueError(f"Expected {len(self.RAW_FEATURES)} features, got {len(feature_array)}")
        return dict(zip(self.RAW_FEATURES, feature_array))

    def get_feature_count(self, include_expert: bool = True) -> int:
        """Get total number of features."""
        base_count = len(self.feature_names)
        if include_expert and self.expert_features_enabled:
            return base_count + 100  # Approximate expert feature count
        return base_count

    def get_expert_analysis(self, symbol: str, ohlcv: pd.DataFrame,
                           current_price: float, current_spread: float,
                           current_volume: float = 1.0, avg_volume: float = 1.0,
                           atr: float = 0.001, avg_atr: float = 0.001):
        """
        Get expert analysis results.

        Returns:
            ExpertAnalysis object with all insights, or None if unavailable
        """
        if not self.expert_features_enabled or not self.expert_engine:
            return None

        try:
            return self.expert_engine.analyze(
                symbol=symbol,
                ohlcv=ohlcv,
                current_price=current_price,
                current_spread=current_spread,
                current_volume=current_volume,
                avg_volume=avg_volume,
                atr=atr,
                avg_atr=avg_atr
            )
        except Exception as e:
            logger.warning(f"Expert analysis error: {e}")
            return None

    def start_expert_updates(self, symbols: List[str]):
        """Start background updates for expert modules."""
        if self.expert_engine:
            self.expert_engine.start_background_updates(symbols)

    def stop_expert_updates(self):
        """Stop background updates for expert modules."""
        if self.expert_engine:
            self.expert_engine.stop_background_updates()

    def get_feature_names(self) -> List[str]:
        """Get list of all feature names."""
        return self.feature_names.copy()

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get features organized by group."""
        return {
            'raw': self.RAW_FEATURES,
            'ema': [f for f in self.feature_names if 'ema' in f and f not in self.RAW_FEATURES],
            'adx': [f for f in self.feature_names if 'adx' in f or 'di_' in f and f not in self.RAW_FEATURES],
            'rsi': [f for f in self.feature_names if 'rsi' in f and f not in self.RAW_FEATURES],
            'macd': [f for f in self.feature_names if 'macd' in f and f not in self.RAW_FEATURES],
            'bollinger': [f for f in self.feature_names if 'bb_' in f and f not in self.RAW_FEATURES],
            'volatility': [f for f in self.feature_names if 'volatil' in f or 'atr' in f and f not in self.RAW_FEATURES],
            'price_action': [f for f in self.feature_names if 'candle' in f or 'price_' in f and f not in self.RAW_FEATURES],
            'time': [f for f in self.feature_names if 'hour' in f or 'day' in f or 'session' in f],
            'confluence': [f for f in self.feature_names if 'confluence' in f],
            'sentiment': [f for f in self.feature_names if 'news' in f],
            'calendar': [f for f in self.feature_names if 'event' in f or 'impact' in f],
            'fundamental': [f for f in self.feature_names if 'rate' in f or 'gdp' in f or 'vix' in f],
            'spread': [f for f in self.feature_names if 'spread' in f],
            'regime': [f for f in self.feature_names if 'regime' in f]
        }
