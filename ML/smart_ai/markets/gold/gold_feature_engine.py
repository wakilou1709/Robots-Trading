"""
Gold Feature Engine

Specialized feature engineering for XAUUSD trading using techniques
from professional gold traders and institutional-grade modules:

1. DXY Correlation Analysis + InterMarket Correlations
2. Real Yields Impact + Full FRED Fundamentals
3. Gold/Silver Ratio
4. Session-Specific Patterns (London Fix, COMEX)
5. Seasonal Patterns (Chinese NY, Diwali)
6. Safe Haven Flows (VIX correlation)
7. Technical Analysis (optimized for gold)
8. Support/Resistance at round numbers
9. Smart Money Concepts (Order Blocks, FVG, Liquidity)
10. COT Data (Commitment of Traders)
11. News & Sentiment Analysis
12. Economic Calendar (FOMC, NFP, CPI events)
13. Retail Sentiment (contrarian signals)
14. Order Flow & Volume Profile
15. Market Microstructure (VPIN, spread analysis)
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Local imports
from .gold_collectors import (
    GoldMacroCollector,
    GoldSilverRatioCollector,
    GoldSessionCollector,
    GoldSeasonalCollector
)

# === Expert modules (all with graceful fallback) ===
_EXPERT_BASE = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, _EXPERT_BASE)

def _safe_import(primary_path, fallback_path, class_name):
    """Import a class with graceful fallback to None."""
    try:
        mod = __import__(primary_path, fromlist=[class_name])
        return getattr(mod, class_name)
    except (ImportError, AttributeError):
        try:
            mod = __import__(fallback_path, fromlist=[class_name])
            return getattr(mod, class_name)
        except (ImportError, AttributeError):
            return None

# COT Collector
COTCollector = _safe_import(
    'smart_ai.experts.cot_collector', 'experts.cot_collector', 'COTCollector')

# InterMarket Correlations (DXY, VIX, SPX, Bonds, Gold, Oil)
InterMarketCorrelations = _safe_import(
    'smart_ai.experts.correlations', 'experts.correlations', 'InterMarketCorrelations')

# Smart Money Concepts (Order Blocks, FVG, Liquidity Sweeps, BOS/CHoCH)
SmartMoneyConcepts = _safe_import(
    'smart_ai.experts.smart_money_concepts', 'experts.smart_money_concepts', 'SmartMoneyConcepts')

# Retail Sentiment (contrarian signals)
RetailSentimentCollector = _safe_import(
    'smart_ai.experts.retail_sentiment', 'experts.retail_sentiment', 'RetailSentimentCollector')

# Order Flow & Volume Profile
OrderFlowAnalyzer = _safe_import(
    'smart_ai.experts.order_flow', 'experts.order_flow', 'OrderFlowAnalyzer')

# Market Microstructure (VPIN, spread, Kyle's Lambda)
MarketMicrostructure = _safe_import(
    'smart_ai.experts.market_microstructure', 'experts.market_microstructure', 'MarketMicrostructure')

# News Collector (RSS + NewsAPI sentiment)
NewsCollector = _safe_import(
    'smart_ai.collectors.news_collector', 'collectors.news_collector', 'NewsCollector')

# Calendar Collector (FOMC, NFP, CPI events)
CalendarCollector = _safe_import(
    'smart_ai.collectors.calendar_collector', 'collectors.calendar_collector', 'CalendarCollector')

# Fundamental Collector (full FRED macro data)
FundamentalCollector = _safe_import(
    'smart_ai.collectors.fundamental_collector', 'collectors.fundamental_collector', 'FundamentalCollector')

# Multi-Timeframe Analyzer (HTF/MTF/LTF confluence)
MultiTimeframeAnalyzer = _safe_import(
    'smart_ai.experts.multi_timeframe', 'experts.multi_timeframe', 'MultiTimeframeAnalyzer')

# Seasonality Analyzer (temporal patterns, session quality)
SeasonalityAnalyzer = _safe_import(
    'smart_ai.experts.seasonality', 'experts.seasonality', 'SeasonalityAnalyzer')

# Advanced Risk Manager (VaR, CVaR, vol regimes, tail risk)
AdvancedRiskManager = _safe_import(
    'smart_ai.experts.advanced_risk', 'experts.advanced_risk', 'AdvancedRiskManager')

logger = logging.getLogger(__name__)


class GoldFeatureEngine:
    """
    Generates gold-specific features for ML models.

    Feature categories:
    - Technical (40+ features): Price action, momentum, volatility
    - Macro (20+ features): DXY, yields, inflation, VIX
    - Ratio (10+ features): Gold/Silver, correlations
    - Session (15+ features): London Fix, COMEX timing
    - Seasonal (15+ features): Monthly patterns, events
    - Round Numbers (10+ features): Key price levels

    Total: ~110 gold-specific features
    """

    # Key gold price levels (psychological)
    ROUND_NUMBERS = [1800, 1850, 1900, 1950, 2000, 2050, 2100, 2150, 2200, 2250, 2300, 2400, 2500]

    # Seasonal bias mapping (month -> bias score)
    SEASONAL_BIAS = {
        1: 0.6, 2: 0.6, 3: 0.5, 4: 0.4, 5: 0.4, 6: 0.45,
        7: 0.5, 8: 0.5, 9: 0.6, 10: 0.65, 11: 0.6, 12: 0.5
    }

    def __init__(self, fred_api_key: Optional[str] = None):
        """Initialize gold feature engine with ALL collectors and experts."""
        # === Gold-specific collectors ===
        self.macro_collector = GoldMacroCollector(fred_api_key=fred_api_key)
        self.ratio_collector = GoldSilverRatioCollector()
        self.session_collector = GoldSessionCollector()
        self.seasonal_collector = GoldSeasonalCollector()

        # === Expert modules (institutional-grade) ===
        self.cot_collector = self._init_module(COTCollector, 'COTCollector')
        self.correlation_analyzer = self._init_module(
            InterMarketCorrelations, 'InterMarketCorrelations')
        self.smc_analyzer = self._init_module(
            SmartMoneyConcepts, 'SmartMoneyConcepts')
        self.retail_sentiment = self._init_module(
            RetailSentimentCollector, 'RetailSentimentCollector')
        self.order_flow = self._init_module(
            OrderFlowAnalyzer, 'OrderFlowAnalyzer')
        self.microstructure = self._init_module(
            MarketMicrostructure, 'MarketMicrostructure')
        self.news_collector = self._init_module(
            NewsCollector, 'NewsCollector')
        self.calendar_collector = self._init_module(
            CalendarCollector, 'CalendarCollector')
        self.fundamental_collector = self._init_module(
            FundamentalCollector, 'FundamentalCollector',
            api_key=fred_api_key) if FundamentalCollector else None

        # === New expert modules (Phase 2) ===
        self.mtf_analyzer = self._init_module(
            MultiTimeframeAnalyzer, 'MultiTimeframeAnalyzer')
        self.seasonality_analyzer = self._init_module(
            SeasonalityAnalyzer, 'SeasonalityAnalyzer')
        self.risk_manager = self._init_module(
            AdvancedRiskManager, 'AdvancedRiskManager')

        self.feature_names = []
        active = sum(1 for x in [
            self.cot_collector, self.correlation_analyzer, self.smc_analyzer,
            self.retail_sentiment, self.order_flow, self.microstructure,
            self.news_collector, self.calendar_collector, self.fundamental_collector,
            self.mtf_analyzer, self.seasonality_analyzer, self.risk_manager
        ] if x is not None)
        logger.info(f"GoldFeatureEngine initialized ({active}/12 expert modules active)")

    @staticmethod
    def _init_module(cls, name, **kwargs):
        """Safely initialize an expert module, returning None on failure."""
        if cls is None:
            logger.info(f"{name}: not available (import failed)")
            return None
        try:
            return cls(**kwargs)
        except Exception as e:
            logger.warning(f"{name} init failed: {e}")
            return None

    def generate_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate technical analysis features optimized for gold."""
        features = pd.DataFrame(index=df.index)

        # === PRICE ACTION ===
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_2'] = df['close'].pct_change(2)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)
        features['returns_20'] = df['close'].pct_change(20)

        # Log returns
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Range and position
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Body and wicks
        body = df['close'] - df['open']
        features['body_ratio'] = body / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # === MOVING AVERAGES (Gold traders love MAs) ===
        for period in [9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # Golden cross / Death cross (50/200)
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['ma_spread_50_200'] = (sma_50 - sma_200) / sma_200

        # === MOMENTUM ===
        # RSI
        for period in [9, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / df['close']
        features['macd_signal'] = macd_signal / df['close']
        features['macd_hist'] = (macd - macd_signal) / df['close']
        features['macd_cross_up'] = ((macd > macd_signal) & (macd.shift(1) <= macd_signal.shift(1))).astype(int)
        features['macd_cross_down'] = ((macd < macd_signal) & (macd.shift(1) >= macd_signal.shift(1))).astype(int)

        # Stochastic
        for period in [9, 14, 21]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        features['williams_r_14'] = -100 * (df['high'].rolling(14).max() - df['close']) / \
                                    (df['high'].rolling(14).max() - df['low'].rolling(14).min() + 1e-10)

        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = df['close'].pct_change(period)

        # === VOLATILITY ===
        # ATR
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)

        for period in [10, 14, 21]:
            atr = tr.rolling(period).mean()
            features[f'atr_{period}'] = atr / df['close']
            features[f'atr_{period}_percentile'] = atr.rolling(100).apply(
                lambda x: (x.iloc[-1] > x).mean() if len(x) > 0 else 0.5
            )

        # Bollinger Bands
        for period in [20, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'bb_width_{period}'] = 4 * std / sma
            features[f'bb_position_{period}'] = (df['close'] - (sma - 2 * std)) / (4 * std + 1e-10)
            features[f'bb_squeeze_{period}'] = (std < std.rolling(100).mean() * 0.8).astype(int)

        # Keltner Channels
        ema_20 = df['close'].ewm(span=20).mean()
        atr_10 = tr.rolling(10).mean()
        features['keltner_position'] = (df['close'] - ema_20) / (2 * atr_10 + 1e-10)

        # === ADX (Trend Strength) ===
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        for period in [14, 21]:
            tr_smooth = tr.rolling(period).mean()
            plus_di = 100 * plus_dm.rolling(period).mean() / (tr_smooth + 1e-10)
            minus_di = 100 * minus_dm.rolling(period).mean() / (tr_smooth + 1e-10)
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            features[f'adx_{period}'] = dx.rolling(period).mean()
            features[f'di_diff_{period}'] = plus_di - minus_di

        # === VOLUME (if available) ===
        if 'volume' in df.columns and df['volume'].sum() > 0:
            features['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()

            # OBV
            obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
            features['obv_slope'] = obv.diff(10) / (obv.rolling(10).std() + 1e-10)

            # Volume-Price Trend
            vpt = ((df['close'].diff() / df['close'].shift(1)) * df['volume']).cumsum()
            features['vpt_slope'] = vpt.diff(10) / (vpt.rolling(10).std() + 1e-10)

        return features

    def generate_round_number_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate RELATIVE features based on psychological round number levels.

        Only 5 relative features (no absolute dist_to_{level} that leak price info):
        - dist_to_nearest_round: normalized distance to closest round number
        - dist_to_nearest_above: distance to first round above
        - dist_to_nearest_below: distance to first round below
        - at_round_number: boolean (within 0.5%)
        - between_rounds_position: 0=on support, 1=on resistance
        """
        features = pd.DataFrame(index=df.index)
        current_price = df['close']
        levels = np.array(self.ROUND_NUMBERS)

        # Vectorized: find nearest above and below for each price
        nearest_above = current_price.apply(
            lambda x: min([l for l in levels if l > x], default=x + 100)
        )
        nearest_below = current_price.apply(
            lambda x: max([l for l in levels if l < x], default=x - 100)
        )

        # Normalized distances (relative to price)
        features['dist_to_nearest_above'] = (nearest_above - current_price) / current_price
        features['dist_to_nearest_below'] = (current_price - nearest_below) / current_price

        # Distance to closest round number (whichever is nearer)
        features['dist_to_nearest_round'] = features[['dist_to_nearest_above', 'dist_to_nearest_below']].min(axis=1)

        # At round number (within 0.5%)
        features['at_round_number'] = (features['dist_to_nearest_round'] < 0.005).astype(int)

        # Position between enclosing rounds: 0 = at support, 1 = at resistance
        range_size = nearest_above - nearest_below
        features['between_rounds_position'] = np.where(
            range_size > 0,
            (current_price - nearest_below) / range_size,
            0.5
        )

        return features

    def generate_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate candlestick pattern features."""
        features = pd.DataFrame(index=df.index)

        # Body characteristics
        body = df['close'] - df['open']
        body_abs = abs(body)
        range_size = df['high'] - df['low']

        # Consecutive patterns
        bullish = (df['close'] > df['open']).astype(int)
        features['consec_bullish'] = bullish.rolling(3).sum()
        features['consec_bearish'] = (1 - bullish).rolling(3).sum()

        # Doji (small body)
        features['doji'] = (body_abs / (range_size + 1e-10) < 0.1).astype(int)

        # Hammer/Shooting star
        features['hammer'] = (
            (df['close'] > df['open']) &
            (body_abs / (range_size + 1e-10) > 0.3) &
            ((df['open'] - df['low']) > body_abs * 2)
        ).astype(int)

        features['shooting_star'] = (
            (df['close'] < df['open']) &
            (body_abs / (range_size + 1e-10) > 0.3) &
            ((df['high'] - df['open']) > body_abs * 2)
        ).astype(int)

        # Engulfing patterns
        features['bullish_engulfing'] = (
            (df['close'] > df['open']) &
            (df['close'].shift(1) < df['open'].shift(1)) &
            (df['close'] > df['open'].shift(1)) &
            (df['open'] < df['close'].shift(1))
        ).astype(int)

        features['bearish_engulfing'] = (
            (df['close'] < df['open']) &
            (df['close'].shift(1) > df['open'].shift(1)) &
            (df['close'] < df['open'].shift(1)) &
            (df['open'] > df['close'].shift(1))
        ).astype(int)

        # Inside bar (consolidation)
        features['inside_bar'] = (
            (df['high'] < df['high'].shift(1)) &
            (df['low'] > df['low'].shift(1))
        ).astype(int)

        # Outside bar (volatility expansion)
        features['outside_bar'] = (
            (df['high'] > df['high'].shift(1)) &
            (df['low'] < df['low'].shift(1))
        ).astype(int)

        return features

    def generate_ichimoku_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate Ichimoku Kinko Hyo features (vectorized).

        Standard periods: Tenkan=9, Kijun=26, Senkou B=52 (Gold H1).
        Returns 8 features: tenkan_sen, kijun_sen, tk_cross, price_vs_kumo,
        kumo_thickness, chikou_position, future_kumo, signal_strength.
        """
        features = pd.DataFrame(index=df.index)

        # Ichimoku components
        high = df['high']
        low = df['low']
        close = df['close']

        # Tenkan-sen (Conversion Line) = (9-period high + 9-period low) / 2
        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2

        # Kijun-sen (Base Line) = (26-period high + 26-period low) / 2
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2

        # Senkou Span A = (Tenkan + Kijun) / 2, shifted forward 26 periods
        senkou_a = ((tenkan + kijun) / 2).shift(26)

        # Senkou Span B = (52-period high + 52-period low) / 2, shifted forward 26
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

        # Chikou Span = Close shifted back 26 periods
        chikou = close.shift(-26)

        # Feature 1: Tenkan-Kijun distance (normalized)
        features['ichi_tk_dist'] = (tenkan - kijun) / (close + 1e-10)

        # Feature 2: Tenkan-Kijun cross signal
        tk_diff = tenkan - kijun
        tk_diff_prev = tk_diff.shift(1)
        features['ichi_tk_cross'] = np.where(
            (tk_diff > 0) & (tk_diff_prev <= 0), 1.0,
            np.where((tk_diff < 0) & (tk_diff_prev >= 0), -1.0, 0.0)
        )

        # Feature 3: Price vs Kumo (cloud) position
        kumo_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        kumo_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        features['ichi_price_vs_kumo'] = np.where(
            close > kumo_top, 1.0,
            np.where(close < kumo_bottom, -1.0, 0.0)
        )

        # Feature 4: Kumo thickness (normalized)
        features['ichi_kumo_thickness'] = (kumo_top - kumo_bottom) / (close + 1e-10)

        # Feature 5: Chikou position vs price 26 bars ago
        price_26_ago = close.shift(26)
        features['ichi_chikou_position'] = np.where(
            chikou > price_26_ago, 1.0,
            np.where(chikou < price_26_ago, -1.0, 0.0)
        )

        # Feature 6: Future Kumo direction (current Senkou A vs B, unshifted)
        current_senkou_a = (tenkan + kijun) / 2
        current_senkou_b = (high.rolling(52).max() + low.rolling(52).min()) / 2
        features['ichi_future_kumo'] = np.where(
            current_senkou_a > current_senkou_b, 1.0,
            np.where(current_senkou_a < current_senkou_b, -1.0, 0.0)
        )

        # Feature 7: Price distance to Kijun-sen (normalized)
        features['ichi_price_kijun_dist'] = (close - kijun) / (close + 1e-10)

        # Feature 8: Signal strength (composite: how many Ichimoku signals agree)
        bullish_signals = (
            (features['ichi_price_vs_kumo'] > 0).astype(float) +
            (features['ichi_tk_dist'] > 0).astype(float) +
            (features['ichi_future_kumo'] > 0).astype(float) +
            (features['ichi_price_kijun_dist'] > 0).astype(float)
        )
        features['ichi_signal_strength'] = (bullish_signals / 4.0) * 2 - 1  # Scale to [-1, 1]

        return features

    def generate_mtf_features(self, df: pd.DataFrame, mode: str = 'training') -> Dict[str, float]:
        """
        Generate Multi-Timeframe features by resampling H1 to H4 and D1.

        Returns 15 features: trend_alignment, confluence_score, divergence, etc.
        """
        if self.mtf_analyzer is None:
            return {}
        try:
            # Resample H1 → H4
            h4_df = df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna() if 'volume' in df.columns else df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
            }).dropna()

            # Resample H1 → D1
            d1_df = df.resample('1D').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna() if 'volume' in df.columns else df.resample('1D').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
            }).dropna()

            # Need enough bars for analysis
            if len(h4_df) < 50 or len(d1_df) < 20:
                logger.warning("Not enough bars for MTF analysis after resampling")
                return {}

            return self.mtf_analyzer.generate_features(d1_df, h4_df, df)

        except Exception as e:
            logger.warning(f"MTF feature generation error: {e}")
            return {}

    def generate_extended_seasonal_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate EXTENDED seasonal features that complement the basic ones.
        Only features NOT already in generate_seasonal_features_vectorized().

        8 unique features: month_end, quarter_end, year_end, near_holiday,
        low_liquidity, session_quality, eom_bullish/bearish, day_pattern.
        """
        features = pd.DataFrame(index=df.index)
        month = df.index.month
        day = df.index.day
        dow = df.index.dayofweek
        hour = df.index.hour

        # Month/Quarter/Year end indicators
        # Month end: last 3 business days
        features['season_is_month_end'] = (day >= 27).astype(int)
        features['season_is_quarter_end'] = (
            ((month.isin([3, 6, 9, 12])) & (day >= 27))
        ).astype(int)
        features['season_is_year_end'] = ((month == 12) & (day >= 27)).astype(int)

        # Near holiday (major US/UK holidays approximations)
        # Christmas + New Year period, US Independence, Thanksgiving
        features['season_near_holiday'] = (
            ((month == 12) & (day >= 23)) |     # Christmas week
            ((month == 1) & (day <= 3)) |        # New Year
            ((month == 7) & (day >= 3) & (day <= 5)) |  # US Independence
            ((month == 11) & (day >= 22) & (day <= 28) & (dow == 3))  # Thanksgiving
        ).astype(int)

        # Low liquidity periods for gold
        features['season_low_liquidity'] = (
            ((hour >= 21) | (hour < 2)) |        # Late night
            (dow >= 4) & (hour >= 20) |           # Friday evening
            features['season_near_holiday'].astype(bool)
        ).astype(int)

        # Session quality for gold (best during London and NY overlap)
        quality = pd.Series(0.5, index=df.index)
        quality = quality.where(~((hour >= 8) & (hour < 17)), 0.8)   # London hours
        quality = quality.where(~((hour >= 13) & (hour < 16)), 1.0)  # Overlap
        quality = quality.where(~((hour >= 21) | (hour < 3)), 0.2)   # Dead zone
        features['season_session_quality'] = quality

        # End-of-month effects on gold
        # Gold tends to be slightly bullish at month end (rebalancing flows)
        features['season_eom_bullish'] = ((day >= 27) & (month.isin([1, 2, 9, 10, 11]))).astype(int)
        features['season_eom_bearish'] = ((day >= 27) & (month.isin([4, 5, 6]))).astype(int)

        # Day-of-week pattern for gold (Monday=0, Friday=4)
        # Gold historically stronger Mon-Wed, weaker Thu-Fri
        day_pattern_map = {0: 0.6, 1: 0.6, 2: 0.55, 3: 0.45, 4: 0.4}
        features['season_day_pattern'] = dow.map(day_pattern_map).fillna(0.5)

        return features

    def generate_risk_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Generate risk management features from price returns.

        Returns 15 features: VaR, CVaR, volatility, vol regime, tail risk, etc.
        """
        if self.risk_manager is None:
            return {}
        try:
            returns = df['close'].pct_change().dropna()
            if len(returns) < 50:
                logger.warning("Not enough data for risk features")
                return {}

            # Build a simple equity curve
            equity_curve = (1 + returns).cumprod()

            return self.risk_manager.generate_features(returns, equity_curve)

        except Exception as e:
            logger.warning(f"Risk feature generation error: {e}")
            return {}

    def generate_seasonality_expert_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Get features from SeasonalityAnalyzer for inference (single timestamp).
        """
        if self.seasonality_analyzer is None:
            return {}
        try:
            return self.seasonality_analyzer.get_features('XAUUSD', timestamp)
        except Exception as e:
            logger.warning(f"Seasonality expert features error: {e}")
            return {}

    def generate_macro_features(self) -> Dict[str, float]:
        """Generate macro-economic features for gold (inference/live mode)."""
        return self.macro_collector.collect_all()

    def generate_ratio_features(self) -> Dict[str, float]:
        """Generate gold/silver ratio features (inference/live mode)."""
        return self.ratio_collector.get_ratio()

    def generate_session_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Generate session-specific features (single timestamp, for inference)."""
        return self.session_collector.get_session_features(timestamp)

    def generate_seasonal_features(self, timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """Generate seasonal features (single timestamp, for inference)."""
        return self.seasonal_collector.get_seasonal_features(timestamp)

    # === VECTORIZED METHODS (for training mode) ===

    def generate_session_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate session features for ALL bars using vectorized operations.
        Each bar gets its own session features based on its timestamp.
        """
        features = pd.DataFrame(index=df.index)
        hour = df.index.hour
        dow = df.index.dayofweek

        # Session detection
        features['gold_asia_session'] = ((hour >= 23) | (hour < 7)).astype(int)
        features['gold_london_session'] = ((hour >= 7) & (hour < 16)).astype(int)
        features['gold_ny_session'] = ((hour >= 13) & (hour < 22)).astype(int)

        # Key gold times
        features['gold_london_fix_am'] = ((hour >= 10) & (hour < 11)).astype(int)
        features['gold_london_fix_pm'] = ((hour >= 15) & (hour < 16)).astype(int)
        features['gold_comex_active'] = ((hour >= 14) & (hour < 19)).astype(int)

        # Overlap and liquidity
        features['gold_london_ny_overlap'] = ((hour >= 13) & (hour < 16)).astype(int)
        features['gold_low_liquidity'] = ((hour >= 21) | (hour < 2)).astype(int)

        # Day of week
        features['gold_monday'] = (dow == 0).astype(int)
        features['gold_friday'] = (dow == 4).astype(int)
        features['gold_weekend_risk'] = ((dow == 4) & (hour >= 20)).astype(int)
        features['gold_prime_time'] = ((hour >= 8) & (hour < 17)).astype(int)

        # Cyclical encoding
        features['gold_hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['gold_hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['gold_dow_sin'] = np.sin(2 * np.pi * dow / 5)
        features['gold_dow_cos'] = np.cos(2 * np.pi * dow / 5)

        return features

    def generate_seasonal_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate seasonal features for ALL bars using vectorized operations.
        Each bar gets its own seasonal features based on its month.
        """
        features = pd.DataFrame(index=df.index)
        month = df.index.month
        day = df.index.day

        # Seasonal bias (mapped per bar)
        features['gold_seasonal_bias'] = month.map(self.SEASONAL_BIAS)
        features['gold_seasonal_bullish'] = (features['gold_seasonal_bias'] > 0.55).astype(int)
        features['gold_seasonal_bearish'] = (features['gold_seasonal_bias'] < 0.45).astype(int)

        # Special events
        features['gold_chinese_new_year'] = ((month == 1) | ((month == 2) & (day < 15))).astype(int)
        features['gold_diwali_season'] = ((month == 10) | (month == 11)).astype(int)
        features['gold_year_end'] = ((month == 12) & (day > 20)).astype(int)

        # Quarters
        features['gold_q1'] = (month <= 3).astype(int)
        features['gold_q2'] = ((month >= 4) & (month <= 6)).astype(int)
        features['gold_q3'] = ((month >= 7) & (month <= 9)).astype(int)
        features['gold_q4'] = (month >= 10).astype(int)

        # Cyclical encoding
        features['gold_month_sin'] = np.sin(2 * np.pi * month / 12)
        features['gold_month_cos'] = np.cos(2 * np.pi * month / 12)

        return features

    def generate_cot_features(self) -> Dict[str, float]:
        """
        Generate COT (Commitment of Traders) features for gold futures.
        Uses code '088691' (GOLD) from CFTC data.

        Returns dict of COT features; all 0.0 if COT is unavailable/fallback.
        """
        if self.cot_collector is None:
            return self._default_cot_features()

        try:
            # Collect gold COT data
            self.cot_collector.collect(currencies=['GOLD'])
            cot_features = self.cot_collector.get_features('GOLDUSD')

            # Rename to gold-specific prefix
            gold_cot = {}
            for key, val in cot_features.items():
                gold_cot[f'gold_{key}'] = val
            return gold_cot

        except Exception as e:
            logger.warning(f"COT feature generation error: {e}")
            return self._default_cot_features()

    def _default_cot_features(self) -> Dict[str, float]:
        """Return zero COT features (neutral fallback)."""
        return {
            'gold_cot_score': 0.0, 'gold_cot_strength': 0.0,
            'gold_cot_long_base': 0.0, 'gold_cot_short_base': 0.0,
            'gold_cot_commercial_divergence': 0.0,
            'gold_cot_extreme_positioning': 0.0,
            'gold_cot_positioning_shift': 0.0,
            'gold_cot_base_net_pct': 0.0, 'gold_cot_base_extreme_long': 0.0,
            'gold_cot_base_extreme_short': 0.0, 'gold_cot_base_commercial_pct': 0.0,
            'gold_cot_quote_net_pct': 0.0, 'gold_cot_quote_extreme_long': 0.0,
            'gold_cot_quote_extreme_short': 0.0, 'gold_cot_quote_commercial_pct': 0.0,
        }

    # === EXPERT MODULE FEATURE METHODS ===

    def generate_correlation_features(self) -> Dict[str, float]:
        """InterMarket correlations: DXY, VIX, SPX, Bonds, Oil cross-asset signals."""
        if self.correlation_analyzer is None:
            return {}
        try:
            return self.correlation_analyzer.get_features('XAUUSD')
        except Exception as e:
            logger.warning(f"Correlation features error: {e}")
            return {}

    def generate_smc_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Smart Money Concepts: Order Blocks, FVG, Liquidity, BOS/CHoCH."""
        if self.smc_analyzer is None:
            return {}
        try:
            return self.smc_analyzer.get_features(df, symbol='XAUUSD')
        except Exception as e:
            logger.warning(f"SMC features error: {e}")
            return {}

    def generate_news_features(self) -> Dict[str, float]:
        """News sentiment from RSS feeds and NewsAPI."""
        if self.news_collector is None:
            return {}
        try:
            # Fetch latest news then get features
            self.news_collector._fetch_data()
            return self.news_collector.get_features('XAUUSD')
        except Exception as e:
            logger.warning(f"News features error: {e}")
            return {}

    def generate_calendar_features(self) -> Dict[str, float]:
        """Economic calendar: FOMC, NFP, CPI events risk."""
        if self.calendar_collector is None:
            return {}
        try:
            self.calendar_collector._fetch_data()
            return self.calendar_collector.get_features('XAUUSD')
        except Exception as e:
            logger.warning(f"Calendar features error: {e}")
            return {}

    def generate_fundamental_features(self) -> Dict[str, float]:
        """Full FRED fundamental data: rates, GDP, CPI, unemployment."""
        if self.fundamental_collector is None:
            return {}
        try:
            self.fundamental_collector._fetch_data()
            return self.fundamental_collector.get_features('XAUUSD')
        except Exception as e:
            logger.warning(f"Fundamental features error: {e}")
            return {}

    def generate_retail_sentiment_features(self) -> Dict[str, float]:
        """Retail trader positioning (contrarian signals)."""
        if self.retail_sentiment is None:
            return {}
        try:
            return self.retail_sentiment.get_features('XAUUSD')
        except Exception as e:
            logger.warning(f"Retail sentiment features error: {e}")
            return {}

    def generate_order_flow_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Order flow: Volume Profile, Delta, Absorption, Imbalance."""
        if self.order_flow is None:
            return {}
        try:
            return self.order_flow.get_features(df, symbol='XAUUSD')
        except Exception as e:
            logger.warning(f"Order flow features error: {e}")
            return {}

    def generate_microstructure_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Market microstructure: VPIN, spread analysis, Kyle's Lambda."""
        if self.microstructure is None:
            return {}
        try:
            return self.microstructure.generate_features(df)
        except Exception as e:
            logger.warning(f"Microstructure features error: {e}")
            return {}

    def generate_all_features(self, df: pd.DataFrame,
                               timestamp: Optional[datetime] = None,
                               mode: str = 'inference') -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all gold-specific features.

        Args:
            df: OHLCV DataFrame with gold price data (DatetimeIndex required for training mode)
            timestamp: Current timestamp for session/seasonal features (inference mode only)
            mode: 'training' uses vectorized per-bar features + yfinance historical data
                  'inference' (default) uses point-in-time features for live trading

        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info(f"Generating gold features ({len(df)} bars, mode={mode})...")

        if timestamp is None:
            timestamp = datetime.now()

        # Technical features (time-series) — same for both modes
        tech_features = self.generate_technical_features(df)
        round_features = self.generate_round_number_features(df)
        pattern_features = self.generate_pattern_features(df)

        # Ichimoku features (time-series, vectorized) — same for both modes
        ichimoku_features = self.generate_ichimoku_features(df)

        # Combine time-series features
        all_features = pd.concat([tech_features, round_features, pattern_features, ichimoku_features], axis=1)

        if mode == 'training':
            # === TRAINING MODE: vectorized per-bar features ===

            # Session features: one per bar based on bar's timestamp
            session_vec = self.generate_session_features_vectorized(df)
            all_features = pd.concat([all_features, session_vec], axis=1)

            # Seasonal features: one per bar based on bar's month
            seasonal_vec = self.generate_seasonal_features_vectorized(df)
            all_features = pd.concat([all_features, seasonal_vec], axis=1)

            # Extended seasonal features (unique to SeasonalityAnalyzer)
            extended_seasonal = self.generate_extended_seasonal_vectorized(df)
            all_features = pd.concat([all_features, extended_seasonal], axis=1)

            # Historical macro data via yfinance (daily → hourly via merge+ffill)
            start_date = df.index.min().strftime('%Y-%m-%d')
            end_date = df.index.max().strftime('%Y-%m-%d')

            macro_series = self.macro_collector.get_historical_macro_series(start_date, end_date)
            if macro_series is not None:
                # Merge daily macro data to hourly bars via date-based join
                macro_series.index = pd.to_datetime(macro_series.index)
                for col in macro_series.columns:
                    # Map daily values to hourly bars by date
                    daily_map = macro_series[col].dropna()
                    all_features[col] = df.index.normalize().map(
                        daily_map.to_dict()
                    )
                all_features[macro_series.columns] = all_features[macro_series.columns].ffill(limit=24).bfill(limit=24).fillna(0)
                logger.info(f"Merged {len(macro_series.columns)} macro features from yfinance")
            else:
                # No macro data → set to 0.0
                for col in ['dxy_value', 'vix_level', 'nominal_yield_10y']:
                    all_features[col] = 0.0
                logger.warning("No yfinance macro data available, macro features set to 0.0")

            # Historical gold/silver ratio via yfinance
            ratio_series = self.ratio_collector.get_historical_ratio_series(start_date, end_date)
            if ratio_series is not None:
                ratio_series.index = pd.to_datetime(ratio_series.index)
                daily_ratio = ratio_series.dropna()
                all_features['gold_silver_ratio'] = df.index.normalize().map(
                    daily_ratio.to_dict()
                )
                all_features['gold_silver_ratio'] = all_features['gold_silver_ratio'].ffill(limit=24).bfill(limit=24).fillna(0)
                # Derived ratio features
                historical_avg = 65
                all_features['ratio_vs_avg'] = np.where(
                    all_features['gold_silver_ratio'] > 0,
                    (all_features['gold_silver_ratio'] - historical_avg) / historical_avg,
                    0.0
                )
                all_features['ratio_elevated'] = (all_features['gold_silver_ratio'] > 80).astype(int)
                all_features['ratio_depressed'] = (all_features['gold_silver_ratio'] < 50).astype(int)
                logger.info("Merged gold/silver ratio from yfinance")
            else:
                for col in ['gold_silver_ratio', 'ratio_vs_avg', 'ratio_elevated', 'ratio_depressed']:
                    all_features[col] = 0.0
                logger.warning("No yfinance ratio data available, ratio features set to 0.0")

            # COT features (point-in-time for now — weekly data doesn't vary per bar)
            cot_dict = self.generate_cot_features()
            for key, value in cot_dict.items():
                all_features[key] = value

        else:
            # === INFERENCE MODE: point-in-time broadcast (existing behavior) ===
            macro_dict = self.generate_macro_features()
            ratio_dict = self.generate_ratio_features()
            session_dict = self.generate_session_features(timestamp)
            seasonal_dict = self.generate_seasonal_features(timestamp)
            cot_dict = self.generate_cot_features()

            for feat_dict in [macro_dict, ratio_dict, session_dict, seasonal_dict, cot_dict]:
                for key, value in feat_dict.items():
                    all_features[key] = value

        # === EXPERT MODULES (both modes — point-in-time broadcast) ===
        # These produce point-in-time features that are broadcast to all rows.
        # In training mode they are constants per training run (acceptable for
        # weekly/daily data like correlations, COT, sentiment).

        expert_dicts = [
            ('correlations', self.generate_correlation_features()),
            ('news', self.generate_news_features()),
            ('calendar', self.generate_calendar_features()),
            ('fundamental', self.generate_fundamental_features()),
            ('retail_sentiment', self.generate_retail_sentiment_features()),
            ('multi_timeframe', self.generate_mtf_features(df, mode=mode)),
            ('risk', self.generate_risk_features(df)),
        ]

        # Seasonality expert features (inference mode only — training uses vectorized)
        if mode != 'training':
            expert_dicts.append(
                ('seasonality_expert', self.generate_seasonality_expert_features(timestamp))
            )
        for name, feat_dict in expert_dicts:
            if feat_dict:
                for key, value in feat_dict.items():
                    all_features[key] = value
                logger.info(f"  Added {len(feat_dict)} {name} features")

        # === EXPERT MODULES needing DataFrame (per-bar analysis) ===
        # SMC, OrderFlow, Microstructure analyze the price data directly
        smc_dict = self.generate_smc_features(df)
        if smc_dict:
            for key, value in smc_dict.items():
                all_features[key] = value
            logger.info(f"  Added {len(smc_dict)} SMC features")

        of_dict = self.generate_order_flow_features(df)
        if of_dict:
            for key, value in of_dict.items():
                all_features[key] = value
            logger.info(f"  Added {len(of_dict)} order flow features")

        micro_dict = self.generate_microstructure_features(df)
        if micro_dict:
            for key, value in micro_dict.items():
                all_features[key] = value
            logger.info(f"  Added {len(micro_dict)} microstructure features")

        # Clean up
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        nan_pct = all_features.isna().mean().mean()
        if nan_pct > 0.10:
            logger.warning(f"High NaN rate ({nan_pct:.1%}) in gold features before fill.")
        all_features = all_features.ffill(limit=5).bfill(limit=5).fillna(0)

        # Drop warmup period
        warmup = 200
        all_features = all_features.iloc[warmup:]

        self.feature_names = list(all_features.columns)
        logger.info(f"Generated {len(self.feature_names)} gold features (mode={mode})")

        return all_features, self.feature_names

    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Return features grouped by category."""
        return {
            'technical': [
                'returns_1', 'rsi_14', 'macd', 'stoch_k_14', 'adx_14',
                'bb_position_20', 'atr_14', 'golden_cross'
            ],
            'round_numbers': [
                'dist_to_nearest_round', 'dist_to_nearest_above', 'dist_to_nearest_below',
                'at_round_number', 'between_rounds_position'
            ],
            'patterns': [
                'doji', 'hammer', 'shooting_star', 'bullish_engulfing',
                'bearish_engulfing', 'inside_bar', 'outside_bar'
            ],
            'macro': [
                'dxy_value', 'vix_level', 'nominal_yield_10y'
            ],
            'ratio': [
                'gold_silver_ratio', 'ratio_vs_avg', 'ratio_elevated', 'ratio_depressed'
            ],
            'session': [
                'gold_london_fix_am', 'gold_london_fix_pm', 'gold_comex_active',
                'gold_london_ny_overlap', 'gold_prime_time',
                'gold_hour_sin', 'gold_hour_cos', 'gold_dow_sin', 'gold_dow_cos'
            ],
            'seasonal': [
                'gold_seasonal_bias', 'gold_chinese_new_year', 'gold_diwali_season',
                'gold_q1', 'gold_q4', 'gold_month_sin', 'gold_month_cos'
            ],
            'cot': [
                'gold_cot_score', 'gold_cot_strength',
                'gold_cot_commercial_divergence', 'gold_cot_extreme_positioning',
                'gold_cot_base_net_pct'
            ],
            'correlations': [
                'corr_risk_score', 'corr_dollar_strength', 'corr_yield_slope',
                'corr_alignment', 'corr_divergence', 'corr_bullish', 'corr_confidence'
            ],
            'smart_money': [
                'smc_structure', 'smc_structure_confidence', 'smc_at_ob', 'smc_at_fvg',
                'smc_recent_sweep', 'smc_pd_level', 'smc_total_confluence'
            ],
            'news': [
                'news_sentiment_base', 'news_sentiment_combined',
                'news_confidence', 'news_impact_avg'
            ],
            'calendar': [
                'hours_to_high_impact_base', 'event_risk_score',
                'is_pre_event', 'high_impact_count_24h'
            ],
            'fundamental': [
                'rate_differential', 'gdp_diff', 'cpi_diff',
                'yield_spread', 'fundamental_score'
            ],
            'retail_sentiment': [
                'retail_net_position', 'retail_contrarian_bullish',
                'retail_contrarian_strength', 'retail_sentiment_score'
            ],
            'order_flow': [
                'of_price_vs_poc', 'of_delta_divergence',
                'of_absorption', 'of_buy_imbalance'
            ],
            'microstructure': [
                'micro_spread_bps', 'micro_vpin',
                'micro_flow_imbalance', 'micro_liquidity'
            ],
            'ichimoku': [
                'ichi_tk_dist', 'ichi_tk_cross', 'ichi_price_vs_kumo',
                'ichi_kumo_thickness', 'ichi_chikou_position', 'ichi_future_kumo',
                'ichi_price_kijun_dist', 'ichi_signal_strength'
            ],
            'multi_timeframe': [
                'mtf_trend_alignment', 'mtf_alignment_strength',
                'mtf_confluence_score', 'mtf_bullish', 'mtf_bearish',
                'mtf_htf_strong_up', 'mtf_entry_quality', 'mtf_divergence',
                'mtf_momentum_div', 'mtf_structure_score'
            ],
            'extended_seasonal': [
                'season_is_month_end', 'season_is_quarter_end', 'season_is_year_end',
                'season_near_holiday', 'season_low_liquidity',
                'season_session_quality', 'season_eom_bullish', 'season_eom_bearish',
                'season_day_pattern'
            ],
            'risk': [
                'risk_var_95', 'risk_var_99', 'risk_cvar_95', 'risk_cvar_99',
                'risk_volatility', 'risk_vol_regime_low', 'risk_vol_regime_high',
                'risk_vol_regime_extreme', 'risk_tail_score', 'risk_position_multiplier',
                'risk_overall_score', 'risk_current_dd', 'risk_max_dd',
                'risk_skewness', 'risk_kurtosis'
            ]
        }


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    # Create synthetic gold data
    import MetaTrader5 as mt5

    if mt5.initialize():
        rates = mt5.copy_rates_from_pos('XAUUSD', mt5.TIMEFRAME_H1, 0, 5000)
        if rates is not None:
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)

            engine = GoldFeatureEngine()
            features, names = engine.generate_all_features(df)

            print(f"\nGenerated {len(names)} features")
            print(f"Sample:\n{features.tail()}")

        mt5.shutdown()
