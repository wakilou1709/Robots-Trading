"""
Silver Feature Engine

Specialized feature engineering for XAGUSD trading, adapted from GoldFeatureEngine.
~90% identical to gold — same macro drivers, sessions, and expert modules.

Key differences from gold:
- Round numbers: Silver price levels ($20-$34 range)
- Gold/Silver ratio interpretation inverted (high ratio = silver undervalued = bullish silver)
- COT code: '084691' (SILVER) instead of '088691' (GOLD)
- Higher volatility scaling (silver is ~1.5x more volatile than gold)
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Reuse gold collectors — same macro drivers affect silver
from ..gold.gold_collectors import (
    GoldMacroCollector,
    GoldSilverRatioCollector,
    GoldSessionCollector,
    GoldSeasonalCollector
)

# === Expert modules (all with graceful fallback) ===
_EXPERT_BASE = os.path.join(os.path.dirname(__file__), '..', '..', '..')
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

COTCollector = _safe_import(
    'smart_ai.experts.cot_collector', 'experts.cot_collector', 'COTCollector')
InterMarketCorrelations = _safe_import(
    'smart_ai.experts.correlations', 'experts.correlations', 'InterMarketCorrelations')
SmartMoneyConcepts = _safe_import(
    'smart_ai.experts.smart_money_concepts', 'experts.smart_money_concepts', 'SmartMoneyConcepts')
RetailSentimentCollector = _safe_import(
    'smart_ai.experts.retail_sentiment', 'experts.retail_sentiment', 'RetailSentimentCollector')
OrderFlowAnalyzer = _safe_import(
    'smart_ai.experts.order_flow', 'experts.order_flow', 'OrderFlowAnalyzer')
MarketMicrostructure = _safe_import(
    'smart_ai.experts.market_microstructure', 'experts.market_microstructure', 'MarketMicrostructure')
NewsCollector = _safe_import(
    'smart_ai.collectors.news_collector', 'collectors.news_collector', 'NewsCollector')
CalendarCollector = _safe_import(
    'smart_ai.collectors.calendar_collector', 'collectors.calendar_collector', 'CalendarCollector')
FundamentalCollector = _safe_import(
    'smart_ai.collectors.fundamental_collector', 'collectors.fundamental_collector', 'FundamentalCollector')
MultiTimeframeAnalyzer = _safe_import(
    'smart_ai.experts.multi_timeframe', 'experts.multi_timeframe', 'MultiTimeframeAnalyzer')
SeasonalityAnalyzer = _safe_import(
    'smart_ai.experts.seasonality', 'experts.seasonality', 'SeasonalityAnalyzer')
AdvancedRiskManager = _safe_import(
    'smart_ai.experts.advanced_risk', 'experts.advanced_risk', 'AdvancedRiskManager')

logger = logging.getLogger(__name__)


class SilverFeatureEngine:
    """
    Generates silver-specific features for ML models.

    Adapted from GoldFeatureEngine. Same 12 expert modules, same macro collectors.
    Differences: round numbers, ratio interpretation, COT code.
    """

    # Silver price levels (psychological)
    ROUND_NUMBERS = [20, 22, 24, 26, 28, 30, 32, 34]

    # Seasonal bias — similar to gold but silver has stronger industrial demand
    SEASONAL_BIAS = {
        1: 0.55, 2: 0.6, 3: 0.5, 4: 0.45, 5: 0.4, 6: 0.45,
        7: 0.5, 8: 0.5, 9: 0.6, 10: 0.65, 11: 0.6, 12: 0.5
    }

    def __init__(self, fred_api_key: Optional[str] = None):
        """Initialize silver feature engine with ALL collectors and experts."""
        # === Reuse gold collectors (same macro drivers) ===
        self.macro_collector = GoldMacroCollector(fred_api_key=fred_api_key)
        self.ratio_collector = GoldSilverRatioCollector()
        self.session_collector = GoldSessionCollector()
        self.seasonal_collector = GoldSeasonalCollector()

        # === Expert modules (identical to gold) ===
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
        logger.info(f"SilverFeatureEngine initialized ({active}/12 expert modules active)")

    @staticmethod
    def _init_module(cls, name, **kwargs):
        if cls is None:
            logger.info(f"{name}: not available (import failed)")
            return None
        try:
            return cls(**kwargs)
        except Exception as e:
            logger.warning(f"{name} init failed: {e}")
            return None

    # ================================================================
    # Technical features — identical to gold (price-action universal)
    # ================================================================

    def generate_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate technical analysis features (same as gold)."""
        features = pd.DataFrame(index=df.index)

        # === PRICE ACTION ===
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_2'] = df['close'].pct_change(2)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)
        features['returns_20'] = df['close'].pct_change(20)
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        body = df['close'] - df['open']
        features['body_ratio'] = body / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # === MOVING AVERAGES ===
        for period in [9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['ma_spread_50_200'] = (sma_50 - sma_200) / sma_200

        # === MOMENTUM ===
        for period in [9, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / df['close']
        features['macd_signal'] = macd_signal / df['close']
        features['macd_hist'] = (macd - macd_signal) / df['close']
        features['macd_cross_up'] = ((macd > macd_signal) & (macd.shift(1) <= macd_signal.shift(1))).astype(int)
        features['macd_cross_down'] = ((macd < macd_signal) & (macd.shift(1) >= macd_signal.shift(1))).astype(int)

        for period in [9, 14, 21]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        features['williams_r_14'] = -100 * (df['high'].rolling(14).max() - df['close']) / \
                                    (df['high'].rolling(14).max() - df['low'].rolling(14).min() + 1e-10)

        for period in [5, 10, 20]:
            features[f'roc_{period}'] = df['close'].pct_change(period)

        # === VOLATILITY ===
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

        for period in [20, 50]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'bb_width_{period}'] = 4 * std / sma
            features[f'bb_position_{period}'] = (df['close'] - (sma - 2 * std)) / (4 * std + 1e-10)
            features[f'bb_squeeze_{period}'] = (std < std.rolling(100).mean() * 0.8).astype(int)

        ema_20 = df['close'].ewm(span=20).mean()
        atr_10 = tr.rolling(10).mean()
        features['keltner_position'] = (df['close'] - ema_20) / (2 * atr_10 + 1e-10)

        # === ADX ===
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

        # === VOLUME ===
        if 'volume' in df.columns and df['volume'].sum() > 0:
            features['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
            features['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()
            obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
            features['obv_slope'] = obv.diff(10) / (obv.rolling(10).std() + 1e-10)
            vpt = ((df['close'].diff() / df['close'].shift(1)) * df['volume']).cumsum()
            features['vpt_slope'] = vpt.diff(10) / (vpt.rolling(10).std() + 1e-10)

        return features

    # ================================================================
    # Silver-specific: Round numbers
    # ================================================================

    def generate_round_number_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate round number features using SILVER price levels."""
        features = pd.DataFrame(index=df.index)
        current_price = df['close']
        levels = np.array(self.ROUND_NUMBERS)

        nearest_above = current_price.apply(
            lambda x: min([l for l in levels if l > x], default=x + 2)
        )
        nearest_below = current_price.apply(
            lambda x: max([l for l in levels if l < x], default=x - 2)
        )

        features['dist_to_nearest_above'] = (nearest_above - current_price) / current_price
        features['dist_to_nearest_below'] = (current_price - nearest_below) / current_price
        features['dist_to_nearest_round'] = features[['dist_to_nearest_above', 'dist_to_nearest_below']].min(axis=1)
        features['at_round_number'] = (features['dist_to_nearest_round'] < 0.005).astype(int)

        range_size = nearest_above - nearest_below
        features['between_rounds_position'] = np.where(
            range_size > 0,
            (current_price - nearest_below) / range_size,
            0.5
        )

        return features

    def generate_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate candlestick pattern features (identical to gold)."""
        features = pd.DataFrame(index=df.index)
        body = df['close'] - df['open']
        body_abs = abs(body)
        range_size = df['high'] - df['low']

        bullish = (df['close'] > df['open']).astype(int)
        features['consec_bullish'] = bullish.rolling(3).sum()
        features['consec_bearish'] = (1 - bullish).rolling(3).sum()
        features['doji'] = (body_abs / (range_size + 1e-10) < 0.1).astype(int)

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

        features['inside_bar'] = (
            (df['high'] < df['high'].shift(1)) &
            (df['low'] > df['low'].shift(1))
        ).astype(int)

        features['outside_bar'] = (
            (df['high'] > df['high'].shift(1)) &
            (df['low'] < df['low'].shift(1))
        ).astype(int)

        return features

    def generate_ichimoku_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate Ichimoku features (identical to gold)."""
        features = pd.DataFrame(index=df.index)
        high = df['high']
        low = df['low']
        close = df['close']

        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(26)
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
        chikou = close.shift(-26)

        features['ichi_tk_dist'] = (tenkan - kijun) / (close + 1e-10)
        tk_diff = tenkan - kijun
        tk_diff_prev = tk_diff.shift(1)
        features['ichi_tk_cross'] = np.where(
            (tk_diff > 0) & (tk_diff_prev <= 0), 1.0,
            np.where((tk_diff < 0) & (tk_diff_prev >= 0), -1.0, 0.0)
        )

        kumo_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        kumo_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        features['ichi_price_vs_kumo'] = np.where(
            close > kumo_top, 1.0,
            np.where(close < kumo_bottom, -1.0, 0.0)
        )
        features['ichi_kumo_thickness'] = (kumo_top - kumo_bottom) / (close + 1e-10)

        price_26_ago = close.shift(26)
        features['ichi_chikou_position'] = np.where(
            chikou > price_26_ago, 1.0,
            np.where(chikou < price_26_ago, -1.0, 0.0)
        )

        current_senkou_a = (tenkan + kijun) / 2
        current_senkou_b = (high.rolling(52).max() + low.rolling(52).min()) / 2
        features['ichi_future_kumo'] = np.where(
            current_senkou_a > current_senkou_b, 1.0,
            np.where(current_senkou_a < current_senkou_b, -1.0, 0.0)
        )

        features['ichi_price_kijun_dist'] = (close - kijun) / (close + 1e-10)
        bullish_signals = (
            (features['ichi_price_vs_kumo'] > 0).astype(float) +
            (features['ichi_tk_dist'] > 0).astype(float) +
            (features['ichi_future_kumo'] > 0).astype(float) +
            (features['ichi_price_kijun_dist'] > 0).astype(float)
        )
        features['ichi_signal_strength'] = (bullish_signals / 4.0) * 2 - 1

        return features

    # ================================================================
    # Session & Seasonal — reuse gold's (same trading hours)
    # ================================================================

    def generate_session_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate session features (same sessions as gold)."""
        features = pd.DataFrame(index=df.index)
        hour = df.index.hour
        dow = df.index.dayofweek

        features['gold_asia_session'] = ((hour >= 23) | (hour < 7)).astype(int)
        features['gold_london_session'] = ((hour >= 7) & (hour < 16)).astype(int)
        features['gold_ny_session'] = ((hour >= 13) & (hour < 22)).astype(int)
        features['gold_london_fix_am'] = ((hour >= 10) & (hour < 11)).astype(int)
        features['gold_london_fix_pm'] = ((hour >= 15) & (hour < 16)).astype(int)
        features['gold_comex_active'] = ((hour >= 14) & (hour < 19)).astype(int)
        features['gold_london_ny_overlap'] = ((hour >= 13) & (hour < 16)).astype(int)
        features['gold_low_liquidity'] = ((hour >= 21) | (hour < 2)).astype(int)
        features['gold_monday'] = (dow == 0).astype(int)
        features['gold_friday'] = (dow == 4).astype(int)
        features['gold_weekend_risk'] = ((dow == 4) & (hour >= 20)).astype(int)
        features['gold_prime_time'] = ((hour >= 8) & (hour < 17)).astype(int)
        features['gold_hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['gold_hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['gold_dow_sin'] = np.sin(2 * np.pi * dow / 5)
        features['gold_dow_cos'] = np.cos(2 * np.pi * dow / 5)

        return features

    def generate_seasonal_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate seasonal features using silver-specific bias."""
        features = pd.DataFrame(index=df.index)
        month = df.index.month
        day = df.index.day

        features['gold_seasonal_bias'] = month.map(self.SEASONAL_BIAS)
        features['gold_seasonal_bullish'] = (features['gold_seasonal_bias'] > 0.55).astype(int)
        features['gold_seasonal_bearish'] = (features['gold_seasonal_bias'] < 0.45).astype(int)
        features['gold_chinese_new_year'] = ((month == 1) | ((month == 2) & (day < 15))).astype(int)
        features['gold_diwali_season'] = ((month == 10) | (month == 11)).astype(int)
        features['gold_year_end'] = ((month == 12) & (day > 20)).astype(int)
        features['gold_q1'] = (month <= 3).astype(int)
        features['gold_q2'] = ((month >= 4) & (month <= 6)).astype(int)
        features['gold_q3'] = ((month >= 7) & (month <= 9)).astype(int)
        features['gold_q4'] = (month >= 10).astype(int)
        features['gold_month_sin'] = np.sin(2 * np.pi * month / 12)
        features['gold_month_cos'] = np.cos(2 * np.pi * month / 12)

        return features

    def generate_extended_seasonal_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate extended seasonal features (identical to gold)."""
        features = pd.DataFrame(index=df.index)
        month = df.index.month
        day = df.index.day
        dow = df.index.dayofweek
        hour = df.index.hour

        features['season_is_month_end'] = (day >= 27).astype(int)
        features['season_is_quarter_end'] = (
            ((month.isin([3, 6, 9, 12])) & (day >= 27))
        ).astype(int)
        features['season_is_year_end'] = ((month == 12) & (day >= 27)).astype(int)

        features['season_near_holiday'] = (
            ((month == 12) & (day >= 23)) |
            ((month == 1) & (day <= 3)) |
            ((month == 7) & (day >= 3) & (day <= 5)) |
            ((month == 11) & (day >= 22) & (day <= 28) & (dow == 3))
        ).astype(int)

        features['season_low_liquidity'] = (
            ((hour >= 21) | (hour < 2)) |
            (dow >= 4) & (hour >= 20) |
            features['season_near_holiday'].astype(bool)
        ).astype(int)

        quality = pd.Series(0.5, index=df.index)
        quality = quality.where(~((hour >= 8) & (hour < 17)), 0.8)
        quality = quality.where(~((hour >= 13) & (hour < 16)), 1.0)
        quality = quality.where(~((hour >= 21) | (hour < 3)), 0.2)
        features['season_session_quality'] = quality

        features['season_eom_bullish'] = ((day >= 27) & (month.isin([1, 2, 9, 10, 11]))).astype(int)
        features['season_eom_bearish'] = ((day >= 27) & (month.isin([4, 5, 6]))).astype(int)

        day_pattern_map = {0: 0.6, 1: 0.6, 2: 0.55, 3: 0.45, 4: 0.4}
        features['season_day_pattern'] = dow.map(day_pattern_map).fillna(0.5)

        return features

    # ================================================================
    # Silver-specific: COT features (different code)
    # ================================================================

    def generate_cot_features(self) -> Dict[str, float]:
        """Generate COT features for SILVER futures (code '084691')."""
        if self.cot_collector is None:
            return self._default_cot_features()

        try:
            self.cot_collector.collect(currencies=['SILVER'])
            cot_features = self.cot_collector.get_features('SILVERUSD')

            silver_cot = {}
            for key, val in cot_features.items():
                silver_cot[f'gold_{key}'] = val  # Keep 'gold_' prefix for feature compatibility
            return silver_cot

        except Exception as e:
            logger.warning(f"Silver COT feature generation error: {e}")
            return self._default_cot_features()

    def _default_cot_features(self) -> Dict[str, float]:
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

    # ================================================================
    # Silver-specific: Gold/Silver ratio (inverted interpretation)
    # ================================================================

    def generate_ratio_features_training(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate gold/silver ratio features with INVERTED interpretation for silver.

        High ratio = silver undervalued = BULLISH for silver (opposite of gold).
        """
        features = pd.DataFrame(index=df.index)

        start_date = df.index.min().strftime('%Y-%m-%d')
        end_date = df.index.max().strftime('%Y-%m-%d')

        ratio_series = self.ratio_collector.get_historical_ratio_series(start_date, end_date)
        if ratio_series is not None:
            ratio_series.index = pd.to_datetime(ratio_series.index)
            daily_ratio = ratio_series.dropna()
            features['gold_silver_ratio'] = df.index.normalize().map(daily_ratio.to_dict())
            features['gold_silver_ratio'] = features['gold_silver_ratio'].ffill(limit=24).bfill(limit=24).fillna(0)

            historical_avg = 65
            features['ratio_vs_avg'] = np.where(
                features['gold_silver_ratio'] > 0,
                (features['gold_silver_ratio'] - historical_avg) / historical_avg,
                0.0
            )
            # INVERTED for silver: high ratio = bullish silver
            features['ratio_elevated'] = (features['gold_silver_ratio'] > 80).astype(int)
            features['ratio_depressed'] = (features['gold_silver_ratio'] < 50).astype(int)
            # Silver-specific: ratio mean-reversion signal
            features['silver_ratio_bullish'] = (features['gold_silver_ratio'] > 80).astype(int)
            features['silver_ratio_bearish'] = (features['gold_silver_ratio'] < 55).astype(int)
        else:
            for col in ['gold_silver_ratio', 'ratio_vs_avg', 'ratio_elevated',
                         'ratio_depressed', 'silver_ratio_bullish', 'silver_ratio_bearish']:
                features[col] = 0.0

        return features

    # ================================================================
    # Expert module wrappers (identical to gold)
    # ================================================================

    def generate_mtf_features(self, df: pd.DataFrame, mode: str = 'training') -> Dict[str, float]:
        if self.mtf_analyzer is None:
            return {}
        try:
            h4_df = df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna() if 'volume' in df.columns else df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
            }).dropna()

            d1_df = df.resample('1D').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna() if 'volume' in df.columns else df.resample('1D').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
            }).dropna()

            if len(h4_df) < 50 or len(d1_df) < 20:
                return {}
            return self.mtf_analyzer.generate_features(d1_df, h4_df, df)
        except Exception as e:
            logger.warning(f"MTF feature generation error: {e}")
            return {}

    def generate_risk_features(self, df: pd.DataFrame) -> Dict[str, float]:
        if self.risk_manager is None:
            return {}
        try:
            returns = df['close'].pct_change().dropna()
            if len(returns) < 50:
                return {}
            equity_curve = (1 + returns).cumprod()
            return self.risk_manager.generate_features(returns, equity_curve)
        except Exception as e:
            logger.warning(f"Risk feature generation error: {e}")
            return {}

    def generate_correlation_features(self) -> Dict[str, float]:
        if self.correlation_analyzer is None:
            return {}
        try:
            return self.correlation_analyzer.get_features('XAGUSD')
        except Exception as e:
            logger.warning(f"Correlation features error: {e}")
            return {}

    def generate_smc_features(self, df: pd.DataFrame) -> Dict[str, float]:
        if self.smc_analyzer is None:
            return {}
        try:
            return self.smc_analyzer.get_features(df, symbol='XAGUSD')
        except Exception as e:
            logger.warning(f"SMC features error: {e}")
            return {}

    def generate_news_features(self) -> Dict[str, float]:
        if self.news_collector is None:
            return {}
        try:
            self.news_collector._fetch_data()
            return self.news_collector.get_features('XAGUSD')
        except Exception as e:
            logger.warning(f"News features error: {e}")
            return {}

    def generate_calendar_features(self) -> Dict[str, float]:
        if self.calendar_collector is None:
            return {}
        try:
            self.calendar_collector._fetch_data()
            return self.calendar_collector.get_features('XAGUSD')
        except Exception as e:
            logger.warning(f"Calendar features error: {e}")
            return {}

    def generate_fundamental_features(self) -> Dict[str, float]:
        if self.fundamental_collector is None:
            return {}
        try:
            self.fundamental_collector._fetch_data()
            return self.fundamental_collector.get_features('XAGUSD')
        except Exception as e:
            logger.warning(f"Fundamental features error: {e}")
            return {}

    def generate_retail_sentiment_features(self) -> Dict[str, float]:
        if self.retail_sentiment is None:
            return {}
        try:
            return self.retail_sentiment.get_features('XAGUSD')
        except Exception as e:
            logger.warning(f"Retail sentiment features error: {e}")
            return {}

    def generate_order_flow_features(self, df: pd.DataFrame) -> Dict[str, float]:
        if self.order_flow is None:
            return {}
        try:
            return self.order_flow.get_features(df, symbol='XAGUSD')
        except Exception as e:
            logger.warning(f"Order flow features error: {e}")
            return {}

    def generate_microstructure_features(self, df: pd.DataFrame) -> Dict[str, float]:
        if self.microstructure is None:
            return {}
        try:
            return self.microstructure.generate_features(df)
        except Exception as e:
            logger.warning(f"Microstructure features error: {e}")
            return {}

    # ================================================================
    # Main entry point
    # ================================================================

    def generate_all_features(self, df: pd.DataFrame,
                               timestamp: Optional[datetime] = None,
                               mode: str = 'inference') -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all silver-specific features.

        Args:
            df: OHLCV DataFrame with silver price data
            timestamp: Current timestamp (inference mode)
            mode: 'training' or 'inference'

        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info(f"Generating silver features ({len(df)} bars, mode={mode})...")

        if timestamp is None:
            timestamp = datetime.now()

        # Technical features (identical to gold)
        tech_features = self.generate_technical_features(df)
        round_features = self.generate_round_number_features(df)
        pattern_features = self.generate_pattern_features(df)
        ichimoku_features = self.generate_ichimoku_features(df)

        all_features = pd.concat([tech_features, round_features, pattern_features, ichimoku_features], axis=1)

        if mode == 'training':
            session_vec = self.generate_session_features_vectorized(df)
            all_features = pd.concat([all_features, session_vec], axis=1)

            seasonal_vec = self.generate_seasonal_features_vectorized(df)
            all_features = pd.concat([all_features, seasonal_vec], axis=1)

            extended_seasonal = self.generate_extended_seasonal_vectorized(df)
            all_features = pd.concat([all_features, extended_seasonal], axis=1)

            # Historical macro data via yfinance
            start_date = df.index.min().strftime('%Y-%m-%d')
            end_date = df.index.max().strftime('%Y-%m-%d')

            macro_series = self.macro_collector.get_historical_macro_series(start_date, end_date)
            if macro_series is not None:
                macro_series.index = pd.to_datetime(macro_series.index)
                for col in macro_series.columns:
                    daily_map = macro_series[col].dropna()
                    all_features[col] = df.index.normalize().map(daily_map.to_dict())
                all_features[macro_series.columns] = all_features[macro_series.columns].ffill(limit=24).bfill(limit=24).fillna(0)
                logger.info(f"Merged {len(macro_series.columns)} macro features from yfinance")
            else:
                for col in ['dxy_value', 'vix_level', 'nominal_yield_10y']:
                    all_features[col] = 0.0

            # Silver-specific ratio features (inverted interpretation)
            ratio_features = self.generate_ratio_features_training(df)
            all_features = pd.concat([all_features, ratio_features], axis=1)

            # COT features
            cot_dict = self.generate_cot_features()
            for key, value in cot_dict.items():
                all_features[key] = value

        else:
            # Inference mode
            macro_dict = self.macro_collector.collect_all()
            ratio_dict = self.ratio_collector.get_ratio()
            session_dict = self.session_collector.get_session_features(timestamp)
            seasonal_dict = self.seasonal_collector.get_seasonal_features(timestamp)
            cot_dict = self.generate_cot_features()

            for feat_dict in [macro_dict, ratio_dict, session_dict, seasonal_dict, cot_dict]:
                for key, value in feat_dict.items():
                    all_features[key] = value

        # === EXPERT MODULES ===
        expert_dicts = [
            ('correlations', self.generate_correlation_features()),
            ('news', self.generate_news_features()),
            ('calendar', self.generate_calendar_features()),
            ('fundamental', self.generate_fundamental_features()),
            ('retail_sentiment', self.generate_retail_sentiment_features()),
            ('multi_timeframe', self.generate_mtf_features(df, mode=mode)),
            ('risk', self.generate_risk_features(df)),
        ]

        for name, feat_dict in expert_dicts:
            if feat_dict:
                for key, value in feat_dict.items():
                    all_features[key] = value
                logger.info(f"  Added {len(feat_dict)} {name} features")

        smc_dict = self.generate_smc_features(df)
        if smc_dict:
            for key, value in smc_dict.items():
                all_features[key] = value

        of_dict = self.generate_order_flow_features(df)
        if of_dict:
            for key, value in of_dict.items():
                all_features[key] = value

        micro_dict = self.generate_microstructure_features(df)
        if micro_dict:
            for key, value in micro_dict.items():
                all_features[key] = value

        # Clean up
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        nan_pct = all_features.isna().mean().mean()
        if nan_pct > 0.10:
            logger.warning(f"High NaN rate ({nan_pct:.1%}) in silver features before fill.")
        all_features = all_features.ffill(limit=5).bfill(limit=5).fillna(0)

        warmup = 200
        all_features = all_features.iloc[warmup:]

        self.feature_names = list(all_features.columns)
        logger.info(f"Generated {len(self.feature_names)} silver features (mode={mode})")

        return all_features, self.feature_names
