"""
Forex Feature Engine
=====================
Specialized feature engineering for forex pairs (EURUSD, GBPUSD, USDJPY,
AUDUSD, USDCAD) with ~142 features across 14 categories.

Replicates gold/indices proven architecture with forex-specific adaptations:
- Round number steps adapted for pip structure (0.0100 vs 1.00 for JPY)
- DXY sign flipped for USD-base vs USD-quote pairs
- Per-pair session emphasis
- Pair-specific central bank selection

Pattern: gold_feature_engine.py
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Local imports
from .forex_collectors import (
    ForexMacroCollector,
    ForexSessionCollector,
    ForexCentralBankCollector,
    ForexCOTCollector,
)

# Expert modules (graceful fallback)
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


RetailSentimentCollector = _safe_import(
    'smart_ai.experts.retail_sentiment', 'experts.retail_sentiment', 'RetailSentimentCollector')

logger = logging.getLogger(__name__)


# ============================================================
# Pair-specific configuration
# ============================================================

PAIR_CONFIG = {
    'EURUSD': {
        'round_step': 0.0100,     # e.g., 1.0800, 1.0900
        'round_levels_range': 0.1,  # generate levels ±0.1 around price
        'dxy_sign': -1,           # USD is quote → inverse correlation
        'pip_divisor': 0.0001,
    },
    'GBPUSD': {
        'round_step': 0.0100,
        'round_levels_range': 0.1,
        'dxy_sign': -1,
        'pip_divisor': 0.0001,
    },
    'USDJPY': {
        'round_step': 1.00,       # e.g., 150.00, 151.00
        'round_levels_range': 10.0,
        'dxy_sign': 1,            # USD is base → direct correlation
        'pip_divisor': 0.01,
    },
    'AUDUSD': {
        'round_step': 0.0100,
        'round_levels_range': 0.1,
        'dxy_sign': -1,
        'pip_divisor': 0.0001,
    },
    'USDCAD': {
        'round_step': 0.0100,
        'round_levels_range': 0.1,
        'dxy_sign': 1,
        'pip_divisor': 0.0001,
    },
}


class ForexFeatureEngine:
    """
    Generates forex-specific features for ML models.

    Feature categories (~142 total):
    1. Price Action (12)
    2. Moving Averages (16)
    3. Ichimoku (8)
    4. Momentum (18)
    5. Volatility (16)
    6. Volume (10)
    7. ADX/Trend (10)
    8. Round Numbers (6)
    9. Session/Time (12)
    10. Macro (10)
    11. Multi-TF (8)
    12. Central Bank (6)
    13. COT (6)
    14. Retail Sentiment (4)
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        """Initialize forex feature engine with all collectors."""
        self.macro_collector = ForexMacroCollector(fred_api_key=fred_api_key)
        self.session_collector = ForexSessionCollector()
        self.cb_collector = ForexCentralBankCollector()
        self.cot_collector = ForexCOTCollector()

        self.retail_sentiment = None
        if RetailSentimentCollector is not None:
            try:
                self.retail_sentiment = RetailSentimentCollector()
            except Exception as e:
                logger.warning(f"RetailSentimentCollector init failed: {e}")

        self.feature_names: List[str] = []
        logger.info("ForexFeatureEngine initialized")

    def generate_all_features(
        self,
        df: pd.DataFrame,
        symbol: str = 'EURUSD',
        mode: str = 'training',
        df_h4: Optional[pd.DataFrame] = None,
        df_d1: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all features for a forex pair.

        Args:
            df: H1 OHLCV DataFrame
            symbol: Forex pair name (e.g., 'EURUSD')
            mode: 'training' or 'live'
            df_h4: Optional H4 DataFrame for multi-timeframe features
            df_d1: Optional D1 DataFrame for multi-timeframe features

        Returns:
            Tuple of (features_df, feature_names_list)
        """
        cfg = PAIR_CONFIG.get(symbol, PAIR_CONFIG['EURUSD'])

        all_features = []

        # 1. Price Action (12)
        all_features.append(self._price_action_features(df))

        # 2. Moving Averages (16)
        all_features.append(self._moving_average_features(df))

        # 3. Ichimoku (8)
        all_features.append(self._ichimoku_features(df))

        # 4. Momentum (18)
        all_features.append(self._momentum_features(df))

        # 5. Volatility (16)
        all_features.append(self._volatility_features(df))

        # 6. Volume (10)
        all_features.append(self._volume_features(df))

        # 7. ADX/Trend (10)
        all_features.append(self._adx_trend_features(df))

        # 8. Round Numbers (6)
        all_features.append(self._round_number_features(df, cfg))

        # 9. Session/Time (12)
        all_features.append(self._session_time_features(df, symbol))

        # 10. Macro (10)
        all_features.append(self._macro_features(df, cfg))

        # 11. Multi-TF (8)
        all_features.append(self._multi_timeframe_features(df, df_h4, df_d1))

        # 12. Central Bank (6)
        all_features.append(self._central_bank_features(df, symbol))

        # 13. COT (6)
        all_features.append(self._cot_features(df, symbol))

        # 14. Retail Sentiment (4)
        all_features.append(self._retail_sentiment_features(df, symbol))

        # Combine all
        features = pd.concat(all_features, axis=1)

        # Clean: replace inf, limit ffill
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill(limit=5).bfill(limit=5).fillna(0)

        self.feature_names = list(features.columns)
        return features, self.feature_names

    # ============================================================
    # 1. Price Action (12 features)
    # ============================================================

    def _price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        # Returns at multiple horizons
        for period in [1, 3, 5, 10, 20]:
            features[f'returns_{period}'] = df['close'].pct_change(period)

        # Log returns
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Range
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Body and wicks
        body = df['close'] - df['open']
        hl_range = df['high'] - df['low'] + 1e-10
        features['body_ratio'] = body / hl_range
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / hl_range
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / hl_range

        # Consecutive direction
        features['consecutive_up'] = (df['close'] > df['open']).rolling(5).sum()

        return features

    # ============================================================
    # 2. Moving Averages (16 features)
    # ============================================================

    def _moving_average_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']

        for period in [9, 21, 50, 200]:
            sma = close.rolling(period).mean()
            ema = close.ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (close - sma) / (sma + 1e-10)
            features[f'ema_{period}_dist'] = (close - ema) / (ema + 1e-10)

        # Slopes
        for period in [21, 50, 200]:
            sma = close.rolling(period).mean()
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # Cross signals and spreads
        sma_50 = close.rolling(50).mean()
        sma_200 = close.rolling(200).mean()
        ema_9 = close.ewm(span=9).mean()
        ema_21 = close.ewm(span=21).mean()

        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['ma_spread_50_200'] = (sma_50 - sma_200) / (sma_200 + 1e-10)
        features['ema_200_dist'] = (close - close.ewm(span=200).mean()) / (close.ewm(span=200).mean() + 1e-10)
        features['ema_9_21_cross'] = (ema_9 > ema_21).astype(int)

        return features

    # ============================================================
    # 3. Ichimoku (8 features) — Most stable in gold walk-forward
    # ============================================================

    def _ichimoku_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']

        # Tenkan-sen (conversion line) - 9 period
        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2

        # Kijun-sen (base line) - 26 period
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2

        # Senkou Span A (leading span A)
        senkou_a = ((tenkan + kijun) / 2).shift(26)

        # Senkou Span B (leading span B) - 52 period
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

        # Kumo (cloud)
        kumo_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        kumo_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)

        # Features
        features['ichi_tk_dist'] = (tenkan - kijun) / (close + 1e-10)
        features['ichi_tk_cross'] = (tenkan > kijun).astype(int)
        features['ichi_price_vs_kumo'] = np.where(
            close > kumo_top, 1,
            np.where(close < kumo_bottom, -1, 0)
        )
        features['ichi_kumo_thickness'] = (kumo_top - kumo_bottom) / (close + 1e-10)
        features['ichi_chikou_position'] = (close - close.shift(26)) / (close.shift(26) + 1e-10)

        # Future kumo (current senkou spans, not shifted)
        future_a = (tenkan + kijun) / 2
        future_b = (high.rolling(52).max() + low.rolling(52).min()) / 2
        features['ichi_future_kumo'] = (future_a > future_b).astype(int)

        # Kijun distance
        features['ichi_kijun_dist'] = (close - kijun) / (close + 1e-10)

        # Signal strength composite
        features['ichi_signal_strength'] = (
            features['ichi_tk_cross'].astype(float) +
            features['ichi_price_vs_kumo'].astype(float) +
            features['ichi_future_kumo'].astype(float)
        ) / 3.0

        return features

    # ============================================================
    # 4. Momentum (18 features)
    # ============================================================

    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']

        # RSI at multiple periods
        for period in [7, 14, 21]:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # Stochastic
        for period in [9, 14]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            k = 100 * (close - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_k_{period}'] = k
            features[f'stoch_d_{period}'] = k.rolling(3).mean()

        # MACD
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / (close + 1e-10)
        features['macd_signal'] = macd_signal / (close + 1e-10)
        features['macd_hist'] = (macd - macd_signal) / (close + 1e-10)

        # Rate of Change
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = close.pct_change(period)

        # Williams %R
        high_14 = df['high'].rolling(14).max()
        low_14 = df['low'].rolling(14).min()
        features['williams_r'] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-10)

        return features

    # ============================================================
    # 5. Volatility (16 features)
    # ============================================================

    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']

        # ATR at multiple periods
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        for period in [7, 14, 21]:
            atr = tr.rolling(period).mean()
            features[f'atr_{period}'] = atr
            features[f'atr_{period}_pct'] = atr / (close + 1e-10)

        # ATR percentile (21-period)
        atr_21 = tr.rolling(21).mean()
        features['atr_21_percentile'] = atr_21.rolling(100, min_periods=20).rank(pct=True)

        # Bollinger Bands
        sma_20 = close.rolling(20).mean()
        std_20 = close.rolling(20).std()
        upper_bb = sma_20 + 2 * std_20
        lower_bb = sma_20 - 2 * std_20
        bb_width = (upper_bb - lower_bb) / (sma_20 + 1e-10)

        features['bb_position'] = (close - lower_bb) / (upper_bb - lower_bb + 1e-10)
        features['bb_width'] = bb_width
        features['bb_squeeze'] = (bb_width < bb_width.rolling(50, min_periods=10).quantile(0.2)).astype(int)

        # Volatility regime (percentile-based)
        vol_pct = features['atr_21_percentile']
        features['vol_regime'] = np.where(vol_pct > 0.8, 2,
                                          np.where(vol_pct < 0.2, 0, 1))

        # Historical volatility (annualized)
        features['hist_volatility'] = close.pct_change().rolling(20).std() * np.sqrt(252 * 24)

        return features

    # ============================================================
    # 6. Volume (10 features)
    # ============================================================

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        vol = df['volume'].replace(0, np.nan).ffill().fillna(1)

        # Volume SMA ratio
        vol_sma_20 = vol.rolling(20).mean()
        features['volume_sma_ratio'] = vol / (vol_sma_20 + 1e-10)

        # Volume trend
        features['volume_trend'] = vol.rolling(10).mean() / (vol.rolling(50, min_periods=10).mean() + 1e-10)

        # OBV slope
        obv = (np.sign(df['close'].diff()) * vol).cumsum()
        features['obv_slope_5'] = obv.diff(5) / (vol_sma_20 + 1e-10)

        # Money Flow Index
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * vol
        pos_flow = money_flow.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
        neg_flow = money_flow.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
        features['mfi'] = 100 - (100 / (1 + pos_flow / (neg_flow + 1e-10)))

        # VWAP distance (session VWAP approximation using rolling window)
        vwap = (typical_price * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)
        features['vwap_dist'] = (df['close'] - vwap) / (vwap + 1e-10)

        # Volume-price correlation
        features['vol_price_corr'] = df['close'].pct_change().rolling(20).corr(vol.pct_change())

        # High volume bars
        features['high_volume'] = (vol > vol_sma_20 * 1.5).astype(int)

        # Volume acceleration
        features['volume_accel'] = vol.diff().rolling(5).mean() / (vol_sma_20 + 1e-10)

        # Accumulation/Distribution
        clv = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-10)
        features['ad_line_slope'] = (clv * vol).cumsum().diff(5) / (vol_sma_20 + 1e-10)

        return features

    # ============================================================
    # 7. ADX/Trend (10 features)
    # ============================================================

    def _adx_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        high = df['high']
        low = df['low']
        close = df['close']

        for period in [14, 21]:
            plus_dm = high.diff()
            minus_dm = -low.diff()
            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(period).mean()

            plus_di = 100 * (plus_dm.rolling(period).mean() / (atr + 1e-10))
            minus_di = 100 * (minus_dm.rolling(period).mean() / (atr + 1e-10))
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            adx = dx.rolling(period).mean()

            features[f'adx_{period}'] = adx
            if period == 14:
                features['plus_di'] = plus_di
                features['minus_di'] = minus_di
                features['di_cross'] = (plus_di > minus_di).astype(int)

        # Trend strength categories
        adx_14 = features['adx_14']
        features['trend_strong'] = (adx_14 > 25).astype(int)
        features['trend_weak'] = ((adx_14 > 15) & (adx_14 <= 25)).astype(int)
        features['trend_ranging'] = (adx_14 <= 15).astype(int)

        return features

    # ============================================================
    # 8. Round Numbers (6 features)
    # ============================================================

    def _round_number_features(self, df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        step = cfg['round_step']

        # Distance to nearest round number
        nearest_below = (close // step) * step
        nearest_above = nearest_below + step
        nearest_round = np.where(
            (close - nearest_below) < (nearest_above - close),
            nearest_below, nearest_above
        )

        features['dist_to_nearest_round'] = (close - nearest_round) / (step + 1e-10)
        features['dist_to_nearest_above'] = (nearest_above - close) / (step + 1e-10)
        features['dist_to_nearest_below'] = (close - nearest_below) / (step + 1e-10)
        features['between_rounds_position'] = (close - nearest_below) / (step + 1e-10)

        # At round number (within 10% of step)
        features['at_round_number'] = (abs(close - nearest_round) < step * 0.1).astype(int)

        # Round number breakout (cross above/below)
        prev_close = close.shift(1)
        prev_nearest_above = ((prev_close // step) * step) + step
        features['round_breakout'] = (
            ((close > nearest_above.shift(1)) & (prev_close <= prev_nearest_above)) |
            ((close < nearest_below.shift(1)) & (prev_close >= (prev_close // step) * step))
        ).astype(int)

        return features

    # ============================================================
    # 9. Session/Time (12 features) — vectorized for speed
    # ============================================================

    def _session_time_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        # Vectorized session detection
        hour = df.index.hour
        dow = df.index.weekday

        features['fx_asian_session'] = ((hour >= 0) & (hour < 8)).astype(int)
        features['fx_london_session'] = ((hour >= 8) & (hour < 16)).astype(int)
        features['fx_ny_session'] = ((hour >= 13) & (hour < 21)).astype(int)
        features['fx_overlap_session'] = ((hour >= 13) & (hour < 16)).astype(int)

        # Session quality (pair-specific)
        emphasis = self.session_collector.PAIR_SESSION_EMPHASIS.get(symbol, {})
        session_quality = np.full(len(df), 0.8)
        session_quality[features['fx_overlap_session'] == 1] = emphasis.get('overlap', 1.2)
        session_quality[(features['fx_london_session'] == 1) & (features['fx_overlap_session'] == 0)] = emphasis.get('london', 1.0)
        session_quality[(features['fx_ny_session'] == 1) & (features['fx_overlap_session'] == 0) & (features['fx_london_session'] == 0)] = emphasis.get('new_york', 1.0)
        session_quality[features['fx_asian_session'] == 1] = emphasis.get('asian', 0.7)
        features['fx_session_quality'] = session_quality

        # Market active
        features['fx_market_active'] = ((dow < 5) & (hour < 22)).astype(int)

        # Day patterns
        features['fx_is_monday'] = (dow == 0).astype(int)
        features['fx_is_friday'] = (dow == 4).astype(int)
        features['fx_weekend_risk'] = ((dow == 4) & (hour >= 20)).astype(int)

        # Cyclical encoding
        features['fx_hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['fx_hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['fx_dow_sin'] = np.sin(2 * np.pi * dow / 5)
        features['fx_dow_cos'] = np.cos(2 * np.pi * dow / 5)

        # Month cyclical
        if hasattr(df.index, 'month'):
            month = df.index.month
            features['fx_month_sin'] = np.sin(2 * np.pi * month / 12)
            features['fx_month_cos'] = np.cos(2 * np.pi * month / 12)

        return features

    # ============================================================
    # 10. Macro (10 features)
    # ============================================================

    def _macro_features(self, df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        # Try to get historical macro series
        start_date = df.index[0].strftime('%Y-%m-%d') if hasattr(df.index[0], 'strftime') else '2020-01-01'
        end_date = df.index[-1].strftime('%Y-%m-%d') if hasattr(df.index[-1], 'strftime') else '2026-12-31'

        macro_df = self.macro_collector.get_historical_macro_series(start_date, end_date)

        if macro_df is not None and not macro_df.empty:
            # Reindex to match hourly data (forward-fill daily into hourly)
            macro_daily = macro_df.copy()
            macro_hourly = macro_daily.reindex(df.index, method='ffill')

            for col in ['dxy_value', 'vix_level', 'yield_10y', 'yield_2y',
                        'yield_curve_spread', 'dxy_sma_20', 'dxy_change_5d',
                        'vix_sma_20', 'vix_percentile', 'risk_on_composite']:
                if col in macro_hourly.columns:
                    features[col] = macro_hourly[col]

            # DXY pair alignment (pair-specific directional signal)
            if 'dxy_change_5d' in features.columns:
                features['dxy_pair_alignment'] = features['dxy_change_5d'] * cfg['dxy_sign']
        else:
            # Fallback: fill with neutral values
            defaults = self.macro_collector._get_defaults()
            for key, val in defaults.items():
                features[key] = val
            features['dxy_pair_alignment'] = 0.0

        return features

    # ============================================================
    # 11. Multi-Timeframe (8 features)
    # ============================================================

    def _multi_timeframe_features(
        self,
        df: pd.DataFrame,
        df_h4: Optional[pd.DataFrame] = None,
        df_d1: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        # Synthesize H4 from H1 if not provided
        if df_h4 is None and len(df) > 200:
            df_h4 = df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()

        # Synthesize D1 from H1 if not provided
        if df_d1 is None and len(df) > 200:
            df_d1 = df.resample('D').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()

        # H4 features
        if df_h4 is not None and len(df_h4) > 50:
            h4_close = df_h4['close']
            h4_sma_50 = h4_close.rolling(50, min_periods=10).mean()

            h4_trend = (h4_close > h4_sma_50).astype(int)
            h4_trend = h4_trend.reindex(df.index, method='ffill')
            features['h4_trend'] = h4_trend

            # H4 RSI
            h4_delta = h4_close.diff()
            h4_gain = h4_delta.where(h4_delta > 0, 0).rolling(14).mean()
            h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
            h4_rsi = 100 - (100 / (1 + h4_gain / (h4_loss + 1e-10)))
            features['h4_rsi'] = h4_rsi.reindex(df.index, method='ffill')

            # H4 ADX
            h4_high = df_h4['high']
            h4_low = df_h4['low']
            h4_plus_dm = h4_high.diff()
            h4_minus_dm = -h4_low.diff()
            h4_plus_dm = h4_plus_dm.where((h4_plus_dm > h4_minus_dm) & (h4_plus_dm > 0), 0.0)
            h4_minus_dm = h4_minus_dm.where((h4_minus_dm > h4_plus_dm) & (h4_minus_dm > 0), 0.0)
            h4_tr = pd.concat([
                h4_high - h4_low,
                abs(h4_high - h4_close.shift(1)),
                abs(h4_low - h4_close.shift(1))
            ], axis=1).max(axis=1)
            h4_atr = h4_tr.rolling(14).mean()
            h4_plus_di = 100 * (h4_plus_dm.rolling(14).mean() / (h4_atr + 1e-10))
            h4_minus_di = 100 * (h4_minus_dm.rolling(14).mean() / (h4_atr + 1e-10))
            h4_dx = 100 * abs(h4_plus_di - h4_minus_di) / (h4_plus_di + h4_minus_di + 1e-10)
            h4_adx = h4_dx.rolling(14).mean()
            features['h4_adx'] = h4_adx.reindex(df.index, method='ffill')

            # H4 Bollinger position
            h4_sma20 = h4_close.rolling(20).mean()
            h4_std20 = h4_close.rolling(20).std()
            h4_bb_pos = (h4_close - (h4_sma20 - 2*h4_std20)) / (4*h4_std20 + 1e-10)
            features['h4_bb_position'] = h4_bb_pos.reindex(df.index, method='ffill')
        else:
            features['h4_trend'] = 0
            features['h4_rsi'] = 50.0
            features['h4_adx'] = 20.0
            features['h4_bb_position'] = 0.5

        # D1 features
        if df_d1 is not None and len(df_d1) > 50:
            d1_close = df_d1['close']
            d1_sma_50 = d1_close.rolling(50, min_periods=10).mean()

            d1_trend = (d1_close > d1_sma_50).astype(int)
            features['d1_trend'] = d1_trend.reindex(df.index, method='ffill')

            # D1 RSI
            d1_delta = d1_close.diff()
            d1_gain = d1_delta.where(d1_delta > 0, 0).rolling(14).mean()
            d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
            d1_rsi = 100 - (100 / (1 + d1_gain / (d1_loss + 1e-10)))
            features['d1_rsi'] = d1_rsi.reindex(df.index, method='ffill')

            # D1 ADX
            d1_high = df_d1['high']
            d1_low = df_d1['low']
            d1_plus_dm = d1_high.diff()
            d1_minus_dm = -d1_low.diff()
            d1_plus_dm = d1_plus_dm.where((d1_plus_dm > d1_minus_dm) & (d1_plus_dm > 0), 0.0)
            d1_minus_dm = d1_minus_dm.where((d1_minus_dm > d1_plus_dm) & (d1_minus_dm > 0), 0.0)
            d1_tr = pd.concat([
                d1_high - d1_low,
                abs(d1_high - d1_close.shift(1)),
                abs(d1_low - d1_close.shift(1))
            ], axis=1).max(axis=1)
            d1_atr = d1_tr.rolling(14).mean()
            d1_plus_di = 100 * (d1_plus_dm.rolling(14).mean() / (d1_atr + 1e-10))
            d1_minus_di = 100 * (d1_minus_dm.rolling(14).mean() / (d1_atr + 1e-10))
            d1_dx = 100 * abs(d1_plus_di - d1_minus_di) / (d1_plus_di + d1_minus_di + 1e-10)
            d1_adx = d1_dx.rolling(14).mean()
            features['d1_adx'] = d1_adx.reindex(df.index, method='ffill')
        else:
            features['d1_trend'] = 0
            features['d1_rsi'] = 50.0
            features['d1_adx'] = 20.0

        # MTF alignment strength
        features['mtf_alignment_strength'] = (
            features['h4_trend'].astype(float) +
            features['d1_trend'].astype(float) +
            (features['h4_rsi'] > 50).astype(float) +
            (features['d1_rsi'] > 50).astype(float)
        ) / 4.0

        return features

    # ============================================================
    # 12. Central Bank (6 features) — vectorized for speed
    # ============================================================

    def _central_bank_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        banks = self.cb_collector.PAIR_BANKS.get(symbol, ['FOMC'])

        for bank in banks:
            dates = self.cb_collector._parsed_dates.get(bank, [])
            if not dates:
                continue

            prefix = bank.lower()
            dates_arr = np.array([d.value for d in dates])  # nanoseconds

            idx_ns = df.index.values.astype('int64')  # nanoseconds
            ns_per_day = 86400 * 1_000_000_000

            # Vectorized: days until next meeting
            days_until = np.full(len(df), 90.0)
            is_day = np.zeros(len(df), dtype=int)
            is_week = np.zeros(len(df), dtype=int)
            blackout = np.zeros(len(df), dtype=int)
            post_drift = np.zeros(len(df), dtype=int)

            for i, ts_ns in enumerate(idx_ns):
                # Days until next
                future_mask = dates_arr >= ts_ns
                if future_mask.any():
                    next_ns = dates_arr[future_mask][0]
                    d_until = (next_ns - ts_ns) / ns_per_day
                    days_until[i] = min(d_until, 90)
                    is_day[i] = 1 if d_until < 1 else 0
                    is_week[i] = 1 if d_until <= 7 else 0
                    blackout[i] = 1 if 0 < d_until <= 7 else 0

                # Days since last
                past_mask = dates_arr < ts_ns
                if past_mask.any():
                    last_ns = dates_arr[past_mask][-1]
                    d_since = (ts_ns - last_ns) / ns_per_day
                    post_drift[i] = 1 if 0 < d_since <= 3 else 0
                    if d_since < 1:
                        is_day[i] = 1

            features[f'{prefix}_days_until'] = days_until
            features[f'{prefix}_is_day'] = is_day
            features[f'{prefix}_is_week'] = is_week
            features[f'{prefix}_blackout'] = blackout
            features[f'{prefix}_post_drift'] = post_drift

        # Aggregate features
        day_cols = [c for c in features.columns if c.endswith('_is_day')]
        week_cols = [c for c in features.columns if c.endswith('_is_week')]
        until_cols = [c for c in features.columns if c.endswith('_days_until')]

        features['cb_any_day'] = features[day_cols].max(axis=1) if day_cols else 0
        features['cb_any_week'] = features[week_cols].max(axis=1) if week_cols else 0
        features['cb_min_days_until'] = features[until_cols].min(axis=1) if until_cols else 90

        return features

    # ============================================================
    # 13. COT (6 features)
    # ============================================================

    def _cot_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        cot_data = self.cot_collector.get_cot_features(symbol=symbol)

        # Broadcast scalar COT data to all rows (weekly data, same for whole bar set)
        for key, val in cot_data.items():
            features[key] = val

        return features

    # ============================================================
    # 14. Retail Sentiment (4 features)
    # ============================================================

    def _retail_sentiment_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        if self.retail_sentiment is not None:
            try:
                sentiment = self.retail_sentiment.get_sentiment(symbol)
                if sentiment and isinstance(sentiment, dict):
                    features['retail_long_pct'] = sentiment.get('long_percentage', 50) / 100.0
                    features['retail_extreme_long'] = 1 if features['retail_long_pct'].iloc[0] > 0.70 else 0
                    features['retail_extreme_short'] = 1 if features['retail_long_pct'].iloc[0] < 0.30 else 0
                    features['retail_contrarian'] = 1.0 - features['retail_long_pct']
                    return features
            except Exception as e:
                logger.debug(f"Retail sentiment error for {symbol}: {e}")

        # Defaults
        features['retail_long_pct'] = 0.5
        features['retail_extreme_long'] = 0
        features['retail_extreme_short'] = 0
        features['retail_contrarian'] = 0.5

        return features
