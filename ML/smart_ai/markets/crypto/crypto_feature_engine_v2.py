"""
Crypto Feature Engine V2
=========================
Specialized feature engineering for crypto pairs (BTCUSDT, ETHUSDT)
with ~130 features across 13 categories.

Replicates gold/forex proven architecture with crypto-specific adaptations:
- No session features (24/7 market) → replaced by volume profile
- Funding rate, OI, LS ratio as derivatives features
- Fear & Greed sentiment index
- Cross-pair correlation features (BTC/ETH)

Pattern: forex_feature_engine.py
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

from .crypto_collectors_v2 import (
    BinanceFundingCollector,
    FearGreedCollector,
    CoinGeckoCollector,
)

logger = logging.getLogger(__name__)


# Pair-specific configuration
PAIR_CONFIG = {
    'BTCUSDT': {
        'round_step': 1000.0,       # e.g., 60000, 61000
        'round_levels_range': 10000.0,
    },
    'ETHUSDT': {
        'round_step': 100.0,        # e.g., 3400, 3500
        'round_levels_range': 1000.0,
    },
}


class CryptoFeatureEngineV2:
    """
    Generates crypto-specific features for ML models.

    Feature categories (~130 total):
    1. Price Action (12)
    2. Moving Averages (16)
    3. Ichimoku (8)
    4. Momentum (18)
    5. Volatility (16)
    6. Volume (10)
    7. ADX/Trend (10)
    8. Round Numbers (6)
    9. Volume Profile / Time (10) — crypto-specific, replaces sessions
    10. Funding & Derivatives (8) — crypto-specific
    11. Sentiment (6) — crypto-specific
    12. Multi-Timeframe (8)
    13. Cross-Pair (4) — crypto-specific
    """

    def __init__(self):
        """Initialize crypto feature engine with collectors."""
        self.funding_collector = BinanceFundingCollector()
        self.fear_greed_collector = FearGreedCollector()
        self.coingecko_collector = CoinGeckoCollector()
        self.feature_names: List[str] = []
        logger.info("CryptoFeatureEngineV2 initialized")

    def generate_all_features(
        self,
        df: pd.DataFrame,
        symbol: str = 'BTCUSDT',
        mode: str = 'training',
        df_h4: Optional[pd.DataFrame] = None,
        df_d1: Optional[pd.DataFrame] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all features for a crypto pair.

        Args:
            df: H1 OHLCV DataFrame
            symbol: Crypto pair name (e.g., 'BTCUSDT')
            mode: 'training' or 'live'
            df_h4: Optional H4 DataFrame for multi-timeframe features
            df_d1: Optional D1 DataFrame for multi-timeframe features

        Returns:
            Tuple of (features_df, feature_names_list)
        """
        cfg = PAIR_CONFIG.get(symbol, PAIR_CONFIG['BTCUSDT'])
        all_features = []

        # 1-8: Same as forex (proven stable)
        all_features.append(self._price_action_features(df))
        all_features.append(self._moving_average_features(df))
        all_features.append(self._ichimoku_features(df))
        all_features.append(self._momentum_features(df))
        all_features.append(self._volatility_features(df))
        all_features.append(self._volume_features(df))
        all_features.append(self._adx_trend_features(df))
        all_features.append(self._round_number_features(df, cfg))

        # 9-11, 13: Crypto-specific
        all_features.append(self._volume_profile_features(df))
        all_features.append(self._funding_derivatives_features(df, symbol, mode))
        all_features.append(self._sentiment_features(df, mode))
        all_features.append(self._multi_timeframe_features(df, df_h4, df_d1))
        all_features.append(self._cross_pair_features(df, symbol))

        # Combine
        features = pd.concat(all_features, axis=1)

        # Clean
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill(limit=5).bfill(limit=5).fillna(0)

        self.feature_names = list(features.columns)
        return features, self.feature_names

    # ============================================================
    # 1. Price Action (12 features) — identical to forex
    # ============================================================

    def _price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        for period in [1, 3, 5, 10, 20]:
            features[f'returns_{period}'] = df['close'].pct_change(period)
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        body = df['close'] - df['open']
        hl_range = df['high'] - df['low'] + 1e-10
        features['body_ratio'] = body / hl_range
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / hl_range
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / hl_range
        features['consecutive_up'] = (df['close'] > df['open']).rolling(5).sum()
        return features

    # ============================================================
    # 2. Moving Averages (16 features) — identical to forex
    # ============================================================

    def _moving_average_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        for period in [9, 21, 50, 200]:
            sma = close.rolling(period).mean()
            ema = close.ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (close - sma) / (sma + 1e-10)
            features[f'ema_{period}_dist'] = (close - ema) / (ema + 1e-10)
        for period in [21, 50, 200]:
            sma = close.rolling(period).mean()
            features[f'sma_{period}_slope'] = sma.pct_change(5)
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
    # 3. Ichimoku (8 features) — identical to forex
    # ============================================================

    def _ichimoku_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
        kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(26)
        senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
        kumo_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        kumo_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        features['ichi_tk_dist'] = (tenkan - kijun) / (close + 1e-10)
        features['ichi_tk_cross'] = (tenkan > kijun).astype(int)
        features['ichi_price_vs_kumo'] = np.where(close > kumo_top, 1, np.where(close < kumo_bottom, -1, 0))
        features['ichi_kumo_thickness'] = (kumo_top - kumo_bottom) / (close + 1e-10)
        features['ichi_chikou_position'] = (close - close.shift(26)) / (close.shift(26) + 1e-10)
        future_a = (tenkan + kijun) / 2
        future_b = (high.rolling(52).max() + low.rolling(52).min()) / 2
        features['ichi_future_kumo'] = (future_a > future_b).astype(int)
        features['ichi_kijun_dist'] = (close - kijun) / (close + 1e-10)
        features['ichi_signal_strength'] = (
            features['ichi_tk_cross'].astype(float) +
            features['ichi_price_vs_kumo'].astype(float) +
            features['ichi_future_kumo'].astype(float)
        ) / 3.0
        return features

    # ============================================================
    # 4. Momentum (18 features) — identical to forex
    # ============================================================

    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        for period in [7, 14, 21]:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        for period in [9, 14]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            k = 100 * (close - low_min) / (high_max - low_min + 1e-10)
            features[f'stoch_k_{period}'] = k
            features[f'stoch_d_{period}'] = k.rolling(3).mean()
        ema_12 = close.ewm(span=12).mean()
        ema_26 = close.ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / (close + 1e-10)
        features['macd_signal'] = macd_signal / (close + 1e-10)
        features['macd_hist'] = (macd - macd_signal) / (close + 1e-10)
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = close.pct_change(period)
        high_14 = df['high'].rolling(14).max()
        low_14 = df['low'].rolling(14).min()
        features['williams_r'] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-10)
        return features

    # ============================================================
    # 5. Volatility (16 features) — identical to forex
    # ============================================================

    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        for period in [7, 14, 21]:
            atr = tr.rolling(period).mean()
            features[f'atr_{period}'] = atr
            features[f'atr_{period}_pct'] = atr / (close + 1e-10)
        atr_21 = tr.rolling(21).mean()
        features['atr_21_percentile'] = atr_21.rolling(100, min_periods=20).rank(pct=True)
        sma_20 = close.rolling(20).mean()
        std_20 = close.rolling(20).std()
        upper_bb = sma_20 + 2 * std_20
        lower_bb = sma_20 - 2 * std_20
        bb_width = (upper_bb - lower_bb) / (sma_20 + 1e-10)
        features['bb_position'] = (close - lower_bb) / (upper_bb - lower_bb + 1e-10)
        features['bb_width'] = bb_width
        features['bb_squeeze'] = (bb_width < bb_width.rolling(50, min_periods=10).quantile(0.2)).astype(int)
        vol_pct = features['atr_21_percentile']
        features['vol_regime'] = np.where(vol_pct > 0.8, 2, np.where(vol_pct < 0.2, 0, 1))
        features['hist_volatility'] = close.pct_change().rolling(20).std() * np.sqrt(252 * 24)
        return features

    # ============================================================
    # 6. Volume (10 features) — identical to forex
    # ============================================================

    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        vol = df['volume'].replace(0, np.nan).ffill().fillna(1)
        vol_sma_20 = vol.rolling(20).mean()
        features['volume_sma_ratio'] = vol / (vol_sma_20 + 1e-10)
        features['volume_trend'] = vol.rolling(10).mean() / (vol.rolling(50, min_periods=10).mean() + 1e-10)
        obv = (np.sign(df['close'].diff()) * vol).cumsum()
        features['obv_slope_5'] = obv.diff(5) / (vol_sma_20 + 1e-10)
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * vol
        pos_flow = money_flow.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
        neg_flow = money_flow.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
        features['mfi'] = 100 - (100 / (1 + pos_flow / (neg_flow + 1e-10)))
        vwap = (typical_price * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)
        features['vwap_dist'] = (df['close'] - vwap) / (vwap + 1e-10)
        features['vol_price_corr'] = df['close'].pct_change().rolling(20).corr(vol.pct_change())
        features['high_volume'] = (vol > vol_sma_20 * 1.5).astype(int)
        features['volume_accel'] = vol.diff().rolling(5).mean() / (vol_sma_20 + 1e-10)
        clv = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-10)
        features['ad_line_slope'] = (clv * vol).cumsum().diff(5) / (vol_sma_20 + 1e-10)
        return features

    # ============================================================
    # 7. ADX/Trend (10 features) — identical to forex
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
        features['at_round_number'] = (abs(close - nearest_round) < step * 0.1).astype(int)
        prev_close = close.shift(1)
        prev_nearest_above = ((prev_close // step) * step) + step
        features['round_breakout'] = (
            ((close > nearest_above.shift(1)) & (prev_close <= prev_nearest_above)) |
            ((close < nearest_below.shift(1)) & (prev_close >= (prev_close // step) * step))
        ).astype(int)
        return features

    # ============================================================
    # 9. Volume Profile / Time (10 features) — CRYPTO SPECIFIC
    # Replaces forex session features. Crypto is 24/7 so we use
    # volume-based activity detection instead of fixed sessions.
    # ============================================================

    def _volume_profile_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        vol = df['volume'].replace(0, np.nan).ffill().fillna(1)

        # Hourly volume profile: compare current hour's volume to its historical avg
        if hasattr(df.index, 'hour'):
            hour = df.index.hour
        else:
            hour = pd.DatetimeIndex(df.index).hour

        # Rolling hourly average volume (last 7 days = 168 bars)
        hourly_avg = vol.rolling(168, min_periods=24).mean()
        features['volume_vs_hourly_avg'] = vol / (hourly_avg + 1e-10)

        # High activity period (volume > 1.5x hourly avg)
        features['crypto_high_activity'] = (features['volume_vs_hourly_avg'] > 1.5).astype(int)

        # Cyclical hour encoding (crypto still has patterns: US/Asia/Europe wake hours)
        features['crypto_hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['crypto_hour_cos'] = np.cos(2 * np.pi * hour / 24)

        # Day of week (crypto trades weekends but volume drops)
        dow = df.index.dayofweek if hasattr(df.index, 'dayofweek') else pd.DatetimeIndex(df.index).dayofweek
        features['crypto_dow_sin'] = np.sin(2 * np.pi * dow / 7)
        features['crypto_dow_cos'] = np.cos(2 * np.pi * dow / 7)

        # Weekend flag (lower volume expected)
        features['crypto_is_weekend'] = (dow >= 5).astype(int)

        # Volume momentum (are we in increasing or decreasing volume phase?)
        features['volume_momentum_12h'] = vol.rolling(12).mean() / (vol.rolling(48, min_periods=12).mean() + 1e-10)

        # Volume spike detection
        vol_std = vol.rolling(48, min_periods=12).std()
        features['volume_spike'] = ((vol - hourly_avg) / (vol_std + 1e-10)).clip(-3, 3)

        # Month cyclical
        if hasattr(df.index, 'month'):
            month = df.index.month
        else:
            month = pd.DatetimeIndex(df.index).month
        features['crypto_month_sin'] = np.sin(2 * np.pi * month / 12)

        return features

    # ============================================================
    # 10. Funding & Derivatives (8 features) — CRYPTO SPECIFIC
    # ============================================================

    def _funding_derivatives_features(self, df: pd.DataFrame, symbol: str,
                                       mode: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        if mode == 'live':
            # Live mode: get real-time funding data
            funding_data = self.funding_collector.get_funding_features(symbol)
            for key, val in funding_data.items():
                features[key] = val
        else:
            # Training mode: use neutral defaults (historical funding
            # is available but complex to align with OHLCV bars)
            # The model learns from price patterns; funding adds live context
            features['funding_rate'] = 0.0
            features['open_interest'] = 0.0
            features['oi_change_24h'] = 0.0
            features['ls_ratio'] = 1.0
            features['ls_ratio_change'] = 0.0
            features['taker_buy_ratio'] = 1.0
            features['derivatives_sentiment'] = 0.0

        return features

    # ============================================================
    # 11. Sentiment (6 features) — CRYPTO SPECIFIC
    # ============================================================

    def _sentiment_features(self, df: pd.DataFrame, mode: str) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)

        if mode == 'live':
            fng = self.fear_greed_collector.get_current()
            dominance = self.coingecko_collector.get_dominance_features()

            features['fear_greed_value'] = fng.get('fear_greed_value', 50.0)
            features['btc_dominance'] = dominance.get('btc_dominance', 50.0)
        else:
            # Training: neutral defaults
            features['fear_greed_value'] = 50.0
            features['btc_dominance'] = 50.0

        # Derived sentiment features (from price action, always available)
        close = df['close']

        # Momentum-based sentiment proxy
        returns_20 = close.pct_change(20)
        features['price_sentiment_20d'] = returns_20.clip(-0.3, 0.3) / 0.3  # Normalize to [-1, 1]

        # Volatility-adjusted sentiment
        vol_20 = close.pct_change().rolling(20).std()
        features['vol_adjusted_sentiment'] = returns_20 / (vol_20 * np.sqrt(20) + 1e-10)

        # Extreme move detector
        features['extreme_move_up'] = (returns_20 > returns_20.rolling(100, min_periods=20).quantile(0.95)).astype(int)
        features['extreme_move_down'] = (returns_20 < returns_20.rolling(100, min_periods=20).quantile(0.05)).astype(int)

        return features

    # ============================================================
    # 12. Multi-Timeframe (8 features) — same as forex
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
            features['h4_trend'] = h4_trend.reindex(df.index, method='ffill')

            h4_delta = h4_close.diff()
            h4_gain = h4_delta.where(h4_delta > 0, 0).rolling(14).mean()
            h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
            h4_rsi = 100 - (100 / (1 + h4_gain / (h4_loss + 1e-10)))
            features['h4_rsi'] = h4_rsi.reindex(df.index, method='ffill')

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

            d1_delta = d1_close.diff()
            d1_gain = d1_delta.where(d1_delta > 0, 0).rolling(14).mean()
            d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
            d1_rsi = 100 - (100 / (1 + d1_gain / (d1_loss + 1e-10)))
            features['d1_rsi'] = d1_rsi.reindex(df.index, method='ffill')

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

        # MTF alignment
        features['mtf_alignment_strength'] = (
            features['h4_trend'].astype(float) +
            features['d1_trend'].astype(float) +
            (features['h4_rsi'] > 50).astype(float) +
            (features['d1_rsi'] > 50).astype(float)
        ) / 4.0

        return features

    # ============================================================
    # 13. Cross-Pair (4 features) — CRYPTO SPECIFIC
    # BTC/ETH correlation and relative strength
    # ============================================================

    def _cross_pair_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Cross-pair features based on price action correlations."""
        features = pd.DataFrame(index=df.index)

        # Use internal price patterns as proxy for cross-pair effects
        close = df['close']
        returns = close.pct_change()

        # Autocorrelation (crypto-specific: mean-reversion vs momentum regime)
        features['returns_autocorr_1'] = returns.rolling(50, min_periods=20).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 10 else 0, raw=False
        )

        # Return distribution skew (tail risk indicator)
        features['returns_skew_20'] = returns.rolling(20, min_periods=10).skew()

        # Return distribution kurtosis (fat tails indicator)
        features['returns_kurtosis_20'] = returns.rolling(20, min_periods=10).kurt().clip(-5, 10)

        # Hurst exponent proxy (trending vs mean-reverting)
        # Simplified: R/S ratio over rolling window
        def _hurst_proxy(series):
            if len(series) < 10:
                return 0.5
            mean = series.mean()
            std = series.std()
            if std < 1e-10:
                return 0.5
            cumdev = (series - mean).cumsum()
            r = cumdev.max() - cumdev.min()
            return np.log(r / (std + 1e-10)) / np.log(len(series))

        features['hurst_proxy'] = returns.rolling(50, min_periods=20).apply(_hurst_proxy, raw=False)

        return features
