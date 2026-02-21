"""
Indices Feature Engine
Generates ~140 features specific to stock indices trading
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class IndicesFeatureEngine:
    """
    Feature engineering for stock indices (US500, US100, US30, DE40, UK100)

    Features include:
    - Price action (20)
    - Momentum indicators (25)
    - Volatility features (20)
    - Volume features (15)
    - Session/Time features (15)
    - Gap analysis (10)
    - Market regime (15)
    - Inter-market (10)
    - VIX-based (10)
    Total: ~140 features
    """

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred_api_key = fred_api_key

        # Key levels for major indices
        self.round_numbers = {
            'US500': [4000, 4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900, 5000, 5100, 5200, 5300, 5400, 5500],
            'US100': [14000, 14500, 15000, 15500, 16000, 16500, 17000, 17500, 18000, 18500, 19000, 19500, 20000],
            'US30': [34000, 35000, 36000, 37000, 38000, 39000, 40000, 41000, 42000, 43000, 44000],
            'DE40': [15000, 15500, 16000, 16500, 17000, 17500, 18000, 18500, 19000, 19500, 20000],
            'UK100': [7000, 7200, 7400, 7600, 7800, 8000, 8200, 8400, 8600]
        }

    def generate_all_features(self, df: pd.DataFrame, symbol: str = 'US500') -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate all features for indices trading

        Args:
            df: DataFrame with OHLCV data (lowercase columns)
            symbol: Index symbol for specific features

        Returns:
            Tuple of (DataFrame with features, list of feature names)
        """
        features = pd.DataFrame(index=df.index)

        # Ensure lowercase columns
        df.columns = df.columns.str.lower()

        # 1. Price Action Features (20)
        features = self._add_price_action_features(df, features)

        # 2. Momentum Features (25)
        features = self._add_momentum_features(df, features)

        # 3. Volatility Features (20)
        features = self._add_volatility_features(df, features)

        # 4. Volume Features (15)
        features = self._add_volume_features(df, features)

        # 5. Session/Time Features (15)
        features = self._add_session_features(df, features)

        # 6. Gap Analysis Features (10)
        features = self._add_gap_features(df, features)

        # 7. Market Regime Features (15)
        features = self._add_regime_features(df, features)

        # 8. Round Number Features (10)
        features = self._add_round_number_features(df, features, symbol)

        # 9. Trend Features (10)
        features = self._add_trend_features(df, features)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)
        nan_pct = features.isna().mean().mean()
        if nan_pct > 0.10:
            logger.warning(f"High NaN rate ({nan_pct:.1%}) in indices features before fill.")
        features = features.ffill(limit=5).bfill(limit=5).fillna(0)

        feature_names = features.columns.tolist()
        logger.info(f"Generated {len(feature_names)} features for {symbol}")

        return features, feature_names

    def _add_price_action_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Price action features"""

        # Returns
        features['returns_1'] = df['close'].pct_change(1)
        features['returns_3'] = df['close'].pct_change(3)
        features['returns_5'] = df['close'].pct_change(5)
        features['returns_10'] = df['close'].pct_change(10)
        features['returns_20'] = df['close'].pct_change(20)

        # Log returns
        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Candle patterns
        features['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Price position
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        features['high_low_range'] = (df['high'] - df['low']) / df['close']

        # SMA distances
        for period in [5, 9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'price_above_sma_{period}'] = (df['close'] > sma).astype(int)

        # EMA distances
        for period in [9, 21, 50]:
            ema = df['close'].ewm(span=period).mean()
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema

        return features

    def _add_momentum_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Momentum indicators"""

        # RSI
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))
            features[f'rsi_{period}_overbought'] = (features[f'rsi_{period}'] > 70).astype(int)
            features[f'rsi_{period}_oversold'] = (features[f'rsi_{period}'] < 30).astype(int)

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9).mean()
        features['macd_norm'] = macd_line / df['close']
        features['macd_signal_norm'] = signal_line / df['close']
        features['macd_hist_norm'] = (macd_line - signal_line) / df['close']
        features['macd_cross'] = ((macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))).astype(int)
        features['macd_hist_increasing'] = (features['macd_hist_norm'] > features['macd_hist_norm'].shift(1)).astype(int)

        # Stochastic
        for period in [5, 14, 21]:
            lowest = df['low'].rolling(period).min()
            highest = df['high'].rolling(period).max()
            stoch_k = 100 * (df['close'] - lowest) / (highest - lowest + 1e-10)
            stoch_d = stoch_k.rolling(3).mean()
            features[f'stoch_k_{period}'] = stoch_k
            features[f'stoch_d_{period}'] = stoch_d
            features[f'stoch_cross_{period}'] = ((stoch_k > stoch_d) & (stoch_k.shift(1) <= stoch_d.shift(1))).astype(int)

        # ROC (Rate of Change)
        for period in [5, 10, 20]:
            features[f'roc_{period}'] = df['close'].pct_change(period) * 100

        # Momentum
        for period in [5, 10, 20]:
            features[f'momentum_{period}'] = df['close'] - df['close'].shift(period)

        # Williams %R
        for period in [14, 21]:
            highest = df['high'].rolling(period).max()
            lowest = df['low'].rolling(period).min()
            features[f'williams_r_{period}'] = -100 * (highest - df['close']) / (highest - lowest + 1e-10)

        # CCI
        for period in [14, 20]:
            tp = (df['high'] + df['low'] + df['close']) / 3
            tp_sma = tp.rolling(period).mean()
            tp_mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
            features[f'cci_{period}'] = (tp - tp_sma) / (0.015 * tp_mad + 1e-10)

        return features

    def _add_volatility_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Volatility features"""

        # ATR
        for period in [7, 14, 21]:
            tr1 = df['high'] - df['low']
            tr2 = abs(df['high'] - df['close'].shift(1))
            tr3 = abs(df['low'] - df['close'].shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(period).mean()
            features[f'atr_{period}_pct'] = atr / df['close']
            features[f'atr_{period}_sma'] = atr / atr.rolling(20).mean()

        # Bollinger Bands
        for period in [20]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            upper = sma + 2 * std
            lower = sma - 2 * std
            features[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower + 1e-10)
            features[f'bb_width_{period}'] = (upper - lower) / sma
            features[f'bb_squeeze_{period}'] = (features[f'bb_width_{period}'] < features[f'bb_width_{period}'].rolling(50).mean() * 0.5).astype(int)

        # Keltner Channel
        ema_20 = df['close'].ewm(span=20).mean()
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)
        atr_10 = tr.rolling(10).mean()
        features['kc_upper_dist'] = (df['close'] - (ema_20 + 2 * atr_10)) / df['close']
        features['kc_lower_dist'] = (df['close'] - (ema_20 - 2 * atr_10)) / df['close']
        features['kc_position'] = (df['close'] - (ema_20 - 2 * atr_10)) / (4 * atr_10 + 1e-10)

        # Realized volatility
        for period in [5, 10, 20]:
            features[f'realized_vol_{period}'] = features['log_returns'].rolling(period).std() * np.sqrt(252)

        # ATR expansion/contraction
        atr_14 = tr.rolling(14).mean()
        atr_14_ma = atr_14.rolling(50).mean()
        features['atr_expansion'] = (atr_14 > atr_14_ma * 1.5).astype(int)
        features['atr_contraction'] = (atr_14 < atr_14_ma * 0.5).astype(int)

        # Volatility percentile
        vol_20 = features['realized_vol_20'].rolling(252).rank(pct=True)
        features['vol_percentile'] = vol_20
        features['high_vol_regime'] = (vol_20 > 0.8).astype(int)
        features['low_vol_regime'] = (vol_20 < 0.2).astype(int)

        return features

    def _add_volume_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Volume-based features"""

        if 'volume' not in df.columns or df['volume'].sum() == 0:
            # Generate synthetic volume features if not available
            features['volume_sma_ratio'] = 1.0
            features['volume_spike'] = 0
            features['obv_slope_5'] = 0
            features['obv_slope_10'] = 0
            features['vwap_dist'] = 0
            features['volume_trend'] = 0
            features['accumulation'] = 0
            features['distribution'] = 0
            features['volume_breakout'] = 0
            features['mfi'] = 50.0
            features['volume_momentum'] = 0
            features['relative_volume'] = 1.0
            features['volume_climax'] = 0
            features['dry_up'] = 0
            features['volume_confirmation'] = 0
            return features

        # Volume SMA ratio
        vol_sma_20 = df['volume'].rolling(20).mean()
        features['volume_sma_ratio'] = df['volume'] / (vol_sma_20 + 1e-10)

        # Volume spike
        vol_std = df['volume'].rolling(20).std()
        features['volume_spike'] = (df['volume'] > vol_sma_20 + 2 * vol_std).astype(int)

        # OBV
        obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
        features['obv_slope_5'] = obv.diff(5) / (obv.rolling(5).mean() + 1e-10)
        features['obv_slope_10'] = obv.diff(10) / (obv.rolling(10).mean() + 1e-10)

        # VWAP distance
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        vwap = (typical_price * df['volume']).rolling(20).sum() / (df['volume'].rolling(20).sum() + 1e-10)
        features['vwap_dist'] = (df['close'] - vwap) / vwap

        # Volume trend
        features['volume_trend'] = (vol_sma_20 > vol_sma_20.shift(5)).astype(int)

        # Accumulation/Distribution
        clv = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-10)
        ad = (clv * df['volume']).cumsum()
        features['accumulation'] = (ad > ad.shift(5)).astype(int)
        features['distribution'] = (ad < ad.shift(5)).astype(int)

        # Volume breakout
        features['volume_breakout'] = (features['volume_sma_ratio'] > 2).astype(int)

        # MFI (Money Flow Index)
        tp = (df['high'] + df['low'] + df['close']) / 3
        mf = tp * df['volume']
        pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
        neg_mf = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
        features['mfi'] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-10)))

        # Volume momentum
        features['volume_momentum'] = df['volume'].pct_change(5)

        # Relative volume
        features['relative_volume'] = df['volume'] / (df['volume'].rolling(50).mean() + 1e-10)

        # Volume climax
        features['volume_climax'] = ((features['volume_sma_ratio'] > 3) & (abs(features['returns_1']) > features['returns_1'].rolling(20).std() * 2)).astype(int)

        # Dry up
        features['dry_up'] = (features['volume_sma_ratio'] < 0.5).astype(int)

        # Volume confirmation
        features['volume_confirmation'] = ((features['returns_1'] > 0) & (features['volume_sma_ratio'] > 1)).astype(int) - \
                                          ((features['returns_1'] < 0) & (features['volume_sma_ratio'] > 1)).astype(int)

        return features

    def _add_session_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Session and time-based features"""

        # Check if we have datetime index
        if isinstance(df.index, pd.DatetimeIndex):
            dt = df.index
        elif 'time' in df.columns:
            dt = pd.to_datetime(df['time'])
        else:
            # Create dummy time features
            features['hour_sin'] = 0
            features['hour_cos'] = 0
            features['dow_sin'] = 0
            features['dow_cos'] = 0
            features['month_sin'] = 0
            features['month_cos'] = 0
            features['is_monday'] = 0
            features['is_friday'] = 0
            features['month_start'] = 0
            features['month_end'] = 0
            features['quarter_end'] = 0
            features['pre_market'] = 0
            features['market_open_hour'] = 0
            features['power_hour'] = 0
            features['lunch_lull'] = 0
            features['opex_week'] = 0
            return features

        hour = dt.hour
        dow = dt.dayofweek
        month = dt.month
        day = dt.day

        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        features['dow_cos'] = np.cos(2 * np.pi * dow / 7)
        features['month_sin'] = np.sin(2 * np.pi * month / 12)
        features['month_cos'] = np.cos(2 * np.pi * month / 12)

        # Day of week
        features['is_monday'] = (dow == 0).astype(int)
        features['is_friday'] = (dow == 4).astype(int)

        # Month timing
        features['month_start'] = (day <= 5).astype(int)
        features['month_end'] = (day >= 25).astype(int)
        features['quarter_end'] = (month.isin([3, 6, 9, 12]) & (day >= 25)).astype(int)

        # US market sessions (assuming UTC time, adjust as needed)
        # Pre-market: 4-9:30 ET = 9-14:30 UTC
        features['pre_market'] = ((hour >= 9) & (hour < 14)).astype(int)

        # Market open hour: 9:30-10:30 ET = 14:30-15:30 UTC
        features['market_open_hour'] = ((hour == 14) | (hour == 15)).astype(int)

        # Power hour: 3-4 PM ET = 20-21 UTC
        features['power_hour'] = ((hour == 20) | (hour == 21)).astype(int)

        # Lunch lull: 11:30-2 PM ET = 16:30-19 UTC
        features['lunch_lull'] = ((hour >= 16) & (hour < 19)).astype(int)

        # Options expiration week (3rd week of month)
        features['opex_week'] = ((day >= 15) & (day <= 21)).astype(int)

        return features

    def _add_gap_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Gap analysis features"""

        # Gap calculation
        gap = df['open'] - df['close'].shift(1)
        gap_pct = gap / df['close'].shift(1)

        features['gap_pct'] = gap_pct
        features['gap_up'] = (gap_pct > 0.002).astype(int)  # 0.2% gap up
        features['gap_down'] = (gap_pct < -0.002).astype(int)  # 0.2% gap down
        features['large_gap_up'] = (gap_pct > 0.005).astype(int)  # 0.5% gap
        features['large_gap_down'] = (gap_pct < -0.005).astype(int)

        # Gap fill
        gap_filled_up = (df['low'] <= df['close'].shift(1)) & (features['gap_up'] == 1)
        gap_filled_down = (df['high'] >= df['close'].shift(1)) & (features['gap_down'] == 1)
        features['gap_filled'] = (gap_filled_up | gap_filled_down).astype(int)

        # Gap tendency (how often gaps fill)
        features['gap_fill_ratio'] = features['gap_filled'].rolling(20).mean()

        # Continuation vs reversal
        features['gap_continuation'] = ((features['gap_up'] == 1) & (features['returns_1'] > 0)).astype(int) | \
                                       ((features['gap_down'] == 1) & (features['returns_1'] < 0)).astype(int)

        # Gap and go
        features['gap_and_go'] = ((abs(gap_pct) > 0.003) & (np.sign(gap_pct) == np.sign(features['returns_1']))).astype(int)

        # Overnight range
        features['overnight_range'] = abs(gap_pct)

        return features

    def _add_regime_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Market regime features"""

        # ADX for trend strength
        for period in [14, 21]:
            high_diff = df['high'].diff()
            low_diff = -df['low'].diff()

            plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
            minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)

            tr = pd.concat([
                df['high'] - df['low'],
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            ], axis=1).max(axis=1)

            atr = tr.rolling(period).mean()
            plus_di = 100 * (plus_dm.rolling(period).mean() / (atr + 1e-10))
            minus_di = 100 * (minus_dm.rolling(period).mean() / (atr + 1e-10))

            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            features[f'adx_{period}'] = dx.rolling(period).mean()
            features[f'plus_di_{period}'] = plus_di
            features[f'minus_di_{period}'] = minus_di
            features[f'di_cross_{period}'] = ((plus_di > minus_di) & (plus_di.shift(1) <= minus_di.shift(1))).astype(int)

        # Trend regime based on ADX
        features['trend_strong'] = (features['adx_14'] > 40).astype(int)
        features['trend_weak'] = ((features['adx_14'] > 25) & (features['adx_14'] <= 40)).astype(int)
        features['ranging'] = (features['adx_14'] < 20).astype(int)

        # Trend direction
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['trend_direction'] = np.sign(sma_50 - sma_200)

        # Golden/Death cross
        features['golden_cross'] = ((sma_50 > sma_200) & (sma_50.shift(1) <= sma_200.shift(1))).astype(int)
        features['death_cross'] = ((sma_50 < sma_200) & (sma_50.shift(1) >= sma_200.shift(1))).astype(int)
        features['above_200sma'] = (df['close'] > sma_200).astype(int)

        # Aroon
        for period in [14, 25]:
            aroon_up = 100 * df['high'].rolling(period + 1).apply(lambda x: x.argmax()) / period
            aroon_down = 100 * df['low'].rolling(period + 1).apply(lambda x: x.argmin()) / period
            features[f'aroon_osc_{period}'] = aroon_up - aroon_down

        return features

    def _add_round_number_features(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Round number/psychological level features"""

        levels = self.round_numbers.get(symbol, self.round_numbers['US500'])

        # Distance to nearest round number
        def get_nearest_round(price, levels):
            distances = [abs(price - level) for level in levels]
            min_idx = np.argmin(distances)
            return levels[min_idx], distances[min_idx]

        nearest_levels = df['close'].apply(lambda x: get_nearest_round(x, levels))
        features['nearest_round'] = nearest_levels.apply(lambda x: x[0])
        features['dist_to_round'] = nearest_levels.apply(lambda x: x[1]) / df['close']

        # At round number (within 0.1%)
        features['at_round_number'] = (features['dist_to_round'] < 0.001).astype(int)

        # Above/below major levels
        major_levels = levels[len(levels)//2:]  # Upper half of levels
        features['above_major_level'] = (df['close'] > min(major_levels)).astype(int)

        # Resistance/support test
        features['testing_resistance'] = ((df['high'] >= features['nearest_round']) & (df['close'] < features['nearest_round'])).astype(int)
        features['testing_support'] = ((df['low'] <= features['nearest_round']) & (df['close'] > features['nearest_round'])).astype(int)

        # Breakout above round number
        features['round_breakout'] = ((df['close'] > features['nearest_round']) & (df['close'].shift(1) <= features['nearest_round'].shift(1))).astype(int)

        # Distance from all-time high proxy (highest in 252 periods)
        ath = df['high'].rolling(252).max()
        features['dist_from_ath'] = (ath - df['close']) / ath
        features['at_ath'] = (df['close'] >= ath * 0.99).astype(int)

        return features

    def _add_trend_features(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Additional trend features"""

        # Trend strength
        for period in [9, 21, 50]:
            sma = df['close'].rolling(period).mean()
            slope = (sma - sma.shift(5)) / sma.shift(5)
            features[f'sma_{period}_slope'] = slope

        # EMA crossovers
        ema_9 = df['close'].ewm(span=9).mean()
        ema_21 = df['close'].ewm(span=21).mean()
        ema_50 = df['close'].ewm(span=50).mean()

        features['ema_9_21_cross'] = ((ema_9 > ema_21) & (ema_9.shift(1) <= ema_21.shift(1))).astype(int)
        features['ema_21_50_cross'] = ((ema_21 > ema_50) & (ema_21.shift(1) <= ema_50.shift(1))).astype(int)
        features['ema_9_21_dist'] = (ema_9 - ema_21) / ema_21
        features['ema_21_50_dist'] = (ema_21 - ema_50) / ema_50

        # Consecutive up/down days
        up_day = (df['close'] > df['close'].shift(1)).astype(int)
        down_day = (df['close'] < df['close'].shift(1)).astype(int)

        # Count consecutive days
        features['consecutive_up'] = up_day.groupby((up_day != up_day.shift()).cumsum()).cumsum()
        features['consecutive_down'] = down_day.groupby((down_day != down_day.shift()).cumsum()).cumsum()

        # Higher highs, lower lows
        features['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int)
        features['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int)
        features['higher_low'] = (df['low'] > df['low'].shift(1)).astype(int)
        features['lower_high'] = (df['high'] < df['high'].shift(1)).astype(int)

        return features

    def add_higher_timeframe_features(self, df: pd.DataFrame, df_h4: pd.DataFrame, df_d1: pd.DataFrame) -> pd.DataFrame:
        """Add higher timeframe features for multi-timeframe analysis"""

        # H4 features
        if df_h4 is not None and len(df_h4) > 0:
            # H4 trend
            h4_sma_20 = df_h4['close'].rolling(20).mean()
            h4_sma_50 = df_h4['close'].rolling(50).mean()
            df_h4['h4_trend'] = np.where(h4_sma_20 > h4_sma_50, 1, -1)

            # H4 RSI
            delta = df_h4['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / (loss + 1e-10)
            df_h4['h4_rsi'] = 100 - (100 / (1 + rs))

            # Merge to main dataframe
            df_h4_resampled = df_h4[['h4_trend', 'h4_rsi']].reindex(df.index, method='ffill')
            df = pd.concat([df, df_h4_resampled], axis=1)
        else:
            df['h4_trend'] = 0
            df['h4_rsi'] = 50

        # D1 features
        if df_d1 is not None and len(df_d1) > 0:
            # D1 trend
            d1_sma_20 = df_d1['close'].rolling(20).mean()
            d1_sma_50 = df_d1['close'].rolling(50).mean()
            df_d1['d1_trend'] = np.where(d1_sma_20 > d1_sma_50, 1, -1)

            # D1 RSI
            delta = df_d1['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / (loss + 1e-10)
            df_d1['d1_rsi'] = 100 - (100 / (1 + rs))

            # Merge to main dataframe
            df_d1_resampled = df_d1[['d1_trend', 'd1_rsi']].reindex(df.index, method='ffill')
            df = pd.concat([df, df_d1_resampled], axis=1)
        else:
            df['d1_trend'] = 0
            df['d1_rsi'] = 50

        return df
