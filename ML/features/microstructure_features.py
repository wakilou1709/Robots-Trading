"""
microstructure_features.py - Market Microstructure Features for Binary Options
===============================================================================
Advanced features based on order flow and tick-level analysis.
Critical for short-term (60 second) predictions.

Features:
- Tick imbalance
- Order flow toxicity (VPIN)
- Bid-ask spread dynamics
- Price impact
- Trade clustering
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MicrostructureConfig:
    """Configuration for microstructure features."""
    vpin_buckets: int = 50           # Number of volume buckets for VPIN
    tick_window: int = 20            # Window for tick-based features
    imbalance_window: int = 10       # Window for order imbalance
    volatility_window: int = 30      # Window for realized volatility
    spread_percentile_window: int = 100  # Window for spread percentiles


class MicrostructureFeatureEngine:
    """
    Calculate microstructure features for binary options.

    These features capture market dynamics at the tick/second level,
    which is crucial for 60-second binary options predictions.
    """

    def __init__(self, config: MicrostructureConfig = None):
        """Initialize feature engine."""
        self.config = config or MicrostructureConfig()

    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all microstructure features.

        Args:
            df: DataFrame with OHLCV + spread data

        Returns:
            DataFrame with microstructure features
        """
        features = pd.DataFrame(index=df.index)

        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1, index=df.index)
        spread = df['spread'] if 'spread' in df.columns else pd.Series(0, index=df.index)

        # =============================================
        # TICK DIRECTION FEATURES
        # =============================================

        # Tick direction
        tick_direction = np.sign(close.diff())
        features['tick_direction'] = tick_direction

        # Tick run (consecutive same-direction ticks)
        run = tick_direction.groupby(
            (tick_direction != tick_direction.shift()).cumsum()
        ).cumsum()
        features['tick_run'] = run

        # Tick imbalance (buy vs sell pressure)
        buy_ticks = (tick_direction > 0).rolling(self.config.tick_window).sum()
        sell_ticks = (tick_direction < 0).rolling(self.config.tick_window).sum()
        total_ticks = buy_ticks + sell_ticks + 1e-10
        features['tick_imbalance'] = (buy_ticks - sell_ticks) / total_ticks

        # =============================================
        # ORDER FLOW FEATURES
        # =============================================

        # Volume-weighted tick direction
        vol_tick = tick_direction * volume
        features['volume_delta'] = vol_tick.rolling(self.config.tick_window).sum()

        # Normalized volume delta
        total_vol = volume.rolling(self.config.tick_window).sum()
        features['norm_volume_delta'] = features['volume_delta'] / (total_vol + 1e-10)

        # Order flow imbalance (OFI) - more sophisticated
        price_change = close.diff()
        vol_up = volume.where(price_change > 0, 0)
        vol_down = volume.where(price_change < 0, 0)

        ofi = vol_up.rolling(self.config.imbalance_window).sum() - \
              vol_down.rolling(self.config.imbalance_window).sum()
        features['order_flow_imbalance'] = ofi / (volume.rolling(self.config.imbalance_window).sum() + 1e-10)

        # =============================================
        # VPIN (Volume-synchronized Probability of Informed Trading)
        # =============================================

        features['vpin'] = self._calculate_vpin(df)

        # =============================================
        # SPREAD FEATURES
        # =============================================

        # Spread in pips (normalized)
        if spread.max() > 0:
            features['spread_pips'] = spread
            features['spread_pct'] = spread / close * 10000  # In basis points

            # Spread percentile (is current spread high or low?)
            features['spread_percentile'] = spread.rolling(
                self.config.spread_percentile_window
            ).rank(pct=True)

            # Spread change
            features['spread_change'] = spread.diff()
            features['spread_widening'] = (spread > spread.shift(1)).astype(float)
        else:
            features['spread_pips'] = 0
            features['spread_pct'] = 0
            features['spread_percentile'] = 0.5
            features['spread_change'] = 0
            features['spread_widening'] = 0

        # =============================================
        # PRICE IMPACT FEATURES
        # =============================================

        # Kyle's Lambda (price impact of volume)
        returns = close.pct_change()
        rolling_cov = returns.rolling(self.config.tick_window).cov(volume)
        rolling_var_vol = volume.rolling(self.config.tick_window).var()
        features['kyle_lambda'] = rolling_cov / (rolling_var_vol + 1e-10)

        # Amihud illiquidity
        features['amihud'] = returns.abs() / (volume * close + 1e-10) * 1e6

        # =============================================
        # VOLATILITY FEATURES
        # =============================================

        # Realized volatility (different estimators)

        # Close-to-close
        features['rv_cc'] = returns.rolling(self.config.volatility_window).std() * np.sqrt(252 * 24 * 60)

        # Parkinson (high-low)
        hl_ratio = np.log(high / low)
        features['rv_parkinson'] = np.sqrt(
            hl_ratio.rolling(self.config.volatility_window).apply(
                lambda x: (x ** 2).sum() / (4 * len(x) * np.log(2))
            )
        ) * np.sqrt(252 * 24 * 60)

        # Garman-Klass
        log_hl = np.log(high / low) ** 2
        log_co = np.log(close / open_price) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        features['rv_garman_klass'] = np.sqrt(
            gk.rolling(self.config.volatility_window).mean() * 252 * 24 * 60
        )

        # Volatility ratio (short/long)
        vol_short = returns.rolling(5).std()
        vol_long = returns.rolling(20).std()
        features['vol_ratio'] = vol_short / (vol_long + 1e-10)

        # =============================================
        # TRADE CLUSTERING FEATURES
        # =============================================

        # Time between significant moves
        big_move = (returns.abs() > returns.abs().rolling(50).quantile(0.9)).astype(int)
        features['time_since_big_move'] = big_move.groupby(big_move.cumsum()).cumcount()

        # Clustering coefficient
        same_direction = (tick_direction == tick_direction.shift(1)).astype(float)
        features['direction_clustering'] = same_direction.rolling(self.config.tick_window).mean()

        # =============================================
        # MOMENTUM MICRO FEATURES
        # =============================================

        # Micro-momentum (1-5 bars)
        for period in [1, 2, 3, 5]:
            features[f'micro_momentum_{period}'] = close.pct_change(period) * 100

        # Momentum acceleration
        mom_1 = close.pct_change(1)
        mom_3 = close.pct_change(3)
        features['momentum_accel_micro'] = mom_1 - mom_1.shift(1)

        # =============================================
        # REVERSAL PROBABILITY
        # =============================================

        # Mean reversion indicator
        sma_10 = close.rolling(10).mean()
        distance_from_mean = (close - sma_10) / sma_10
        features['distance_from_mean'] = distance_from_mean

        # Z-score of price
        rolling_mean = close.rolling(20).mean()
        rolling_std = close.rolling(20).std()
        features['price_zscore'] = (close - rolling_mean) / (rolling_std + 1e-10)

        # Extreme z-score (potential reversal)
        features['extreme_zscore'] = (features['price_zscore'].abs() > 2).astype(float)

        # =============================================
        # CLEAN UP
        # =============================================

        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().fillna(0)

        return features

    def _calculate_vpin(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate Volume-Synchronized Probability of Informed Trading.

        VPIN measures the probability of information-based trading.
        High VPIN = more informed traders = higher volatility expected.
        """
        close = df['close']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1, index=df.index)

        n = len(df)
        bucket_size = volume.sum() / self.config.vpin_buckets

        # Classify volume as buy or sell
        tick_direction = np.sign(close.diff())
        buy_volume = volume.where(tick_direction > 0, 0)
        sell_volume = volume.where(tick_direction < 0, 0)

        # Calculate VPIN for rolling window
        vpin = pd.Series(0.5, index=df.index)

        window = min(50, n // 4)
        if window > 5:
            buy_sum = buy_volume.rolling(window).sum()
            sell_sum = sell_volume.rolling(window).sum()
            total = buy_sum + sell_sum + 1e-10

            vpin = (buy_sum - sell_sum).abs() / total

        return vpin

    def get_feature_names(self) -> List[str]:
        """Get list of microstructure feature names."""
        return [
            'tick_direction', 'tick_run', 'tick_imbalance',
            'volume_delta', 'norm_volume_delta', 'order_flow_imbalance',
            'vpin',
            'spread_pips', 'spread_pct', 'spread_percentile',
            'spread_change', 'spread_widening',
            'kyle_lambda', 'amihud',
            'rv_cc', 'rv_parkinson', 'rv_garman_klass', 'vol_ratio',
            'time_since_big_move', 'direction_clustering',
            'micro_momentum_1', 'micro_momentum_2', 'micro_momentum_3',
            'micro_momentum_5', 'momentum_accel_micro',
            'distance_from_mean', 'price_zscore', 'extreme_zscore'
        ]

    def get_feature_count(self) -> int:
        """Get total number of microstructure features."""
        return len(self.get_feature_names())


def add_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to add microstructure features to a DataFrame.

    Args:
        df: DataFrame with OHLCV data

    Returns:
        DataFrame with original + microstructure features
    """
    engine = MicrostructureFeatureEngine()
    micro_features = engine.calculate_features(df)

    return pd.concat([df, micro_features], axis=1)


if __name__ == "__main__":
    # Test
    print("MicrostructureFeatureEngine Test")
    print("=" * 50)

    # Generate test data
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2024-01-01', periods=n, freq='1min')

    price = 100 + np.cumsum(np.random.normal(0, 0.1, n))
    df = pd.DataFrame({
        'open': price + np.random.normal(0, 0.05, n),
        'high': price + np.abs(np.random.normal(0, 0.1, n)),
        'low': price - np.abs(np.random.normal(0, 0.1, n)),
        'close': price,
        'volume': np.random.uniform(100, 1000, n).astype(int),
        'spread': np.random.uniform(1, 5, n)
    }, index=dates)

    engine = MicrostructureFeatureEngine()
    features = engine.calculate_features(df)

    print(f"Generated {engine.get_feature_count()} features")
    print(f"Feature names: {engine.get_feature_names()[:10]}...")
    print(f"\nSample features:")
    print(features.iloc[-1])
