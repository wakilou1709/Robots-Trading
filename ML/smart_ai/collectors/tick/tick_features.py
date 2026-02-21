"""
Tick Feature Engine

Generates microstructure features from tick-by-tick data:
- VPIN (Volume-Synchronized Probability of Informed Trading)
- Order Imbalance
- Trade Intensity
- Spread Analysis
- Kyle's Lambda
- Amihud Illiquidity
- Price Impact
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from collections import deque

logger = logging.getLogger(__name__)


class TickFeatureEngine:
    """
    Generates institutional-grade microstructure features from tick data.

    Features:
    - VPIN: Probability of informed trading
    - Order flow imbalance
    - Trade intensity and clustering
    - Bid-ask spread dynamics
    - Price impact estimation
    - Toxicity indicators
    """

    def __init__(self, vpin_buckets: int = 50, vpin_bucket_size: int = 100):
        """
        Initialize tick feature engine.

        Args:
            vpin_buckets: Number of volume buckets for VPIN
            vpin_bucket_size: Volume per bucket for VPIN calculation
        """
        self.vpin_buckets = vpin_buckets
        self.vpin_bucket_size = vpin_bucket_size

        # VPIN state
        self._vpin_history: Dict[str, deque] = {}
        self._current_bucket: Dict[str, Dict] = {}

        logger.info("TickFeatureEngine initialized")

    def calculate_vpin(self, ticks: pd.DataFrame, symbol: str) -> float:
        """
        Calculate VPIN (Volume-Synchronized Probability of Informed Trading).

        VPIN measures the probability of informed trading based on
        volume imbalance in time-bucketed data.

        Higher VPIN = Higher probability of informed traders = Higher toxicity

        Args:
            ticks: DataFrame with tick data
            symbol: Symbol name

        Returns:
            VPIN value (0-1)
        """
        if ticks.empty or 'volume' not in ticks.columns:
            return 0.5

        # Initialize history if needed
        if symbol not in self._vpin_history:
            self._vpin_history[symbol] = deque(maxlen=self.vpin_buckets)
            self._current_bucket[symbol] = {'buy_volume': 0, 'sell_volume': 0, 'total_volume': 0}

        bucket = self._current_bucket[symbol]

        # Process ticks into volume buckets
        for _, tick in ticks.iterrows():
            volume = tick.get('volume', 1)

            if tick.get('is_buy', False):
                bucket['buy_volume'] += volume
            elif tick.get('is_sell', False):
                bucket['sell_volume'] += volume

            bucket['total_volume'] += volume

            # Bucket full - calculate imbalance
            if bucket['total_volume'] >= self.vpin_bucket_size:
                total = bucket['buy_volume'] + bucket['sell_volume']
                if total > 0:
                    imbalance = abs(bucket['buy_volume'] - bucket['sell_volume']) / total
                else:
                    imbalance = 0

                self._vpin_history[symbol].append(imbalance)

                # Reset bucket
                bucket['buy_volume'] = 0
                bucket['sell_volume'] = 0
                bucket['total_volume'] = 0

        # Calculate VPIN as average imbalance
        if len(self._vpin_history[symbol]) > 0:
            return np.mean(list(self._vpin_history[symbol]))
        return 0.5

    def calculate_order_imbalance(self, ticks: pd.DataFrame,
                                   window: int = 100) -> Dict[str, float]:
        """
        Calculate order flow imbalance metrics.

        Args:
            ticks: DataFrame with tick data
            window: Rolling window size

        Returns:
            Dict with imbalance metrics
        """
        if ticks.empty:
            return {
                'order_imbalance': 0.0,
                'volume_imbalance': 0.0,
                'imbalance_ma': 0.0,
                'imbalance_std': 0.0
            }

        recent = ticks.tail(window)

        # Count-based imbalance
        buy_count = recent['is_buy'].sum() if 'is_buy' in recent.columns else 0
        sell_count = recent['is_sell'].sum() if 'is_sell' in recent.columns else 0
        total_count = buy_count + sell_count

        if total_count > 0:
            order_imbalance = (buy_count - sell_count) / total_count
        else:
            order_imbalance = 0.0

        # Volume-based imbalance
        if 'volume' in recent.columns:
            buy_volume = recent[recent.get('is_buy', False) == True]['volume'].sum()
            sell_volume = recent[recent.get('is_sell', False) == True]['volume'].sum()
            total_volume = buy_volume + sell_volume

            if total_volume > 0:
                volume_imbalance = (buy_volume - sell_volume) / total_volume
            else:
                volume_imbalance = 0.0
        else:
            volume_imbalance = order_imbalance

        # Rolling statistics
        if 'direction' in ticks.columns and len(ticks) >= window:
            rolling_imb = ticks['direction'].rolling(window).mean()
            imbalance_ma = rolling_imb.iloc[-1] if not pd.isna(rolling_imb.iloc[-1]) else 0
            imbalance_std = ticks['direction'].rolling(window).std().iloc[-1]
            imbalance_std = imbalance_std if not pd.isna(imbalance_std) else 0
        else:
            imbalance_ma = order_imbalance
            imbalance_std = 0.0

        return {
            'order_imbalance': order_imbalance,
            'volume_imbalance': volume_imbalance,
            'imbalance_ma': imbalance_ma,
            'imbalance_std': imbalance_std
        }

    def calculate_trade_intensity(self, ticks: pd.DataFrame,
                                   time_window: int = 60) -> Dict[str, float]:
        """
        Calculate trade intensity and clustering metrics.

        Args:
            ticks: DataFrame with tick data
            time_window: Time window in seconds

        Returns:
            Dict with intensity metrics
        """
        if ticks.empty or 'time' not in ticks.columns:
            return {
                'trade_intensity': 0.0,
                'trade_acceleration': 0.0,
                'inter_arrival_time': 0.0,
                'clustering_factor': 0.0
            }

        # Recent ticks
        now = ticks['time'].max()
        cutoff = now - timedelta(seconds=time_window)
        recent = ticks[ticks['time'] >= cutoff]

        # Trades per second
        if len(recent) > 1:
            time_span = (recent['time'].max() - recent['time'].min()).total_seconds()
            if time_span > 0:
                trade_intensity = len(recent) / time_span
            else:
                trade_intensity = len(recent)
        else:
            trade_intensity = 0.0

        # Inter-arrival time
        if 'time_msc' in ticks.columns and len(ticks) > 1:
            inter_arrival = ticks['time_msc'].diff().dropna()
            if len(inter_arrival) > 0:
                avg_inter_arrival = inter_arrival.mean() / 1000  # Convert to seconds
                inter_arrival_std = inter_arrival.std() / 1000
            else:
                avg_inter_arrival = 1.0
                inter_arrival_std = 0.0
        else:
            avg_inter_arrival = 1.0
            inter_arrival_std = 0.0

        # Trade acceleration (comparing recent vs earlier)
        if len(ticks) > time_window * 2:
            earlier = ticks.iloc[-time_window*2:-time_window]
            recent_count = len(recent)
            earlier_count = len(earlier)

            if earlier_count > 0:
                trade_acceleration = (recent_count - earlier_count) / earlier_count
            else:
                trade_acceleration = 0.0
        else:
            trade_acceleration = 0.0

        # Clustering factor (burstiness)
        if avg_inter_arrival > 0:
            clustering_factor = inter_arrival_std / avg_inter_arrival
        else:
            clustering_factor = 0.0

        return {
            'trade_intensity': trade_intensity,
            'trade_acceleration': trade_acceleration,
            'inter_arrival_time': avg_inter_arrival,
            'clustering_factor': clustering_factor
        }

    def calculate_spread_metrics(self, ticks: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate bid-ask spread metrics.

        Args:
            ticks: DataFrame with tick data

        Returns:
            Dict with spread metrics
        """
        if ticks.empty or 'spread' not in ticks.columns:
            return {
                'current_spread': 0.0,
                'avg_spread': 0.0,
                'spread_volatility': 0.0,
                'spread_percentile': 0.5,
                'relative_spread': 0.0,
                'spread_widening': 0
            }

        spreads = ticks['spread'].dropna()

        if len(spreads) == 0:
            return {
                'current_spread': 0.0,
                'avg_spread': 0.0,
                'spread_volatility': 0.0,
                'spread_percentile': 0.5,
                'relative_spread': 0.0,
                'spread_widening': 0
            }

        current_spread = spreads.iloc[-1]
        avg_spread = spreads.mean()
        spread_std = spreads.std()

        # Spread percentile
        spread_percentile = (spreads < current_spread).mean()

        # Relative spread (spread / mid price)
        if 'mid_price' in ticks.columns:
            mid_prices = ticks['mid_price'].dropna()
            if len(mid_prices) > 0 and mid_prices.iloc[-1] > 0:
                relative_spread = current_spread / mid_prices.iloc[-1]
            else:
                relative_spread = 0.0
        else:
            relative_spread = 0.0

        # Spread widening (is current spread above average?)
        spread_widening = 1 if current_spread > avg_spread * 1.5 else 0

        return {
            'current_spread': current_spread,
            'avg_spread': avg_spread,
            'spread_volatility': spread_std,
            'spread_percentile': spread_percentile,
            'relative_spread': relative_spread,
            'spread_widening': spread_widening
        }

    def calculate_kyle_lambda(self, ticks: pd.DataFrame,
                               window: int = 100) -> float:
        """
        Estimate Kyle's Lambda (price impact coefficient).

        Lambda measures how much prices move in response to order flow.
        Higher Lambda = Lower liquidity = Higher price impact

        Args:
            ticks: DataFrame with tick data
            window: Window for calculation

        Returns:
            Kyle's Lambda estimate
        """
        if ticks.empty or len(ticks) < window:
            return 0.0

        recent = ticks.tail(window)

        if 'mid_price' not in recent.columns or 'direction' not in recent.columns:
            return 0.0

        # Price changes
        price_changes = recent['mid_price'].diff().dropna()

        # Signed volume (direction * volume)
        if 'volume' in recent.columns:
            signed_volume = (recent['direction'] * recent['volume']).iloc[1:]
        else:
            signed_volume = recent['direction'].iloc[1:]

        # Ensure same length
        min_len = min(len(price_changes), len(signed_volume))
        if min_len < 10:
            return 0.0

        price_changes = price_changes.iloc[:min_len].values
        signed_volume = signed_volume.iloc[:min_len].values

        # Regression: price_change = lambda * signed_volume
        try:
            # Simple OLS
            vol_var = np.var(signed_volume)
            if vol_var > 0:
                kyle_lambda = np.cov(price_changes, signed_volume)[0, 1] / vol_var
            else:
                kyle_lambda = 0.0
        except Exception:
            kyle_lambda = 0.0

        return abs(kyle_lambda)

    def calculate_amihud_illiquidity(self, ticks: pd.DataFrame,
                                      window: int = 100) -> float:
        """
        Calculate Amihud Illiquidity Ratio.

        Measures price impact per unit of volume.
        Higher ratio = Less liquidity

        Args:
            ticks: DataFrame with tick data
            window: Window for calculation

        Returns:
            Amihud ratio
        """
        if ticks.empty or len(ticks) < window:
            return 0.0

        recent = ticks.tail(window)

        if 'mid_price' not in recent.columns:
            return 0.0

        # Absolute returns
        returns = recent['mid_price'].pct_change().abs().dropna()

        # Volume
        if 'volume' in recent.columns:
            volume = recent['volume'].iloc[1:]
        else:
            volume = pd.Series([1] * (len(recent) - 1))

        # Ensure same length
        min_len = min(len(returns), len(volume))
        if min_len < 5:
            return 0.0

        returns = returns.iloc[:min_len].values
        volume = volume.iloc[:min_len].values

        # Amihud = mean(|return| / volume)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = returns / (volume + 1e-10)
            amihud = np.nanmean(ratios)

        return amihud if not np.isnan(amihud) else 0.0

    def calculate_toxicity(self, ticks: pd.DataFrame, symbol: str) -> Dict[str, float]:
        """
        Calculate flow toxicity indicators.

        Combines multiple metrics to assess order flow quality.

        Args:
            ticks: DataFrame with tick data
            symbol: Symbol name

        Returns:
            Dict with toxicity metrics
        """
        if ticks.empty:
            return {
                'vpin': 0.5,
                'toxicity_score': 0.5,
                'adverse_selection_risk': 0.5
            }

        # Calculate VPIN
        vpin = self.calculate_vpin(ticks, symbol)

        # Order imbalance extremes
        imbalance = self.calculate_order_imbalance(ticks)
        imb_extreme = abs(imbalance['volume_imbalance'])

        # Spread widening
        spread = self.calculate_spread_metrics(ticks)
        spread_signal = spread['spread_percentile']

        # Combined toxicity score
        toxicity_score = (
            vpin * 0.4 +
            imb_extreme * 0.3 +
            spread_signal * 0.3
        )

        # Adverse selection risk
        kyle = self.calculate_kyle_lambda(ticks)
        amihud = self.calculate_amihud_illiquidity(ticks)

        # Normalize
        adverse_selection = min(1.0, (kyle * 1000 + amihud * 100) / 2)

        return {
            'vpin': vpin,
            'toxicity_score': toxicity_score,
            'adverse_selection_risk': adverse_selection
        }

    def generate_all_features(self, ticks: pd.DataFrame, symbol: str) -> Dict[str, float]:
        """
        Generate all microstructure features.

        Args:
            ticks: DataFrame with tick data
            symbol: Symbol name

        Returns:
            Dict with all features (~30 features)
        """
        features = {}

        # VPIN and toxicity
        toxicity = self.calculate_toxicity(ticks, symbol)
        features['tick_vpin'] = toxicity['vpin']
        features['tick_toxicity'] = toxicity['toxicity_score']
        features['tick_adverse_selection'] = toxicity['adverse_selection_risk']

        # Order imbalance
        imbalance = self.calculate_order_imbalance(ticks)
        features['tick_order_imbalance'] = imbalance['order_imbalance']
        features['tick_volume_imbalance'] = imbalance['volume_imbalance']
        features['tick_imbalance_ma'] = imbalance['imbalance_ma']
        features['tick_imbalance_std'] = imbalance['imbalance_std']

        # Trade intensity
        intensity = self.calculate_trade_intensity(ticks)
        features['tick_trade_intensity'] = min(intensity['trade_intensity'] / 10, 1.0)
        features['tick_trade_acceleration'] = intensity['trade_acceleration']
        features['tick_inter_arrival'] = min(intensity['inter_arrival_time'], 10.0) / 10
        features['tick_clustering'] = min(intensity['clustering_factor'], 5.0) / 5

        # Spread metrics
        spread = self.calculate_spread_metrics(ticks)
        features['tick_spread_current'] = spread['current_spread']
        features['tick_spread_avg'] = spread['avg_spread']
        features['tick_spread_volatility'] = spread['spread_volatility']
        features['tick_spread_percentile'] = spread['spread_percentile']
        features['tick_spread_relative'] = spread['relative_spread']
        features['tick_spread_widening'] = spread['spread_widening']

        # Kyle's Lambda and Amihud
        features['tick_kyle_lambda'] = self.calculate_kyle_lambda(ticks)
        features['tick_amihud'] = self.calculate_amihud_illiquidity(ticks)

        # Derived signals
        features['tick_bullish_flow'] = 1 if imbalance['volume_imbalance'] > 0.3 else 0
        features['tick_bearish_flow'] = 1 if imbalance['volume_imbalance'] < -0.3 else 0
        features['tick_high_toxicity'] = 1 if toxicity['toxicity_score'] > 0.7 else 0
        features['tick_low_liquidity'] = 1 if spread['spread_percentile'] > 0.8 else 0

        # Composite scores
        features['tick_flow_quality'] = 1 - toxicity['toxicity_score']
        features['tick_execution_risk'] = (
            toxicity['adverse_selection_risk'] * 0.5 +
            spread['spread_percentile'] * 0.3 +
            (1 - features['tick_flow_quality']) * 0.2
        )

        # Buy/Sell pressure
        if not ticks.empty and 'direction' in ticks.columns:
            recent = ticks.tail(100)
            buy_pressure = (recent['direction'] == 1).sum() / len(recent)
            sell_pressure = (recent['direction'] == -1).sum() / len(recent)
            features['tick_buy_pressure'] = buy_pressure
            features['tick_sell_pressure'] = sell_pressure
            features['tick_pressure_diff'] = buy_pressure - sell_pressure
        else:
            features['tick_buy_pressure'] = 0.5
            features['tick_sell_pressure'] = 0.5
            features['tick_pressure_diff'] = 0.0

        return features


if __name__ == '__main__':
    # Test with synthetic data
    logging.basicConfig(level=logging.INFO)

    # Create synthetic tick data
    np.random.seed(42)
    n_ticks = 1000

    directions = np.random.choice([-1, 0, 1], size=n_ticks, p=[0.45, 0.1, 0.45])
    prices = 1.1000 + np.cumsum(directions * 0.0001)

    ticks = pd.DataFrame({
        'time': pd.date_range('2024-01-01', periods=n_ticks, freq='100ms'),
        'time_msc': np.arange(n_ticks) * 100,
        'bid': prices - 0.00005,
        'ask': prices + 0.00005,
        'last': prices,
        'volume': np.random.randint(1, 100, n_ticks),
        'direction': directions,
        'is_buy': directions == 1,
        'is_sell': directions == -1,
        'spread': np.abs(np.random.normal(0.0001, 0.00002, n_ticks)),
        'mid_price': prices
    })

    # Test feature engine
    engine = TickFeatureEngine()

    print("\n=== VPIN ===")
    vpin = engine.calculate_vpin(ticks, 'EURUSD')
    print(f"VPIN: {vpin:.4f}")

    print("\n=== Order Imbalance ===")
    imbalance = engine.calculate_order_imbalance(ticks)
    for k, v in imbalance.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== Trade Intensity ===")
    intensity = engine.calculate_trade_intensity(ticks)
    for k, v in intensity.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== Spread Metrics ===")
    spread = engine.calculate_spread_metrics(ticks)
    for k, v in spread.items():
        print(f"  {k}: {v:.6f}")

    print("\n=== All Features ===")
    features = engine.generate_all_features(ticks, 'EURUSD')
    for k, v in sorted(features.items()):
        print(f"  {k}: {v:.4f}")
