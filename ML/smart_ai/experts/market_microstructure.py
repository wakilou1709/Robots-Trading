"""
Market Microstructure Analysis
===============================
Advanced market microstructure features used by HFT and institutional traders:
- Bid-Ask spread analysis
- Order book imbalance
- Trade flow toxicity (VPIN)
- Price impact estimation
- Liquidity metrics
- Market maker behavior detection
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MicrostructureMetrics:
    """Market microstructure metrics."""
    # Spread metrics
    spread_bps: float = 0.0  # Spread in basis points
    spread_percentile: float = 50.0  # vs historical
    spread_regime: str = "NORMAL"  # TIGHT, NORMAL, WIDE, EXTREME

    # Liquidity
    liquidity_score: float = 50.0  # 0-100
    depth_imbalance: float = 0.0  # -1 to 1 (bid vs ask)

    # Toxicity
    vpin: float = 0.0  # Volume-synchronized probability of informed trading
    toxicity_alert: bool = False

    # Price impact
    kyle_lambda: float = 0.0  # Price impact coefficient
    amihud_illiquidity: float = 0.0

    # Flow metrics
    order_flow_imbalance: float = 0.0  # -1 to 1
    aggressive_buying: float = 0.0  # 0-100
    aggressive_selling: float = 0.0  # 0-100

    # Market maker
    mm_inventory_signal: float = 0.0  # -1 to 1
    mm_positioning: str = "NEUTRAL"

    def to_dict(self) -> Dict:
        return {
            'spread_bps': self.spread_bps,
            'spread_percentile': self.spread_percentile,
            'spread_regime': self.spread_regime,
            'liquidity_score': self.liquidity_score,
            'depth_imbalance': self.depth_imbalance,
            'vpin': self.vpin,
            'toxicity_alert': self.toxicity_alert,
            'kyle_lambda': self.kyle_lambda,
            'amihud_illiquidity': self.amihud_illiquidity,
            'order_flow_imbalance': self.order_flow_imbalance,
            'aggressive_buying': self.aggressive_buying,
            'aggressive_selling': self.aggressive_selling,
            'mm_inventory_signal': self.mm_inventory_signal,
            'mm_positioning': self.mm_positioning
        }


class MarketMicrostructure:
    """
    Market microstructure analysis.

    Techniques used by:
    - High-frequency traders
    - Market makers
    - Institutional execution desks
    """

    def __init__(self,
                 vpin_buckets: int = 50,
                 lookback_bars: int = 100):

        self.vpin_buckets = vpin_buckets
        self.lookback_bars = lookback_bars

        # Historical spread data for percentile calculation
        self.spread_history = deque(maxlen=1000)

        # Spread regime thresholds (in basis points)
        self.spread_regimes = {
            'TIGHT': 5,
            'NORMAL': 15,
            'WIDE': 30,
            'EXTREME': 100
        }

        logger.info("MarketMicrostructure initialized")

    def calculate_spread_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate spread-based metrics.

        Requires 'bid' and 'ask' columns, or estimates from OHLC.
        """
        if 'bid' in df.columns and 'ask' in df.columns:
            spread = df['ask'] - df['bid']
            mid = (df['bid'] + df['ask']) / 2
        else:
            # Estimate spread from high-low range
            # Corwin-Schultz estimator
            spread = self._corwin_schultz_spread(df)
            mid = df['close']

        spread_bps = (spread / mid * 10000).iloc[-1] if len(spread) > 0 else 0

        # Update history
        self.spread_history.append(spread_bps)

        # Percentile
        if len(self.spread_history) > 10:
            percentile = sum(1 for s in self.spread_history if s <= spread_bps) / len(self.spread_history) * 100
        else:
            percentile = 50

        # Regime classification
        if spread_bps < self.spread_regimes['TIGHT']:
            regime = 'TIGHT'
        elif spread_bps < self.spread_regimes['NORMAL']:
            regime = 'NORMAL'
        elif spread_bps < self.spread_regimes['WIDE']:
            regime = 'WIDE'
        else:
            regime = 'EXTREME'

        return {
            'spread_bps': float(spread_bps),
            'spread_percentile': float(percentile),
            'spread_regime': regime
        }

    def _corwin_schultz_spread(self, df: pd.DataFrame) -> pd.Series:
        """
        Corwin-Schultz high-low spread estimator.
        Estimates effective spread from daily high-low prices.
        """
        high = df['high']
        low = df['low']

        # Beta calculation
        log_hl = np.log(high / low) ** 2
        beta = log_hl + log_hl.shift(1)

        # Gamma calculation
        high_2 = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
        low_2 = pd.concat([low, low.shift(1)], axis=1).min(axis=1)
        gamma = np.log(high_2 / low_2) ** 2

        # Alpha
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))

        # Spread estimate
        spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        spread = spread.clip(lower=0)

        return spread * df['close']

    def calculate_vpin(self, df: pd.DataFrame) -> float:
        """
        Calculate VPIN (Volume-Synchronized Probability of Informed Trading).

        High VPIN indicates toxic order flow (informed traders).
        Often precedes large price moves or flash crashes.
        """
        if 'volume' not in df.columns or len(df) < self.vpin_buckets:
            return 0.0

        # Total volume per bucket
        total_volume = df['volume'].sum()
        bucket_volume = total_volume / self.vpin_buckets

        # Classify trades as buy or sell based on price movement
        returns = df['close'].pct_change()
        buy_volume = df['volume'].where(returns > 0, 0)
        sell_volume = df['volume'].where(returns <= 0, 0)

        # Aggregate into buckets
        buy_buckets = []
        sell_buckets = []
        current_buy = 0
        current_sell = 0
        current_total = 0

        for i in range(len(df)):
            current_buy += buy_volume.iloc[i]
            current_sell += sell_volume.iloc[i]
            current_total += df['volume'].iloc[i]

            if current_total >= bucket_volume:
                buy_buckets.append(current_buy)
                sell_buckets.append(current_sell)
                current_buy = 0
                current_sell = 0
                current_total = 0

        if not buy_buckets:
            return 0.0

        # VPIN = average |Buy - Sell| / (Buy + Sell)
        buy_arr = np.array(buy_buckets)
        sell_arr = np.array(sell_buckets)
        total_arr = buy_arr + sell_arr

        vpin = np.mean(np.abs(buy_arr - sell_arr) / (total_arr + 1e-10))

        return float(vpin)

    def calculate_order_flow_imbalance(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate order flow imbalance metrics.
        """
        if len(df) < 10:
            return {'imbalance': 0, 'aggressive_buy': 50, 'aggressive_sell': 50}

        # Estimate buy/sell pressure from candle structure
        body = df['close'] - df['open']
        range_size = df['high'] - df['low']

        # Buying pressure: close near high
        buy_pressure = (df['close'] - df['low']) / (range_size + 1e-10)

        # Selling pressure: close near low
        sell_pressure = (df['high'] - df['close']) / (range_size + 1e-10)

        # Recent average
        recent_buy = buy_pressure.tail(10).mean()
        recent_sell = sell_pressure.tail(10).mean()

        # Imbalance (-1 to 1)
        imbalance = recent_buy - recent_sell

        # Aggressive metrics (0-100)
        if 'volume' in df.columns:
            vol_weighted_buy = (buy_pressure * df['volume']).tail(10).sum()
            vol_weighted_sell = (sell_pressure * df['volume']).tail(10).sum()
            total = vol_weighted_buy + vol_weighted_sell

            agg_buy = vol_weighted_buy / total * 100 if total > 0 else 50
            agg_sell = vol_weighted_sell / total * 100 if total > 0 else 50
        else:
            agg_buy = recent_buy * 100
            agg_sell = recent_sell * 100

        return {
            'imbalance': float(imbalance),
            'aggressive_buy': float(agg_buy),
            'aggressive_sell': float(agg_sell)
        }

    def calculate_amihud_illiquidity(self, df: pd.DataFrame) -> float:
        """
        Amihud illiquidity ratio.
        Higher = less liquid, higher price impact.
        """
        if 'volume' not in df.columns or len(df) < 10:
            return 0.0

        returns = df['close'].pct_change().abs()
        dollar_volume = df['close'] * df['volume']

        # Amihud = avg(|return| / dollar_volume)
        ratio = returns / (dollar_volume + 1e-10)
        amihud = ratio.tail(20).mean()

        # Scale to reasonable range
        return float(amihud * 1e6)

    def calculate_kyle_lambda(self, df: pd.DataFrame) -> float:
        """
        Kyle's Lambda - price impact coefficient.
        Measures how much prices move per unit of order flow.
        """
        if 'volume' not in df.columns or len(df) < 20:
            return 0.0

        returns = df['close'].pct_change()

        # Signed volume (positive = buying)
        signed_volume = np.sign(returns) * df['volume']

        # Rolling regression: return = lambda * signed_volume
        rolling_window = 20
        lambdas = []

        for i in range(rolling_window, len(df)):
            y = returns.iloc[i-rolling_window:i]
            x = signed_volume.iloc[i-rolling_window:i]

            if x.std() > 0:
                corr = np.corrcoef(x, y)[0, 1]
                lam = corr * y.std() / x.std()
                lambdas.append(lam)

        return float(np.mean(lambdas)) if lambdas else 0.0

    def detect_market_maker_behavior(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Detect market maker inventory positioning.

        Market makers who are long want prices to go up (to unload).
        Market makers who are short want prices to go down.
        """
        if len(df) < 50:
            return {'signal': 0, 'positioning': 'NEUTRAL'}

        # Price momentum
        returns_5 = df['close'].pct_change(5).iloc[-1]
        returns_20 = df['close'].pct_change(20).iloc[-1]

        # Volume trend
        if 'volume' in df.columns:
            vol_trend = df['volume'].tail(5).mean() / df['volume'].tail(20).mean()
        else:
            vol_trend = 1.0

        # MM inventory signal
        # If price up but volume declining = MM may be distributing (short inventory)
        # If price down but volume declining = MM may be accumulating (long inventory)

        signal = 0
        positioning = 'NEUTRAL'

        if returns_20 > 0.02 and vol_trend < 0.8:
            signal = -0.5  # MM distributing
            positioning = 'SHORT_INVENTORY'
        elif returns_20 < -0.02 and vol_trend < 0.8:
            signal = 0.5  # MM accumulating
            positioning = 'LONG_INVENTORY'
        elif returns_5 > 0.01 and vol_trend > 1.2:
            signal = 0.3  # Strong buying
            positioning = 'NEUTRAL'
        elif returns_5 < -0.01 and vol_trend > 1.2:
            signal = -0.3  # Strong selling
            positioning = 'NEUTRAL'

        return {
            'signal': float(signal),
            'positioning': positioning
        }

    def calculate_liquidity_score(self, df: pd.DataFrame) -> float:
        """
        Comprehensive liquidity score (0-100).
        """
        score = 50  # Base score

        # Spread component
        spread_metrics = self.calculate_spread_metrics(df)
        if spread_metrics['spread_regime'] == 'TIGHT':
            score += 20
        elif spread_metrics['spread_regime'] == 'NORMAL':
            score += 10
        elif spread_metrics['spread_regime'] == 'WIDE':
            score -= 15
        else:  # EXTREME
            score -= 30

        # Volume component
        if 'volume' in df.columns:
            recent_vol = df['volume'].tail(5).mean()
            avg_vol = df['volume'].tail(50).mean()
            vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1

            if vol_ratio > 1.5:
                score += 15
            elif vol_ratio > 1.0:
                score += 5
            elif vol_ratio < 0.5:
                score -= 20
            elif vol_ratio < 0.8:
                score -= 10

        # Volatility component (higher vol = lower liquidity usually)
        returns = df['close'].pct_change()
        vol = returns.std()
        avg_vol = returns.rolling(50).std().mean()

        if vol > avg_vol * 2:
            score -= 15
        elif vol > avg_vol * 1.5:
            score -= 8
        elif vol < avg_vol * 0.5:
            score += 10

        return float(max(0, min(100, score)))

    def analyze(self, df: pd.DataFrame) -> MicrostructureMetrics:
        """
        Comprehensive microstructure analysis.
        """
        metrics = MicrostructureMetrics()

        if len(df) < 20:
            return metrics

        # Spread
        spread = self.calculate_spread_metrics(df)
        metrics.spread_bps = spread['spread_bps']
        metrics.spread_percentile = spread['spread_percentile']
        metrics.spread_regime = spread['spread_regime']

        # Liquidity
        metrics.liquidity_score = self.calculate_liquidity_score(df)

        # VPIN
        metrics.vpin = self.calculate_vpin(df)
        metrics.toxicity_alert = metrics.vpin > 0.7

        # Price impact
        metrics.kyle_lambda = self.calculate_kyle_lambda(df)
        metrics.amihud_illiquidity = self.calculate_amihud_illiquidity(df)

        # Order flow
        flow = self.calculate_order_flow_imbalance(df)
        metrics.order_flow_imbalance = flow['imbalance']
        metrics.aggressive_buying = flow['aggressive_buy']
        metrics.aggressive_selling = flow['aggressive_sell']

        # Depth imbalance estimate
        metrics.depth_imbalance = flow['imbalance']

        # Market maker
        mm = self.detect_market_maker_behavior(df)
        metrics.mm_inventory_signal = mm['signal']
        metrics.mm_positioning = mm['positioning']

        return metrics

    def generate_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Generate ML features from microstructure."""
        metrics = self.analyze(df)

        features = {
            'micro_spread_bps': metrics.spread_bps,
            'micro_spread_pct': metrics.spread_percentile / 100,
            'micro_spread_tight': 1 if metrics.spread_regime == 'TIGHT' else 0,
            'micro_spread_wide': 1 if metrics.spread_regime in ['WIDE', 'EXTREME'] else 0,
            'micro_liquidity': metrics.liquidity_score / 100,
            'micro_depth_imbalance': metrics.depth_imbalance,
            'micro_vpin': metrics.vpin,
            'micro_toxicity_alert': 1 if metrics.toxicity_alert else 0,
            'micro_kyle_lambda': metrics.kyle_lambda,
            'micro_amihud': min(metrics.amihud_illiquidity, 10),  # Cap outliers
            'micro_flow_imbalance': metrics.order_flow_imbalance,
            'micro_agg_buying': metrics.aggressive_buying / 100,
            'micro_agg_selling': metrics.aggressive_selling / 100,
            'micro_mm_signal': metrics.mm_inventory_signal,
            'micro_mm_long': 1 if metrics.mm_positioning == 'LONG_INVENTORY' else 0,
            'micro_mm_short': 1 if metrics.mm_positioning == 'SHORT_INVENTORY' else 0
        }

        return features


if __name__ == '__main__':
    # Test microstructure analysis
    print("Testing Market Microstructure...")
    print("=" * 60)

    micro = MarketMicrostructure()

    # Generate sample data
    np.random.seed(42)
    n = 200
    prices = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.01))

    df = pd.DataFrame({
        'open': prices * (1 + np.random.randn(n) * 0.002),
        'high': prices * (1 + abs(np.random.randn(n) * 0.005)),
        'low': prices * (1 - abs(np.random.randn(n) * 0.005)),
        'close': prices,
        'volume': np.random.uniform(1e6, 5e6, n)
    })

    # Analyze
    metrics = micro.analyze(df)

    print(f"\n--- Microstructure Metrics ---")
    print(f"Spread: {metrics.spread_bps:.2f} bps ({metrics.spread_regime})")
    print(f"Spread Percentile: {metrics.spread_percentile:.1f}%")
    print(f"Liquidity Score: {metrics.liquidity_score:.1f}/100")
    print(f"VPIN: {metrics.vpin:.3f} {'[TOXIC!]' if metrics.toxicity_alert else ''}")
    print(f"Kyle's Lambda: {metrics.kyle_lambda:.6f}")
    print(f"Amihud Illiquidity: {metrics.amihud_illiquidity:.4f}")
    print(f"Order Flow Imbalance: {metrics.order_flow_imbalance:+.2f}")
    print(f"Aggressive Buying: {metrics.aggressive_buying:.1f}%")
    print(f"Aggressive Selling: {metrics.aggressive_selling:.1f}%")
    print(f"MM Positioning: {metrics.mm_positioning} ({metrics.mm_inventory_signal:+.2f})")

    # Features
    print(f"\n--- ML Features ---")
    features = micro.generate_features(df)
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")
