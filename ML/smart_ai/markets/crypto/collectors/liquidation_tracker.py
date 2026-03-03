"""
Crypto Liquidation Tracker
===========================
Tracks and predicts liquidation cascades in crypto markets.

Liquidation cascades occur when:
1. Price moves against leveraged positions
2. Forced liquidations trigger more selling/buying
3. Creates waterfall effect pushing price further

Key metrics:
- Open Interest changes
- Funding rates
- Liquidation levels (estimated)
- Cascade risk score
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime
import requests
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LiquidationMetrics:
    """Liquidation risk metrics."""
    timestamp: datetime

    # Open Interest
    open_interest_usd: float = 0.0
    oi_change_24h: float = 0.0  # Percentage
    oi_weighted_price: float = 0.0

    # Funding
    funding_rate: float = 0.0
    funding_rate_annualized: float = 0.0
    funding_sentiment: str = "NEUTRAL"  # EXTREME_LONG, LONG, NEUTRAL, SHORT, EXTREME_SHORT

    # Liquidation estimates
    longs_liquidation_price: float = 0.0  # Estimated mass liquidation level
    shorts_liquidation_price: float = 0.0
    distance_to_long_liq: float = 0.0  # Percentage
    distance_to_short_liq: float = 0.0

    # Risk scores
    long_liquidation_risk: float = 0.0  # 0-100
    short_liquidation_risk: float = 0.0
    cascade_risk: float = 0.0  # 0-100

    # Recent liquidations
    longs_liquidated_24h: float = 0.0
    shorts_liquidated_24h: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp.isoformat(),
            'open_interest_usd': self.open_interest_usd,
            'oi_change_24h': self.oi_change_24h,
            'funding_rate': self.funding_rate,
            'funding_sentiment': self.funding_sentiment,
            'distance_to_long_liq': self.distance_to_long_liq,
            'distance_to_short_liq': self.distance_to_short_liq,
            'long_liquidation_risk': self.long_liquidation_risk,
            'short_liquidation_risk': self.short_liquidation_risk,
            'cascade_risk': self.cascade_risk
        }


class LiquidationTracker:
    """
    Tracks and estimates liquidation risks in crypto markets.

    Uses:
    - Funding rate data
    - Open interest
    - Price levels
    - Historical liquidation patterns
    """

    # Average leverage estimates by market condition
    AVG_LEVERAGE = {
        'conservative': 5,
        'normal': 10,
        'aggressive': 20,
        'degen': 50
    }

    def __init__(self):
        # CoinGlass/Coinalyze style API (public endpoints)
        self.coinglass_api = "https://open-api.coinglass.com/public/v2"

        logger.info("LiquidationTracker initialized")

    def estimate_liquidation_levels(self,
                                    current_price: float,
                                    funding_rate: float,
                                    avg_leverage: float = 10) -> Dict[str, float]:
        """
        Estimate mass liquidation levels based on average leverage.

        For longs: Liquidation when price drops enough to wipe margin
        For shorts: Liquidation when price rises enough to wipe margin
        """
        # Maintenance margin ~ 0.5% for most exchanges
        maintenance_margin = 0.005

        # Liquidation distance = 1 / leverage - maintenance_margin
        liq_distance = 1 / avg_leverage - maintenance_margin

        # Adjust leverage estimate based on funding rate
        # High positive funding = more longs = higher leverage on long side
        if funding_rate > 0.001:  # >0.1% funding = extremely bullish positioning
            long_leverage = avg_leverage * 1.5
            short_leverage = avg_leverage * 0.7
        elif funding_rate < -0.001:
            long_leverage = avg_leverage * 0.7
            short_leverage = avg_leverage * 1.5
        else:
            long_leverage = avg_leverage
            short_leverage = avg_leverage

        long_liq_distance = 1 / long_leverage - maintenance_margin
        short_liq_distance = 1 / short_leverage - maintenance_margin

        # Calculate liquidation prices
        long_liq_price = current_price * (1 - long_liq_distance)
        short_liq_price = current_price * (1 + short_liq_distance)

        return {
            'long_liq_price': long_liq_price,
            'short_liq_price': short_liq_price,
            'long_liq_distance': long_liq_distance * 100,  # Percentage
            'short_liq_distance': short_liq_distance * 100,
            'estimated_long_leverage': long_leverage,
            'estimated_short_leverage': short_leverage
        }

    def estimate_cascade_risk(self,
                              current_price: float,
                              volatility: float,
                              funding_rate: float,
                              oi_change: float) -> Dict[str, float]:
        """
        Estimate risk of liquidation cascade.

        Higher risk when:
        - High leverage positioning (extreme funding)
        - High volatility
        - Increasing OI (new positions)
        - Price near liquidation clusters
        """
        risk_score = 50  # Base risk

        # Funding rate impact
        # Extreme funding = crowded trade = cascade risk
        abs_funding = abs(funding_rate)
        if abs_funding > 0.001:  # >0.1%
            risk_score += 20
        elif abs_funding > 0.0005:  # >0.05%
            risk_score += 10

        # Direction of risk
        if funding_rate > 0.0005:
            long_risk_bias = 1.3
            short_risk_bias = 0.7
        elif funding_rate < -0.0005:
            long_risk_bias = 0.7
            short_risk_bias = 1.3
        else:
            long_risk_bias = 1.0
            short_risk_bias = 1.0

        # Volatility impact
        if volatility > 0.05:  # >5% daily vol
            risk_score += 15
        elif volatility > 0.03:
            risk_score += 8

        # OI change impact
        if oi_change > 10:  # >10% OI increase = new leverage entering
            risk_score += 12
        elif oi_change > 5:
            risk_score += 6

        # Calculate directional risks
        long_risk = min(100, risk_score * long_risk_bias)
        short_risk = min(100, risk_score * short_risk_bias)

        return {
            'cascade_risk': min(100, risk_score),
            'long_liquidation_risk': long_risk,
            'short_liquidation_risk': short_risk
        }

    def classify_funding_sentiment(self, funding_rate: float) -> str:
        """Classify market sentiment from funding rate."""
        if funding_rate > 0.001:
            return 'EXTREME_LONG'
        elif funding_rate > 0.0003:
            return 'LONG'
        elif funding_rate < -0.001:
            return 'EXTREME_SHORT'
        elif funding_rate < -0.0003:
            return 'SHORT'
        else:
            return 'NEUTRAL'

    def calculate_metrics(self,
                          current_price: float,
                          funding_rate: float = 0.0,
                          open_interest: float = 0.0,
                          oi_change_24h: float = 0.0,
                          volatility: float = 0.02) -> LiquidationMetrics:
        """
        Calculate comprehensive liquidation metrics.

        WARNING: If funding_rate and open_interest are left at defaults (0.0),
        the metrics will be ESTIMATES, not based on real exchange data.
        For accurate results, pass real funding rates from Binance/Bybit API.
        """
        if funding_rate == 0.0 and open_interest == 0.0:
            logger.warning(
                "LiquidationTracker: Using default funding_rate=0 and OI=0. "
                "Pass real exchange data for accurate liquidation estimates. "
                "Returning neutral metrics (risk=0)."
            )
            return LiquidationMetrics(timestamp=datetime.now())

        metrics = LiquidationMetrics(timestamp=datetime.now())

        metrics.funding_rate = funding_rate
        metrics.funding_rate_annualized = funding_rate * 3 * 365  # 3 fundings per day
        metrics.funding_sentiment = self.classify_funding_sentiment(funding_rate)

        metrics.open_interest_usd = open_interest
        metrics.oi_change_24h = oi_change_24h

        # Estimate liquidation levels
        liq_levels = self.estimate_liquidation_levels(
            current_price, funding_rate,
            avg_leverage=self.AVG_LEVERAGE['normal']
        )
        metrics.longs_liquidation_price = liq_levels['long_liq_price']
        metrics.shorts_liquidation_price = liq_levels['short_liq_price']
        metrics.distance_to_long_liq = liq_levels['long_liq_distance']
        metrics.distance_to_short_liq = liq_levels['short_liq_distance']

        # Cascade risk
        cascade = self.estimate_cascade_risk(
            current_price, volatility, funding_rate, oi_change_24h
        )
        metrics.cascade_risk = cascade['cascade_risk']
        metrics.long_liquidation_risk = cascade['long_liquidation_risk']
        metrics.short_liquidation_risk = cascade['short_liquidation_risk']

        return metrics

    def detect_liquidation_hunt(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Detect potential liquidation hunt patterns.

        Liquidation hunts are rapid price moves designed to trigger stops
        before reversing.
        """
        if len(df) < 20:
            return {'detected': False, 'type': None, 'confidence': 0}

        # Look for wicks that exceed body significantly
        body = abs(df['close'] - df['open'])
        upper_wick = df['high'] - df[['close', 'open']].max(axis=1)
        lower_wick = df[['close', 'open']].min(axis=1) - df['low']

        # Recent candles
        recent = df.tail(5)
        recent_body = body.tail(5)
        recent_upper = upper_wick.tail(5)
        recent_lower = lower_wick.tail(5)

        # Detect long wick candles (potential hunts)
        avg_body = body.tail(20).mean()

        # Upper wick hunt (liquidated shorts, then reversed)
        upper_hunt = (recent_upper > recent_body * 2) & (recent_upper > avg_body * 1.5)

        # Lower wick hunt (liquidated longs, then reversed)
        lower_hunt = (recent_lower > recent_body * 2) & (recent_lower > avg_body * 1.5)

        if upper_hunt.any():
            return {
                'detected': True,
                'type': 'SHORT_LIQUIDATION_HUNT',
                'confidence': min(100, (recent_upper.max() / avg_body) * 30),
                'implication': 'BULLISH'  # Shorts were hunted, price may continue up
            }
        elif lower_hunt.any():
            return {
                'detected': True,
                'type': 'LONG_LIQUIDATION_HUNT',
                'confidence': min(100, (recent_lower.max() / avg_body) * 30),
                'implication': 'BEARISH'  # Longs were hunted, price may continue down
            }

        return {'detected': False, 'type': None, 'confidence': 0, 'implication': 'NEUTRAL'}

    def generate_features(self,
                          df: pd.DataFrame,
                          funding_rate: float = 0.0,
                          open_interest: float = 0.0,
                          oi_change: float = 0.0) -> Dict[str, float]:
        """Generate ML features from liquidation analysis."""
        current_price = df['close'].iloc[-1]
        volatility = df['close'].pct_change().std()

        metrics = self.calculate_metrics(
            current_price, funding_rate, open_interest, oi_change, volatility
        )

        hunt = self.detect_liquidation_hunt(df)

        features = {
            'liq_funding_rate': metrics.funding_rate * 100,  # Scale up
            'liq_funding_annualized': metrics.funding_rate_annualized,
            'liq_extreme_long': 1 if metrics.funding_sentiment == 'EXTREME_LONG' else 0,
            'liq_extreme_short': 1 if metrics.funding_sentiment == 'EXTREME_SHORT' else 0,
            'liq_oi_change': metrics.oi_change_24h / 100,
            'liq_distance_long': metrics.distance_to_long_liq / 100,
            'liq_distance_short': metrics.distance_to_short_liq / 100,
            'liq_long_risk': metrics.long_liquidation_risk / 100,
            'liq_short_risk': metrics.short_liquidation_risk / 100,
            'liq_cascade_risk': metrics.cascade_risk / 100,
            'liq_hunt_detected': 1 if hunt['detected'] else 0,
            'liq_hunt_bullish': 1 if hunt.get('implication') == 'BULLISH' else 0,
            'liq_hunt_bearish': 1 if hunt.get('implication') == 'BEARISH' else 0,
            'liq_hunt_confidence': hunt.get('confidence', 0) / 100
        }

        return features


if __name__ == '__main__':
    # Test liquidation tracker
    print("Testing Liquidation Tracker...")
    print("=" * 60)

    tracker = LiquidationTracker()

    # Simulate BTC scenario
    current_price = 65000
    funding_rate = 0.0008  # 0.08% = quite bullish

    metrics = tracker.calculate_metrics(
        current_price=current_price,
        funding_rate=funding_rate,
        open_interest=25e9,  # $25B OI
        oi_change_24h=8.5,   # 8.5% increase
        volatility=0.035     # 3.5% daily vol
    )

    print(f"\n--- BTC Liquidation Analysis ---")
    print(f"Current Price: ${current_price:,.0f}")
    print(f"\nFunding Rate: {metrics.funding_rate*100:.4f}%")
    print(f"Funding Annualized: {metrics.funding_rate_annualized*100:.1f}%")
    print(f"Funding Sentiment: {metrics.funding_sentiment}")
    print(f"\nEstimated Long Liquidation: ${metrics.longs_liquidation_price:,.0f} ({metrics.distance_to_long_liq:.1f}% away)")
    print(f"Estimated Short Liquidation: ${metrics.shorts_liquidation_price:,.0f} ({metrics.distance_to_short_liq:.1f}% away)")
    print(f"\nLong Liquidation Risk: {metrics.long_liquidation_risk:.1f}/100")
    print(f"Short Liquidation Risk: {metrics.short_liquidation_risk:.1f}/100")
    print(f"Cascade Risk: {metrics.cascade_risk:.1f}/100")

    # Test liquidation hunt detection
    np.random.seed(42)
    prices = 65000 + np.cumsum(np.random.randn(50) * 200)
    df = pd.DataFrame({
        'open': prices,
        'high': prices + abs(np.random.randn(50) * 300),
        'low': prices - abs(np.random.randn(50) * 300),
        'close': prices + np.random.randn(50) * 100,
        'volume': np.random.uniform(1e9, 3e9, 50)
    })

    # Add a liquidation hunt candle
    df.loc[48, 'low'] = df.loc[48, 'close'] - 1500  # Long lower wick

    hunt = tracker.detect_liquidation_hunt(df)
    print(f"\n--- Liquidation Hunt Detection ---")
    print(f"Hunt Detected: {hunt['detected']}")
    if hunt['detected']:
        print(f"Type: {hunt['type']}")
        print(f"Confidence: {hunt['confidence']:.1f}%")
        print(f"Implication: {hunt['implication']}")

    # Features
    print(f"\n--- ML Features ---")
    features = tracker.generate_features(df, funding_rate, 25e9, 8.5)
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")
