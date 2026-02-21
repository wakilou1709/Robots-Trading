"""
Multi-Timeframe Confluence Analyzer
====================================
Professional multi-timeframe analysis:
- HTF (Higher Time Frame) trend alignment
- MTF (Multiple Time Frame) confluence scoring
- Fractal structure detection
- Cross-timeframe momentum
- Entry timing optimization
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Trend(Enum):
    STRONG_UP = 2
    UP = 1
    NEUTRAL = 0
    DOWN = -1
    STRONG_DOWN = -2


@dataclass
class TimeframeAnalysis:
    """Analysis for a single timeframe."""
    timeframe: str
    trend: Trend
    trend_strength: float  # 0-100
    momentum: float  # -100 to 100
    key_level_distance: float  # Distance to nearest S/R
    overbought: bool
    oversold: bool
    structure: str  # HH-HL, LH-LL, RANGE


@dataclass
class MTFConfluence:
    """Multi-timeframe confluence result."""
    # Trend alignment
    trend_alignment: float  # -1 to 1 (negative = bearish, positive = bullish)
    alignment_strength: float  # 0-100

    # Confluence
    confluence_score: float  # 0-100
    confluence_direction: str  # BULLISH, BEARISH, MIXED

    # Individual timeframes
    htf_trend: Trend  # Higher timeframe
    mtf_trend: Trend  # Middle timeframe
    ltf_trend: Trend  # Lower timeframe

    # Entry quality
    entry_quality: float  # 0-100
    optimal_entry: bool

    # Divergences
    htf_ltf_divergence: bool
    momentum_divergence: bool

    # Structure
    structure_score: float  # 0-100

    def to_dict(self) -> Dict:
        return {
            'trend_alignment': self.trend_alignment,
            'alignment_strength': self.alignment_strength,
            'confluence_score': self.confluence_score,
            'confluence_direction': self.confluence_direction,
            'htf_trend': self.htf_trend.name,
            'mtf_trend': self.mtf_trend.name,
            'ltf_trend': self.ltf_trend.name,
            'entry_quality': self.entry_quality,
            'optimal_entry': self.optimal_entry,
            'htf_ltf_divergence': self.htf_ltf_divergence,
            'momentum_divergence': self.momentum_divergence,
            'structure_score': self.structure_score
        }


class MultiTimeframeAnalyzer:
    """
    Professional multi-timeframe analysis.

    Used by institutional traders for:
    - Trend confirmation across timeframes
    - Entry timing optimization
    - Risk assessment via HTF structure
    """

    # Timeframe relationships
    TIMEFRAME_RATIOS = {
        'M1': ['M5', 'M15', 'H1'],
        'M5': ['M15', 'H1', 'H4'],
        'M15': ['H1', 'H4', 'D1'],
        'H1': ['H4', 'D1', 'W1'],
        'H4': ['D1', 'W1', 'MN'],
        'D1': ['W1', 'MN', 'MN']
    }

    def __init__(self):
        logger.info("MultiTimeframeAnalyzer initialized")

    def analyze_single_timeframe(self, df: pd.DataFrame, tf: str) -> TimeframeAnalysis:
        """Analyze a single timeframe."""
        if len(df) < 50:
            return TimeframeAnalysis(
                timeframe=tf, trend=Trend.NEUTRAL, trend_strength=0,
                momentum=0, key_level_distance=0, overbought=False,
                oversold=False, structure='UNKNOWN'
            )

        # Trend detection
        sma_20 = df['close'].rolling(20).mean()
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean() if len(df) >= 200 else sma_50

        current_price = df['close'].iloc[-1]

        # Trend classification
        above_20 = current_price > sma_20.iloc[-1]
        above_50 = current_price > sma_50.iloc[-1]
        above_200 = current_price > sma_200.iloc[-1] if len(df) >= 200 else above_50
        sma_20_above_50 = sma_20.iloc[-1] > sma_50.iloc[-1]

        if above_20 and above_50 and above_200 and sma_20_above_50:
            trend = Trend.STRONG_UP
        elif above_20 and above_50:
            trend = Trend.UP
        elif not above_20 and not above_50 and not above_200 and not sma_20_above_50:
            trend = Trend.STRONG_DOWN
        elif not above_20 and not above_50:
            trend = Trend.DOWN
        else:
            trend = Trend.NEUTRAL

        # Trend strength (ADX-like)
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean().iloc[-1]

        trend_strength = min(100, adx) if not np.isnan(adx) else 50

        # Momentum (RSI-based)
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        rsi_value = rsi.iloc[-1]

        momentum = (rsi_value - 50) * 2  # Scale to -100 to 100
        overbought = rsi_value > 70
        oversold = rsi_value < 30

        # Structure detection (HH-HL = uptrend, LH-LL = downtrend)
        highs = df['high'].rolling(5).max()
        lows = df['low'].rolling(5).min()

        recent_highs = highs.tail(20)
        recent_lows = lows.tail(20)

        hh = recent_highs.iloc[-1] > recent_highs.iloc[0]
        hl = recent_lows.iloc[-1] > recent_lows.iloc[0]
        lh = recent_highs.iloc[-1] < recent_highs.iloc[0]
        ll = recent_lows.iloc[-1] < recent_lows.iloc[0]

        if hh and hl:
            structure = 'HH-HL'
        elif lh and ll:
            structure = 'LH-LL'
        else:
            structure = 'RANGE'

        # Key level distance (simplified)
        pivot = (df['high'].iloc[-1] + df['low'].iloc[-1] + df['close'].iloc[-1]) / 3
        key_level_distance = abs(current_price - pivot) / current_price * 100

        return TimeframeAnalysis(
            timeframe=tf,
            trend=trend,
            trend_strength=trend_strength,
            momentum=momentum,
            key_level_distance=key_level_distance,
            overbought=overbought,
            oversold=oversold,
            structure=structure
        )

    def analyze_confluence(self,
                           htf_df: pd.DataFrame,
                           mtf_df: pd.DataFrame,
                           ltf_df: pd.DataFrame,
                           htf_name: str = 'D1',
                           mtf_name: str = 'H4',
                           ltf_name: str = 'H1') -> MTFConfluence:
        """
        Analyze confluence across three timeframes.

        htf = Higher Time Frame (trend context)
        mtf = Middle Time Frame (swing structure)
        ltf = Lower Time Frame (entry timing)
        """
        htf_analysis = self.analyze_single_timeframe(htf_df, htf_name)
        mtf_analysis = self.analyze_single_timeframe(mtf_df, mtf_name)
        ltf_analysis = self.analyze_single_timeframe(ltf_df, ltf_name)

        # Trend alignment
        htf_value = htf_analysis.trend.value
        mtf_value = mtf_analysis.trend.value
        ltf_value = ltf_analysis.trend.value

        # Average trend (-2 to 2 scale, normalized to -1 to 1)
        trend_alignment = (htf_value + mtf_value + ltf_value) / 6

        # Alignment strength (how consistent are the trends)
        all_positive = htf_value > 0 and mtf_value > 0 and ltf_value > 0
        all_negative = htf_value < 0 and mtf_value < 0 and ltf_value < 0
        all_aligned = all_positive or all_negative

        if all_aligned:
            alignment_strength = 80 + min(20, (htf_analysis.trend_strength + mtf_analysis.trend_strength) / 5)
        elif (htf_value >= 0 and mtf_value >= 0) or (htf_value <= 0 and mtf_value <= 0):
            alignment_strength = 50 + min(30, htf_analysis.trend_strength / 4)
        else:
            alignment_strength = max(0, 50 - abs(htf_value - ltf_value) * 15)

        # Confluence direction
        if trend_alignment > 0.3:
            confluence_direction = 'BULLISH'
        elif trend_alignment < -0.3:
            confluence_direction = 'BEARISH'
        else:
            confluence_direction = 'MIXED'

        # Entry quality
        entry_quality = 50

        # Best entry: HTF trend clear, LTF pulling back
        if htf_analysis.trend in [Trend.STRONG_UP, Trend.UP]:
            if ltf_analysis.oversold:
                entry_quality = 90  # Pullback in uptrend
            elif ltf_analysis.trend in [Trend.UP, Trend.STRONG_UP]:
                entry_quality = 70  # Trend continuation
            else:
                entry_quality = 40

        elif htf_analysis.trend in [Trend.STRONG_DOWN, Trend.DOWN]:
            if ltf_analysis.overbought:
                entry_quality = 90  # Pullback in downtrend
            elif ltf_analysis.trend in [Trend.DOWN, Trend.STRONG_DOWN]:
                entry_quality = 70
            else:
                entry_quality = 40

        # Optimal entry conditions
        optimal_entry = (
            (alignment_strength >= 70) and
            (entry_quality >= 70) and
            not (htf_analysis.trend == Trend.NEUTRAL)
        )

        # Divergences
        htf_ltf_divergence = (
            (htf_value > 0 and ltf_value < 0) or
            (htf_value < 0 and ltf_value > 0)
        )

        momentum_divergence = (
            (htf_analysis.momentum > 30 and ltf_analysis.momentum < -30) or
            (htf_analysis.momentum < -30 and ltf_analysis.momentum > 30)
        )

        # Confluence score
        confluence_score = (
            alignment_strength * 0.4 +
            entry_quality * 0.3 +
            (100 if not htf_ltf_divergence else 30) * 0.15 +
            htf_analysis.trend_strength * 0.15
        )

        # Structure score
        structure_score = 50
        if htf_analysis.structure == 'HH-HL' and mtf_analysis.structure == 'HH-HL':
            structure_score = 90
        elif htf_analysis.structure == 'LH-LL' and mtf_analysis.structure == 'LH-LL':
            structure_score = 90
        elif htf_analysis.structure == mtf_analysis.structure:
            structure_score = 70

        return MTFConfluence(
            trend_alignment=trend_alignment,
            alignment_strength=alignment_strength,
            confluence_score=confluence_score,
            confluence_direction=confluence_direction,
            htf_trend=htf_analysis.trend,
            mtf_trend=mtf_analysis.trend,
            ltf_trend=ltf_analysis.trend,
            entry_quality=entry_quality,
            optimal_entry=optimal_entry,
            htf_ltf_divergence=htf_ltf_divergence,
            momentum_divergence=momentum_divergence,
            structure_score=structure_score
        )

    def generate_features(self,
                          htf_df: pd.DataFrame,
                          mtf_df: pd.DataFrame,
                          ltf_df: pd.DataFrame) -> Dict[str, float]:
        """Generate ML features from MTF analysis."""
        conf = self.analyze_confluence(htf_df, mtf_df, ltf_df)

        features = {
            'mtf_trend_alignment': conf.trend_alignment,
            'mtf_alignment_strength': conf.alignment_strength / 100,
            'mtf_confluence_score': conf.confluence_score / 100,
            'mtf_bullish': 1 if conf.confluence_direction == 'BULLISH' else 0,
            'mtf_bearish': 1 if conf.confluence_direction == 'BEARISH' else 0,
            'mtf_htf_strong_up': 1 if conf.htf_trend == Trend.STRONG_UP else 0,
            'mtf_htf_strong_down': 1 if conf.htf_trend == Trend.STRONG_DOWN else 0,
            'mtf_htf_trend_value': conf.htf_trend.value / 2,
            'mtf_mtf_trend_value': conf.mtf_trend.value / 2,
            'mtf_ltf_trend_value': conf.ltf_trend.value / 2,
            'mtf_entry_quality': conf.entry_quality / 100,
            'mtf_optimal_entry': 1 if conf.optimal_entry else 0,
            'mtf_divergence': 1 if conf.htf_ltf_divergence else 0,
            'mtf_momentum_div': 1 if conf.momentum_divergence else 0,
            'mtf_structure_score': conf.structure_score / 100
        }

        return features


if __name__ == '__main__':
    # Test MTF analyzer
    print("Testing Multi-Timeframe Analyzer...")
    print("=" * 60)

    mtf = MultiTimeframeAnalyzer()

    # Generate sample data for different timeframes
    np.random.seed(42)

    def generate_trending_data(n, trend_direction=1):
        drift = 0.001 * trend_direction
        returns = np.random.randn(n) * 0.01 + drift
        prices = 100 * np.exp(np.cumsum(returns))
        return pd.DataFrame({
            'open': prices * (1 + np.random.randn(n) * 0.002),
            'high': prices * (1 + abs(np.random.randn(n) * 0.005)),
            'low': prices * (1 - abs(np.random.randn(n) * 0.005)),
            'close': prices,
            'volume': np.random.uniform(1e6, 5e6, n)
        })

    # HTF: Strong uptrend
    htf_df = generate_trending_data(250, trend_direction=1)

    # MTF: Uptrend
    mtf_df = generate_trending_data(200, trend_direction=0.8)

    # LTF: Pullback (slight downtrend)
    ltf_df = generate_trending_data(100, trend_direction=-0.3)

    # Analyze
    conf = mtf.analyze_confluence(htf_df, mtf_df, ltf_df)

    print(f"\n--- MTF Confluence ---")
    print(f"HTF Trend: {conf.htf_trend.name}")
    print(f"MTF Trend: {conf.mtf_trend.name}")
    print(f"LTF Trend: {conf.ltf_trend.name}")
    print(f"\nTrend Alignment: {conf.trend_alignment:+.2f}")
    print(f"Alignment Strength: {conf.alignment_strength:.1f}%")
    print(f"Confluence Direction: {conf.confluence_direction}")
    print(f"Confluence Score: {conf.confluence_score:.1f}/100")
    print(f"\nEntry Quality: {conf.entry_quality:.1f}/100")
    print(f"Optimal Entry: {'YES' if conf.optimal_entry else 'NO'}")
    print(f"HTF-LTF Divergence: {'YES' if conf.htf_ltf_divergence else 'NO'}")
    print(f"Momentum Divergence: {'YES' if conf.momentum_divergence else 'NO'}")
    print(f"Structure Score: {conf.structure_score:.1f}/100")

    # Features
    print(f"\n--- ML Features ---")
    features = mtf.generate_features(htf_df, mtf_df, ltf_df)
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")
