"""
Smart Money Concepts (SMC) - Institutional Trading Techniques
=============================================================
Implements the key concepts used by institutional traders:
- Order Blocks (OB): Zones where institutions placed large orders
- Fair Value Gaps (FVG): Price imbalances that tend to get filled
- Liquidity Sweeps: Stop hunts by smart money
- Break of Structure (BOS): Trend continuation signals
- Change of Character (CHoCH): Trend reversal signals
- Premium/Discount Zones: Fibonacci-based value areas
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class StructureType(Enum):
    """Market structure types."""
    BULLISH = 1
    BEARISH = -1
    NEUTRAL = 0


class ZoneType(Enum):
    """SMC zone types."""
    BULLISH_OB = "bullish_order_block"
    BEARISH_OB = "bearish_order_block"
    BULLISH_FVG = "bullish_fvg"
    BEARISH_FVG = "bearish_fvg"
    DEMAND_ZONE = "demand_zone"
    SUPPLY_ZONE = "supply_zone"


@dataclass
class SMCZone:
    """Represents an SMC zone (Order Block, FVG, etc.)."""
    zone_type: ZoneType
    high: float
    low: float
    created_time: int  # Bar index when created
    strength: float  # 0-1, based on move after zone
    tested: bool = False
    broken: bool = False
    test_count: int = 0


@dataclass
class StructurePoint:
    """Represents a swing high/low point."""
    price: float
    index: int
    is_high: bool
    broken: bool = False


@dataclass
class SMCAnalysis:
    """Complete SMC analysis result."""
    # Structure
    current_structure: StructureType
    structure_confidence: float
    last_bos: Optional[str]  # "bullish" or "bearish"
    last_choch: Optional[str]

    # Zones
    active_order_blocks: List[SMCZone]
    active_fvgs: List[SMCZone]
    nearest_ob_distance: float  # ATR-normalized
    nearest_fvg_distance: float

    # Liquidity
    liquidity_above: float  # Distance to liquidity pool above
    liquidity_below: float  # Distance to liquidity pool below
    recent_sweep: bool
    sweep_direction: Optional[str]

    # Premium/Discount
    in_premium: bool  # Price above 50% of range
    in_discount: bool  # Price below 50% of range
    pd_level: float  # 0-1, where 0.5 is equilibrium

    # Signals
    ob_confluence: bool  # Price at order block
    fvg_confluence: bool  # Price at FVG
    structure_aligned: bool  # Structure supports direction


class SmartMoneyConcepts:
    """
    Smart Money Concepts analyzer.
    Detects institutional trading patterns and key levels.
    """

    def __init__(self, swing_lookback: int = 10,
                 zone_max_age: int = 100,
                 min_impulse_atr: float = 1.5):
        """
        Initialize SMC analyzer.

        Args:
            swing_lookback: Bars to look back for swing detection
            zone_max_age: Maximum age of zones in bars
            min_impulse_atr: Minimum impulse size in ATR for valid OB
        """
        self.swing_lookback = swing_lookback
        self.zone_max_age = zone_max_age
        self.min_impulse_atr = min_impulse_atr

        # Storage
        self._zones: Dict[str, List[SMCZone]] = {}
        self._structure_points: Dict[str, List[StructurePoint]] = {}
        self._last_analysis: Dict[str, SMCAnalysis] = {}

        logger.info("SmartMoneyConcepts initialized")

    def analyze(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> SMCAnalysis:
        """
        Perform complete SMC analysis.

        Args:
            df: OHLCV DataFrame
            symbol: Trading symbol

        Returns:
            SMCAnalysis with all SMC components
        """
        if len(df) < self.swing_lookback * 2:
            return self._empty_analysis()

        # Calculate ATR for normalization
        atr = self._calculate_atr(df)
        current_price = df['close'].iloc[-1]

        # 1. Detect swing points and structure
        swing_highs, swing_lows = self._detect_swings(df)
        structure, confidence, last_bos, last_choch = self._analyze_structure(
            swing_highs, swing_lows, df
        )

        # 2. Detect Order Blocks
        order_blocks = self._detect_order_blocks(df, swing_highs, swing_lows, atr)
        self._update_zones(symbol, 'ob', order_blocks, df)

        # 3. Detect Fair Value Gaps
        fvgs = self._detect_fvg(df)
        self._update_zones(symbol, 'fvg', fvgs, df)

        # 4. Detect liquidity pools
        liq_above, liq_below = self._detect_liquidity(df, swing_highs, swing_lows, atr)

        # 5. Check for recent liquidity sweep
        recent_sweep, sweep_dir = self._detect_sweep(df, swing_highs, swing_lows)

        # 6. Calculate Premium/Discount
        pd_level = self._calculate_premium_discount(df)

        # 7. Get active zones near price
        active_obs = self._get_active_zones(symbol, 'ob', current_price, atr)
        active_fvgs = self._get_active_zones(symbol, 'fvg', current_price, atr)

        # 8. Calculate distances
        nearest_ob = self._nearest_zone_distance(active_obs, current_price, atr)
        nearest_fvg = self._nearest_zone_distance(active_fvgs, current_price, atr)

        # 9. Check confluences
        ob_conf = self._check_zone_confluence(active_obs, current_price, atr)
        fvg_conf = self._check_zone_confluence(active_fvgs, current_price, atr)

        # Build analysis
        analysis = SMCAnalysis(
            current_structure=structure,
            structure_confidence=confidence,
            last_bos=last_bos,
            last_choch=last_choch,
            active_order_blocks=active_obs,
            active_fvgs=active_fvgs,
            nearest_ob_distance=nearest_ob,
            nearest_fvg_distance=nearest_fvg,
            liquidity_above=liq_above,
            liquidity_below=liq_below,
            recent_sweep=recent_sweep,
            sweep_direction=sweep_dir,
            in_premium=pd_level > 0.5,
            in_discount=pd_level < 0.5,
            pd_level=pd_level,
            ob_confluence=ob_conf,
            fvg_confluence=fvg_conf,
            structure_aligned=(structure != StructureType.NEUTRAL)
        )

        self._last_analysis[symbol] = analysis
        return analysis

    def get_features(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> Dict[str, float]:
        """
        Get SMC features for ML model.

        Returns:
            Dict with SMC features
        """
        analysis = self.analyze(df, symbol)

        return {
            # Structure features
            'smc_structure': float(analysis.current_structure.value),
            'smc_structure_confidence': analysis.structure_confidence,
            'smc_has_bos': 1.0 if analysis.last_bos else 0.0,
            'smc_bos_bullish': 1.0 if analysis.last_bos == 'bullish' else 0.0,
            'smc_has_choch': 1.0 if analysis.last_choch else 0.0,
            'smc_choch_bullish': 1.0 if analysis.last_choch == 'bullish' else 0.0,

            # Order Block features
            'smc_ob_count': float(len(analysis.active_order_blocks)),
            'smc_bullish_ob_count': sum(1 for z in analysis.active_order_blocks
                                        if z.zone_type == ZoneType.BULLISH_OB),
            'smc_bearish_ob_count': sum(1 for z in analysis.active_order_blocks
                                        if z.zone_type == ZoneType.BEARISH_OB),
            'smc_nearest_ob_dist': analysis.nearest_ob_distance,
            'smc_at_ob': 1.0 if analysis.ob_confluence else 0.0,

            # FVG features
            'smc_fvg_count': float(len(analysis.active_fvgs)),
            'smc_bullish_fvg_count': sum(1 for z in analysis.active_fvgs
                                         if z.zone_type == ZoneType.BULLISH_FVG),
            'smc_bearish_fvg_count': sum(1 for z in analysis.active_fvgs
                                         if z.zone_type == ZoneType.BEARISH_FVG),
            'smc_nearest_fvg_dist': analysis.nearest_fvg_distance,
            'smc_at_fvg': 1.0 if analysis.fvg_confluence else 0.0,

            # Liquidity features
            'smc_liq_above': analysis.liquidity_above,
            'smc_liq_below': analysis.liquidity_below,
            'smc_liq_imbalance': analysis.liquidity_above - analysis.liquidity_below,
            'smc_recent_sweep': 1.0 if analysis.recent_sweep else 0.0,
            'smc_sweep_bullish': 1.0 if analysis.sweep_direction == 'bullish' else 0.0,

            # Premium/Discount features
            'smc_pd_level': analysis.pd_level,
            'smc_in_premium': 1.0 if analysis.in_premium else 0.0,
            'smc_in_discount': 1.0 if analysis.in_discount else 0.0,

            # Confluence features
            'smc_structure_aligned': 1.0 if analysis.structure_aligned else 0.0,
            'smc_total_confluence': (
                (1.0 if analysis.ob_confluence else 0.0) +
                (1.0 if analysis.fvg_confluence else 0.0) +
                (1.0 if analysis.structure_aligned else 0.0) +
                (1.0 if analysis.recent_sweep else 0.0)
            ) / 4.0
        }

    def _detect_swings(self, df: pd.DataFrame) -> Tuple[List[StructurePoint], List[StructurePoint]]:
        """Detect swing highs and lows."""
        highs = df['high'].values
        lows = df['low'].values
        n = len(df)
        lb = self.swing_lookback

        swing_highs = []
        swing_lows = []

        for i in range(lb, n - lb):
            # Swing high: highest in lookback window
            if highs[i] == max(highs[i-lb:i+lb+1]):
                swing_highs.append(StructurePoint(
                    price=highs[i],
                    index=i,
                    is_high=True
                ))

            # Swing low: lowest in lookback window
            if lows[i] == min(lows[i-lb:i+lb+1]):
                swing_lows.append(StructurePoint(
                    price=lows[i],
                    index=i,
                    is_high=False
                ))

        return swing_highs, swing_lows

    def _analyze_structure(self, swing_highs: List[StructurePoint],
                          swing_lows: List[StructurePoint],
                          df: pd.DataFrame) -> Tuple[StructureType, float, Optional[str], Optional[str]]:
        """Analyze market structure for BOS and CHoCH."""
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return StructureType.NEUTRAL, 0.0, None, None

        # Get recent swings
        recent_highs = sorted(swing_highs, key=lambda x: x.index)[-4:]
        recent_lows = sorted(swing_lows, key=lambda x: x.index)[-4:]

        current_price = df['close'].iloc[-1]

        # Check for higher highs and higher lows (bullish structure)
        hh = len(recent_highs) >= 2 and recent_highs[-1].price > recent_highs[-2].price
        hl = len(recent_lows) >= 2 and recent_lows[-1].price > recent_lows[-2].price

        # Check for lower highs and lower lows (bearish structure)
        lh = len(recent_highs) >= 2 and recent_highs[-1].price < recent_highs[-2].price
        ll = len(recent_lows) >= 2 and recent_lows[-1].price < recent_lows[-2].price

        # Determine structure
        last_bos = None
        last_choch = None

        if hh and hl:
            structure = StructureType.BULLISH
            confidence = 0.8
            # Check if price broke above last high (BOS)
            if current_price > recent_highs[-1].price:
                last_bos = 'bullish'
        elif lh and ll:
            structure = StructureType.BEARISH
            confidence = 0.8
            # Check if price broke below last low (BOS)
            if current_price < recent_lows[-1].price:
                last_bos = 'bearish'
        elif hh and ll:
            # CHoCH - Change of Character
            structure = StructureType.BULLISH
            confidence = 0.6
            last_choch = 'bullish'
        elif lh and hl:
            structure = StructureType.BEARISH
            confidence = 0.6
            last_choch = 'bearish'
        else:
            structure = StructureType.NEUTRAL
            confidence = 0.3

        return structure, confidence, last_bos, last_choch

    def _detect_order_blocks(self, df: pd.DataFrame,
                            swing_highs: List[StructurePoint],
                            swing_lows: List[StructurePoint],
                            atr: float) -> List[SMCZone]:
        """Detect order blocks at swing points."""
        order_blocks = []
        n = len(df)

        # Bullish Order Blocks: Last bearish candle before impulsive move up
        for swing_low in swing_lows[-10:]:  # Recent swing lows
            idx = swing_low.index
            if idx < 1 or idx >= n - 3:
                continue

            # Find the last bearish candle before the swing low
            for i in range(idx, max(0, idx - 5), -1):
                if df['close'].iloc[i] < df['open'].iloc[i]:  # Bearish candle
                    # Check for impulsive move after
                    move_after = df['high'].iloc[idx:min(idx+5, n)].max() - swing_low.price
                    if move_after > atr * self.min_impulse_atr:
                        ob = SMCZone(
                            zone_type=ZoneType.BULLISH_OB,
                            high=df['high'].iloc[i],
                            low=df['low'].iloc[i],
                            created_time=i,
                            strength=min(1.0, move_after / (atr * 3))
                        )
                        order_blocks.append(ob)
                    break

        # Bearish Order Blocks: Last bullish candle before impulsive move down
        for swing_high in swing_highs[-10:]:
            idx = swing_high.index
            if idx < 1 or idx >= n - 3:
                continue

            for i in range(idx, max(0, idx - 5), -1):
                if df['close'].iloc[i] > df['open'].iloc[i]:  # Bullish candle
                    move_after = swing_high.price - df['low'].iloc[idx:min(idx+5, n)].min()
                    if move_after > atr * self.min_impulse_atr:
                        ob = SMCZone(
                            zone_type=ZoneType.BEARISH_OB,
                            high=df['high'].iloc[i],
                            low=df['low'].iloc[i],
                            created_time=i,
                            strength=min(1.0, move_after / (atr * 3))
                        )
                        order_blocks.append(ob)
                    break

        return order_blocks

    def _detect_fvg(self, df: pd.DataFrame) -> List[SMCZone]:
        """Detect Fair Value Gaps (imbalances)."""
        fvgs = []
        n = len(df)

        for i in range(2, n):
            # Bullish FVG: Gap between candle 1 high and candle 3 low
            if df['low'].iloc[i] > df['high'].iloc[i-2]:
                gap_size = df['low'].iloc[i] - df['high'].iloc[i-2]
                fvgs.append(SMCZone(
                    zone_type=ZoneType.BULLISH_FVG,
                    high=df['low'].iloc[i],
                    low=df['high'].iloc[i-2],
                    created_time=i-1,
                    strength=min(1.0, gap_size / df['close'].iloc[i] * 100)
                ))

            # Bearish FVG: Gap between candle 1 low and candle 3 high
            if df['high'].iloc[i] < df['low'].iloc[i-2]:
                gap_size = df['low'].iloc[i-2] - df['high'].iloc[i]
                fvgs.append(SMCZone(
                    zone_type=ZoneType.BEARISH_FVG,
                    high=df['low'].iloc[i-2],
                    low=df['high'].iloc[i],
                    created_time=i-1,
                    strength=min(1.0, gap_size / df['close'].iloc[i] * 100)
                ))

        return fvgs

    def _detect_liquidity(self, df: pd.DataFrame,
                         swing_highs: List[StructurePoint],
                         swing_lows: List[StructurePoint],
                         atr: float) -> Tuple[float, float]:
        """Detect liquidity pools (clusters of stops)."""
        current_price = df['close'].iloc[-1]

        # Liquidity above: Recent swing highs (stops above)
        liq_above = float('inf')
        for sh in swing_highs[-5:]:
            if sh.price > current_price:
                dist = (sh.price - current_price) / atr
                liq_above = min(liq_above, dist)

        if liq_above == float('inf'):
            liq_above = 10.0  # Default far away

        # Liquidity below: Recent swing lows (stops below)
        liq_below = float('inf')
        for sl in swing_lows[-5:]:
            if sl.price < current_price:
                dist = (current_price - sl.price) / atr
                liq_below = min(liq_below, dist)

        if liq_below == float('inf'):
            liq_below = 10.0

        return liq_above, liq_below

    def _detect_sweep(self, df: pd.DataFrame,
                     swing_highs: List[StructurePoint],
                     swing_lows: List[StructurePoint]) -> Tuple[bool, Optional[str]]:
        """Detect recent liquidity sweep."""
        if len(df) < 5:
            return False, None

        recent_high = df['high'].iloc[-5:].max()
        recent_low = df['low'].iloc[-5:].min()
        current_close = df['close'].iloc[-1]

        # Bullish sweep: Price went below swing low then closed above
        for sl in swing_lows[-3:]:
            if recent_low < sl.price and current_close > sl.price:
                return True, 'bullish'

        # Bearish sweep: Price went above swing high then closed below
        for sh in swing_highs[-3:]:
            if recent_high > sh.price and current_close < sh.price:
                return True, 'bearish'

        return False, None

    def _calculate_premium_discount(self, df: pd.DataFrame, lookback: int = 50) -> float:
        """Calculate premium/discount level (0=discount, 0.5=equilibrium, 1=premium)."""
        if len(df) < lookback:
            lookback = len(df)

        recent_high = df['high'].iloc[-lookback:].max()
        recent_low = df['low'].iloc[-lookback:].min()
        current_price = df['close'].iloc[-1]

        if recent_high == recent_low:
            return 0.5

        return (current_price - recent_low) / (recent_high - recent_low)

    def _update_zones(self, symbol: str, zone_type: str,
                     new_zones: List[SMCZone], df: pd.DataFrame):
        """Update zone storage, removing old/broken zones."""
        key = f"{symbol}_{zone_type}"

        if key not in self._zones:
            self._zones[key] = []

        current_price = df['close'].iloc[-1]
        current_bar = len(df) - 1

        # Update existing zones
        updated_zones = []
        for zone in self._zones[key]:
            # Check if zone is too old
            if current_bar - zone.created_time > self.zone_max_age:
                continue

            # Check if zone was broken
            if zone.zone_type in [ZoneType.BULLISH_OB, ZoneType.BULLISH_FVG]:
                if current_price < zone.low:
                    zone.broken = True
            else:
                if current_price > zone.high:
                    zone.broken = True

            if not zone.broken:
                # Check if zone was tested
                if zone.low <= current_price <= zone.high:
                    zone.tested = True
                    zone.test_count += 1

                updated_zones.append(zone)

        # Add new zones
        updated_zones.extend(new_zones)

        self._zones[key] = updated_zones

    def _get_active_zones(self, symbol: str, zone_type: str,
                         current_price: float, atr: float) -> List[SMCZone]:
        """Get active zones near current price."""
        key = f"{symbol}_{zone_type}"
        zones = self._zones.get(key, [])

        # Filter zones within 5 ATR
        active = []
        for zone in zones:
            if not zone.broken:
                mid_price = (zone.high + zone.low) / 2
                distance = abs(current_price - mid_price) / atr
                if distance < 5:
                    active.append(zone)

        return active

    def _nearest_zone_distance(self, zones: List[SMCZone],
                               current_price: float, atr: float) -> float:
        """Calculate distance to nearest zone in ATR."""
        if not zones:
            return 10.0  # Far away

        min_dist = float('inf')
        for zone in zones:
            mid_price = (zone.high + zone.low) / 2
            dist = abs(current_price - mid_price) / atr
            min_dist = min(min_dist, dist)

        return min_dist

    def _check_zone_confluence(self, zones: List[SMCZone],
                               current_price: float, atr: float) -> bool:
        """Check if price is at a zone (confluence)."""
        for zone in zones:
            # Price within zone or within 0.3 ATR
            if zone.low - atr * 0.3 <= current_price <= zone.high + atr * 0.3:
                return True
        return False

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ATR."""
        if len(df) < period:
            return df['high'].iloc[-1] - df['low'].iloc[-1]

        high = df['high'].values
        low = df['low'].values
        close = df['close'].values

        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(abs(high[1:] - close[:-1]),
                                 abs(low[1:] - close[:-1])))

        return np.mean(tr[-period:])

    def _empty_analysis(self) -> SMCAnalysis:
        """Return empty analysis."""
        return SMCAnalysis(
            current_structure=StructureType.NEUTRAL,
            structure_confidence=0.0,
            last_bos=None,
            last_choch=None,
            active_order_blocks=[],
            active_fvgs=[],
            nearest_ob_distance=10.0,
            nearest_fvg_distance=10.0,
            liquidity_above=10.0,
            liquidity_below=10.0,
            recent_sweep=False,
            sweep_direction=None,
            in_premium=False,
            in_discount=False,
            pd_level=0.5,
            ob_confluence=False,
            fvg_confluence=False,
            structure_aligned=False
        )
