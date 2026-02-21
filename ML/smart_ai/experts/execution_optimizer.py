"""
Algorithmic Execution Optimizer
===============================
Professional execution techniques for minimizing slippage and market impact:
- TWAP (Time Weighted Average Price)
- VWAP (Volume Weighted Average Price)
- Optimal execution timing
- Slippage prediction
- Market impact modeling
- Smart order routing
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ExecutionStrategy(Enum):
    """Execution strategy types."""
    MARKET = "market"
    LIMIT = "limit"
    TWAP = "twap"
    VWAP = "vwap"
    ICEBERG = "iceberg"
    SNIPER = "sniper"  # Wait for optimal moment


class OrderTiming(Enum):
    """Order timing recommendations."""
    IMMEDIATE = "immediate"
    WAIT_PULLBACK = "wait_pullback"
    WAIT_SESSION = "wait_session"
    WAIT_SPREAD = "wait_spread"
    SCALE_IN = "scale_in"


@dataclass
class ExecutionSlice:
    """Single slice of a multi-part execution."""
    size: float
    target_time: datetime
    executed: bool = False
    execution_price: Optional[float] = None


@dataclass
class SlippageEstimate:
    """Slippage estimation."""
    expected_slippage_pips: float
    max_slippage_pips: float
    slippage_cost: float  # In base currency
    confidence: float


@dataclass
class ExecutionPlan:
    """Complete execution plan."""
    strategy: ExecutionStrategy
    total_size: float
    slices: List[ExecutionSlice]
    estimated_duration: timedelta
    expected_avg_price: float
    slippage_estimate: SlippageEstimate
    optimal_start_time: datetime
    notes: List[str]


@dataclass
class ExecutionTiming:
    """Optimal execution timing analysis."""
    timing: OrderTiming
    optimal_delay_seconds: int
    reason: str
    expected_improvement_pips: float
    session_quality: float
    spread_quality: float
    volatility_quality: float


@dataclass
class MarketConditions:
    """Current market conditions for execution."""
    spread_pips: float
    avg_spread_pips: float
    spread_ratio: float  # current / average
    volume_ratio: float  # current / average
    volatility_ratio: float
    session: str
    liquidity_score: float  # 0-1


class ExecutionOptimizer:
    """
    Algorithmic execution optimizer.
    Minimizes market impact and slippage through smart order execution.
    """

    # Session definitions (UTC hours)
    SESSIONS = {
        'asia': (0, 8),
        'london': (7, 16),
        'newyork': (13, 22),
        'overlap': (13, 16),
    }

    # Typical spreads by pair (pips)
    TYPICAL_SPREADS = {
        'EURUSD': 0.8,
        'GBPUSD': 1.0,
        'USDJPY': 0.8,
        'USDCHF': 1.2,
        'AUDUSD': 1.0,
        'USDCAD': 1.2,
        'NZDUSD': 1.5,
        'EURJPY': 1.5,
        'GBPJPY': 2.0,
        'EURGBP': 1.0,
    }

    def __init__(self):
        """Initialize execution optimizer."""
        self._execution_history: List[Dict] = []
        self._spread_history: Dict[str, List[Tuple[datetime, float]]] = {}
        logger.info("ExecutionOptimizer initialized")

    def analyze_market_conditions(self, symbol: str,
                                  current_spread: float,
                                  current_volume: float,
                                  avg_volume: float,
                                  atr: float,
                                  avg_atr: float) -> MarketConditions:
        """
        Analyze current market conditions for execution.

        Args:
            symbol: Trading pair
            current_spread: Current spread in pips
            current_volume: Current volume
            avg_volume: Average volume
            atr: Current ATR
            avg_atr: Average ATR

        Returns:
            MarketConditions analysis
        """
        # Get typical spread
        typical = self.TYPICAL_SPREADS.get(symbol[:6], 1.0)
        avg_spread = typical

        # Calculate ratios
        spread_ratio = current_spread / avg_spread if avg_spread > 0 else 1.0
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1.0
        volatility_ratio = atr / avg_atr if avg_atr > 0 else 1.0

        # Determine session
        hour = datetime.utcnow().hour
        session = self._determine_session(hour)

        # Calculate liquidity score
        liquidity = self._calculate_liquidity_score(
            symbol, spread_ratio, volume_ratio, session
        )

        return MarketConditions(
            spread_pips=current_spread,
            avg_spread_pips=avg_spread,
            spread_ratio=spread_ratio,
            volume_ratio=volume_ratio,
            volatility_ratio=volatility_ratio,
            session=session,
            liquidity_score=liquidity
        )

    def get_optimal_timing(self, symbol: str,
                           conditions: MarketConditions,
                           urgency: str = 'normal') -> ExecutionTiming:
        """
        Get optimal execution timing recommendation.

        Args:
            symbol: Trading pair
            conditions: Current market conditions
            urgency: 'urgent', 'normal', 'patient'

        Returns:
            ExecutionTiming recommendation
        """
        delay = 0
        reason = ""
        improvement = 0.0

        # Check spread quality
        if conditions.spread_ratio > 2.0:
            if urgency != 'urgent':
                delay = 300  # Wait 5 minutes
                reason = "Spread is elevated, wait for normalization"
                improvement = (conditions.spread_ratio - 1.0) * 0.5
                timing = OrderTiming.WAIT_SPREAD
        elif conditions.spread_ratio > 1.5:
            if urgency == 'patient':
                delay = 120
                reason = "Spread slightly elevated"
                improvement = 0.2
                timing = OrderTiming.WAIT_SPREAD
            else:
                timing = OrderTiming.IMMEDIATE
                reason = "Acceptable spread"
        else:
            timing = OrderTiming.IMMEDIATE
            reason = "Good spread conditions"

        # Check session quality
        session_quality = self._get_session_quality(symbol, conditions.session)
        if session_quality < 0.5 and urgency != 'urgent':
            if timing == OrderTiming.IMMEDIATE:
                timing = OrderTiming.WAIT_SESSION
                reason = f"Wait for better session (current: {conditions.session})"
                # Calculate time to next good session
                delay = self._time_to_good_session(symbol)
                improvement = 0.3

        # Check volatility
        if conditions.volatility_ratio > 2.0:
            timing = OrderTiming.SCALE_IN
            reason = "High volatility - consider scaling in"
            improvement = 0.5

        spread_quality = 1.0 - min((conditions.spread_ratio - 1.0) / 2.0, 1.0)
        volatility_quality = 1.0 - min((conditions.volatility_ratio - 1.0) / 2.0, 1.0)

        return ExecutionTiming(
            timing=timing,
            optimal_delay_seconds=delay,
            reason=reason,
            expected_improvement_pips=improvement,
            session_quality=session_quality,
            spread_quality=spread_quality,
            volatility_quality=volatility_quality
        )

    def estimate_slippage(self, symbol: str,
                          size_lots: float,
                          conditions: MarketConditions,
                          direction: str) -> SlippageEstimate:
        """
        Estimate expected slippage for an order.

        Args:
            symbol: Trading pair
            size_lots: Order size in lots
            conditions: Current market conditions
            direction: 'buy' or 'sell'

        Returns:
            SlippageEstimate
        """
        # Base slippage from spread
        base_slippage = conditions.spread_pips * 0.5

        # Size impact (larger orders = more slippage)
        size_factor = 1.0 + (size_lots - 0.1) * 0.1  # 10% more per 0.1 lot above minimum

        # Liquidity impact
        liquidity_factor = 2.0 - conditions.liquidity_score

        # Volatility impact
        volatility_factor = conditions.volatility_ratio ** 0.5

        # Calculate expected slippage
        expected = base_slippage * size_factor * liquidity_factor * volatility_factor

        # Max slippage (95th percentile estimate)
        max_slippage = expected * 2.5

        # Cost in currency (assuming $10 per pip per lot)
        cost = expected * size_lots * 10

        # Confidence based on conditions
        confidence = conditions.liquidity_score * (1.0 / volatility_factor)
        confidence = min(max(confidence, 0.3), 0.95)

        return SlippageEstimate(
            expected_slippage_pips=round(expected, 2),
            max_slippage_pips=round(max_slippage, 2),
            slippage_cost=round(cost, 2),
            confidence=round(confidence, 2)
        )

    def create_twap_plan(self, symbol: str,
                         total_size: float,
                         duration_minutes: int,
                         current_price: float,
                         conditions: MarketConditions) -> ExecutionPlan:
        """
        Create TWAP execution plan.

        Args:
            symbol: Trading pair
            total_size: Total order size in lots
            duration_minutes: Duration to spread execution
            current_price: Current market price
            conditions: Current market conditions

        Returns:
            ExecutionPlan for TWAP execution
        """
        # Determine number of slices (minimum 0.01 lot per slice)
        min_slice = 0.01
        max_slices = int(total_size / min_slice)
        desired_slices = min(duration_minutes // 5, max_slices)  # One slice per 5 min
        desired_slices = max(desired_slices, 1)

        slice_size = total_size / desired_slices
        slice_size = max(round(slice_size, 2), min_slice)

        # Recalculate actual slices
        actual_slices = int(total_size / slice_size)
        remainder = round(total_size - (actual_slices * slice_size), 2)

        # Create execution slices
        slices = []
        now = datetime.now()
        interval = timedelta(minutes=duration_minutes / actual_slices)

        for i in range(actual_slices):
            slices.append(ExecutionSlice(
                size=slice_size,
                target_time=now + (interval * i)
            ))

        # Add remainder to last slice
        if remainder > 0 and slices:
            slices[-1].size = round(slices[-1].size + remainder, 2)

        # Estimate slippage
        avg_slice_size = total_size / len(slices) if slices else total_size
        slippage = self.estimate_slippage(symbol, avg_slice_size, conditions, 'buy')

        return ExecutionPlan(
            strategy=ExecutionStrategy.TWAP,
            total_size=total_size,
            slices=slices,
            estimated_duration=timedelta(minutes=duration_minutes),
            expected_avg_price=current_price,
            slippage_estimate=slippage,
            optimal_start_time=now,
            notes=[
                f"TWAP over {duration_minutes} minutes",
                f"{len(slices)} slices of ~{slice_size} lots each",
                f"Expected slippage: {slippage.expected_slippage_pips} pips"
            ]
        )

    def create_vwap_plan(self, symbol: str,
                         total_size: float,
                         volume_profile: List[float],
                         current_price: float,
                         conditions: MarketConditions) -> ExecutionPlan:
        """
        Create VWAP execution plan based on volume profile.

        Args:
            symbol: Trading pair
            total_size: Total order size
            volume_profile: Normalized volume distribution (sum to 1)
            current_price: Current price
            conditions: Market conditions

        Returns:
            ExecutionPlan for VWAP execution
        """
        if not volume_profile:
            # Default hourly profile for forex (London/NY overlap heavy)
            volume_profile = [
                0.02, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10,  # 0-7 UTC
                0.12, 0.10, 0.08, 0.07, 0.06, 0.08, 0.05, 0.04   # 8-15 UTC
            ]

        # Normalize profile
        total = sum(volume_profile)
        volume_profile = [v / total for v in volume_profile]

        # Create slices based on volume distribution
        slices = []
        now = datetime.now()
        min_slice = 0.01

        for i, vol_pct in enumerate(volume_profile):
            slice_size = total_size * vol_pct
            if slice_size >= min_slice:
                slices.append(ExecutionSlice(
                    size=round(slice_size, 2),
                    target_time=now + timedelta(hours=i)
                ))

        # Estimate slippage (lower for VWAP)
        slippage = self.estimate_slippage(symbol, total_size / len(slices), conditions, 'buy')
        slippage.expected_slippage_pips *= 0.8  # VWAP typically has less slippage

        return ExecutionPlan(
            strategy=ExecutionStrategy.VWAP,
            total_size=total_size,
            slices=slices,
            estimated_duration=timedelta(hours=len(volume_profile)),
            expected_avg_price=current_price,
            slippage_estimate=slippage,
            optimal_start_time=now,
            notes=[
                "VWAP execution following volume profile",
                f"{len(slices)} slices over {len(volume_profile)} hours",
                "Execution weighted by historical volume"
            ]
        )

    def create_iceberg_plan(self, symbol: str,
                            total_size: float,
                            visible_size: float,
                            current_price: float,
                            conditions: MarketConditions) -> ExecutionPlan:
        """
        Create iceberg order execution plan.

        Args:
            symbol: Trading pair
            total_size: Total order size
            visible_size: Visible order size
            current_price: Current price
            conditions: Market conditions

        Returns:
            ExecutionPlan for iceberg execution
        """
        # Calculate number of iterations
        iterations = int(np.ceil(total_size / visible_size))
        actual_visible = total_size / iterations

        slices = []
        now = datetime.now()

        for i in range(iterations):
            slices.append(ExecutionSlice(
                size=round(actual_visible, 2),
                target_time=now + timedelta(seconds=i * 30)  # 30 sec between fills
            ))

        slippage = self.estimate_slippage(symbol, visible_size, conditions, 'buy')

        return ExecutionPlan(
            strategy=ExecutionStrategy.ICEBERG,
            total_size=total_size,
            slices=slices,
            estimated_duration=timedelta(seconds=iterations * 30),
            expected_avg_price=current_price,
            slippage_estimate=slippage,
            optimal_start_time=now,
            notes=[
                f"Iceberg order: {visible_size} lots visible",
                f"{iterations} total fills",
                "Hides true order size from market"
            ]
        )

    def get_sniper_entry(self, symbol: str,
                         target_price: float,
                         direction: str,
                         max_wait_minutes: int,
                         conditions: MarketConditions) -> Dict[str, Any]:
        """
        Calculate sniper entry parameters for optimal fill.

        Args:
            symbol: Trading pair
            target_price: Desired entry price
            direction: 'buy' or 'sell'
            max_wait_minutes: Max time to wait
            conditions: Market conditions

        Returns:
            Sniper entry configuration
        """
        pip_value = 0.0001 if 'JPY' not in symbol else 0.01

        # Calculate acceptable price range
        spread_buffer = conditions.spread_pips * pip_value
        volatility_buffer = pip_value * 5 * conditions.volatility_ratio

        if direction == 'buy':
            max_price = target_price + spread_buffer
            ideal_price = target_price - volatility_buffer
        else:
            min_price = target_price - spread_buffer
            ideal_price = target_price + volatility_buffer

        return {
            'strategy': ExecutionStrategy.SNIPER.value,
            'target_price': target_price,
            'ideal_price': ideal_price,
            'max_acceptable_price': max_price if direction == 'buy' else min_price,
            'max_wait_minutes': max_wait_minutes,
            'conditions_required': {
                'max_spread': conditions.spread_pips * 1.5,
                'min_volume_ratio': 0.5,
                'preferred_sessions': ['london', 'newyork', 'overlap']
            },
            'notes': [
                "Wait for price pullback to ideal level",
                "Execute only if spread conditions are met",
                "Cancel if max wait time exceeded"
            ]
        }

    def get_features(self, symbol: str,
                     conditions: MarketConditions) -> Dict[str, float]:
        """
        Get execution features for ML model.

        Returns:
            Dict with execution quality features
        """
        timing = self.get_optimal_timing(symbol, conditions)

        return {
            # Spread features
            'exec_spread_ratio': min(conditions.spread_ratio, 3.0) / 3.0,
            'exec_spread_quality': timing.spread_quality,

            # Volume features
            'exec_volume_ratio': min(conditions.volume_ratio, 3.0) / 3.0,

            # Volatility features
            'exec_volatility_ratio': min(conditions.volatility_ratio, 3.0) / 3.0,
            'exec_volatility_quality': timing.volatility_quality,

            # Session features
            'exec_session_quality': timing.session_quality,
            'exec_is_overlap': 1.0 if conditions.session == 'overlap' else 0.0,
            'exec_is_off_hours': 1.0 if conditions.session == 'off_hours' else 0.0,

            # Liquidity
            'exec_liquidity_score': conditions.liquidity_score,

            # Timing
            'exec_timing_immediate': 1.0 if timing.timing == OrderTiming.IMMEDIATE else 0.0,
            'exec_timing_wait': 1.0 if timing.optimal_delay_seconds > 0 else 0.0,
            'exec_expected_improvement': min(timing.expected_improvement_pips / 2.0, 1.0),

            # Overall
            'exec_quality_score': (
                timing.spread_quality * 0.4 +
                timing.session_quality * 0.3 +
                timing.volatility_quality * 0.3
            ),
        }

    def _determine_session(self, hour: int) -> str:
        """Determine current trading session."""
        if 13 <= hour < 16:
            return 'overlap'
        elif 7 <= hour < 16:
            return 'london'
        elif 13 <= hour < 22:
            return 'newyork'
        elif 0 <= hour < 8:
            return 'asia'
        else:
            return 'off_hours'

    def _calculate_liquidity_score(self, symbol: str,
                                   spread_ratio: float,
                                   volume_ratio: float,
                                   session: str) -> float:
        """Calculate liquidity score (0-1)."""
        # Base on spread (lower is better)
        spread_score = 1.0 / spread_ratio if spread_ratio > 0 else 1.0
        spread_score = min(spread_score, 1.0)

        # Volume component
        volume_score = min(volume_ratio, 1.0)

        # Session component
        session_scores = {
            'overlap': 1.0,
            'london': 0.9,
            'newyork': 0.85,
            'asia': 0.6,
            'off_hours': 0.3
        }
        session_score = session_scores.get(session, 0.5)

        # Weighted average
        return (spread_score * 0.4 + volume_score * 0.3 + session_score * 0.3)

    def _get_session_quality(self, symbol: str, session: str) -> float:
        """Get session quality for specific pair."""
        # Pair-specific session quality
        quality_map = {
            'EURUSD': {'overlap': 1.0, 'london': 0.95, 'newyork': 0.85, 'asia': 0.4},
            'GBPUSD': {'overlap': 1.0, 'london': 1.0, 'newyork': 0.8, 'asia': 0.3},
            'USDJPY': {'asia': 0.9, 'newyork': 0.85, 'london': 0.7, 'overlap': 0.8},
            'AUDUSD': {'asia': 1.0, 'overlap': 0.8, 'london': 0.6, 'newyork': 0.7},
        }

        pair = symbol[:6]
        pair_quality = quality_map.get(pair, {
            'overlap': 0.9, 'london': 0.8, 'newyork': 0.8, 'asia': 0.5
        })

        return pair_quality.get(session, 0.3)

    def _time_to_good_session(self, symbol: str) -> int:
        """Calculate seconds until next good session."""
        hour = datetime.utcnow().hour

        # Target sessions by pair
        if symbol[:6] in ['USDJPY', 'AUDUSD', 'NZDUSD']:
            target_hours = [0, 7, 13]  # Asia, London, NY
        else:
            target_hours = [7, 13]  # London, overlap

        # Find next target
        for target in target_hours:
            if hour < target:
                return (target - hour) * 3600

        # Next day
        return (24 - hour + target_hours[0]) * 3600

    def record_execution(self, symbol: str,
                         planned_price: float,
                         executed_price: float,
                         size: float,
                         strategy: ExecutionStrategy):
        """Record execution for analysis."""
        pip_value = 0.0001 if 'JPY' not in symbol else 0.01
        slippage = abs(executed_price - planned_price) / pip_value

        self._execution_history.append({
            'timestamp': datetime.now(),
            'symbol': symbol,
            'planned_price': planned_price,
            'executed_price': executed_price,
            'slippage_pips': slippage,
            'size': size,
            'strategy': strategy.value
        })

        # Keep last 1000 executions
        if len(self._execution_history) > 1000:
            self._execution_history = self._execution_history[-1000:]

    def get_execution_stats(self, symbol: Optional[str] = None) -> Dict[str, float]:
        """Get execution statistics."""
        history = self._execution_history
        if symbol:
            history = [e for e in history if e['symbol'] == symbol]

        if not history:
            return {
                'avg_slippage': 0.0,
                'max_slippage': 0.0,
                'execution_count': 0
            }

        slippages = [e['slippage_pips'] for e in history]
        return {
            'avg_slippage': np.mean(slippages),
            'max_slippage': max(slippages),
            'std_slippage': np.std(slippages),
            'execution_count': len(history)
        }
