"""
Advanced Position Management System
====================================
Professional position management techniques:
- Scaling in/out of positions
- Pyramiding (adding to winners)
- Partial take profit management
- Dynamic stop loss (trailing, break-even, ATR-based)
- Position sizing (Kelly, fixed fractional, volatility-adjusted)
- Risk management per trade and portfolio
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ScaleType(Enum):
    """Type of position scaling."""
    SCALE_IN = "scale_in"
    SCALE_OUT = "scale_out"
    PYRAMID = "pyramid"
    PARTIAL_TP = "partial_tp"


class StopLossType(Enum):
    """Type of stop loss."""
    FIXED = "fixed"
    ATR_BASED = "atr_based"
    SWING = "swing"
    TRAILING = "trailing"
    BREAK_EVEN = "break_even"


@dataclass
class PositionLevel:
    """Represents a position entry level."""
    entry_price: float
    size: float
    entry_time: datetime
    level_number: int
    stop_loss: float
    take_profit: Optional[float] = None


@dataclass
class ScaleAction:
    """Recommended scaling action."""
    action: ScaleType
    size_pct: float  # % of current or max position
    price_level: float
    reason: str
    priority: int  # 1=highest


@dataclass
class StopLossRecommendation:
    """Stop loss recommendation."""
    stop_type: StopLossType
    stop_price: float
    distance_pips: float
    reason: str
    move_to_breakeven_at: Optional[float] = None


@dataclass
class TakeProfitLevel:
    """Take profit level."""
    price: float
    size_pct: float  # % of position to close
    reason: str


@dataclass
class PositionSizeRecommendation:
    """Position sizing recommendation."""
    size_lots: float
    risk_amount: float
    risk_pct: float
    method: str
    max_size: float
    min_size: float
    confidence_adjusted: bool


@dataclass
class PositionPlan:
    """Complete position management plan."""
    # Entry
    initial_size: float
    max_position_size: float
    scale_in_levels: List[ScaleAction]

    # Exit
    stop_loss: StopLossRecommendation
    take_profit_levels: List[TakeProfitLevel]
    scale_out_plan: List[ScaleAction]

    # Pyramiding
    pyramid_levels: List[ScaleAction]
    max_pyramid_count: int

    # Risk metrics
    risk_reward_ratio: float
    max_risk_pct: float
    portfolio_heat: float  # Total risk across all positions


class AdvancedPositionManager:
    """
    Professional position management system.
    Implements institutional-grade position sizing and management.
    """

    def __init__(self, account_balance: float = 10000.0,
                 max_risk_per_trade: float = 0.02,
                 max_portfolio_risk: float = 0.06,
                 default_leverage: float = 100.0):
        """
        Initialize position manager.

        Args:
            account_balance: Account balance in base currency
            max_risk_per_trade: Max risk per trade (default 2%)
            max_portfolio_risk: Max total portfolio risk (default 6%)
            default_leverage: Default leverage
        """
        self.account_balance = account_balance
        self.max_risk_per_trade = max_risk_per_trade
        self.max_portfolio_risk = max_portfolio_risk
        self.default_leverage = default_leverage

        # Active positions tracking
        self._positions: Dict[str, List[PositionLevel]] = {}
        self._portfolio_risk: float = 0.0

        logger.info(f"AdvancedPositionManager initialized: "
                   f"balance={account_balance}, max_risk={max_risk_per_trade}")

    def calculate_position_size(self, symbol: str,
                               entry_price: float,
                               stop_loss: float,
                               confidence: float = 0.5,
                               method: str = 'volatility_adjusted') -> PositionSizeRecommendation:
        """
        Calculate optimal position size.

        Args:
            symbol: Trading pair
            entry_price: Entry price
            stop_loss: Stop loss price
            confidence: Signal confidence (0-1)
            method: Sizing method

        Returns:
            PositionSizeRecommendation
        """
        # Calculate risk in pips
        pip_value = self._get_pip_value(symbol)
        stop_distance = abs(entry_price - stop_loss)
        stop_pips = stop_distance / pip_value

        # Base risk amount
        available_risk = (self.max_portfolio_risk - self._portfolio_risk) * self.account_balance
        trade_risk = min(
            self.max_risk_per_trade * self.account_balance,
            available_risk
        )

        # Adjust by confidence
        confidence_adjusted = False
        if confidence < 0.7:
            trade_risk *= confidence
            confidence_adjusted = True

        # Calculate lot size based on method
        if method == 'fixed_fractional':
            size_lots = self._fixed_fractional_size(trade_risk, stop_pips, pip_value)
        elif method == 'kelly':
            size_lots = self._kelly_criterion_size(trade_risk, confidence, stop_pips, pip_value)
        elif method == 'volatility_adjusted':
            size_lots = self._volatility_adjusted_size(symbol, trade_risk, stop_pips, pip_value)
        else:
            size_lots = self._fixed_fractional_size(trade_risk, stop_pips, pip_value)

        # Apply limits
        max_size = self._get_max_lot_size(symbol)
        min_size = 0.01
        size_lots = max(min_size, min(max_size, size_lots))

        return PositionSizeRecommendation(
            size_lots=round(size_lots, 2),
            risk_amount=trade_risk,
            risk_pct=trade_risk / self.account_balance,
            method=method,
            max_size=max_size,
            min_size=min_size,
            confidence_adjusted=confidence_adjusted
        )

    def create_position_plan(self, symbol: str,
                            direction: str,
                            entry_price: float,
                            atr: float,
                            confidence: float,
                            market_regime: str = 'normal') -> PositionPlan:
        """
        Create comprehensive position management plan.

        Args:
            symbol: Trading pair
            direction: 'long' or 'short'
            entry_price: Entry price
            atr: Current ATR value
            confidence: Signal confidence
            market_regime: Current market regime

        Returns:
            PositionPlan with full management strategy
        """
        pip_value = self._get_pip_value(symbol)
        is_long = direction.lower() == 'long'

        # Calculate stop loss
        stop_rec = self._calculate_stop_loss(
            symbol, entry_price, atr, is_long, market_regime
        )

        # Calculate initial size
        size_rec = self.calculate_position_size(
            symbol, entry_price, stop_rec.stop_price, confidence
        )

        # Calculate take profit levels
        tp_levels = self._calculate_take_profits(
            entry_price, stop_rec.stop_price, is_long, market_regime
        )

        # Calculate scale-in levels
        scale_in = self._calculate_scale_in_levels(
            entry_price, atr, is_long, size_rec.size_lots
        )

        # Calculate scale-out plan
        scale_out = self._calculate_scale_out_plan(
            entry_price, tp_levels, is_long
        )

        # Calculate pyramid levels
        pyramid = self._calculate_pyramid_levels(
            entry_price, atr, is_long, size_rec.size_lots, confidence
        )

        # Calculate risk metrics
        rr_ratio = self._calculate_risk_reward(
            entry_price, stop_rec.stop_price, tp_levels
        )

        return PositionPlan(
            initial_size=size_rec.size_lots,
            max_position_size=size_rec.size_lots * 3,  # Max 3x initial
            scale_in_levels=scale_in,
            stop_loss=stop_rec,
            take_profit_levels=tp_levels,
            scale_out_plan=scale_out,
            pyramid_levels=pyramid,
            max_pyramid_count=3,
            risk_reward_ratio=rr_ratio,
            max_risk_pct=self.max_risk_per_trade,
            portfolio_heat=self._portfolio_risk
        )

    def get_dynamic_stop(self, symbol: str,
                         entry_price: float,
                         current_price: float,
                         initial_stop: float,
                         atr: float,
                         is_long: bool,
                         pips_in_profit: float) -> StopLossRecommendation:
        """
        Get dynamic stop loss adjustment.

        Args:
            symbol: Trading pair
            entry_price: Original entry
            current_price: Current price
            initial_stop: Initial stop loss
            atr: Current ATR
            is_long: Long position flag
            pips_in_profit: Current profit in pips

        Returns:
            Updated stop loss recommendation
        """
        pip_value = self._get_pip_value(symbol)
        current_stop = initial_stop

        # Break-even logic
        be_threshold = 20  # pips
        if pips_in_profit >= be_threshold:
            be_stop = entry_price + (pip_value * 2 if is_long else -pip_value * 2)
            if (is_long and be_stop > current_stop) or (not is_long and be_stop < current_stop):
                return StopLossRecommendation(
                    stop_type=StopLossType.BREAK_EVEN,
                    stop_price=be_stop,
                    distance_pips=abs(current_price - be_stop) / pip_value,
                    reason="Move to break-even + 2 pips"
                )

        # Trailing stop logic
        trail_threshold = 40  # pips
        if pips_in_profit >= trail_threshold:
            trail_distance = atr * 2
            if is_long:
                trail_stop = current_price - trail_distance
                if trail_stop > current_stop:
                    return StopLossRecommendation(
                        stop_type=StopLossType.TRAILING,
                        stop_price=trail_stop,
                        distance_pips=trail_distance / pip_value,
                        reason=f"Trailing stop at 2x ATR ({trail_distance / pip_value:.1f} pips)"
                    )
            else:
                trail_stop = current_price + trail_distance
                if trail_stop < current_stop:
                    return StopLossRecommendation(
                        stop_type=StopLossType.TRAILING,
                        stop_price=trail_stop,
                        distance_pips=trail_distance / pip_value,
                        reason=f"Trailing stop at 2x ATR ({trail_distance / pip_value:.1f} pips)"
                    )

        # No change needed
        return StopLossRecommendation(
            stop_type=StopLossType.FIXED,
            stop_price=current_stop,
            distance_pips=abs(current_price - current_stop) / pip_value,
            reason="Keep current stop"
        )

    def should_pyramid(self, symbol: str,
                       entry_price: float,
                       current_price: float,
                       current_positions: int,
                       atr: float,
                       is_long: bool,
                       trend_strength: float) -> Optional[ScaleAction]:
        """
        Determine if pyramiding is appropriate.

        Args:
            symbol: Trading pair
            entry_price: Average entry price
            current_price: Current price
            current_positions: Number of current positions
            atr: Current ATR
            is_long: Long position flag
            trend_strength: Trend strength (0-1)

        Returns:
            ScaleAction if pyramiding recommended, None otherwise
        """
        if current_positions >= 3:
            return None  # Max pyramid count

        if trend_strength < 0.6:
            return None  # Need strong trend

        pip_value = self._get_pip_value(symbol)
        profit_pips = (current_price - entry_price) / pip_value
        if not is_long:
            profit_pips = -profit_pips

        # Pyramid at significant profit levels
        pyramid_thresholds = [30, 60, 90]  # pips
        current_threshold = pyramid_thresholds[min(current_positions, 2)]

        if profit_pips >= current_threshold:
            # Reduce size for each pyramid level
            size_pct = 0.5 ** current_positions  # 50%, 25%, 12.5%

            return ScaleAction(
                action=ScaleType.PYRAMID,
                size_pct=size_pct,
                price_level=current_price,
                reason=f"Pyramid level {current_positions + 1} at {profit_pips:.0f} pips profit",
                priority=2
            )

        return None

    def get_partial_tp_action(self, symbol: str,
                              entry_price: float,
                              current_price: float,
                              remaining_size: float,
                              is_long: bool,
                              target_levels: List[float]) -> Optional[ScaleAction]:
        """
        Get partial take profit action if target reached.

        Args:
            symbol: Trading pair
            entry_price: Entry price
            current_price: Current price
            remaining_size: Remaining position size
            is_long: Long position flag
            target_levels: List of TP prices

        Returns:
            ScaleAction if partial TP needed
        """
        pip_value = self._get_pip_value(symbol)

        for i, target in enumerate(target_levels):
            # Check if target is reached
            if is_long and current_price >= target:
                # Calculate how much to close
                levels_remaining = len(target_levels) - i
                close_pct = 1.0 / (levels_remaining + 1)

                return ScaleAction(
                    action=ScaleType.PARTIAL_TP,
                    size_pct=close_pct,
                    price_level=current_price,
                    reason=f"Partial TP level {i + 1} reached",
                    priority=1
                )
            elif not is_long and current_price <= target:
                levels_remaining = len(target_levels) - i
                close_pct = 1.0 / (levels_remaining + 1)

                return ScaleAction(
                    action=ScaleType.PARTIAL_TP,
                    size_pct=close_pct,
                    price_level=current_price,
                    reason=f"Partial TP level {i + 1} reached",
                    priority=1
                )

        return None

    def get_features(self, symbol: str,
                     entry_price: float,
                     current_price: float,
                     stop_loss: float,
                     confidence: float) -> Dict[str, float]:
        """
        Get position management features for ML.

        Returns:
            Dict with position management features
        """
        pip_value = self._get_pip_value(symbol)
        is_long = current_price > entry_price

        # Calculate metrics
        profit_pips = abs(current_price - entry_price) / pip_value
        risk_pips = abs(entry_price - stop_loss) / pip_value
        current_rr = profit_pips / risk_pips if risk_pips > 0 else 0

        # Position sizing
        size_rec = self.calculate_position_size(symbol, entry_price, stop_loss, confidence)

        return {
            # Risk metrics
            'pm_risk_pct': size_rec.risk_pct,
            'pm_risk_reward_current': min(current_rr, 5.0) / 5.0,

            # Position sizing
            'pm_size_lots': min(size_rec.size_lots, 1.0),
            'pm_confidence_adjusted': 1.0 if size_rec.confidence_adjusted else 0.0,

            # Portfolio
            'pm_portfolio_heat': self._portfolio_risk / self.max_portfolio_risk,
            'pm_available_risk': (self.max_portfolio_risk - self._portfolio_risk) / self.max_portfolio_risk,

            # Profit metrics
            'pm_profit_pips': min(profit_pips / 100, 1.0),
            'pm_at_breakeven': 1.0 if profit_pips >= 20 else 0.0,
            'pm_trailing_active': 1.0 if profit_pips >= 40 else 0.0,

            # Pyramid potential
            'pm_pyramid_potential': min(profit_pips / 30, 1.0) if profit_pips > 0 else 0.0,
        }

    def _calculate_stop_loss(self, symbol: str,
                            entry_price: float,
                            atr: float,
                            is_long: bool,
                            market_regime: str) -> StopLossRecommendation:
        """Calculate initial stop loss."""
        pip_value = self._get_pip_value(symbol)

        # Base multiplier
        multiplier = 2.0

        # Adjust for regime
        if market_regime == 'high_volatility':
            multiplier = 3.0
        elif market_regime == 'low_volatility':
            multiplier = 1.5

        stop_distance = atr * multiplier

        if is_long:
            stop_price = entry_price - stop_distance
        else:
            stop_price = entry_price + stop_distance

        return StopLossRecommendation(
            stop_type=StopLossType.ATR_BASED,
            stop_price=stop_price,
            distance_pips=stop_distance / pip_value,
            reason=f"ATR-based stop ({multiplier}x ATR)",
            move_to_breakeven_at=entry_price + (stop_distance if is_long else -stop_distance)
        )

    def _calculate_take_profits(self, entry_price: float,
                               stop_price: float,
                               is_long: bool,
                               market_regime: str) -> List[TakeProfitLevel]:
        """Calculate multiple take profit levels."""
        risk = abs(entry_price - stop_price)
        levels = []

        # TP ratios based on regime
        if market_regime == 'trending':
            ratios = [1.5, 2.5, 4.0]
            sizes = [0.33, 0.33, 0.34]
        else:
            ratios = [1.0, 1.5, 2.0]
            sizes = [0.5, 0.3, 0.2]

        for ratio, size in zip(ratios, sizes):
            if is_long:
                tp_price = entry_price + (risk * ratio)
            else:
                tp_price = entry_price - (risk * ratio)

            levels.append(TakeProfitLevel(
                price=tp_price,
                size_pct=size,
                reason=f"R:R {ratio}:1"
            ))

        return levels

    def _calculate_scale_in_levels(self, entry_price: float,
                                   atr: float,
                                   is_long: bool,
                                   initial_size: float) -> List[ScaleAction]:
        """Calculate scale-in levels for averaging into position."""
        levels = []

        # Scale in at pullbacks
        pullback_levels = [0.5, 1.0]  # ATR multiples

        for i, level in enumerate(pullback_levels):
            if is_long:
                price = entry_price - (atr * level)
            else:
                price = entry_price + (atr * level)

            levels.append(ScaleAction(
                action=ScaleType.SCALE_IN,
                size_pct=0.5,  # 50% of initial
                price_level=price,
                reason=f"Scale-in at {level}x ATR pullback",
                priority=i + 1
            ))

        return levels

    def _calculate_scale_out_plan(self, entry_price: float,
                                  tp_levels: List[TakeProfitLevel],
                                  is_long: bool) -> List[ScaleAction]:
        """Calculate scale-out plan."""
        plan = []

        for i, tp in enumerate(tp_levels):
            plan.append(ScaleAction(
                action=ScaleType.SCALE_OUT,
                size_pct=tp.size_pct,
                price_level=tp.price,
                reason=tp.reason,
                priority=i + 1
            ))

        return plan

    def _calculate_pyramid_levels(self, entry_price: float,
                                  atr: float,
                                  is_long: bool,
                                  initial_size: float,
                                  confidence: float) -> List[ScaleAction]:
        """Calculate pyramid levels for adding to winners."""
        if confidence < 0.7:
            return []  # No pyramiding on low confidence

        levels = []
        pyramid_distances = [1.5, 3.0, 4.5]  # ATR multiples in profit

        for i, dist in enumerate(pyramid_distances):
            if is_long:
                price = entry_price + (atr * dist)
            else:
                price = entry_price - (atr * dist)

            # Decreasing size for each pyramid
            size_pct = 0.5 ** (i + 1)

            levels.append(ScaleAction(
                action=ScaleType.PYRAMID,
                size_pct=size_pct,
                price_level=price,
                reason=f"Pyramid level {i + 1} at {dist}x ATR profit",
                priority=i + 1
            ))

        return levels

    def _calculate_risk_reward(self, entry_price: float,
                              stop_price: float,
                              tp_levels: List[TakeProfitLevel]) -> float:
        """Calculate weighted average risk/reward ratio."""
        risk = abs(entry_price - stop_price)
        if risk == 0:
            return 0.0

        total_rr = 0.0
        total_weight = 0.0

        for tp in tp_levels:
            reward = abs(tp.price - entry_price)
            rr = reward / risk
            total_rr += rr * tp.size_pct
            total_weight += tp.size_pct

        return total_rr / total_weight if total_weight > 0 else 0.0

    def _fixed_fractional_size(self, risk_amount: float,
                               stop_pips: float,
                               pip_value: float) -> float:
        """Calculate size using fixed fractional method."""
        if stop_pips <= 0:
            return 0.01

        # Standard lot = 100,000 units, pip value ~$10 for majors
        pip_cost_per_lot = 10.0
        risk_per_lot = stop_pips * pip_cost_per_lot

        return risk_amount / risk_per_lot

    def _kelly_criterion_size(self, risk_amount: float,
                              win_probability: float,
                              stop_pips: float,
                              pip_value: float) -> float:
        """Calculate size using Kelly criterion."""
        # Assume 1.5:1 R:R for Kelly calculation
        win_loss_ratio = 1.5

        # Kelly formula: K = (p * b - q) / b
        # p = win probability, q = loss probability, b = win/loss ratio
        q = 1 - win_probability
        kelly_pct = (win_probability * win_loss_ratio - q) / win_loss_ratio

        # Half Kelly for safety
        kelly_pct = max(0, kelly_pct / 2)

        # Apply Kelly to risk amount
        adjusted_risk = risk_amount * min(kelly_pct * 5, 1.0)  # Cap adjustment

        return self._fixed_fractional_size(adjusted_risk, stop_pips, pip_value)

    def _volatility_adjusted_size(self, symbol: str,
                                  risk_amount: float,
                                  stop_pips: float,
                                  pip_value: float) -> float:
        """Calculate size adjusted for volatility."""
        # Base calculation
        base_size = self._fixed_fractional_size(risk_amount, stop_pips, pip_value)

        # Would adjust based on current vs average volatility
        # For now, return base size
        return base_size

    def _get_pip_value(self, symbol: str) -> float:
        """Get pip value for symbol."""
        # JPY pairs have different pip value
        if 'JPY' in symbol:
            return 0.01
        return 0.0001

    def _get_max_lot_size(self, symbol: str) -> float:
        """Get maximum lot size for symbol."""
        # Based on account size and leverage
        max_exposure = self.account_balance * self.default_leverage
        # Assume 100k per lot
        return max_exposure / 100000

    def update_account_balance(self, balance: float):
        """Update account balance."""
        self.account_balance = balance
        logger.info(f"Account balance updated to {balance}")

    def update_portfolio_risk(self, risk: float):
        """Update current portfolio risk."""
        self._portfolio_risk = risk
