"""
strategy.py - ML Strategy Wrapper for Backtesting
==================================================
Defines strategy configurations and ML model wrappers.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import numpy as np


class RiskMode(Enum):
    """Risk management modes."""
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


@dataclass
class StrategyConfig:
    """Strategy configuration."""
    name: str = "ML_Strategy"
    description: str = ""

    # Signal thresholds
    min_confidence: float = 0.55
    min_quality_score: float = 50  # For Smart AI
    max_regime_volatility: float = 0.8

    # Position management
    max_positions: int = 1
    scale_in_enabled: bool = False
    scale_out_enabled: bool = True

    # Risk
    risk_mode: RiskMode = RiskMode.MODERATE
    risk_per_trade: float = 0.02
    max_daily_loss: float = 0.05
    max_drawdown_pause: float = 0.10

    # Time filters
    trade_sessions: List[str] = field(default_factory=lambda: ["london", "new_york"])
    avoid_news_hours: float = 1.0  # Hours before high-impact news

    # Exit rules
    trailing_stop_enabled: bool = True
    trailing_stop_activation: float = 1.5  # R multiple
    breakeven_activation: float = 1.0

    # Symbols
    allowed_symbols: List[str] = field(default_factory=list)
    symbol_configs: Dict[str, Dict] = field(default_factory=dict)

    def get_risk_params(self) -> Dict[str, float]:
        """Get risk parameters based on mode."""
        if self.risk_mode == RiskMode.CONSERVATIVE:
            return {
                "risk_per_trade": 0.01,
                "min_confidence": 0.60,
                "min_quality_score": 60,
                "max_positions": 1
            }
        elif self.risk_mode == RiskMode.AGGRESSIVE:
            return {
                "risk_per_trade": 0.03,
                "min_confidence": 0.52,
                "min_quality_score": 40,
                "max_positions": 3
            }
        else:  # MODERATE
            return {
                "risk_per_trade": 0.02,
                "min_confidence": 0.55,
                "min_quality_score": 50,
                "max_positions": 2
            }


class MLStrategy:
    """
    ML-based trading strategy wrapper.

    Integrates multiple ML models with risk management.
    """

    def __init__(self, config: StrategyConfig, models: Dict[str, Any] = None):
        """
        Initialize strategy.

        Args:
            config: Strategy configuration
            models: Dict of loaded ML models
        """
        self.config = config
        self.models = models or {}

        # State
        self.positions = []
        self.daily_pnl = 0.0
        self.is_paused = False
        self.pause_reason = ""

    def should_trade(self, symbol: str, features: Dict[str, float],
                     ml_prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Determine if we should take a trade.

        Args:
            symbol: Trading pair
            features: Current market features
            ml_prediction: ML model prediction output

        Returns:
            Dict with trading decision
        """
        result = {
            "trade": False,
            "direction": None,
            "confidence": 0.0,
            "reason": "",
            "risk_adjustment": 1.0
        }

        # Check if paused
        if self.is_paused:
            result["reason"] = f"Trading paused: {self.pause_reason}"
            return result

        # Check daily loss limit
        if abs(self.daily_pnl) >= self.config.max_daily_loss:
            self.is_paused = True
            self.pause_reason = "Daily loss limit reached"
            result["reason"] = self.pause_reason
            return result

        # Check max positions
        if len(self.positions) >= self.config.max_positions:
            result["reason"] = "Max positions reached"
            return result

        # Check confidence
        confidence = ml_prediction.get("confidence", 0)
        if confidence < self.config.min_confidence:
            result["reason"] = f"Low confidence: {confidence:.2f}"
            return result

        # Check quality score (Smart AI)
        quality = ml_prediction.get("quality_score", 100)
        if quality < self.config.min_quality_score:
            result["reason"] = f"Low quality: {quality:.0f}"
            return result

        # Check no-trade signal
        if ml_prediction.get("no_trade", False):
            result["reason"] = ml_prediction.get("no_trade_reason", "No-trade signal")
            return result

        # Check news avoidance
        hours_to_news = features.get("hours_to_high_impact", 999)
        if hours_to_news < self.config.avoid_news_hours:
            result["reason"] = f"High-impact news in {hours_to_news:.1f}h"
            return result

        # Check regime
        regime = ml_prediction.get("regime", "UNKNOWN")
        if regime == "CHOPPY":
            result["reason"] = "Choppy market regime"
            return result

        # Passed all filters
        result["trade"] = True
        result["direction"] = ml_prediction.get("direction", "LONG")
        result["confidence"] = confidence

        # Risk adjustments
        if regime == "HIGH_VOLATILITY":
            result["risk_adjustment"] = 0.5
            result["reason"] = "Risk reduced: high volatility"
        elif quality < 60:
            result["risk_adjustment"] = 0.75
            result["reason"] = "Risk reduced: moderate quality"

        return result

    def calculate_position_size(self, account_balance: float,
                                entry_price: float,
                                stop_loss: float,
                                risk_adjustment: float = 1.0) -> float:
        """
        Calculate position size based on risk.

        Args:
            account_balance: Current account balance
            entry_price: Entry price
            stop_loss: Stop loss price
            risk_adjustment: Risk multiplier (0-1)

        Returns:
            Position size in lots
        """
        risk_params = self.config.get_risk_params()
        risk_per_trade = risk_params["risk_per_trade"] * risk_adjustment

        risk_amount = account_balance * risk_per_trade
        sl_distance = abs(entry_price - stop_loss)

        if sl_distance == 0:
            return 0.01  # Minimum

        # Assuming pip value calculation
        pip_value = 10  # USD per pip per standard lot
        sl_pips = sl_distance / 0.0001  # Convert to pips

        position_size = risk_amount / (sl_pips * pip_value)

        # Round to valid lot size
        position_size = round(position_size, 2)

        # Enforce limits
        position_size = max(0.01, min(position_size, 10.0))

        return position_size

    def manage_exit(self, position: Dict, current_price: float,
                    features: Dict[str, float]) -> Dict[str, Any]:
        """
        Manage exit for existing position.

        Args:
            position: Current position dict
            current_price: Current market price
            features: Current market features

        Returns:
            Dict with exit decision
        """
        result = {
            "exit": False,
            "reason": "",
            "new_sl": None,
            "new_tp": None
        }

        entry_price = position["entry_price"]
        direction = position["direction"]
        stop_loss = position["stop_loss"]
        take_profit = position["take_profit"]

        # Calculate current R multiple
        if direction == "LONG":
            current_pnl = current_price - entry_price
            risk = entry_price - stop_loss
        else:
            current_pnl = entry_price - current_price
            risk = stop_loss - entry_price

        r_multiple = current_pnl / risk if risk != 0 else 0

        # Move to breakeven
        if self.config.scale_out_enabled and r_multiple >= self.config.breakeven_activation:
            if direction == "LONG" and stop_loss < entry_price:
                result["new_sl"] = entry_price
                result["reason"] = "Moved to breakeven"
            elif direction == "SHORT" and stop_loss > entry_price:
                result["new_sl"] = entry_price
                result["reason"] = "Moved to breakeven"

        # Trailing stop
        if self.config.trailing_stop_enabled and r_multiple >= self.config.trailing_stop_activation:
            atr = features.get("atr_14", current_price * 0.01)

            if direction == "LONG":
                new_trailing_sl = current_price - 2 * atr
                if new_trailing_sl > stop_loss:
                    result["new_sl"] = new_trailing_sl
                    result["reason"] = "Trailing stop adjusted"
            else:
                new_trailing_sl = current_price + 2 * atr
                if new_trailing_sl < stop_loss:
                    result["new_sl"] = new_trailing_sl
                    result["reason"] = "Trailing stop adjusted"

        return result

    def reset_daily(self):
        """Reset daily stats."""
        self.daily_pnl = 0.0
        self.is_paused = False
        self.pause_reason = ""

    def get_status(self) -> Dict[str, Any]:
        """Get strategy status."""
        return {
            "name": self.config.name,
            "risk_mode": self.config.risk_mode.value,
            "positions": len(self.positions),
            "daily_pnl": self.daily_pnl,
            "is_paused": self.is_paused,
            "pause_reason": self.pause_reason
        }


# Pre-defined strategy configurations
CONSERVATIVE_CONFIG = StrategyConfig(
    name="Conservative",
    description="Low-risk strategy for capital preservation",
    risk_mode=RiskMode.CONSERVATIVE,
    min_confidence=0.60,
    min_quality_score=65,
    max_positions=1,
    trailing_stop_enabled=True
)

BALANCED_CONFIG = StrategyConfig(
    name="Balanced",
    description="Balanced risk/reward strategy",
    risk_mode=RiskMode.MODERATE,
    min_confidence=0.55,
    min_quality_score=50,
    max_positions=2,
    trailing_stop_enabled=True
)

AGGRESSIVE_CONFIG = StrategyConfig(
    name="Aggressive",
    description="Higher risk for experienced traders",
    risk_mode=RiskMode.AGGRESSIVE,
    min_confidence=0.52,
    min_quality_score=40,
    max_positions=3,
    trailing_stop_enabled=True,
    scale_in_enabled=True
)
