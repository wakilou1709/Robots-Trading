"""
Global Risk Manager
Manages risk across all trading systems (Forex, Gold, Crypto, Binary, Indices)
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SystemState:
    """State of a single trading system"""
    name: str
    active: bool = False
    balance: float = 0.0
    daily_pnl: float = 0.0
    open_positions: int = 0
    open_exposure: float = 0.0
    trades_today: int = 0
    wins_today: int = 0
    losses_today: int = 0
    consecutive_losses: int = 0
    last_trade_time: Optional[datetime] = None
    max_drawdown_today: float = 0.0


@dataclass
class RiskLimits:
    """Risk limits configuration"""
    max_total_exposure_pct: float = 20.0      # Max % of capital at risk
    max_system_exposure_pct: float = 10.0     # Max % per system
    max_daily_loss_pct: float = 5.0           # Max daily loss %
    max_drawdown_pct: float = 15.0            # Max drawdown before stop
    max_correlation_exposure: float = 30.0    # Max correlated exposure %
    max_consecutive_losses: int = 5           # Stop after X losses
    cooldown_minutes: int = 30                # Cooldown after max losses
    max_trades_per_day: int = 50              # Total trades across systems
    max_trades_per_system: int = 15           # Max trades per system


class GlobalRiskManager:
    """
    Centralized risk management for all trading systems

    Features:
    - Real-time exposure monitoring
    - Correlation-based risk limits
    - Drawdown protection
    - Cross-system position limits
    - Emergency stop functionality
    """

    # Correlation matrix between systems
    CORRELATION_MATRIX = {
        ('forex', 'gold'): 0.3,
        ('forex', 'indices'): 0.5,
        ('forex', 'crypto'): 0.2,
        ('gold', 'indices'): 0.4,
        ('gold', 'crypto'): 0.3,
        ('indices', 'crypto'): 0.4,
        ('binary', 'forex'): 0.8,    # Binary uses forex pairs
        ('binary', 'indices'): 0.3,
    }

    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.total_capital = initial_capital
        self.limits = RiskLimits()

        # System states
        self.systems: Dict[str, SystemState] = {
            'forex': SystemState(name='forex'),
            'gold': SystemState(name='gold'),
            'crypto': SystemState(name='crypto'),
            'binary': SystemState(name='binary'),
            'indices': SystemState(name='indices')
        }

        # Global state
        self.emergency_stop = False
        self.trading_paused = False
        self.pause_until: Optional[datetime] = None

        # History
        self.daily_pnl_history: List[Dict] = []
        self.risk_events: List[Dict] = []

        # Lock for thread safety
        self._lock = threading.Lock()

        # Start monitoring thread
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_running = False

    def start_monitoring(self):
        """Start background risk monitoring"""
        self._monitor_running = True
        self._monitor_thread.start()
        logger.info("Risk monitoring started")

    def stop_monitoring(self):
        """Stop background monitoring"""
        self._monitor_running = False
        if self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5)
        logger.info("Risk monitoring stopped")

    def _monitor_loop(self):
        """Background monitoring loop"""
        while self._monitor_running:
            try:
                self._check_all_limits()
                time.sleep(5)  # Check every 5 seconds
            except Exception as e:
                logger.error(f"Monitor error: {e}")

    def update_system_state(self, system: str, state: Dict[str, Any]):
        """Update state for a trading system"""
        with self._lock:
            if system not in self.systems:
                logger.warning(f"Unknown system: {system}")
                return

            sys_state = self.systems[system]
            sys_state.active = state.get('active', sys_state.active)
            sys_state.balance = state.get('balance', sys_state.balance)
            sys_state.daily_pnl = state.get('daily_pnl', sys_state.daily_pnl)
            sys_state.open_positions = state.get('open_positions', sys_state.open_positions)
            sys_state.open_exposure = state.get('open_exposure', sys_state.open_exposure)
            sys_state.trades_today = state.get('trades_today', sys_state.trades_today)
            sys_state.wins_today = state.get('wins_today', sys_state.wins_today)
            sys_state.losses_today = state.get('losses_today', sys_state.losses_today)
            sys_state.consecutive_losses = state.get('consecutive_losses', sys_state.consecutive_losses)

            if state.get('last_trade_time'):
                sys_state.last_trade_time = datetime.fromisoformat(state['last_trade_time'])

            # Update max drawdown
            if sys_state.daily_pnl < sys_state.max_drawdown_today:
                sys_state.max_drawdown_today = sys_state.daily_pnl

    def can_trade(self, system: str, trade_size: float = 0.0) -> tuple:
        """
        Check if a system is allowed to trade

        Returns:
            (allowed: bool, reason: str)
        """
        with self._lock:
            # Emergency stop
            if self.emergency_stop:
                return False, "EMERGENCY_STOP"

            # Trading paused
            if self.trading_paused:
                if self.pause_until and datetime.now() < self.pause_until:
                    return False, f"PAUSED_UNTIL_{self.pause_until.isoformat()}"
                else:
                    self.trading_paused = False

            if system not in self.systems:
                return False, "UNKNOWN_SYSTEM"

            sys_state = self.systems[system]

            # System not active
            if not sys_state.active:
                return False, "SYSTEM_INACTIVE"

            # Max trades per system
            if sys_state.trades_today >= self.limits.max_trades_per_system:
                return False, "MAX_TRADES_SYSTEM"

            # Total trades
            total_trades = sum(s.trades_today for s in self.systems.values())
            if total_trades >= self.limits.max_trades_per_day:
                return False, "MAX_TRADES_TOTAL"

            # Consecutive losses
            if sys_state.consecutive_losses >= self.limits.max_consecutive_losses:
                return False, "MAX_CONSECUTIVE_LOSSES"

            # Daily loss limit
            total_daily_pnl = sum(s.daily_pnl for s in self.systems.values())
            daily_loss_pct = abs(min(0, total_daily_pnl)) / self.total_capital * 100
            if daily_loss_pct >= self.limits.max_daily_loss_pct:
                return False, "MAX_DAILY_LOSS"

            # Exposure limits
            total_exposure = sum(s.open_exposure for s in self.systems.values())
            total_exposure_pct = total_exposure / self.total_capital * 100

            if total_exposure_pct + (trade_size / self.total_capital * 100) > self.limits.max_total_exposure_pct:
                return False, "MAX_TOTAL_EXPOSURE"

            # System exposure
            system_exposure_pct = (sys_state.open_exposure + trade_size) / self.total_capital * 100
            if system_exposure_pct > self.limits.max_system_exposure_pct:
                return False, "MAX_SYSTEM_EXPOSURE"

            # Correlation check
            correlated_exposure = self._calculate_correlated_exposure(system)
            if correlated_exposure > self.limits.max_correlation_exposure:
                return False, "MAX_CORRELATION_EXPOSURE"

            # Drawdown check
            total_drawdown = sum(s.max_drawdown_today for s in self.systems.values())
            drawdown_pct = abs(total_drawdown) / self.total_capital * 100
            if drawdown_pct >= self.limits.max_drawdown_pct:
                return False, "MAX_DRAWDOWN"

            return True, "OK"

    def _calculate_correlated_exposure(self, system: str) -> float:
        """Calculate correlated exposure for a system"""
        sys_state = self.systems[system]
        correlated_exposure = sys_state.open_exposure

        for other_system, other_state in self.systems.items():
            if other_system == system:
                continue

            # Get correlation
            pair = tuple(sorted([system, other_system]))
            correlation = self.CORRELATION_MATRIX.get(pair, 0.0)

            # Add correlated exposure
            correlated_exposure += other_state.open_exposure * correlation

        return correlated_exposure / self.total_capital * 100

    def _check_all_limits(self):
        """Check all risk limits and take action if needed"""
        with self._lock:
            # Calculate totals
            total_pnl = sum(s.daily_pnl for s in self.systems.values())
            total_exposure = sum(s.open_exposure for s in self.systems.values())
            total_trades = sum(s.trades_today for s in self.systems.values())

            # Daily loss check
            if total_pnl < -self.total_capital * self.limits.max_daily_loss_pct / 100:
                self._trigger_emergency("MAX_DAILY_LOSS_REACHED")
                return

            # Drawdown check
            for sys_name, sys_state in self.systems.items():
                if sys_state.max_drawdown_today < -self.total_capital * self.limits.max_drawdown_pct / 100:
                    self._pause_system(sys_name, "MAX_DRAWDOWN")

    def _trigger_emergency(self, reason: str):
        """Trigger emergency stop"""
        self.emergency_stop = True
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': 'EMERGENCY_STOP',
            'reason': reason
        }
        self.risk_events.append(event)
        logger.critical(f"EMERGENCY STOP: {reason}")

    def _pause_system(self, system: str, reason: str):
        """Pause a specific system"""
        if system in self.systems:
            self.systems[system].active = False
            event = {
                'timestamp': datetime.now().isoformat(),
                'type': 'SYSTEM_PAUSED',
                'system': system,
                'reason': reason
            }
            self.risk_events.append(event)
            logger.warning(f"System {system} paused: {reason}")

    def emergency_stop_all(self):
        """Emergency stop all trading"""
        with self._lock:
            self.emergency_stop = True
            for system in self.systems.values():
                system.active = False
            logger.critical("EMERGENCY STOP ALL SYSTEMS")

    def resume_trading(self):
        """Resume trading after emergency stop"""
        with self._lock:
            self.emergency_stop = False
            self.trading_paused = False
            logger.info("Trading resumed")

    def pause_trading(self, minutes: int = 30):
        """Temporarily pause all trading"""
        with self._lock:
            self.trading_paused = True
            self.pause_until = datetime.now() + timedelta(minutes=minutes)
            logger.info(f"Trading paused for {minutes} minutes")

    def get_risk_summary(self) -> Dict[str, Any]:
        """Get current risk summary"""
        with self._lock:
            total_pnl = sum(s.daily_pnl for s in self.systems.values())
            total_exposure = sum(s.open_exposure for s in self.systems.values())
            total_trades = sum(s.trades_today for s in self.systems.values())
            total_wins = sum(s.wins_today for s in self.systems.values())
            total_losses = sum(s.losses_today for s in self.systems.values())

            # Calculate risk score (A-F)
            risk_score = self._calculate_risk_score()

            return {
                'emergency_stop': self.emergency_stop,
                'trading_paused': self.trading_paused,
                'total_capital': self.total_capital,
                'total_pnl': total_pnl,
                'total_pnl_pct': total_pnl / self.total_capital * 100,
                'total_exposure': total_exposure,
                'total_exposure_pct': total_exposure / self.total_capital * 100,
                'total_trades': total_trades,
                'win_rate': total_wins / max(1, total_wins + total_losses) * 100,
                'active_systems': sum(1 for s in self.systems.values() if s.active),
                'risk_score': risk_score,
                'systems': {
                    name: {
                        'active': s.active,
                        'balance': s.balance,
                        'daily_pnl': s.daily_pnl,
                        'exposure': s.open_exposure,
                        'trades': s.trades_today,
                        'consecutive_losses': s.consecutive_losses
                    }
                    for name, s in self.systems.items()
                },
                'limits': {
                    'max_exposure': self.limits.max_total_exposure_pct,
                    'max_daily_loss': self.limits.max_daily_loss_pct,
                    'max_drawdown': self.limits.max_drawdown_pct
                },
                'recent_events': self.risk_events[-10:]
            }

    def _calculate_risk_score(self) -> str:
        """Calculate risk score from A (best) to F (worst)"""
        total_pnl = sum(s.daily_pnl for s in self.systems.values())
        total_exposure = sum(s.open_exposure for s in self.systems.values())
        total_consecutive = max(s.consecutive_losses for s in self.systems.values())

        score = 100

        # PnL impact
        pnl_pct = total_pnl / self.total_capital * 100
        if pnl_pct < -3:
            score -= 30
        elif pnl_pct < -1:
            score -= 15
        elif pnl_pct > 2:
            score += 10

        # Exposure impact
        exp_pct = total_exposure / self.total_capital * 100
        if exp_pct > 15:
            score -= 25
        elif exp_pct > 10:
            score -= 15
        elif exp_pct < 5:
            score += 10

        # Consecutive losses impact
        if total_consecutive >= 4:
            score -= 30
        elif total_consecutive >= 2:
            score -= 10

        # Emergency/pause status
        if self.emergency_stop:
            score = 0
        elif self.trading_paused:
            score -= 20

        # Convert to letter grade
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'

    def reset_daily(self):
        """Reset daily statistics (call at start of new trading day)"""
        with self._lock:
            for system in self.systems.values():
                # Save yesterday's PnL
                self.daily_pnl_history.append({
                    'date': (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                    'system': system.name,
                    'pnl': system.daily_pnl
                })

                # Reset
                system.daily_pnl = 0.0
                system.trades_today = 0
                system.wins_today = 0
                system.losses_today = 0
                system.consecutive_losses = 0
                system.max_drawdown_today = 0.0

            # Reset emergency/pause if applicable
            self.trading_paused = False
            self.pause_until = None

            logger.info("Daily statistics reset")


# Global instance
risk_manager = GlobalRiskManager()


def get_risk_manager() -> GlobalRiskManager:
    """Get global risk manager instance"""
    return risk_manager
