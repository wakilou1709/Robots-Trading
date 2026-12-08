"""
Backtesting Engine
==================
Professional backtesting framework with:
- Realistic spread and slippage simulation
- Commission costs
- Position sizing
- Risk management
- Walk-forward optimization
- Monte Carlo analysis
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import logging
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TradeType(Enum):
    BUY = 'BUY'
    SELL = 'SELL'


@dataclass
class Trade:
    """Represents a completed trade."""
    entry_time: datetime
    exit_time: datetime
    trade_type: TradeType
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pips: float
    commission: float
    slippage: float
    duration_bars: int
    max_favorable: float
    max_adverse: float
    exit_reason: str


@dataclass
class Position:
    """Represents an open position."""
    entry_time: datetime
    trade_type: TradeType
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float
    entry_bar: int
    # Tracking fields for advanced trade management
    highest_price: float = 0.0
    lowest_price: float = float('inf')
    original_stop_loss: float = 0.0
    trailing_active: bool = False
    original_size: float = 0.0
    partial_tp_taken: bool = False
    entry_regime: int = 1


    # Per-symbol cost overrides
    # pip_size: price movement per pip (0.0001 for forex, 0.10 for gold, etc.)
    # pip_value_usd: USD value of 1 pip per 1 standard lot
    #   Forex: 100,000 units * 0.0001 = $10/pip
    #   Gold:  100 oz * $0.10 = $10/pip
    #   BTC:   1 BTC * $1.00 = $1/pip
SYMBOL_COSTS = {
    'EURUSD': {'spread_pips': 1.2, 'commission_per_lot': 7.0, 'slippage_pips': 0.5, 'pip_size': 0.0001, 'pip_value_usd': 10.0},
    'GBPUSD': {'spread_pips': 1.5, 'commission_per_lot': 7.0, 'slippage_pips': 0.7, 'pip_size': 0.0001, 'pip_value_usd': 10.0},
    'USDJPY': {'spread_pips': 1.3, 'commission_per_lot': 7.0, 'slippage_pips': 0.5, 'pip_size': 0.01, 'pip_value_usd': 10.0},
    'AUDUSD': {'spread_pips': 1.5, 'commission_per_lot': 7.0, 'slippage_pips': 0.6, 'pip_size': 0.0001, 'pip_value_usd': 10.0},
    'USDCAD': {'spread_pips': 1.8, 'commission_per_lot': 7.0, 'slippage_pips': 0.7, 'pip_size': 0.0001, 'pip_value_usd': 10.0},
    'XAUUSD': {'spread_pips': 3.0, 'commission_per_lot': 10.0, 'slippage_pips': 1.5, 'pip_size': 0.10, 'pip_value_usd': 10.0},
    'XAGUSD': {'spread_pips': 5.0, 'commission_per_lot': 10.0, 'slippage_pips': 2.0, 'pip_size': 0.01, 'pip_value_usd': 50.0},
    'US500': {'spread_pips': 0.5, 'commission_per_lot': 5.0, 'slippage_pips': 0.3, 'pip_size': 0.01, 'pip_value_usd': 10.0},
    'BTCUSD': {'spread_pips': 50.0, 'commission_per_lot': 0.0, 'slippage_pips': 20.0, 'pip_size': 1.0, 'pip_value_usd': 1.0},
    # Crypto au comptant (Binance spot). Trois differences avec le forex :
    #  - commission_pct : 0,1 % du notionnel PAR COTE (frais Binance spot).
    #    Un montant fixe par lot n'a pas de sens quand le BTC passe de 30 000
    #    a 100 000 $ ; sans ces frais, des strategies perdantes passaient
    #    pour gagnantes.
    #  - max_leverage 1 : au comptant on n'engage pas plus que son capital.
    #  - units_per_lot : unites de la crypto dans un « lot » du moteur.
    # pip_value_usd = pip_size x units_per_lot (ETH valait 1.0 au lieu de
    # 0.10 : chaque gain et perte etait gonfle d'un facteur 10).
    'BTCUSDT': {'spread_pips': 50.0, 'commission_per_lot': 0.0, 'slippage_pips': 20.0, 'pip_size': 1.0, 'pip_value_usd': 1.0,
                'commission_pct': 0.001, 'max_leverage': 1.0, 'units_per_lot': 1.0},
    'ETHUSDT': {'spread_pips': 3.0, 'commission_per_lot': 0.0, 'slippage_pips': 2.0, 'pip_size': 0.10, 'pip_value_usd': 0.10,
                'commission_pct': 0.001, 'max_leverage': 1.0, 'units_per_lot': 1.0},
    'SOLUSDT': {'spread_pips': 2.0, 'commission_per_lot': 0.0, 'slippage_pips': 2.0, 'pip_size': 0.01, 'pip_value_usd': 0.10,
                'commission_pct': 0.001, 'max_leverage': 1.0, 'units_per_lot': 10.0},
    'BNBUSDT': {'spread_pips': 2.0, 'commission_per_lot': 0.0, 'slippage_pips': 2.0, 'pip_size': 0.10, 'pip_value_usd': 0.10,
                'commission_pct': 0.001, 'max_leverage': 1.0, 'units_per_lot': 1.0},
}


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    # Capital
    initial_capital: float = 10000.0
    leverage: float = 100.0

    # Costs (defaults, overridden per-symbol via SYMBOL_COSTS)
    spread_pips: float = 1.5  # Average spread (conservative default)
    commission_per_lot: float = 7.0  # Round trip commission
    slippage_pips: float = 0.8  # Average slippage (conservative default)

    # Risk management
    risk_per_trade: float = 0.02  # 2% risk per trade
    max_positions: int = 1
    max_daily_loss: float = 0.05  # 5% max daily loss

    # Position sizing
    fixed_lot_size: Optional[float] = None  # If set, use fixed size
    min_lot_size: float = 0.01
    max_lot_size: float = 10.0

    # Exits
    default_sl_atr: float = 2.0  # SL at 2x ATR
    default_tp_atr: float = 3.0  # TP at 3x ATR
    max_holding_bars: int = 100  # Max bars to hold

    # Filters
    min_quality_score: int = 50
    allowed_regimes: List[int] = field(default_factory=lambda: [0, 1, 2])  # Exclude CHOPPY

    # Trailing stop (disabled by default)
    trailing_stop_enabled: bool = False
    trailing_activation_atr: float = 1.0  # Activate after 1 ATR profit
    trailing_distance_atr: float = 1.0  # Trail at 1 ATR distance

    # Confidence-based position sizing (disabled by default)
    confidence_sizing_enabled: bool = False
    kelly_fraction: float = 0.5  # Half-Kelly

    # Partial take profit (disabled by default)
    partial_tp_enabled: bool = False
    partial_tp_atr: float = 1.0  # Take partial at 1 ATR profit
    partial_tp_fraction: float = 0.5  # Close 50% of position
    breakeven_after_partial: bool = True  # Move SL to breakeven after partial TP

    # Session-end exit (disabled by default)
    session_end_exit_enabled: bool = False
    session_end_hour: int = 21  # UTC hour to exit
    session_end_min_bars: int = 4  # Min bars held before session exit

    # Regime-change exit (disabled by default)
    regime_change_exit_enabled: bool = False

    # Session filter (disabled by default)
    session_filter_enabled: bool = False
    allowed_hours: Optional[List[int]] = None

    # Dynamic slippage (off by default for backward compat)
    dynamic_slippage_enabled: bool = False
    atr_median_window: int = 100      # Rolling median for "normal" ATR
    vol_ratio_floor: float = 0.5      # Min slippage multiplier
    vol_ratio_cap: float = 3.0        # Max slippage multiplier (3x during crisis)
    spread_vol_sensitivity: float = 0.8  # Spread widens less aggressively
    spread_vol_cap: float = 2.5       # Max spread multiplier


@dataclass
class BacktestResult:
    """Backtesting results."""
    # Performance
    total_return: float
    total_return_pct: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int  # bars

    # Trade stats
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_rr: float  # Average risk/reward
    expectancy: float

    # Risk metrics
    var_95: float  # Value at Risk 95%
    cvar_95: float  # Conditional VaR
    calmar_ratio: float
    ulcer_index: float

    # Time analysis
    avg_trade_duration: float
    max_consecutive_wins: int
    max_consecutive_losses: int

    # Costs
    total_commission: float
    total_slippage: float

    # Raw data
    trades: List[Trade]
    equity_curve: pd.Series
    drawdown_curve: pd.Series


class BacktestEngine:
    """
    Professional backtesting engine.
    """

    def __init__(self, config: BacktestConfig = None):
        """
        Initialize backtesting engine.

        Args:
            config: Backtesting configuration
        """
        self.config = config or BacktestConfig()
        self.reset()

    def reset(self):
        """Reset backtester state."""
        self.capital = self.config.initial_capital
        self.equity = self.config.initial_capital
        self.position: Optional[Position] = None
        self.trades: List[Trade] = []
        self.equity_history: List[Tuple[datetime, float]] = []
        self.daily_pnl: Dict[str, float] = {}
        self.pip_value_usd: float = 10.0  # default, overridden in run()
        self.commission_pct: float = 0.0     # par cote, sur le notionnel
        self.units_per_lot: float = 1.0
        self.max_leverage: Optional[float] = None

    def run(self, df: pd.DataFrame,
            signals: pd.DataFrame,
            symbol: str = 'EURUSD') -> BacktestResult:
        """
        Run backtest on historical data.

        Args:
            df: OHLCV DataFrame with datetime index
            signals: DataFrame with columns: direction, quality, regime
            symbol: Trading symbol

        Returns:
            BacktestResult with full analysis
        """
        self.reset()

        # Ensure aligned indices
        df = df.copy()
        signals = signals.reindex(df.index)

        # Calculate ATR for position sizing
        df['atr'] = self._calculate_atr(df)

        # Pre-compute rolling ATR median for dynamic slippage
        if self.config.dynamic_slippage_enabled:
            df['atr_median'] = df['atr'].rolling(
                self.config.atr_median_window, min_periods=20
            ).median()

        # Apply per-symbol cost overrides
        symbol_costs = SYMBOL_COSTS.get(symbol, {})
        if symbol_costs:
            self.config.spread_pips = symbol_costs.get('spread_pips', self.config.spread_pips)
            self.config.commission_per_lot = symbol_costs.get('commission_per_lot', self.config.commission_per_lot)
            self.config.slippage_pips = symbol_costs.get('slippage_pips', self.config.slippage_pips)

        # Get pip size and pip value from symbol config (falls back to forex defaults)
        pip_value = symbol_costs.get('pip_size', 0.0001 if 'JPY' not in symbol else 0.01)
        self.pip_value_usd = symbol_costs.get('pip_value_usd', 10.0)
        self.commission_pct = symbol_costs.get('commission_pct', 0.0)
        self.units_per_lot = symbol_costs.get('units_per_lot', 1.0)
        self.max_leverage = symbol_costs.get('max_leverage')

        logger.info(f"Running backtest on {len(df)} bars...")

        for i in range(len(df)):
            bar_time = df.index[i]
            bar = df.iloc[i]

            # Record equity
            self.equity_history.append((bar_time, self.equity))

            # Check daily loss limit
            date_str = bar_time.strftime('%Y-%m-%d')
            daily_pnl = self.daily_pnl.get(date_str, 0)
            if daily_pnl < -self.config.max_daily_loss * self.config.initial_capital:
                continue  # Skip trading for this day

            # Manage existing position
            if self.position is not None:
                sig = signals.iloc[i] if i < len(signals) else None
                self._manage_position(bar, i, pip_value, date_str, sig)

            # Check for new signal
            if self.position is None and i < len(signals):
                signal = signals.iloc[i]
                self._check_entry(signal, bar, i, pip_value)

        # Close any remaining position
        if self.position is not None:
            last_bar = df.iloc[-1]
            self._close_position(last_bar, len(df)-1, pip_value, 'end_of_data',
                                df.index[-1].strftime('%Y-%m-%d'))

        # Calculate results
        return self._calculate_results(df)

    def _check_entry(self, signal: pd.Series, bar: pd.Series,
                     bar_idx: int, pip_value: float):
        """Check if we should enter a trade."""
        # Session filter
        if self.config.session_filter_enabled and self.config.allowed_hours is not None:
            current_hour = bar.name.hour if hasattr(bar.name, 'hour') else 0
            if current_hour not in self.config.allowed_hours:
                return

        direction = signal.get('direction', 1)  # Default HOLD
        quality = signal.get('quality', 0)
        regime = signal.get('regime', 1)

        # Apply filters
        if quality < self.config.min_quality_score:
            return
        if regime not in self.config.allowed_regimes:
            return
        if direction == 1:  # HOLD
            return

        # Determine trade type
        trade_type = TradeType.BUY if direction == 2 else TradeType.SELL

        # Calculate entry price with slippage
        spread, slippage = self._get_dynamic_costs(bar, pip_value)

        if trade_type == TradeType.BUY:
            entry_price = bar['close'] + spread / 2 + slippage
        else:
            entry_price = bar['close'] - spread / 2 - slippage

        # Calculate SL/TP
        atr = bar['atr']
        if pd.isna(atr) or atr <= 0:
            return  # No valid ATR — skip trade
        if trade_type == TradeType.BUY:
            stop_loss = entry_price - self.config.default_sl_atr * atr
            take_profit = entry_price + self.config.default_tp_atr * atr
        else:
            stop_loss = entry_price + self.config.default_sl_atr * atr
            take_profit = entry_price - self.config.default_tp_atr * atr

        # Calculate position size
        risk_amount = self.equity * self.config.risk_per_trade

        # Confidence-based sizing (Kelly criterion)
        if self.config.confidence_sizing_enabled:
            # Map quality (50-100) to win probability (0.52-0.70)
            win_prob = 0.52 + (quality - 50) / 50 * 0.18
            win_prob = max(0.52, min(0.70, win_prob))
            # Assume R:R = TP/SL ratio as the payoff
            b = self.config.default_tp_atr / self.config.default_sl_atr
            q = 1.0 - win_prob
            kelly = (win_prob * b - q) / b
            kelly = max(0.0, kelly)
            # Scale risk: 0.5x to 1.5x base risk
            sizing_multiplier = 0.5 + kelly * self.config.kelly_fraction
            sizing_multiplier = max(0.5, min(1.5, sizing_multiplier))
            risk_amount *= sizing_multiplier

        sl_pips = abs(entry_price - stop_loss) / pip_value
        size = self._calculate_position_size(risk_amount, sl_pips)

        # Au comptant, le notionnel ne depasse pas le capital.
        if self.max_leverage:
            notional_per_lot = entry_price * self.units_per_lot
            if notional_per_lot > 0:
                cap = self.equity * self.max_leverage / notional_per_lot
                size = min(size, int(cap * 100) / 100)

        if size < self.config.min_lot_size:
            return  # Position too small

        # Skip trade if min lot size forces risk beyond 1.5x budget
        # (prevents outsized losses when ATR is very high, e.g. COVID)
        if size == self.config.min_lot_size:
            actual_risk = sl_pips * self.pip_value_usd * size
            if actual_risk > risk_amount * 1.5:
                return  # Actual risk too far above budget

        # Open position with tracking fields
        self.position = Position(
            entry_time=bar.name,
            trade_type=trade_type,
            entry_price=entry_price,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_bar=bar_idx,
            highest_price=entry_price if trade_type == TradeType.BUY else float('inf'),
            lowest_price=entry_price if trade_type == TradeType.SELL else float('inf'),
            original_stop_loss=stop_loss,
            original_size=size,
            entry_regime=regime,
        )

    def _manage_position(self, bar: pd.Series, bar_idx: int,
                        pip_value: float, date_str: str,
                        signal: pd.Series = None):
        """Manage open position - check for exit conditions."""
        pos = self.position
        bars_held = bar_idx - pos.entry_bar
        atr = bar.get('atr', 0)
        if pd.isna(atr) or atr <= 0:
            atr = abs(pos.entry_price - pos.original_stop_loss) / self.config.default_sl_atr

        # 1. Update price tracking
        if pos.trade_type == TradeType.BUY:
            pos.highest_price = max(pos.highest_price, bar['high'])
        else:
            pos.lowest_price = min(pos.lowest_price, bar['low'])

        # 2. Session-end exit
        if self.config.session_end_exit_enabled:
            bar_hour = bar.name.hour if hasattr(bar.name, 'hour') else 0
            if bar_hour >= self.config.session_end_hour and bars_held >= self.config.session_end_min_bars:
                self._close_position(bar, bar_idx, pip_value, 'session_end', date_str)
                return

        # 3. Regime-change exit (TRENDING→other or VOLATILE→other)
        if self.config.regime_change_exit_enabled and signal is not None:
            current_regime = signal.get('regime', pos.entry_regime)
            if pos.entry_regime == 0 and current_regime != 0:  # Was TRENDING, now not
                self._close_position(bar, bar_idx, pip_value, 'regime_change', date_str)
                return
            if pos.entry_regime == 2 and current_regime != 2:  # Was VOLATILE, now not
                self._close_position(bar, bar_idx, pip_value, 'regime_change', date_str)
                return

        # 4. Partial take profit
        if self.config.partial_tp_enabled and not pos.partial_tp_taken:
            if pos.trade_type == TradeType.BUY:
                profit_atr = (bar['high'] - pos.entry_price) / atr if atr > 0 else 0
            else:
                profit_atr = (pos.entry_price - bar['low']) / atr if atr > 0 else 0

            if profit_atr >= self.config.partial_tp_atr:
                self._partial_close(bar, bar_idx, pip_value, date_str,
                                   self.config.partial_tp_fraction)
                if self.position is None:
                    return  # Fully closed (remainder too small)
                # Move SL to breakeven after partial TP
                if self.config.breakeven_after_partial:
                    pos.stop_loss = pos.entry_price

        # 5. Trailing stop
        if self.config.trailing_stop_enabled:
            trail_dist = self.config.trailing_distance_atr

            if pos.trade_type == TradeType.BUY:
                profit_atr = (pos.highest_price - pos.entry_price) / atr if atr > 0 else 0
                if profit_atr >= self.config.trailing_activation_atr:
                    new_sl = pos.highest_price - trail_dist * atr
                    if new_sl > pos.stop_loss:  # Only tighten, never loosen
                        pos.stop_loss = new_sl
                        pos.trailing_active = True
            else:
                profit_atr = (pos.entry_price - pos.lowest_price) / atr if atr > 0 else 0
                if profit_atr >= self.config.trailing_activation_atr:
                    new_sl = pos.lowest_price + trail_dist * atr
                    if new_sl < pos.stop_loss:  # Only tighten, never loosen
                        pos.stop_loss = new_sl
                        pos.trailing_active = True

        # 6. Check SL/TP
        if pos.trade_type == TradeType.BUY:
            if bar['low'] <= pos.stop_loss:
                reason = 'trailing_stop' if pos.trailing_active else 'stop_loss'
                self._close_position(bar, bar_idx, pip_value, reason,
                                    date_str, exit_price=pos.stop_loss)
                return
            # TP always active (even with trailing) — lets winners reach full target
            if bar['high'] >= pos.take_profit:
                self._close_position(bar, bar_idx, pip_value, 'take_profit',
                                    date_str, exit_price=pos.take_profit)
                return
        else:
            if bar['high'] >= pos.stop_loss:
                reason = 'trailing_stop' if pos.trailing_active else 'stop_loss'
                self._close_position(bar, bar_idx, pip_value, reason,
                                    date_str, exit_price=pos.stop_loss)
                return
            if bar['low'] <= pos.take_profit:
                self._close_position(bar, bar_idx, pip_value, 'take_profit',
                                    date_str, exit_price=pos.take_profit)
                return

        # 7. Check max holding time
        if bars_held >= self.config.max_holding_bars:
            self._close_position(bar, bar_idx, pip_value, 'timeout', date_str)

    def _close_position(self, bar: pd.Series, bar_idx: int,
                       pip_value: float, reason: str, date_str: str,
                       exit_price: float = None):
        """Close the current position."""
        pos = self.position

        # Calculate exit price
        spread, slippage = self._get_dynamic_costs(bar, pip_value)
        if exit_price is None:
            if pos.trade_type == TradeType.BUY:
                exit_price = bar['close'] - spread / 2 - slippage
            else:
                exit_price = bar['close'] + spread / 2 + slippage

        # Calculate P&L
        if pos.trade_type == TradeType.BUY:
            pnl_pips = (exit_price - pos.entry_price) / pip_value
        else:
            pnl_pips = (pos.entry_price - exit_price) / pip_value

        # Calculate monetary P&L
        pnl = pnl_pips * self.pip_value_usd * pos.size

        # Subtract commission
        commission = self.config.commission_per_lot * pos.size
        commission += self._pct_commission(pos.entry_price, exit_price, pos.size)
        pnl -= commission

        # Slippage cost for reporting (use actual dynamic slippage)
        slippage_cost = (slippage / pip_value) * self.pip_value_usd * pos.size

        # Update equity
        self.equity += pnl
        self.daily_pnl[date_str] = self.daily_pnl.get(date_str, 0) + pnl

        # Record trade
        trade = Trade(
            entry_time=pos.entry_time,
            exit_time=bar.name,
            trade_type=pos.trade_type,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            pnl=pnl,
            pnl_pips=pnl_pips,
            commission=commission,
            slippage=slippage_cost,
            duration_bars=bar_idx - pos.entry_bar,
            max_favorable=0,  # Would need to track during trade
            max_adverse=0,
            exit_reason=reason
        )
        self.trades.append(trade)

        self.position = None

    def _partial_close(self, bar: pd.Series, bar_idx: int,
                       pip_value: float, date_str: str, fraction: float):
        """Close a fraction of the current position (partial take profit)."""
        pos = self.position
        close_size = round(pos.size * fraction, 2)

        # If remainder would be too small, close fully
        remaining = round(pos.size - close_size, 2)
        if remaining < self.config.min_lot_size:
            self._close_position(bar, bar_idx, pip_value, 'partial_tp', date_str)
            return

        # Calculate partial exit price
        spread, slippage = self._get_dynamic_costs(bar, pip_value)
        if pos.trade_type == TradeType.BUY:
            exit_price = bar['close'] - spread / 2 - slippage
            pnl_pips = (exit_price - pos.entry_price) / pip_value
        else:
            exit_price = bar['close'] + spread / 2 + slippage
            pnl_pips = (pos.entry_price - exit_price) / pip_value

        # Calculate monetary P&L for partial size
        pnl = pnl_pips * self.pip_value_usd * close_size
        commission = self.config.commission_per_lot * close_size
        commission += self._pct_commission(pos.entry_price, exit_price, close_size)
        pnl -= commission
        slippage_cost = (slippage / pip_value) * self.pip_value_usd * close_size

        # Update equity
        self.equity += pnl
        self.daily_pnl[date_str] = self.daily_pnl.get(date_str, 0) + pnl

        # Record partial trade
        trade = Trade(
            entry_time=pos.entry_time,
            exit_time=bar.name,
            trade_type=pos.trade_type,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=close_size,
            pnl=pnl,
            pnl_pips=pnl_pips,
            commission=commission,
            slippage=slippage_cost,
            duration_bars=bar_idx - pos.entry_bar,
            max_favorable=0,
            max_adverse=0,
            exit_reason='partial_tp'
        )
        self.trades.append(trade)

        # Reduce position size
        pos.size = remaining
        pos.partial_tp_taken = True

    def _pct_commission(self, entry_price: float, exit_price: float, size: float) -> float:
        """Frais proportionnels, a l'entree ET a la sortie."""
        if not self.commission_pct:
            return 0.0
        return self.commission_pct * (abs(entry_price) + abs(exit_price)) * size * self.units_per_lot

    def _calculate_position_size(self, risk_amount: float, sl_pips: float) -> float:
        """Calculate position size based on risk."""
        if self.config.fixed_lot_size:
            return self.config.fixed_lot_size

        # Risk per pip = Risk amount / SL pips
        # Position size = Risk per pip / pip_value_usd per lot
        if sl_pips <= 0 or pd.isna(sl_pips):
            return self.config.min_lot_size
        size = risk_amount / (sl_pips * self.pip_value_usd)

        # Apply limits
        if pd.isna(size):
            return self.config.min_lot_size
        size = max(self.config.min_lot_size, min(self.config.max_lot_size, size))

        return round(size, 2)

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR."""
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    def _get_dynamic_costs(self, bar, pip_value: float):
        """Return (spread, slippage) in price units, scaled by volatility."""
        if not self.config.dynamic_slippage_enabled:
            return (self.config.spread_pips * pip_value,
                    self.config.slippage_pips * pip_value)

        atr_now = bar.get('atr', 0)
        atr_med = bar.get('atr_median', 0)
        if pd.isna(atr_now) or pd.isna(atr_med) or atr_med <= 0:
            return (self.config.spread_pips * pip_value,
                    self.config.slippage_pips * pip_value)

        vol_ratio = np.clip(atr_now / atr_med,
                            self.config.vol_ratio_floor,
                            self.config.vol_ratio_cap)

        slip = self.config.slippage_pips * vol_ratio * pip_value
        spread_mult = np.clip(vol_ratio * self.config.spread_vol_sensitivity,
                              1.0, self.config.spread_vol_cap)
        sprd = self.config.spread_pips * spread_mult * pip_value
        return sprd, slip

    def _calculate_results(self, df: pd.DataFrame) -> BacktestResult:
        """Calculate comprehensive backtest results."""
        # Build equity curve
        equity_df = pd.DataFrame(self.equity_history, columns=['time', 'equity'])
        equity_df.set_index('time', inplace=True)
        equity_curve = equity_df['equity']

        # Calculate returns (keep hourly for drawdown calc)
        returns = equity_curve.pct_change().dropna()
        total_return = self.equity - self.config.initial_capital
        total_return_pct = total_return / self.config.initial_capital * 100

        # Annualized return
        days = (df.index[-1] - df.index[0]).days
        years = days / 365.25
        annualized_return = ((1 + total_return_pct/100) ** (1/years) - 1) * 100 if years > 0 else 0

        # Resample to daily for Sharpe/Sortino (hourly returns + sqrt(252) is wrong)
        daily_equity = equity_curve.resample('D').last().dropna()
        daily_returns = daily_equity.pct_change().dropna()

        # Sharpe ratio (assuming 0% risk-free rate)
        if len(daily_returns) > 0 and daily_returns.std() > 0:
            sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        else:
            sharpe = 0

        # Sortino ratio
        downside_returns = daily_returns[daily_returns < 0]
        if len(downside_returns) > 0 and downside_returns.std() > 0:
            sortino = daily_returns.mean() / downside_returns.std() * np.sqrt(252)
        else:
            sortino = 0

        # Drawdown
        peak = equity_curve.expanding().max()
        drawdown = (equity_curve - peak) / peak
        max_drawdown = abs(drawdown.min()) * 100

        # Drawdown duration
        dd_duration = 0
        current_dd = 0
        for dd in drawdown:
            if dd < 0:
                current_dd += 1
                dd_duration = max(dd_duration, current_dd)
            else:
                current_dd = 0

        # Trade statistics
        total_trades = len(self.trades)
        if total_trades > 0:
            winning_trades = sum(1 for t in self.trades if t.pnl > 0)
            losing_trades = sum(1 for t in self.trades if t.pnl <= 0)
            win_rate = winning_trades / total_trades * 100

            wins = [t.pnl for t in self.trades if t.pnl > 0]
            losses = [abs(t.pnl) for t in self.trades if t.pnl <= 0]

            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            profit_factor = sum(wins) / sum(losses) if losses and sum(losses) > 0 else float('inf')

            avg_rr = avg_win / avg_loss if avg_loss > 0 else 0
            expectancy = (win_rate/100 * avg_win) - ((1-win_rate/100) * avg_loss)

            avg_duration = np.mean([t.duration_bars for t in self.trades])

            # Consecutive wins/losses
            max_consec_wins = 0
            max_consec_losses = 0
            current_wins = 0
            current_losses = 0
            for t in self.trades:
                if t.pnl > 0:
                    current_wins += 1
                    current_losses = 0
                    max_consec_wins = max(max_consec_wins, current_wins)
                else:
                    current_losses += 1
                    current_wins = 0
                    max_consec_losses = max(max_consec_losses, current_losses)

            total_commission = sum(t.commission for t in self.trades)
            total_slippage = sum(t.slippage for t in self.trades)
        else:
            winning_trades = 0
            losing_trades = 0
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
            avg_rr = 0
            expectancy = 0
            avg_duration = 0
            max_consec_wins = 0
            max_consec_losses = 0
            total_commission = 0
            total_slippage = 0

        # VaR and CVaR
        if len(returns) > 0:
            var_95 = np.percentile(returns, 5) * 100
            cvar_95 = returns[returns <= np.percentile(returns, 5)].mean() * 100 if len(returns[returns <= np.percentile(returns, 5)]) > 0 else var_95
        else:
            var_95 = 0
            cvar_95 = 0

        # Calmar ratio
        calmar = annualized_return / max_drawdown if max_drawdown > 0 else 0

        # Ulcer index
        ulcer = np.sqrt((drawdown ** 2).mean()) * 100

        return BacktestResult(
            total_return=total_return,
            total_return_pct=total_return_pct,
            annualized_return=annualized_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_drawdown,
            max_drawdown_duration=dd_duration,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            avg_rr=avg_rr,
            expectancy=expectancy,
            var_95=var_95,
            cvar_95=cvar_95,
            calmar_ratio=calmar,
            ulcer_index=ulcer,
            avg_trade_duration=avg_duration,
            max_consecutive_wins=max_consec_wins,
            max_consecutive_losses=max_consec_losses,
            total_commission=total_commission,
            total_slippage=total_slippage,
            trades=self.trades,
            equity_curve=equity_curve,
            drawdown_curve=drawdown
        )


def print_results(result: BacktestResult):
    """Print formatted backtest results."""
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS")
    print("=" * 70)

    print("\n--- Performance ---")
    print(f"Total Return: ${result.total_return:,.2f} ({result.total_return_pct:.2f}%)")
    print(f"Annualized Return: {result.annualized_return:.2f}%")
    print(f"Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"Sortino Ratio: {result.sortino_ratio:.2f}")
    print(f"Calmar Ratio: {result.calmar_ratio:.2f}")

    print("\n--- Risk ---")
    print(f"Max Drawdown: {result.max_drawdown:.2f}%")
    print(f"Max DD Duration: {result.max_drawdown_duration} bars")
    print(f"VaR (95%): {result.var_95:.2f}%")
    print(f"CVaR (95%): {result.cvar_95:.2f}%")
    print(f"Ulcer Index: {result.ulcer_index:.2f}")

    print("\n--- Trades ---")
    print(f"Total Trades: {result.total_trades}")
    print(f"Winning: {result.winning_trades} | Losing: {result.losing_trades}")
    print(f"Win Rate: {result.win_rate:.1f}%")
    print(f"Avg Win: ${result.avg_win:.2f} | Avg Loss: ${result.avg_loss:.2f}")
    print(f"Profit Factor: {result.profit_factor:.2f}")
    print(f"Avg R:R: {result.avg_rr:.2f}")
    print(f"Expectancy: ${result.expectancy:.2f}")
    print(f"Avg Duration: {result.avg_trade_duration:.1f} bars")

    print("\n--- Streaks ---")
    print(f"Max Consecutive Wins: {result.max_consecutive_wins}")
    print(f"Max Consecutive Losses: {result.max_consecutive_losses}")

    print("\n--- Costs ---")
    print(f"Total Commission: ${result.total_commission:.2f}")
    print(f"Total Slippage: ${result.total_slippage:.2f}")

    print("=" * 70)


if __name__ == '__main__':
    print("Backtesting Engine - Run with data and signals to test.")
