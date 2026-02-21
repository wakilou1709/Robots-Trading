"""
paper_trading.py - Paper Trading Validation System
===================================================
Simulates live trading without real money to validate model performance.

Features:
- Real-time data feed simulation
- Realistic execution (spread, slippage)
- Performance tracking and reporting
- Automatic model switching based on performance
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import threading
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))


class TradeDirection(Enum):
    """Trade direction."""
    LONG = 1
    SHORT = -1
    NONE = 0


@dataclass
class PaperTrade:
    """Represents a paper trade."""
    id: str
    symbol: str
    direction: TradeDirection
    entry_time: datetime
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float
    confidence: float
    model_name: str

    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None


@dataclass
class PaperTradingConfig:
    """Paper trading configuration."""
    initial_balance: float = 10000.0
    risk_per_trade: float = 0.02
    max_positions: int = 3
    spread_pips: float = 1.5
    slippage_pips: float = 0.5
    min_confidence: float = 0.55
    min_quality_score: float = 50
    max_daily_trades: int = 20
    max_daily_loss_pct: float = 0.05
    cooldown_after_loss: int = 3  # Bars to wait after loss


@dataclass
class TradingSession:
    """Tracks a trading session."""
    start_time: datetime
    initial_balance: float
    trades: List[PaperTrade] = field(default_factory=list)
    current_balance: float = 0.0
    peak_balance: float = 0.0
    daily_pnl: float = 0.0
    daily_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    is_paused: bool = False
    pause_reason: str = ""


class PaperTradingValidator:
    """
    Paper trading system for validating ML models.

    Simulates real trading conditions without risking real money.
    """

    def __init__(self, config: PaperTradingConfig = None):
        """Initialize paper trader."""
        self.config = config or PaperTradingConfig()
        self.session = None
        self.open_positions: Dict[str, PaperTrade] = {}
        self.trade_history: List[PaperTrade] = []
        self.performance_log: List[Dict] = []
        self._trade_counter = 0
        self._cooldown_counter = 0

    def start_session(self) -> TradingSession:
        """Start a new paper trading session."""
        self.session = TradingSession(
            start_time=datetime.now(),
            initial_balance=self.config.initial_balance,
            current_balance=self.config.initial_balance,
            peak_balance=self.config.initial_balance
        )

        self.open_positions = {}
        self.trade_history = []
        self._trade_counter = 0
        self._cooldown_counter = 0

        logger.info(f"Paper trading session started")
        logger.info(f"  Initial balance: ${self.config.initial_balance:,.2f}")
        logger.info(f"  Risk per trade: {self.config.risk_per_trade:.1%}")

        return self.session

    def process_signal(self, signal: Dict[str, Any],
                       current_price: float,
                       current_time: datetime) -> Optional[PaperTrade]:
        """
        Process a trading signal.

        Args:
            signal: Dict with direction, confidence, quality_score, etc.
            current_price: Current market price
            current_time: Current timestamp

        Returns:
            PaperTrade if trade opened, None otherwise
        """
        if self.session is None:
            self.start_session()

        # Check session status
        if self.session.is_paused:
            return None

        # Check cooldown
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return None

        # Check daily limits
        if self.session.daily_trades >= self.config.max_daily_trades:
            return None

        daily_loss_pct = abs(self.session.daily_pnl) / self.session.initial_balance
        if daily_loss_pct >= self.config.max_daily_loss_pct and self.session.daily_pnl < 0:
            self.session.is_paused = True
            self.session.pause_reason = "Daily loss limit reached"
            logger.warning(f"Session paused: {self.session.pause_reason}")
            return None

        # Check position limit
        if len(self.open_positions) >= self.config.max_positions:
            return None

        # Validate signal
        direction_str = signal.get('direction', 'NONE')
        confidence = signal.get('confidence', 0)
        quality_score = signal.get('quality_score', 0)
        no_trade = signal.get('no_trade', False)

        if no_trade:
            return None

        if confidence < self.config.min_confidence:
            return None

        if quality_score < self.config.min_quality_score:
            return None

        # Determine direction
        if direction_str == 'LONG' or direction_str == 'BULLISH':
            direction = TradeDirection.LONG
        elif direction_str == 'SHORT' or direction_str == 'BEARISH':
            direction = TradeDirection.SHORT
        else:
            return None

        # Calculate position size
        risk_amount = self.session.current_balance * self.config.risk_per_trade
        atr = signal.get('atr', current_price * 0.01)

        sl_distance = 2 * atr
        if direction == TradeDirection.LONG:
            stop_loss = current_price - sl_distance
            take_profit = current_price + sl_distance * 1.5
        else:
            stop_loss = current_price + sl_distance
            take_profit = current_price - sl_distance * 1.5

        # Apply spread and slippage
        pip_value = 0.0001 if current_price < 10 else 0.01
        spread_cost = self.config.spread_pips * pip_value
        slippage = self.config.slippage_pips * pip_value

        if direction == TradeDirection.LONG:
            entry_price = current_price + spread_cost / 2 + slippage
        else:
            entry_price = current_price - spread_cost / 2 - slippage

        # Calculate size
        size = risk_amount / (sl_distance * 100000)  # Standard lot
        size = round(size, 2)
        size = max(0.01, min(size, 10.0))

        # Create trade
        self._trade_counter += 1
        trade = PaperTrade(
            id=f"PT{self._trade_counter:06d}",
            symbol=signal.get('symbol', 'UNKNOWN'),
            direction=direction,
            entry_time=current_time,
            entry_price=entry_price,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            model_name=signal.get('model_name', 'default')
        )

        self.open_positions[trade.id] = trade
        self.session.daily_trades += 1

        logger.info(f"Opened trade {trade.id}: {trade.direction.name} {trade.symbol} "
                   f"@ {entry_price:.5f}, SL: {stop_loss:.5f}, TP: {take_profit:.5f}")

        return trade

    def update_positions(self, prices: Dict[str, float],
                         current_time: datetime) -> List[PaperTrade]:
        """
        Update open positions with current prices.

        Args:
            prices: Dict of symbol -> current price
            current_time: Current timestamp

        Returns:
            List of closed trades
        """
        closed_trades = []

        for trade_id, trade in list(self.open_positions.items()):
            current_price = prices.get(trade.symbol)
            if current_price is None:
                continue

            exit_trade = False
            exit_reason = ""
            exit_price = current_price

            # Check stop loss / take profit
            if trade.direction == TradeDirection.LONG:
                if current_price <= trade.stop_loss:
                    exit_trade = True
                    exit_reason = "Stop Loss"
                    exit_price = trade.stop_loss
                elif current_price >= trade.take_profit:
                    exit_trade = True
                    exit_reason = "Take Profit"
                    exit_price = trade.take_profit
            else:  # SHORT
                if current_price >= trade.stop_loss:
                    exit_trade = True
                    exit_reason = "Stop Loss"
                    exit_price = trade.stop_loss
                elif current_price <= trade.take_profit:
                    exit_trade = True
                    exit_reason = "Take Profit"
                    exit_price = trade.take_profit

            if exit_trade:
                closed = self._close_trade(trade, exit_price, exit_reason, current_time)
                closed_trades.append(closed)

        return closed_trades

    def _close_trade(self, trade: PaperTrade, exit_price: float,
                     exit_reason: str, exit_time: datetime) -> PaperTrade:
        """Close a trade and update stats."""
        # Calculate PnL
        if trade.direction == TradeDirection.LONG:
            pnl_pips = (exit_price - trade.entry_price) / (0.0001 if trade.entry_price < 10 else 0.01)
        else:
            pnl_pips = (trade.entry_price - exit_price) / (0.0001 if trade.entry_price < 10 else 0.01)

        pnl = pnl_pips * trade.size * 10  # $10 per pip per lot

        # Update trade
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.exit_reason = exit_reason
        trade.pnl = pnl
        trade.pnl_pct = pnl / self.session.current_balance * 100

        # Update session
        self.session.current_balance += pnl
        self.session.daily_pnl += pnl

        if pnl > 0:
            self.session.winning_trades += 1
        else:
            self.session.losing_trades += 1
            self._cooldown_counter = self.config.cooldown_after_loss

        # Update peak balance
        if self.session.current_balance > self.session.peak_balance:
            self.session.peak_balance = self.session.current_balance

        # Move to history
        del self.open_positions[trade.id]
        self.trade_history.append(trade)
        self.session.trades.append(trade)

        logger.info(f"Closed trade {trade.id}: {exit_reason} @ {exit_price:.5f}, "
                   f"PnL: ${pnl:.2f} ({trade.pnl_pct:.2f}%)")

        return trade

    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report."""
        if self.session is None or len(self.trade_history) == 0:
            return {'error': 'No trades'}

        trades = self.trade_history
        pnls = [t.pnl for t in trades]

        total_trades = len(trades)
        winners = sum(1 for p in pnls if p > 0)
        losers = sum(1 for p in pnls if p < 0)
        win_rate = winners / total_trades * 100 if total_trades > 0 else 0

        gross_profit = sum(p for p in pnls if p > 0)
        gross_loss = abs(sum(p for p in pnls if p < 0))
        net_profit = sum(pnls)

        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        avg_win = gross_profit / winners if winners > 0 else 0
        avg_loss = gross_loss / losers if losers > 0 else 0

        # Drawdown
        equity_curve = [self.session.initial_balance]
        for pnl in pnls:
            equity_curve.append(equity_curve[-1] + pnl)

        peak = np.maximum.accumulate(equity_curve)
        drawdown = (np.array(equity_curve) - peak) / peak * 100
        max_drawdown = abs(drawdown.min())

        # Sharpe ratio (simplified)
        returns = np.diff(equity_curve) / equity_curve[:-1]
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)

        # By model
        model_stats = {}
        for trade in trades:
            model = trade.model_name
            if model not in model_stats:
                model_stats[model] = {'wins': 0, 'losses': 0, 'pnl': 0}

            if trade.pnl > 0:
                model_stats[model]['wins'] += 1
            else:
                model_stats[model]['losses'] += 1
            model_stats[model]['pnl'] += trade.pnl

        return {
            'session_duration': str(datetime.now() - self.session.start_time),
            'initial_balance': self.session.initial_balance,
            'final_balance': self.session.current_balance,
            'net_profit': net_profit,
            'return_pct': (self.session.current_balance / self.session.initial_balance - 1) * 100,
            'total_trades': total_trades,
            'winning_trades': winners,
            'losing_trades': losers,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'model_performance': model_stats
        }

    def save_report(self, filepath: str):
        """Save performance report to file."""
        report = self.get_performance_report()

        # Add trade details
        report['trades'] = [
            {
                'id': t.id,
                'symbol': t.symbol,
                'direction': t.direction.name,
                'entry_time': str(t.entry_time),
                'entry_price': t.entry_price,
                'exit_time': str(t.exit_time),
                'exit_price': t.exit_price,
                'exit_reason': t.exit_reason,
                'pnl': t.pnl,
                'confidence': t.confidence,
                'model_name': t.model_name
            }
            for t in self.trade_history
        ]

        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Report saved to {filepath}")

    def print_summary(self):
        """Print performance summary to console."""
        report = self.get_performance_report()

        print("\n" + "=" * 60)
        print("PAPER TRADING SUMMARY")
        print("=" * 60)
        print(f"Duration: {report.get('session_duration', 'N/A')}")
        print(f"Initial Balance: ${report.get('initial_balance', 0):,.2f}")
        print(f"Final Balance: ${report.get('final_balance', 0):,.2f}")
        print(f"Net Profit: ${report.get('net_profit', 0):,.2f}")
        print(f"Return: {report.get('return_pct', 0):.2f}%")
        print("-" * 40)
        print(f"Total Trades: {report.get('total_trades', 0)}")
        print(f"Win Rate: {report.get('win_rate', 0):.1f}%")
        print(f"Profit Factor: {report.get('profit_factor', 0):.2f}")
        print(f"Max Drawdown: {report.get('max_drawdown', 0):.1f}%")
        print(f"Sharpe Ratio: {report.get('sharpe_ratio', 0):.2f}")
        print("=" * 60)


def run_paper_trading_simulation(data: pd.DataFrame,
                                  model_predict: Callable,
                                  symbol: str = 'EURUSD',
                                  config: PaperTradingConfig = None) -> Dict:
    """
    Run paper trading simulation on historical data.

    Args:
        data: DataFrame with OHLCV and features
        model_predict: Function that takes features and returns signal dict
        symbol: Trading symbol
        config: Paper trading config

    Returns:
        Performance report dict
    """
    validator = PaperTradingValidator(config)
    validator.start_session()

    for i in range(100, len(data)):  # Skip warmup
        current_bar = data.iloc[i]
        prev_bar = data.iloc[i-1]
        current_time = data.index[i] if isinstance(data.index, pd.DatetimeIndex) else datetime.now()

        # Get prediction
        features = prev_bar.to_dict()
        signal = model_predict(features)
        signal['symbol'] = symbol

        current_price = current_bar['close']

        # Process signal
        validator.process_signal(signal, current_price, current_time)

        # Update positions
        prices = {symbol: current_price}
        validator.update_positions(prices, current_time)

    # Close remaining positions
    if len(data) > 0:
        final_price = data.iloc[-1]['close']
        final_time = data.index[-1] if isinstance(data.index, pd.DatetimeIndex) else datetime.now()

        for trade_id, trade in list(validator.open_positions.items()):
            validator._close_trade(trade, final_price, "End of Simulation", final_time)

    validator.print_summary()

    return validator.get_performance_report()


if __name__ == "__main__":
    # Test paper trading
    print("Paper Trading Validation Test")
    print("=" * 50)

    # Create test data
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2024-01-01', periods=n, freq='1h')

    price = 1.10 + np.cumsum(np.random.normal(0, 0.001, n))
    data = pd.DataFrame({
        'open': price + np.random.normal(0, 0.0005, n),
        'high': price + np.abs(np.random.normal(0, 0.001, n)),
        'low': price - np.abs(np.random.normal(0, 0.001, n)),
        'close': price,
        'volume': np.random.uniform(1000, 5000, n)
    }, index=dates)

    # Simple prediction function
    def simple_predict(features):
        # Random prediction for testing
        direction = np.random.choice(['LONG', 'SHORT', 'NONE'], p=[0.3, 0.3, 0.4])
        return {
            'direction': direction,
            'confidence': np.random.uniform(0.5, 0.8),
            'quality_score': np.random.uniform(40, 80),
            'no_trade': direction == 'NONE',
            'atr': 0.001,
            'model_name': 'test_model'
        }

    # Run simulation
    report = run_paper_trading_simulation(data, simple_predict)
