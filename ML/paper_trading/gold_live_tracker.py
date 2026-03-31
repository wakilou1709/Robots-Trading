"""
Gold Live Paper-Trading Tracker
================================
Reads gold_signals.csv (written by gold_ml_server), pulls actual price outcomes
from MT5, simulates trades with walk-forward backtest parameters, and reports
running performance metrics.

Usage:
    cd ML
    python -m paper_trading.gold_live_tracker              # Full report
    python -m paper_trading.gold_live_tracker --days 7     # Last 7 days only
"""

import argparse
import csv
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent  # ML/

# Walk-forward backtest parameters (must match run_gold_walkforward_backtest.py)
SL_ATR_MULT = 1.25
TP_ATR_MULT = 2.0
TRAILING_ACTIVATION_ATR = 2.0
TRAILING_DISTANCE_ATR = 1.25
MAX_HOLDING_BARS = 24
SESSION_END_HOUR = 21
MIN_QUALITY_SCORE = 55
RISK_PER_TRADE = 0.02
INITIAL_CAPITAL = 10000.0


def load_signals(signal_path: Path, days: Optional[int] = None) -> pd.DataFrame:
    """Load signals CSV and filter by date range."""
    if not signal_path.exists():
        logger.error(f"Signal log not found: {signal_path}")
        sys.exit(1)

    df = pd.read_csv(signal_path)
    if df.empty:
        logger.error("Signal log is empty")
        sys.exit(1)

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    if days is not None:
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df['timestamp'] >= cutoff]

    logger.info(f"Loaded {len(df)} signals from {signal_path.name}")
    return df


def load_mt5_prices(start_time: datetime, end_time: datetime,
                    extra_bars: int = 50) -> Optional[pd.DataFrame]:
    """Load XAUUSD H1 prices from MT5 covering signal period + lookahead."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.warning("MetaTrader5 not available. Using signal prices only.")
        return None

    if not mt5.initialize():
        logger.warning(f"MT5 init failed: {mt5.last_error()}")
        return None

    symbols = ["XAUUSD", "GOLD", "XAUUSD.a", "GOLD.a"]
    rates = None
    for sym in symbols:
        rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_H1, start_time, end_time)
        if rates is not None and len(rates) > 0:
            break

    mt5.shutdown()

    if rates is None or len(rates) == 0:
        logger.warning("No MT5 price data available for the signal period")
        return None

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)
    logger.info(f"Loaded {len(df)} price bars from MT5 ({df.index[0]} to {df.index[-1]})")
    return df


def calculate_atr(prices: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate ATR from OHLC data."""
    tr1 = prices['high'] - prices['low']
    tr2 = abs(prices['high'] - prices['close'].shift(1))
    tr3 = abs(prices['low'] - prices['close'].shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def simulate_trade(signal_row: pd.Series, prices: pd.DataFrame,
                   atr_series: pd.Series) -> Optional[Dict]:
    """
    Simulate a single trade using walk-forward backtest parameters.

    Returns trade dict or None if trade can't be evaluated.
    """
    ts = signal_row['timestamp']
    direction = signal_row['direction']
    confidence = signal_row['confidence']
    quality = signal_row['quality_score']

    # Only simulate actionable signals
    if direction not in ('BUY', 'SELL'):
        return None
    if quality < MIN_QUALITY_SCORE:
        return None
    if signal_row.get('no_trade', False) is True or str(signal_row.get('no_trade', '')).lower() == 'true':
        return None

    # Find entry bar in price data
    # Signal timestamp -> find the closest H1 bar
    entry_idx = prices.index.searchsorted(ts)
    if entry_idx >= len(prices):
        return None  # Signal is after available price data

    entry_bar = prices.index[entry_idx]
    entry_price = prices.loc[entry_bar, 'close']

    # ATR at entry
    if entry_bar not in atr_series.index:
        return None
    atr = atr_series.loc[entry_bar]
    if pd.isna(atr) or atr <= 0:
        return None

    sl_dist = SL_ATR_MULT * atr
    tp_dist = TP_ATR_MULT * atr
    trailing_activation = TRAILING_ACTIVATION_ATR * atr
    trailing_dist = TRAILING_DISTANCE_ATR * atr

    if direction == 'BUY':
        sl_price = entry_price - sl_dist
        tp_price = entry_price + tp_dist
    else:
        sl_price = entry_price + sl_dist
        tp_price = entry_price - tp_dist

    # Walk forward through bars to find exit
    max_idx = min(entry_idx + MAX_HOLDING_BARS + 1, len(prices))
    future_bars = prices.iloc[entry_idx + 1:max_idx]

    if future_bars.empty:
        return None  # Not enough lookahead data

    exit_price = None
    exit_time = None
    exit_reason = None
    best_favorable = 0.0
    trailing_active = False
    trailing_stop = None

    for bar_time, bar in future_bars.iterrows():
        high = bar['high']
        low = bar['low']
        close = bar['close']
        bar_hour = bar_time.hour if hasattr(bar_time, 'hour') else 0

        if direction == 'BUY':
            favorable = high - entry_price
            # Check SL
            if low <= sl_price:
                exit_price = sl_price
                exit_reason = 'SL'
            # Check TP
            elif high >= tp_price:
                exit_price = tp_price
                exit_reason = 'TP'
            else:
                # Trailing stop logic
                if favorable >= trailing_activation:
                    trailing_active = True
                    new_stop = high - trailing_dist
                    if trailing_stop is None or new_stop > trailing_stop:
                        trailing_stop = new_stop
                if trailing_active and trailing_stop is not None and low <= trailing_stop:
                    exit_price = trailing_stop
                    exit_reason = 'TRAILING'
            best_favorable = max(best_favorable, favorable)
        else:  # SELL
            favorable = entry_price - low
            # Check SL
            if high >= sl_price:
                exit_price = sl_price
                exit_reason = 'SL'
            # Check TP
            elif low <= tp_price:
                exit_price = tp_price
                exit_reason = 'TP'
            else:
                if favorable >= trailing_activation:
                    trailing_active = True
                    new_stop = low + trailing_dist
                    if trailing_stop is None or new_stop < trailing_stop:
                        trailing_stop = new_stop
                if trailing_active and trailing_stop is not None and high >= trailing_stop:
                    exit_price = trailing_stop
                    exit_reason = 'TRAILING'
            best_favorable = max(best_favorable, favorable)

        if exit_price is not None:
            exit_time = bar_time
            break

        # Session end exit
        if bar_hour >= SESSION_END_HOUR:
            exit_price = close
            exit_time = bar_time
            exit_reason = 'SESSION_END'
            break

    # Max holding time exit
    if exit_price is None and not future_bars.empty:
        last_bar = future_bars.iloc[-1]
        exit_price = last_bar['close']
        exit_time = future_bars.index[-1]
        exit_reason = 'MAX_HOLDING'

    if exit_price is None:
        return None

    # Calculate PnL
    if direction == 'BUY':
        pnl_points = exit_price - entry_price
    else:
        pnl_points = entry_price - exit_price

    pnl_pct = pnl_points / entry_price * 100

    return {
        'signal_time': ts,
        'entry_time': entry_bar,
        'exit_time': exit_time,
        'direction': direction,
        'entry_price': round(entry_price, 2),
        'exit_price': round(exit_price, 2),
        'sl_price': round(sl_price, 2),
        'tp_price': round(tp_price, 2),
        'pnl_points': round(pnl_points, 2),
        'pnl_pct': round(pnl_pct, 4),
        'exit_reason': exit_reason,
        'confidence': confidence,
        'quality': quality,
        'regime': signal_row.get('regime', ''),
        'atr': round(atr, 2),
    }


def compute_metrics(trades: List[Dict]) -> Dict:
    """Compute performance metrics from trade list."""
    if not trades:
        return {'n_trades': 0}

    pnls = [t['pnl_points'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [abs(p) for p in pnls if p <= 0]

    n = len(pnls)
    n_wins = len(wins)
    win_rate = n_wins / n * 100 if n > 0 else 0

    total_win = sum(wins) if wins else 0
    total_loss = sum(losses) if losses else 0
    profit_factor = total_win / total_loss if total_loss > 0 else float('inf')

    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0

    # Simulated equity curve for Sharpe
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = drawdown.max() if len(drawdown) > 0 else 0

    # Sharpe (approximate: assume ~1 trade per day)
    if len(pnls) > 1 and np.std(pnls) > 0:
        sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(252 / max(1, n))
    else:
        sharpe = 0

    # Exit reason breakdown
    from collections import Counter
    exit_reasons = Counter(t['exit_reason'] for t in trades)

    return {
        'n_trades': n,
        'n_wins': n_wins,
        'n_losses': n - n_wins,
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'avg_win_pts': round(avg_win, 2),
        'avg_loss_pts': round(avg_loss, 2),
        'total_pnl_pts': round(sum(pnls), 2),
        'max_drawdown_pts': round(max_dd, 2),
        'sharpe_approx': round(sharpe, 2),
        'exit_reasons': dict(exit_reasons),
    }


def print_report(signals: pd.DataFrame, trades: List[Dict], metrics: Dict):
    """Print comprehensive paper trading report."""
    print("\n" + "=" * 70)
    print("GOLD PAPER TRADING - LIVE SIGNAL VALIDATION")
    print("=" * 70)

    # Signal summary
    n_total = len(signals)
    n_buy = (signals['direction'] == 'BUY').sum()
    n_sell = (signals['direction'] == 'SELL').sum()
    n_hold = (signals['direction'] == 'HOLD').sum()
    n_no_trade = signals['no_trade'].apply(lambda x: str(x).lower() == 'true').sum()

    print(f"\n--- Signal Summary ---")
    if n_total > 0:
        print(f"  Period: {signals['timestamp'].min()} to {signals['timestamp'].max()}")
    print(f"  Total signals: {n_total}")
    print(f"  BUY: {n_buy} | SELL: {n_sell} | HOLD: {n_hold}")
    print(f"  No-trade: {n_no_trade}")

    if metrics['n_trades'] == 0:
        print("\n  No trades to evaluate (need MT5 price data or more signals)")
        return

    print(f"\n--- Trade Performance ---")
    print(f"  Trades simulated: {metrics['n_trades']}")
    print(f"  Wins: {metrics['n_wins']} | Losses: {metrics['n_losses']}")
    print(f"  Win Rate: {metrics['win_rate']}%")
    print(f"  Profit Factor: {metrics['profit_factor']}")
    print(f"  Avg Win: {metrics['avg_win_pts']} pts | Avg Loss: {metrics['avg_loss_pts']} pts")
    print(f"  Total P&L: {metrics['total_pnl_pts']} pts")
    print(f"  Max Drawdown: {metrics['max_drawdown_pts']} pts")
    print(f"  Sharpe (approx): {metrics['sharpe_approx']}")

    print(f"\n--- Exit Reasons ---")
    for reason, count in sorted(metrics['exit_reasons'].items(), key=lambda x: -x[1]):
        pct = count / metrics['n_trades'] * 100
        print(f"  {reason}: {count} ({pct:.1f}%)")

    # Regime breakdown
    regime_trades = {}
    for t in trades:
        r = t.get('regime', 'UNKNOWN')
        if r not in regime_trades:
            regime_trades[r] = []
        regime_trades[r].append(t)

    if len(regime_trades) > 1:
        print(f"\n--- Performance by Regime ---")
        for regime, rtrades in sorted(regime_trades.items()):
            rm = compute_metrics(rtrades)
            print(f"  {regime}: {rm['n_trades']} trades | WR: {rm['win_rate']}% | PF: {rm['profit_factor']}")

    # Comparison with backtest expectations
    print(f"\n--- Backtest Comparison ---")
    print(f"  {'Metric':<20} {'Backtest':>10} {'Live':>10}")
    print(f"  {'-'*42}")
    print(f"  {'Win Rate':<20} {'52.9%':>10} {metrics['win_rate']}%{' ':>4}")
    print(f"  {'Profit Factor':<20} {'1.31':>10} {metrics['profit_factor']:>10}")

    verdict = ""
    if metrics['profit_factor'] >= 1.0 and metrics['win_rate'] >= 45:
        verdict = "CONSISTENT - Live matches backtest expectations"
    elif metrics['profit_factor'] >= 1.0:
        verdict = "VIABLE - Profitable but lower win rate than backtest"
    else:
        verdict = "DIVERGENT - Live underperforms backtest"

    print(f"\n  Verdict: {verdict}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Gold Paper Trading Tracker')
    parser.add_argument('--days', type=int, default=None,
                        help='Only analyze last N days of signals')
    parser.add_argument('--signal-file', type=str, default=None,
                        help='Path to signal CSV (default: paper_trading/gold_signals.csv)')
    args = parser.parse_args()

    signal_path = Path(args.signal_file) if args.signal_file else (
        BASE_DIR / "paper_trading" / "gold_signals.csv"
    )

    # Load signals
    signals = load_signals(signal_path, days=args.days)

    if signals.empty:
        print("No signals to analyze.")
        return

    # Try to load price data from MT5
    start_time = signals['timestamp'].min() - timedelta(hours=24)  # Extra for ATR warmup
    end_time = signals['timestamp'].max() + timedelta(hours=MAX_HOLDING_BARS + 24)
    prices = load_mt5_prices(start_time, end_time)

    trades = []
    if prices is not None and not prices.empty:
        atr_series = calculate_atr(prices, 14)

        # Simulate each actionable signal
        for _, row in signals.iterrows():
            trade = simulate_trade(row, prices, atr_series)
            if trade is not None:
                trades.append(trade)

        logger.info(f"Simulated {len(trades)} trades from {len(signals)} signals")

        # Save trades
        if trades:
            trades_df = pd.DataFrame(trades)
            trades_path = signal_path.parent / "gold_live_trades.csv"
            trades_df.to_csv(trades_path, index=False)
            logger.info(f"Trades saved to {trades_path}")

    metrics = compute_metrics(trades)
    print_report(signals, trades, metrics)


if __name__ == "__main__":
    main()
