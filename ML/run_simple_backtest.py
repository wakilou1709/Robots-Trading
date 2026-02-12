"""
run_simple_backtest.py - Simple Technical Backtest
===================================================
Tests a simple RSI/MA strategy without ML models to verify the backtest engine works.
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate technical indicators."""
    close = df['close']
    high = df['high']
    low = df['low']

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Moving averages
    df['sma_20'] = close.rolling(20).mean()
    df['sma_50'] = close.rolling(50).mean()
    df['ema_12'] = close.ewm(span=12).mean()
    df['ema_26'] = close.ewm(span=26).mean()

    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()

    # Bollinger Bands
    df['bb_upper'] = df['sma_20'] + 2 * close.rolling(20).std()
    df['bb_lower'] = df['sma_20'] - 2 * close.rolling(20).std()

    return df


def get_signal(row: pd.Series) -> tuple:
    """
    Generate trading signal based on multiple indicators.

    Returns:
        tuple: (direction, confidence)
        direction: 'LONG', 'SHORT', or 'HOLD'
        confidence: 0-1
    """
    score = 0
    factors = 0

    # RSI
    if row['rsi'] < 30:
        score += 2  # Oversold - bullish
        factors += 2
    elif row['rsi'] > 70:
        score -= 2  # Overbought - bearish
        factors += 2
    else:
        factors += 1

    # MA crossover
    if row['sma_20'] > row['sma_50']:
        score += 1
        factors += 1
    elif row['sma_20'] < row['sma_50']:
        score -= 1
        factors += 1

    # MACD
    if row['macd'] > row['macd_signal']:
        score += 1
        factors += 1
    elif row['macd'] < row['macd_signal']:
        score -= 1
        factors += 1

    # Price vs Bollinger
    if row['close'] < row['bb_lower']:
        score += 1  # Oversold
        factors += 1
    elif row['close'] > row['bb_upper']:
        score -= 1  # Overbought
        factors += 1

    # Normalize
    normalized_score = score / (factors + 1e-10)
    confidence = abs(normalized_score)

    if normalized_score > 0.3:
        return 'LONG', min(confidence, 1.0)
    elif normalized_score < -0.3:
        return 'SHORT', min(confidence, 1.0)
    else:
        return 'HOLD', 0.0


def run_backtest(symbol: str, data_path: str = None):
    """Run simple backtest."""
    logger.info(f"\n{'='*60}")
    logger.info(f"SIMPLE BACKTEST: {symbol}")
    logger.info(f"{'='*60}")

    # Find data
    if data_path is None:
        data_paths = [
            os.path.join(SCRIPT_DIR, 'data', f'{symbol}_data.csv'),
            os.path.join(SCRIPT_DIR, 'data', 'crypto', f'{symbol}_15m.csv'),
            os.path.join(SCRIPT_DIR, 'data', 'binary', f'{symbol}_1h.csv'),
        ]
        for path in data_paths:
            if os.path.exists(path):
                data_path = path
                break

    if data_path is None or not os.path.exists(data_path):
        logger.error(f"No data found for {symbol}")
        return None

    # Load data
    df = pd.read_csv(data_path)
    df.columns = [c.lower() for c in df.columns]

    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.set_index('datetime')
    elif 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('datetime')
    elif 'time' in df.columns:
        df['datetime'] = pd.to_datetime(df['time'])
        df = df.set_index('datetime')

    logger.info(f"Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")

    # Calculate indicators
    df = calculate_indicators(df)
    df = df.dropna()

    logger.info(f"After warmup: {len(df)} bars")

    # Backtest parameters
    initial_capital = 10000.0
    risk_per_trade = 0.02
    min_confidence = 0.4

    # State
    equity = [initial_capital]
    position = None
    trades = []
    stats = {'LONG': 0, 'SHORT': 0, 'HOLD': 0}

    for i in range(1, len(df)):
        current = df.iloc[i]
        prev = df.iloc[i-1]
        current_price = current['close']

        # Get signal
        direction, confidence = get_signal(prev)
        stats[direction] += 1

        # Exit logic
        if position is not None:
            exit_trade = False
            exit_reason = ""
            exit_price = current_price

            if position['direction'] == 'LONG':
                if current['low'] <= position['stop_loss']:
                    exit_trade = True
                    exit_reason = "SL"
                    exit_price = position['stop_loss']
                elif current['high'] >= position['take_profit']:
                    exit_trade = True
                    exit_reason = "TP"
                    exit_price = position['take_profit']
                # Exit on signal reversal
                elif direction == 'SHORT' and confidence > 0.5:
                    exit_trade = True
                    exit_reason = "Reversal"
            else:  # SHORT
                if current['high'] >= position['stop_loss']:
                    exit_trade = True
                    exit_reason = "SL"
                    exit_price = position['stop_loss']
                elif current['low'] <= position['take_profit']:
                    exit_trade = True
                    exit_reason = "TP"
                    exit_price = position['take_profit']
                elif direction == 'LONG' and confidence > 0.5:
                    exit_trade = True
                    exit_reason = "Reversal"

            # Time exit (max 48 bars)
            if not exit_trade and i - position['entry_bar'] >= 48:
                exit_trade = True
                exit_reason = "Time"

            if exit_trade:
                # Calculate PnL
                if position['direction'] == 'LONG':
                    pnl_pct = (exit_price - position['entry_price']) / position['entry_price']
                else:
                    pnl_pct = (position['entry_price'] - exit_price) / position['entry_price']

                pnl = equity[-1] * risk_per_trade * (pnl_pct / position['risk_pct'])
                pnl = min(pnl, equity[-1] * 0.1)  # Cap at 10%
                pnl = max(pnl, -equity[-1] * risk_per_trade)  # Floor at risk amount

                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': df.index[i],
                    'direction': position['direction'],
                    'entry_price': position['entry_price'],
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'pnl_pct': pnl_pct * 100,
                    'exit_reason': exit_reason,
                    'bars_held': i - position['entry_bar']
                })

                equity.append(equity[-1] + pnl)
                position = None

        # Entry logic
        if position is None and direction in ['LONG', 'SHORT'] and confidence >= min_confidence:
            atr = prev['atr'] if prev['atr'] > 0 else current_price * 0.01

            if direction == 'LONG':
                stop_loss = current_price - 2 * atr
                take_profit = current_price + 3 * atr
                risk_pct = (current_price - stop_loss) / current_price
            else:
                stop_loss = current_price + 2 * atr
                take_profit = current_price - 3 * atr
                risk_pct = (stop_loss - current_price) / current_price

            position = {
                'direction': direction,
                'entry_price': current_price,
                'entry_time': df.index[i],
                'entry_bar': i,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'risk_pct': risk_pct
            }

        # Update equity
        if len(equity) <= i:
            equity.append(equity[-1])

    # Close remaining position
    if position is not None:
        exit_price = df.iloc[-1]['close']
        if position['direction'] == 'LONG':
            pnl_pct = (exit_price - position['entry_price']) / position['entry_price']
        else:
            pnl_pct = (position['entry_price'] - exit_price) / position['entry_price']

        pnl = equity[-1] * risk_per_trade * (pnl_pct / position['risk_pct'])
        trades.append({
            'entry_time': position['entry_time'],
            'exit_time': df.index[-1],
            'direction': position['direction'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'pnl': pnl,
            'pnl_pct': pnl_pct * 100,
            'exit_reason': 'EOD',
            'bars_held': len(df) - position['entry_bar']
        })
        equity.append(equity[-1] + pnl)

    # Results
    logger.info(f"\nSignal stats: LONG={stats['LONG']}, SHORT={stats['SHORT']}, HOLD={stats['HOLD']}")

    trades_df = pd.DataFrame(trades)

    if len(trades_df) > 0:
        total_trades = len(trades_df)
        winners = trades_df[trades_df['pnl'] > 0]
        losers = trades_df[trades_df['pnl'] < 0]

        win_rate = len(winners) / total_trades * 100
        total_pnl = trades_df['pnl'].sum()
        avg_win = winners['pnl'].mean() if len(winners) > 0 else 0
        avg_loss = losers['pnl'].mean() if len(losers) > 0 else 0

        profit_factor = abs(winners['pnl'].sum() / (losers['pnl'].sum() + 1e-10))

        equity_series = pd.Series(equity)
        max_dd = ((equity_series.cummax() - equity_series) / equity_series.cummax()).max() * 100

        returns = equity_series.pct_change().dropna()
        sharpe = returns.mean() / (returns.std() + 1e-10) * np.sqrt(252)

        # Exit reason breakdown
        exit_reasons = trades_df['exit_reason'].value_counts()

        logger.info("\n" + "="*60)
        logger.info("RESULTS")
        logger.info("="*60)
        logger.info(f"Total Trades: {total_trades}")
        logger.info(f"Win Rate: {win_rate:.1f}%")
        logger.info(f"Profit Factor: {profit_factor:.2f}")
        logger.info(f"Total PnL: ${total_pnl:.2f}")
        logger.info(f"Avg Win: ${avg_win:.2f}")
        logger.info(f"Avg Loss: ${avg_loss:.2f}")
        logger.info(f"Max Drawdown: {max_dd:.1f}%")
        logger.info(f"Sharpe Ratio: {sharpe:.2f}")
        logger.info(f"Final Equity: ${equity[-1]:.2f}")
        logger.info(f"Return: {(equity[-1]/initial_capital - 1)*100:.1f}%")
        logger.info(f"\nExit Reasons:")
        for reason, count in exit_reasons.items():
            logger.info(f"  {reason}: {count}")
        logger.info("="*60)

        return {
            'symbol': symbol,
            'total_trades': total_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_pnl': total_pnl,
            'max_drawdown': max_dd,
            'sharpe': sharpe,
            'final_equity': equity[-1],
            'return_pct': (equity[-1]/initial_capital - 1)*100
        }
    else:
        logger.warning("No trades generated!")
        return {'symbol': symbol, 'total_trades': 0}


def main():
    parser = argparse.ArgumentParser(description='Simple Technical Backtest')
    parser.add_argument('--symbols', nargs='+',
                        default=['EURUSD', 'GBPUSD', 'USDJPY'],
                        help='Symbols to backtest')

    args = parser.parse_args()

    all_results = []

    for symbol in args.symbols:
        result = run_backtest(symbol)
        if result:
            all_results.append(result)

    if len(all_results) > 1:
        print("\n" + "="*60)
        print("SUMMARY - ALL SYMBOLS")
        print("="*60)
        for r in all_results:
            print(f"{r['symbol']}: {r['total_trades']} trades, "
                  f"Win Rate: {r.get('win_rate', 0):.1f}%, "
                  f"Return: {r.get('return_pct', 0):.1f}%")


if __name__ == "__main__":
    main()
