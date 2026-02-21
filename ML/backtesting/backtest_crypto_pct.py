"""
Crypto Backtester - Percentage Based
=====================================
Tests the complete 116-feature ML system on cryptocurrency data.
Uses percentage-based P&L calculation (more appropriate for crypto).
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train_full_system import FullFeatureEngine

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class CryptoBacktestResult:
    """Results for crypto backtest."""
    symbol: str
    total_return_pct: float
    win_rate: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float
    max_drawdown_pct: float
    sharpe_ratio: float
    test_period: str
    test_bars: int


class CryptoBacktester:
    """Percentage-based backtester for cryptocurrency."""

    def __init__(self,
                 initial_capital: float = 10000,
                 risk_per_trade: float = 0.02,
                 spread_pct: float = 0.001,  # 0.1% spread
                 min_quality: int = 50,
                 sl_pct: float = 0.03,  # 3% stop loss
                 tp_pct: float = 0.045):  # 4.5% take profit
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.spread_pct = spread_pct
        self.min_quality = min_quality
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def run(self, df: pd.DataFrame, signals: pd.DataFrame, symbol: str) -> CryptoBacktestResult:
        """Run backtest on crypto data."""
        equity = self.initial_capital
        equity_curve = [equity]

        trades = []
        position = None

        for i in range(len(df)):
            bar = df.iloc[i]

            # Check existing position
            if position is not None:
                # Check SL/TP
                if position['type'] == 'BUY':
                    current_pct = (bar['close'] - position['entry']) / position['entry']
                    if bar['low'] <= position['sl']:
                        # Stop loss hit
                        pnl_pct = -self.sl_pct - self.spread_pct
                        equity += equity * self.risk_per_trade * (pnl_pct / self.sl_pct)
                        trades.append({'type': 'BUY', 'pnl_pct': pnl_pct, 'win': False})
                        position = None
                    elif bar['high'] >= position['tp']:
                        # Take profit hit
                        pnl_pct = self.tp_pct - self.spread_pct
                        equity += equity * self.risk_per_trade * (pnl_pct / self.sl_pct)
                        trades.append({'type': 'BUY', 'pnl_pct': pnl_pct, 'win': True})
                        position = None
                else:  # SELL
                    if bar['high'] >= position['sl']:
                        pnl_pct = -self.sl_pct - self.spread_pct
                        equity += equity * self.risk_per_trade * (pnl_pct / self.sl_pct)
                        trades.append({'type': 'SELL', 'pnl_pct': pnl_pct, 'win': False})
                        position = None
                    elif bar['low'] <= position['tp']:
                        pnl_pct = self.tp_pct - self.spread_pct
                        equity += equity * self.risk_per_trade * (pnl_pct / self.sl_pct)
                        trades.append({'type': 'SELL', 'pnl_pct': pnl_pct, 'win': True})
                        position = None

            # Check for new signal
            if position is None and i < len(signals):
                sig = signals.iloc[i]
                direction = sig.get('direction', 1)
                quality = sig.get('quality', 0)
                regime = sig.get('regime', 1)

                # Filters
                if quality < self.min_quality:
                    equity_curve.append(equity)
                    continue
                if regime in [3, 4]:  # HIGH_VOL or CHOPPY
                    equity_curve.append(equity)
                    continue
                if direction == 1:  # HOLD
                    equity_curve.append(equity)
                    continue

                # Open position
                entry = bar['close'] * (1 + self.spread_pct / 2 if direction == 2 else 1 - self.spread_pct / 2)
                if direction == 2:  # BUY
                    sl = entry * (1 - self.sl_pct)
                    tp = entry * (1 + self.tp_pct)
                    position = {'type': 'BUY', 'entry': entry, 'sl': sl, 'tp': tp}
                else:  # SELL
                    sl = entry * (1 + self.sl_pct)
                    tp = entry * (1 - self.tp_pct)
                    position = {'type': 'SELL', 'entry': entry, 'sl': sl, 'tp': tp}

            equity_curve.append(equity)

        # Close remaining position at market
        if position is not None:
            last_close = df.iloc[-1]['close']
            if position['type'] == 'BUY':
                pnl_pct = (last_close - position['entry']) / position['entry'] - self.spread_pct
            else:
                pnl_pct = (position['entry'] - last_close) / position['entry'] - self.spread_pct

            equity += equity * self.risk_per_trade * (pnl_pct / self.sl_pct) if self.sl_pct != 0 else 0
            trades.append({'type': position['type'], 'pnl_pct': pnl_pct, 'win': pnl_pct > 0})

        # Calculate metrics
        total_return_pct = (equity - self.initial_capital) / self.initial_capital * 100

        if trades:
            winning = [t for t in trades if t['win']]
            losing = [t for t in trades if not t['win']]

            win_rate = len(winning) / len(trades) * 100
            avg_win = np.mean([t['pnl_pct'] for t in winning]) * 100 if winning else 0
            avg_loss = np.mean([abs(t['pnl_pct']) for t in losing]) * 100 if losing else 0
            total_wins = sum(t['pnl_pct'] for t in winning)
            total_losses = abs(sum(t['pnl_pct'] for t in losing))
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0

        # Max drawdown
        equity_series = pd.Series(equity_curve)
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak
        max_dd = abs(drawdown.min()) * 100

        # Sharpe
        returns = equity_series.pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if len(returns) > 0 and returns.std() > 0 else 0

        return CryptoBacktestResult(
            symbol=symbol,
            total_return_pct=total_return_pct,
            win_rate=win_rate,
            total_trades=len(trades),
            winning_trades=len([t for t in trades if t['win']]),
            losing_trades=len([t for t in trades if not t['win']]),
            avg_win_pct=avg_win,
            avg_loss_pct=avg_loss,
            profit_factor=profit_factor,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            test_period=f"{df.index[0]} to {df.index[-1]}",
            test_bars=len(df)
        )


def run_crypto_backtest():
    """Run backtest on all crypto symbols with percentage-based P&L."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models', 'full_system')
    data_dir = os.path.join(base_dir, 'data', 'crypto')
    output_dir = os.path.join(base_dir, 'results', 'crypto')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("CRYPTO BACKTEST - PERCENTAGE BASED")
    print("Testing 116 Expert Features on Cryptocurrency")
    print("=" * 70)

    # Load models
    print("\nLoading models...")
    models = {
        'direction': joblib.load(os.path.join(model_dir, 'full_direction_predictor.joblib')),
        'regime': joblib.load(os.path.join(model_dir, 'full_regime_classifier.joblib')),
        'quality': joblib.load(os.path.join(model_dir, 'full_quality_scorer.joblib')),
        'scaler': joblib.load(os.path.join(model_dir, 'full_scaler.joblib'))
    }

    with open(os.path.join(model_dir, 'full_feature_names.json'), 'r') as f:
        feature_names = json.load(f)

    print(f"Loaded {len(feature_names)} features")

    # Feature engine
    feature_engine = FullFeatureEngine()

    # Backtester
    backtester = CryptoBacktester(
        initial_capital=10000,
        risk_per_trade=0.02,
        spread_pct=0.001,  # 0.1% spread
        min_quality=50,
        sl_pct=0.03,  # 3% stop loss
        tp_pct=0.045  # 4.5% take profit (1.5 RR)
    )

    # Find crypto files
    crypto_files = [f for f in os.listdir(data_dir) if f.endswith('_D1.parquet')]
    symbols = list(set([f.replace('_D1.parquet', '') for f in crypto_files]))

    # Priority sort
    priority = ['BTC', 'ETH', 'LTC', 'BCH']
    def sort_fn(s):
        for i, p in enumerate(priority):
            if p in s:
                return (0, i, s)
        return (1, 0, s)
    symbols = sorted(symbols, key=sort_fn)

    print(f"\nTesting {len(symbols)} crypto symbols")

    results = []

    for symbol in symbols[:25]:  # Top 25 symbols
        file_path = os.path.join(data_dir, f'{symbol}_D1.parquet')
        if not os.path.exists(file_path):
            continue

        df = pd.read_parquet(file_path)
        if len(df) < 100:
            print(f"Skipping {symbol}: only {len(df)} bars")
            continue

        print(f"\n--- {symbol} ---")
        print(f"Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")

        # Use last 20% as test
        test_start = int(len(df) * 0.8)
        test_df = df.iloc[test_start:].copy()

        if len(test_df) < 30:
            print(f"Not enough test data ({len(test_df)} bars)")
            continue

        # Generate features on full data, then filter to test period
        try:
            features_df, _ = feature_engine.generate_all_features(df, symbol)
        except Exception as e:
            print(f"Error generating features: {e}")
            continue

        # Filter to test period
        features_df = features_df[features_df.index >= test_df.index[0]]

        if len(features_df) < 20:
            print(f"Not enough features ({len(features_df)})")
            continue

        # Align features
        for feat in feature_names:
            if feat not in features_df.columns:
                features_df[feat] = 0.0
        features_df = features_df[feature_names]

        # Predict
        X = models['scaler'].transform(features_df.values)
        directions = models['direction'].predict(X)
        regimes = models['regime'].predict(X)
        qualities = models['quality'].predict(X)

        signals = pd.DataFrame({
            'direction': directions,
            'quality': qualities,
            'regime': regimes
        }, index=features_df.index)

        # Align
        common_idx = test_df.index.intersection(signals.index)
        test_df_aligned = test_df.loc[common_idx]
        signals = signals.loc[common_idx]

        print(f"Test: {len(test_df_aligned)} bars, BUY: {(signals['direction']==2).sum()}, SELL: {(signals['direction']==0).sum()}")

        # Run backtest
        result = backtester.run(test_df_aligned, signals, symbol)
        results.append(result)

        print(f"Return: {result.total_return_pct:+.2f}% | WinRate: {result.win_rate:.1f}% | Trades: {result.total_trades} | PF: {result.profit_factor:.2f}")

    # Summary
    if not results:
        print("\nNo results!")
        return

    print("\n" + "=" * 70)
    print("CRYPTO BACKTEST SUMMARY")
    print("=" * 70)

    print(f"\n{'Symbol':<10} {'Return':>10} {'WinRate':>10} {'Trades':>8} {'PF':>8} {'MaxDD':>10} {'Sharpe':>8}")
    print("-" * 68)

    for r in results:
        pf_str = f"{r.profit_factor:.2f}" if r.profit_factor != float('inf') else "inf"
        print(f"{r.symbol:<10} {r.total_return_pct:>+9.2f}% {r.win_rate:>9.1f}% {r.total_trades:>8} {pf_str:>8} {r.max_drawdown_pct:>9.2f}% {r.sharpe_ratio:>8.2f}")

    print("-" * 68)

    # Aggregate
    avg_return = np.mean([r.total_return_pct for r in results])
    total_return = sum([r.total_return_pct for r in results])
    avg_win_rate = np.mean([r.win_rate for r in results])
    total_trades = sum([r.total_trades for r in results])
    avg_sharpe = np.mean([r.sharpe_ratio for r in results])
    profitable = sum([1 for r in results if r.total_return_pct > 0])

    print(f"\n{'AVERAGE':<10} {avg_return:>+9.2f}% {avg_win_rate:>9.1f}%")
    print(f"\nTotal Aggregate Return: {total_return:+.2f}%")
    print(f"Total Trades: {total_trades}")
    print(f"Avg Sharpe: {avg_sharpe:.2f}")
    print(f"Profitable Symbols: {profitable}/{len(results)} ({profitable/len(results)*100:.1f}%)")

    # Compare with Forex
    forex_file = os.path.join(base_dir, 'results', 'full_system', 'backtest_summary.json')
    if os.path.exists(forex_file):
        with open(forex_file, 'r') as f:
            forex = json.load(f)

        print("\n" + "=" * 70)
        print("COMPARISON: FOREX vs CRYPTO")
        print("=" * 70)
        print(f"\n{'Metric':<25} {'Forex':>15} {'Crypto':>15}")
        print("-" * 55)
        print(f"{'Total Return':<25} {forex['total_return_pct']:>+14.2f}% {avg_return:>+14.2f}%")
        print(f"{'Win Rate':<25} {forex['win_rate']:>14.1f}% {avg_win_rate:>14.1f}%")
        print(f"{'Sharpe Ratio':<25} {forex['sharpe_ratio']:>15.2f} {avg_sharpe:>15.2f}")
        print(f"{'Max Drawdown':<25} {forex['max_drawdown_pct']:>14.2f}% {np.mean([r.max_drawdown_pct for r in results]):>14.2f}%")

    # Save results
    results_data = [{
        'symbol': r.symbol,
        'total_return_pct': r.total_return_pct,
        'win_rate': r.win_rate,
        'total_trades': r.total_trades,
        'profit_factor': r.profit_factor if r.profit_factor != float('inf') else 999,
        'max_drawdown_pct': r.max_drawdown_pct,
        'sharpe_ratio': r.sharpe_ratio,
        'test_period': r.test_period
    } for r in results]

    pd.DataFrame(results_data).to_csv(os.path.join(output_dir, 'crypto_pct_results.csv'), index=False)

    summary = {
        'avg_return_pct': avg_return,
        'total_aggregate_return': total_return,
        'avg_win_rate': avg_win_rate,
        'avg_sharpe': avg_sharpe,
        'symbols_tested': len(results),
        'profitable_symbols': profitable,
        'total_trades': total_trades,
        'timestamp': datetime.now().isoformat()
    }

    with open(os.path.join(output_dir, 'crypto_pct_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")

    return results


if __name__ == '__main__':
    run_crypto_backtest()
