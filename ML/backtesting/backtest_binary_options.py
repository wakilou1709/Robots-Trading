"""
Binary Options Backtester
==========================
Tests the complete 116-feature ML system for Binary Options trading.

Binary Options Rules:
- Fixed payout (typically 80-90%) if prediction is correct
- Fixed loss (100% of stake) if prediction is wrong
- Trade outcome determined at expiration time
- No early exit possible
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train_full_system import FullFeatureEngine

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class BinaryBacktestResult:
    """Results for binary options backtest."""
    symbol: str
    total_return_pct: float
    win_rate: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    payout_rate: float
    breakeven_winrate: float
    expected_return: float
    max_drawdown_pct: float
    test_period: str


class BinaryOptionsBacktester:
    """
    Backtester for Binary Options trading.

    In binary options:
    - Correct prediction = +payout_rate% (e.g., +80%)
    - Wrong prediction = -100% of stake
    - Direction must be correct at expiration
    """

    def __init__(self,
                 initial_capital: float = 10000,
                 stake_pct: float = 0.02,  # 2% stake per trade
                 payout_rate: float = 0.80,  # 80% payout if win
                 expiration_bars: int = 1,  # 1 bar expiration
                 min_quality: int = 50,
                 min_confidence: float = 0.60):

        self.initial_capital = initial_capital
        self.stake_pct = stake_pct
        self.payout_rate = payout_rate
        self.expiration_bars = expiration_bars
        self.min_quality = min_quality
        self.min_confidence = min_confidence

        # Calculate breakeven win rate
        # To break even: wins * payout = losses * 1.0
        # wins * payout = (1 - wins) * 1.0
        # wins * (payout + 1) = 1
        # wins = 1 / (payout + 1)
        self.breakeven_winrate = 1 / (1 + payout_rate)

    def run(self, df: pd.DataFrame, signals: pd.DataFrame, symbol: str) -> BinaryBacktestResult:
        """Run binary options backtest."""
        equity = self.initial_capital
        equity_curve = [equity]

        trades = []

        for i in range(len(df) - self.expiration_bars):
            sig = signals.iloc[i] if i < len(signals) else None
            if sig is None:
                equity_curve.append(equity)
                continue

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

            # Open binary option
            entry_price = df.iloc[i]['close']
            expiration_price = df.iloc[i + self.expiration_bars]['close']

            # Calculate stake
            stake = equity * self.stake_pct

            # Determine win/loss
            if direction == 2:  # CALL (BUY)
                is_win = expiration_price > entry_price
            else:  # PUT (SELL)
                is_win = expiration_price < entry_price

            # Calculate P&L
            if is_win:
                pnl = stake * self.payout_rate
                trades.append({'type': 'CALL' if direction == 2 else 'PUT',
                              'win': True, 'pnl': pnl})
            else:
                pnl = -stake
                trades.append({'type': 'CALL' if direction == 2 else 'PUT',
                              'win': False, 'pnl': pnl})

            equity += pnl
            equity_curve.append(equity)

        # Calculate metrics
        total_return_pct = (equity - self.initial_capital) / self.initial_capital * 100

        if trades:
            winning = [t for t in trades if t['win']]
            losing = [t for t in trades if not t['win']]
            win_rate = len(winning) / len(trades)

            # Expected return per trade
            # E = win_rate * payout - (1 - win_rate) * 1
            expected_return = win_rate * self.payout_rate - (1 - win_rate)
        else:
            win_rate = 0
            expected_return = 0

        # Max drawdown
        equity_series = pd.Series(equity_curve)
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak
        max_dd = abs(drawdown.min()) * 100

        return BinaryBacktestResult(
            symbol=symbol,
            total_return_pct=total_return_pct,
            win_rate=win_rate * 100,
            total_trades=len(trades),
            winning_trades=len([t for t in trades if t['win']]),
            losing_trades=len([t for t in trades if not t['win']]),
            payout_rate=self.payout_rate * 100,
            breakeven_winrate=self.breakeven_winrate * 100,
            expected_return=expected_return * 100,
            max_drawdown_pct=max_dd,
            test_period=f"{df.index[0]} to {df.index[-1]}"
        )


def run_binary_backtest():
    """Run binary options backtest on Forex data."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models', 'full_system')
    data_dir = os.path.join(base_dir, 'data', 'historical')
    output_dir = os.path.join(base_dir, 'results', 'binary_options')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("BINARY OPTIONS BACKTEST")
    print("Testing 116 Expert Features for Binary Options")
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

    # Different payout scenarios to test
    payout_scenarios = [
        {'name': 'Standard (80%)', 'payout': 0.80},
        {'name': 'High (85%)', 'payout': 0.85},
        {'name': 'Premium (90%)', 'payout': 0.90},
    ]

    # Different expiration periods
    expiration_periods = [
        {'name': 'Daily (D1)', 'bars': 1, 'timeframe': 'D1'},
        {'name': '4-Hour (H4)', 'bars': 1, 'timeframe': 'H4'},
        {'name': 'Hourly (H1)', 'bars': 1, 'timeframe': 'H1'},
    ]

    # Find data files
    forex_symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'NZDUSD']

    all_results = []

    # Test each combination
    for exp_config in expiration_periods:
        timeframe = exp_config['timeframe']
        exp_bars = exp_config['bars']
        exp_name = exp_config['name']

        print(f"\n{'='*70}")
        print(f"EXPIRATION: {exp_name}")
        print(f"{'='*70}")

        for payout_config in payout_scenarios:
            payout = payout_config['payout']
            payout_name = payout_config['name']

            print(f"\n--- Payout: {payout_name} ---")

            backtester = BinaryOptionsBacktester(
                initial_capital=10000,
                stake_pct=0.02,
                payout_rate=payout,
                expiration_bars=exp_bars,
                min_quality=50
            )

            print(f"Breakeven Win Rate: {backtester.breakeven_winrate*100:.1f}%")

            scenario_results = []

            for symbol in forex_symbols:
                file_path = os.path.join(data_dir, f'{symbol}_{timeframe}.parquet')
                if not os.path.exists(file_path):
                    continue

                df = pd.read_parquet(file_path)
                if len(df) < 200:
                    continue

                # Use last 20% as test
                test_start = int(len(df) * 0.8)
                test_df = df.iloc[test_start:].copy()

                if len(test_df) < 50:
                    continue

                # Generate features
                try:
                    features_df, _ = feature_engine.generate_all_features(df, symbol)
                except Exception as e:
                    continue

                # Filter to test period
                features_df = features_df[features_df.index >= test_df.index[0]]
                if len(features_df) < 30:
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

                # Run backtest
                result = backtester.run(test_df_aligned, signals, symbol)
                scenario_results.append(result)

                all_results.append({
                    'expiration': exp_name,
                    'payout': payout_name,
                    'symbol': symbol,
                    'return_pct': result.total_return_pct,
                    'win_rate': result.win_rate,
                    'trades': result.total_trades,
                    'expected_return': result.expected_return,
                    'max_dd': result.max_drawdown_pct
                })

            # Print scenario summary
            if scenario_results:
                avg_return = np.mean([r.total_return_pct for r in scenario_results])
                avg_winrate = np.mean([r.win_rate for r in scenario_results])
                avg_expected = np.mean([r.expected_return for r in scenario_results])
                total_trades = sum([r.total_trades for r in scenario_results])

                print(f"\n{'Symbol':<10} {'Return':>10} {'WinRate':>10} {'Trades':>8} {'Exp.Ret':>10}")
                print("-" * 50)
                for r in scenario_results:
                    status = "WIN" if r.win_rate > r.breakeven_winrate else "LOSS"
                    print(f"{r.symbol:<10} {r.total_return_pct:>+9.2f}% {r.win_rate:>9.1f}% {r.total_trades:>8} {r.expected_return:>+9.2f}% [{status}]")
                print("-" * 50)
                print(f"{'AVERAGE':<10} {avg_return:>+9.2f}% {avg_winrate:>9.1f}% {total_trades:>8} {avg_expected:>+9.2f}%")

    # Final summary
    print("\n" + "=" * 70)
    print("BINARY OPTIONS - FINAL SUMMARY")
    print("=" * 70)

    df_results = pd.DataFrame(all_results)

    print("\nBy Expiration Period:")
    print("-" * 50)
    for exp in df_results['expiration'].unique():
        exp_data = df_results[df_results['expiration'] == exp]
        avg_ret = exp_data['return_pct'].mean()
        avg_wr = exp_data['win_rate'].mean()
        print(f"{exp:<20} Return: {avg_ret:>+8.2f}%  WinRate: {avg_wr:>6.1f}%")

    print("\nBy Payout Rate:")
    print("-" * 50)
    for pay in df_results['payout'].unique():
        pay_data = df_results[df_results['payout'] == pay]
        avg_ret = pay_data['return_pct'].mean()
        avg_wr = pay_data['win_rate'].mean()
        print(f"{pay:<20} Return: {avg_ret:>+8.2f}%  WinRate: {avg_wr:>6.1f}%")

    print("\nOverall:")
    print("-" * 50)
    overall_return = df_results['return_pct'].mean()
    overall_winrate = df_results['win_rate'].mean()
    total_trades = df_results['trades'].sum()
    profitable = (df_results['return_pct'] > 0).sum()
    total_tests = len(df_results)

    print(f"Average Return: {overall_return:+.2f}%")
    print(f"Average Win Rate: {overall_winrate:.1f}%")
    print(f"Total Trades: {total_trades}")
    print(f"Profitable Tests: {profitable}/{total_tests} ({profitable/total_tests*100:.1f}%)")

    # Compare with Forex traditional
    forex_file = os.path.join(base_dir, 'results', 'full_system', 'backtest_summary.json')
    if os.path.exists(forex_file):
        with open(forex_file, 'r') as f:
            forex = json.load(f)

        print("\n" + "=" * 70)
        print("COMPARISON: FOREX TRADITIONAL vs BINARY OPTIONS")
        print("=" * 70)
        print(f"\n{'Metric':<25} {'Forex Trad.':>15} {'Binary Opt.':>15}")
        print("-" * 55)
        print(f"{'Avg Return':<25} {forex['total_return_pct']:>+14.2f}% {overall_return:>+14.2f}%")
        print(f"{'Win Rate':<25} {forex['win_rate']:>14.1f}% {overall_winrate:>14.1f}%")

    # Save results
    df_results.to_csv(os.path.join(output_dir, 'binary_options_results.csv'), index=False)

    summary = {
        'avg_return_pct': overall_return,
        'avg_win_rate': overall_winrate,
        'total_trades': int(total_trades),
        'tests_count': total_tests,
        'profitable_tests': int(profitable),
        'timestamp': datetime.now().isoformat()
    }

    with open(os.path.join(output_dir, 'binary_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")

    return df_results


if __name__ == '__main__':
    run_binary_backtest()
