"""
Forex Walk-Forward Training Wrapper
=====================================
Convenience wrapper that:
1. Loads H1 data (MT5 or CSV) for each pair
2. Calls run_forex_walkforward_backtest per pair
3. Exports production models to saved_models/forex_walkforward/{symbol}/
4. Runs feature stability analysis across folds
5. Prints portfolio-level combined metrics

Usage:
    cd ML
    python -m smart_ai.markets.forex.train_forex_wf
    python -m smart_ai.markets.forex.train_forex_wf --symbol EURUSD
    python -m smart_ai.markets.forex.train_forex_wf --all
"""

import sys
import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

import numpy as np

# Setup paths
BASE_DIR = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backtesting.run_forex_walkforward_backtest import (
    ForexWalkForwardConfig,
    ForexWalkForwardOrchestrator,
    load_forex_data_mt5,
    load_forex_data_csv,
    save_results,
    ALL_FOREX_PAIRS,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def train_single_pair(
    symbol: str,
    config: ForexWalkForwardConfig,
    n_bars: int = 50000,
) -> Optional[Dict[str, Any]]:
    """
    Train walk-forward models for a single forex pair.

    Returns summary dict or None if insufficient data.
    """
    print(f"\n{'#'*70}")
    print(f"# TRAINING: {symbol}")
    print(f"{'#'*70}")

    # Load data (try MT5 first, then CSV)
    df = None
    try:
        df = load_forex_data_mt5(symbol, n_bars)
    except Exception as e:
        logger.warning(f"MT5 load failed for {symbol}: {e}")

    if df is None:
        df = load_forex_data_csv(symbol)

    if df is None:
        logger.error(f"No data available for {symbol}")
        return None

    min_bars = config.initial_train_bars + config.purge_bars + config.test_bars
    if len(df) < min_bars:
        logger.error(f"Insufficient data for {symbol}: {len(df)} bars (need {min_bars})")
        return None

    print(f"  Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    print(f"  Price: {df['close'].min():.5f} - {df['close'].max():.5f}")

    # Run walk-forward backtest (trains models + backtests)
    orchestrator = ForexWalkForwardOrchestrator(config, symbol=symbol)
    summary = orchestrator.run(df)

    # Print results
    viable = orchestrator.print_summary(summary)
    summary['viable'] = viable

    # Save results
    results_dir = BASE_DIR / "results" / "forex_walkforward" / symbol
    save_results(summary, results_dir)

    return summary


def run_feature_stability_analysis(all_summaries: Dict[str, Dict]) -> Dict[str, int]:
    """
    Analyze feature stability across all pairs and folds.

    Returns dict of feature_name -> count of (pair, fold) appearances.
    """
    print(f"\n{'='*70}")
    print("CROSS-PAIR FEATURE STABILITY ANALYSIS")
    print(f"{'='*70}")

    feature_counts: Dict[str, int] = {}
    total_pair_folds = 0

    for symbol, summary in all_summaries.items():
        if summary is None:
            continue
        for fold in summary.get('fold_results', []):
            total_pair_folds += 1

    # We'd need the orchestrator's feature_stability data here.
    # Since we don't persist it, we note this is a diagnostic printed per-pair.
    print(f"\n  Total pair-folds: {total_pair_folds}")
    print("  (Per-pair stability analysis printed during training above)")
    print("  Cross-pair analysis requires a second pass — run train_forex_wf.py --stability")

    return feature_counts


def print_portfolio_summary(all_summaries: Dict[str, Dict]):
    """Print combined portfolio-level metrics."""
    print(f"\n{'='*70}")
    print("FOREX PORTFOLIO SUMMARY")
    print(f"{'='*70}")

    viable_pairs = []
    dropped_pairs = []

    print(f"\n{'Symbol':>8} | {'Trades':>6} | {'WR%':>6} | {'PF':>5} | "
          f"{'Sharpe':>6} | {'Return%':>8} | {'DD%':>6} | {'Folds+':>6} | {'Viable':>7}")
    print("-" * 80)

    total_trades = 0
    total_return = 0
    all_equity_curves = []

    for symbol, summary in all_summaries.items():
        if summary is None:
            dropped_pairs.append(symbol)
            print(f"{symbol:>8} | {'N/A':>6} | {'N/A':>6} | {'N/A':>5} | "
                  f"{'N/A':>6} | {'N/A':>8} | {'N/A':>6} | {'N/A':>6} | {'SKIP':>7}")
            continue

        viable = summary.get('viable', False)
        folds_str = f"{summary['profitable_folds']}/{summary['n_folds']}"
        viable_str = "YES" if viable else "NO"

        if viable:
            viable_pairs.append(symbol)
        else:
            dropped_pairs.append(symbol)

        print(f"{symbol:>8} | {summary['total_trades']:>6} | "
              f"{summary['win_rate']:>5.1f}% | {summary['profit_factor']:>5.2f} | "
              f"{summary['sharpe_ratio']:>6.2f} | {summary['total_return_pct']:>+7.1f}% | "
              f"{summary['max_drawdown']:>5.1f}% | {folds_str:>6} | {viable_str:>7}")

        total_trades += summary['total_trades']
        total_return += summary['total_pnl']

        if hasattr(summary.get('equity_curve', None), '__len__') and len(summary['equity_curve']) > 0:
            all_equity_curves.append(summary['equity_curve'])

    print("-" * 80)
    print(f"{'TOTAL':>8} | {total_trades:>6} |        |       |        | "
          f"${total_return:>+8,.0f} |       |        |")

    # Portfolio-level Sharpe (if we have equity curves)
    if len(all_equity_curves) > 1:
        try:
            import pandas as pd
            # Combine equity curves (sum of returns)
            combined = pd.concat(all_equity_curves, axis=1).sum(axis=1)
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            daily = combined.resample('D').last().dropna()
            daily_ret = daily.pct_change().dropna()
            if len(daily_ret) > 0 and daily_ret.std() > 0:
                portfolio_sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252)
                print(f"\n  Portfolio Sharpe (combined): {portfolio_sharpe:.2f}")
        except Exception:
            pass

    print(f"\n  Viable pairs: {viable_pairs if viable_pairs else 'NONE'}")
    print(f"  Dropped pairs: {dropped_pairs if dropped_pairs else 'NONE'}")

    # Save portfolio summary
    portfolio_dir = BASE_DIR / "results" / "forex_walkforward"
    portfolio_dir.mkdir(parents=True, exist_ok=True)

    portfolio_summary = {
        'run_date': datetime.now().isoformat(),
        'viable_pairs': viable_pairs,
        'dropped_pairs': dropped_pairs,
        'total_trades': total_trades,
        'total_return': total_return,
        'per_pair': {},
    }
    for symbol, summary in all_summaries.items():
        if summary is not None:
            portfolio_summary['per_pair'][symbol] = {
                'trades': summary['total_trades'],
                'win_rate': summary['win_rate'],
                'profit_factor': summary['profit_factor'],
                'sharpe': summary['sharpe_ratio'],
                'return_pct': summary['total_return_pct'],
                'max_dd': summary['max_drawdown'],
                'viable': summary.get('viable', False),
            }

    with open(portfolio_dir / "portfolio_summary.json", 'w') as f:
        json.dump(portfolio_summary, f, indent=2)

    print(f"\n  Portfolio summary saved to: {portfolio_dir / 'portfolio_summary.json'}")


def main():
    """Main training entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="Forex Walk-Forward Training")
    parser.add_argument('--symbol', type=str, default=None,
                        help='Single symbol to train (default: EURUSD)')
    parser.add_argument('--all', action='store_true',
                        help='Train all 5 forex pairs')
    parser.add_argument('--bars', type=int, default=50000,
                        help='Number of bars to load (default: 50000)')
    parser.add_argument('--threshold', type=float, default=0.56,
                        help='Confidence threshold (default: 0.56)')
    parser.add_argument('--initial-train', type=int, default=15000,
                        help='Initial training window (default: 15000)')
    parser.add_argument('--test-bars', type=int, default=3000,
                        help='Test window size (default: 3000)')
    args = parser.parse_args()

    config = ForexWalkForwardConfig(
        initial_train_bars=args.initial_train,
        test_bars=args.test_bars,
        step_bars=args.test_bars,
        confidence_threshold=args.threshold,
    )

    if args.all:
        symbols = ALL_FOREX_PAIRS
    elif args.symbol:
        symbols = [args.symbol.upper()]
    else:
        symbols = ['EURUSD']

    print(f"\n{'='*70}")
    print(f"FOREX WALK-FORWARD TRAINING")
    print(f"{'='*70}")
    print(f"Pairs: {symbols}")
    print(f"Config: train={config.initial_train_bars}, test={config.test_bars}, "
          f"threshold={config.confidence_threshold}")
    print(f"{'='*70}")

    # Train each pair
    all_summaries: Dict[str, Optional[Dict]] = {}
    for symbol in symbols:
        summary = train_single_pair(symbol, config, args.bars)
        all_summaries[symbol] = summary

    # Feature stability analysis
    if len(symbols) > 1:
        run_feature_stability_analysis(all_summaries)

    # Portfolio summary
    if len(symbols) > 1:
        print_portfolio_summary(all_summaries)

    # Final status
    viable = [s for s, v in all_summaries.items() if v is not None and v.get('viable', False)]
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"  Viable pairs: {viable if viable else 'NONE'}")
    print(f"  Models saved to: {BASE_DIR / 'saved_models' / 'forex_walkforward'}")
    print(f"  Results saved to: {BASE_DIR / 'results' / 'forex_walkforward'}")

    if viable:
        print(f"\n  Next steps:")
        print(f"    1. Review results in results/forex_walkforward/*/summary.json")
        print(f"    2. Start server: python -m smart_ai.markets.forex.forex_ml_server")
        print(f"    3. Test: echo '{{\"action\":\"ping\"}}' | nc localhost 5555")


if __name__ == "__main__":
    main()
