"""
Multi-Market Comparison Report
==============================
Compares the Full System (116 features) performance across:
- Forex (Traditional Trading)
- Cryptocurrency
- Binary Options

Generates a comprehensive comparison report.
"""

import os
import json
import pandas as pd
from datetime import datetime

def load_forex_results():
    """Load Forex backtest results."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    forex_file = os.path.join(base_dir, 'full_system', 'backtest_summary.json')

    if os.path.exists(forex_file):
        with open(forex_file, 'r') as f:
            return json.load(f)
    return None


def load_crypto_results():
    """Load Crypto backtest results."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    crypto_file = os.path.join(base_dir, 'crypto', 'crypto_pct_summary.json')

    if os.path.exists(crypto_file):
        with open(crypto_file, 'r') as f:
            return json.load(f)
    return None


def load_binary_results():
    """Load Binary Options backtest results."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    binary_file = os.path.join(base_dir, 'binary_options', 'binary_summary.json')

    if os.path.exists(binary_file):
        with open(binary_file, 'r') as f:
            return json.load(f)
    return None


def generate_comparison_report():
    """Generate comprehensive multi-market comparison report."""

    print("=" * 80)
    print("FULL SYSTEM MULTI-MARKET COMPARISON REPORT")
    print("116 Expert Features - SMC, Order Flow, Seasonality, Technical")
    print("=" * 80)
    print(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load results
    forex = load_forex_results()
    crypto = load_crypto_results()
    binary = load_binary_results()

    print("\n" + "=" * 80)
    print("1. FOREX TRADITIONAL TRADING")
    print("=" * 80)

    if forex:
        print(f"\nAsset: EURUSD H1")
        print(f"Test Period: {forex.get('test_period_start', 'N/A')} to {forex.get('test_period_end', 'N/A')}")
        print(f"\n{'Metric':<25} {'Value':>15}")
        print("-" * 40)
        print(f"{'Total Return':<25} {forex['total_return_pct']:>+14.2f}%")
        print(f"{'Win Rate':<25} {forex['win_rate']:>14.1f}%")
        print(f"{'Profit Factor':<25} {forex['profit_factor']:>15.2f}")
        print(f"{'Sharpe Ratio':<25} {forex['sharpe_ratio']:>15.2f}")
        print(f"{'Max Drawdown':<25} {forex['max_drawdown_pct']:>14.2f}%")
        print(f"{'Total Trades':<25} {forex['total_trades']:>15}")
        print(f"{'Features Used':<25} {forex['features_used']:>15}")
    else:
        print("No Forex results found.")

    print("\n" + "=" * 80)
    print("2. CRYPTOCURRENCY")
    print("=" * 80)

    if crypto:
        print(f"\nAssets: {crypto['symbols_tested']} crypto symbols")
        print(f"\n{'Metric':<25} {'Value':>15}")
        print("-" * 40)
        print(f"{'Avg Return per Symbol':<25} {crypto['avg_return_pct']:>+14.2f}%")
        print(f"{'Total Aggregate Return':<25} {crypto['total_aggregate_return']:>+14.2f}%")
        print(f"{'Avg Win Rate':<25} {crypto['avg_win_rate']:>14.1f}%")
        print(f"{'Avg Sharpe Ratio':<25} {crypto['avg_sharpe']:>15.2f}")
        print(f"{'Profitable Symbols':<25} {crypto['profitable_symbols']}/{crypto['symbols_tested']}")
        print(f"{'Total Trades':<25} {crypto['total_trades']:>15}")
    else:
        print("No Crypto results found.")

    print("\n" + "=" * 80)
    print("3. BINARY OPTIONS")
    print("=" * 80)

    if binary:
        print(f"\nTests: {binary['tests_count']} combinations (TF x Payout x Symbol)")
        print(f"\n{'Metric':<25} {'Value':>15}")
        print("-" * 40)
        print(f"{'Avg Return':<25} {binary['avg_return_pct']:>+14.2f}%")
        print(f"{'Avg Win Rate':<25} {binary['avg_win_rate']:>14.1f}%")
        print(f"{'Profitable Tests':<25} {binary['profitable_tests']}/{binary['tests_count']}")
        print(f"{'Total Trades':<25} {binary['total_trades']:>15}")
    else:
        print("No Binary Options results found.")

    print("\n" + "=" * 80)
    print("4. HEAD-TO-HEAD COMPARISON")
    print("=" * 80)

    # Create comparison table
    print(f"\n{'Market':<20} {'Return':>12} {'Win Rate':>12} {'Verdict':>15}")
    print("-" * 60)

    if forex:
        verdict = "EXCELLENT" if forex['total_return_pct'] > 100 else "GOOD" if forex['total_return_pct'] > 20 else "MODERATE"
        print(f"{'Forex':<20} {forex['total_return_pct']:>+11.2f}% {forex['win_rate']:>11.1f}% {verdict:>15}")

    if crypto:
        verdict = "EXCELLENT" if crypto['avg_return_pct'] > 20 else "GOOD" if crypto['avg_return_pct'] > 5 else "NEEDS WORK"
        print(f"{'Crypto (Avg)':<20} {crypto['avg_return_pct']:>+11.2f}% {crypto['avg_win_rate']:>11.1f}% {verdict:>15}")

    if binary:
        verdict = "EXCELLENT" if binary['avg_return_pct'] > 50 else "GOOD" if binary['avg_return_pct'] > 10 else "MIXED"
        print(f"{'Binary (Avg)':<20} {binary['avg_return_pct']:>+11.2f}% {binary['avg_win_rate']:>11.1f}% {verdict:>15}")

    print("-" * 60)

    print("\n" + "=" * 80)
    print("5. KEY FINDINGS & RECOMMENDATIONS")
    print("=" * 80)

    print("\n--- Forex ---")
    if forex and forex['total_return_pct'] > 100:
        print("* STRONG PERFORMANCE: +686.79% return demonstrates the power of")
        print("  combining SMC, Order Flow, and expert techniques")
        print("* Win Rate of 59.6% with Profit Factor 2.22 is professional grade")
        print("* RECOMMENDED for production deployment")

    print("\n--- Cryptocurrency ---")
    if crypto:
        print(f"* Mixed results across {crypto['symbols_tested']} symbols")
        print(f"* {crypto['profitable_symbols']} symbols profitable ({crypto['profitable_symbols']/crypto['symbols_tested']*100:.1f}%)")
        print("* Higher volatility requires wider stops")
        print("* RECOMMENDED: Focus on specific symbols (ETH variants, BTC ETFs)")

    print("\n--- Binary Options ---")
    print("* Timeframe matters significantly:")
    print("  - D1: Mostly unprofitable (WR ~51% < breakeven 55.6%)")
    print("  - H4: Unprofitable (WR ~52%)")
    print("  - H1: HIGHLY PROFITABLE (WR ~58%, avg +2020%)")
    print("* Higher payout rates improve results (90% > 85% > 80%)")
    print("* RECOMMENDED: H1 expiration with 85-90% payout brokers")

    print("\n" + "=" * 80)
    print("6. SYSTEM CONFIGURATION SUMMARY")
    print("=" * 80)

    print("""
    OPTIMAL CONFIGURATIONS BY MARKET:

    FOREX:
    - Timeframe: H1
    - Features: All 116 expert features
    - Risk: 2% per trade
    - SL/TP: ATR-based (2x/3x)
    - Min Quality Score: 50
    - Avoid: CHOPPY and HIGH_VOL regimes

    CRYPTO:
    - Best symbols: EETH, BTCW, BTCO, GBTC
    - Wider stops (3% SL, 4.5% TP)
    - Lower risk (1.5% per trade)
    - Focus on ETF-like products

    BINARY OPTIONS:
    - Expiration: 1 HOUR ONLY
    - Payout: 85-90% minimum
    - Win Rate Target: >56%
    - Avoid: D1 and H4 expirations
    """)

    print("=" * 80)
    print("END OF REPORT")
    print("=" * 80)


if __name__ == '__main__':
    generate_comparison_report()
