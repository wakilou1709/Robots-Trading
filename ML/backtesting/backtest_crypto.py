"""
Crypto Backtester - Full System
===============================
Tests the complete 116-feature ML system on cryptocurrency data.
Compares performance with Forex results.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train_full_system import FullFeatureEngine
from backtesting.backtest_engine import BacktestEngine, BacktestConfig, print_results

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Crypto-specific configurations
CRYPTO_CONFIGS = {
    'BTC': {
        'spread_pips': 50.0,  # BTC spread in USD
        'pip_value': 1.0,     # 1 pip = $1
        'min_lot': 0.01,
        'volatility_multiplier': 3.0,  # Higher volatility
    },
    'ETH': {
        'spread_pips': 5.0,
        'pip_value': 1.0,
        'min_lot': 0.1,
        'volatility_multiplier': 3.5,
    },
    'LTC': {
        'spread_pips': 0.5,
        'pip_value': 0.01,
        'min_lot': 1.0,
        'volatility_multiplier': 4.0,
    },
    'BCH': {
        'spread_pips': 1.0,
        'pip_value': 0.01,
        'min_lot': 0.5,
        'volatility_multiplier': 4.0,
    },
    'DEFAULT': {
        'spread_pips': 10.0,
        'pip_value': 0.01,
        'min_lot': 0.1,
        'volatility_multiplier': 3.0,
    }
}


def get_crypto_config(symbol: str) -> dict:
    """Get configuration for a crypto symbol."""
    for key in CRYPTO_CONFIGS:
        if key in symbol.upper():
            return CRYPTO_CONFIGS[key]
    return CRYPTO_CONFIGS['DEFAULT']


def load_crypto_data(data_dir: str, symbol: str, timeframe: str = 'D1') -> pd.DataFrame:
    """Load crypto data from parquet files."""
    file_name = f"{symbol}_{timeframe}.parquet"
    file_path = os.path.join(data_dir, file_name)

    if not os.path.exists(file_path):
        # Try without underscore
        file_name = f"{symbol}{timeframe}.parquet"
        file_path = os.path.join(data_dir, file_name)

    if os.path.exists(file_path):
        df = pd.read_parquet(file_path)
        return df
    return None


def backtest_single_crypto(
    symbol: str,
    df: pd.DataFrame,
    models: dict,
    feature_engine: FullFeatureEngine,
    feature_names: List[str]
) -> Tuple[dict, pd.DataFrame]:
    """Run backtest on a single crypto symbol."""

    config = get_crypto_config(symbol)

    print(f"\n{'='*50}")
    print(f"Backtesting {symbol}")
    print(f"{'='*50}")
    print(f"Data: {len(df)} bars")
    print(f"Period: {df.index[0]} to {df.index[-1]}")

    # Use 80% for warmup, 20% for test (like Forex backtest)
    test_start = int(len(df) * 0.8)
    test_df = df.iloc[test_start:].copy()

    if len(test_df) < 50:
        print(f"Not enough test data ({len(test_df)} bars). Skipping.")
        return None, None

    # Generate features
    print(f"Generating 116 expert features...")
    try:
        features_df, _ = feature_engine.generate_all_features(df, symbol)
    except Exception as e:
        print(f"Error generating features: {e}")
        return None, None

    # Keep only test period features
    features_df = features_df[features_df.index >= test_df.index[0]]

    if len(features_df) < 30:
        print(f"Not enough feature samples ({len(features_df)}). Skipping.")
        return None, None

    # Align features with model expectations
    for feat in feature_names:
        if feat not in features_df.columns:
            features_df[feat] = 0.0

    features_df = features_df[feature_names]

    # Scale and predict
    X = models['scaler'].transform(features_df.values)

    directions = models['direction'].predict(X)
    regimes = models['regime'].predict(X)
    qualities = models['quality'].predict(X)

    # Create signals
    signals = pd.DataFrame({
        'direction': directions,
        'quality': qualities,
        'regime': regimes
    }, index=features_df.index)

    # Align test_df with signals
    common_idx = test_df.index.intersection(signals.index)
    test_df_aligned = test_df.loc[common_idx]
    signals = signals.loc[common_idx]

    print(f"Test samples: {len(signals)}")
    print(f"BUY: {(signals['direction'] == 2).sum()}, SELL: {(signals['direction'] == 0).sum()}")

    # Configure backtest for crypto (adjust for higher volatility)
    bt_config = BacktestConfig(
        initial_capital=10000,
        spread_pips=config['spread_pips'],
        commission_per_lot=0.0,  # Most crypto exchanges have no commission
        slippage_pips=config['spread_pips'] * 0.5,  # Slippage based on spread
        risk_per_trade=0.015,  # Slightly lower risk for crypto volatility
        min_quality_score=50,
        allowed_regimes=[0, 1, 2],  # Avoid HIGH_VOL and CHOPPY
        default_sl_atr=3.0,  # Wider stops for crypto
        default_tp_atr=4.5   # Wider targets for crypto
    )

    # Run backtest
    engine = BacktestEngine(bt_config)
    result = engine.run(test_df_aligned, signals, symbol)

    return {
        'symbol': symbol,
        'total_return_pct': result.total_return_pct,
        'sharpe_ratio': result.sharpe_ratio,
        'max_drawdown_pct': result.max_drawdown,
        'total_trades': result.total_trades,
        'win_rate': result.win_rate,
        'profit_factor': result.profit_factor,
        'test_period': f"{test_df_aligned.index[0]} to {test_df_aligned.index[-1]}",
        'test_bars': len(test_df_aligned)
    }, result.equity_curve


def run_crypto_backtest():
    """Run backtest on all crypto symbols."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models', 'full_system')
    data_dir = os.path.join(base_dir, 'data', 'crypto')
    output_dir = os.path.join(base_dir, 'results', 'crypto')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("CRYPTO FULL SYSTEM BACKTEST")
    print("Testing 116 Expert Features on Cryptocurrency Data")
    print("=" * 70)

    # Load models
    print("\nLoading full system models...")
    models = {
        'direction': joblib.load(os.path.join(model_dir, 'full_direction_predictor.joblib')),
        'regime': joblib.load(os.path.join(model_dir, 'full_regime_classifier.joblib')),
        'quality': joblib.load(os.path.join(model_dir, 'full_quality_scorer.joblib')),
        'scaler': joblib.load(os.path.join(model_dir, 'full_scaler.joblib'))
    }

    with open(os.path.join(model_dir, 'full_feature_names.json'), 'r') as f:
        feature_names = json.load(f)

    print(f"Loaded model with {len(feature_names)} features")

    # Initialize feature engine
    feature_engine = FullFeatureEngine()

    # Find all crypto D1 files
    crypto_files = [f for f in os.listdir(data_dir) if f.endswith('_D1.parquet')]

    # Prioritize main cryptos
    priority_symbols = ['BTC', 'ETH', 'LTC', 'BCH']

    # Extract unique symbols
    all_symbols = list(set([f.replace('_D1.parquet', '') for f in crypto_files]))

    # Sort: priority first, then alphabetically
    def sort_key(s):
        for i, p in enumerate(priority_symbols):
            if p in s:
                return (0, i, s)
        return (1, 0, s)

    all_symbols = sorted(all_symbols, key=sort_key)

    print(f"\nFound {len(all_symbols)} crypto symbols to test")

    # Run backtests
    results = []
    equity_curves = {}

    for symbol in all_symbols[:20]:  # Limit to 20 symbols to avoid timeout
        df = load_crypto_data(data_dir, symbol, 'D1')

        if df is None or len(df) < 100:
            print(f"Skipping {symbol}: insufficient data")
            continue

        result, equity = backtest_single_crypto(
            symbol, df, models, feature_engine, feature_names
        )

        if result is not None:
            results.append(result)
            equity_curves[symbol] = equity

            # Print mini summary
            print(f"  Return: {result['total_return_pct']:+.2f}%")
            print(f"  Win Rate: {result['win_rate']:.1%}")
            print(f"  Sharpe: {result['sharpe_ratio']:.2f}")

    # Aggregate results
    if not results:
        print("\nNo valid backtest results!")
        return

    print("\n" + "=" * 70)
    print("CRYPTO BACKTEST SUMMARY")
    print("=" * 70)

    results_df = pd.DataFrame(results)

    print(f"\n{'Symbol':<10} {'Return':>10} {'WinRate':>10} {'Sharpe':>10} {'Trades':>10} {'PF':>10}")
    print("-" * 62)

    for _, row in results_df.iterrows():
        print(f"{row['symbol']:<10} {row['total_return_pct']:>+9.2f}% "
              f"{row['win_rate']:>9.1%} {row['sharpe_ratio']:>10.2f} "
              f"{row['total_trades']:>10} {row['profit_factor']:>10.2f}")

    print("-" * 62)

    # Aggregate statistics
    avg_return = results_df['total_return_pct'].mean()
    total_return = results_df['total_return_pct'].sum()
    avg_win_rate = results_df['win_rate'].mean()
    avg_sharpe = results_df['sharpe_ratio'].mean()
    profitable = (results_df['total_return_pct'] > 0).sum()

    print(f"\n{'AVERAGE':<10} {avg_return:>+9.2f}% {avg_win_rate:>9.1%} {avg_sharpe:>10.2f}")
    print(f"\nTotal Aggregate Return: {total_return:+.2f}%")
    print(f"Profitable Symbols: {profitable}/{len(results_df)} ({profitable/len(results_df):.1%})")

    # Compare with Forex results
    forex_results_file = os.path.join(base_dir, 'results', 'full_system', 'backtest_summary.json')
    if os.path.exists(forex_results_file):
        with open(forex_results_file, 'r') as f:
            forex_results = json.load(f)

        print("\n" + "=" * 70)
        print("COMPARISON: FOREX vs CRYPTO")
        print("=" * 70)
        print(f"\n{'Metric':<25} {'Forex':>15} {'Crypto (Avg)':>15}")
        print("-" * 55)
        print(f"{'Total Return':<25} {forex_results['total_return_pct']:>+14.2f}% {avg_return:>+14.2f}%")
        print(f"{'Win Rate':<25} {forex_results['win_rate']:>14.1%} {avg_win_rate:>14.1%}")
        print(f"{'Sharpe Ratio':<25} {forex_results['sharpe_ratio']:>15.2f} {avg_sharpe:>15.2f}")
        print(f"{'Max Drawdown':<25} {forex_results['max_drawdown_pct']:>14.2f}% {results_df['max_drawdown_pct'].mean():>14.2f}%")

    # Save results
    results_df.to_csv(os.path.join(output_dir, 'crypto_backtest_results.csv'), index=False)

    summary = {
        'avg_return_pct': avg_return,
        'total_aggregate_return_pct': total_return,
        'avg_win_rate': avg_win_rate,
        'avg_sharpe_ratio': avg_sharpe,
        'symbols_tested': len(results_df),
        'profitable_symbols': int(profitable),
        'timestamp': datetime.now().isoformat()
    }

    with open(os.path.join(output_dir, 'crypto_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")

    return results_df


if __name__ == '__main__':
    run_crypto_backtest()
