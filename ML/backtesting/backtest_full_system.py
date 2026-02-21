"""
Full System Backtester
======================
Backtests the complete ML system with ALL 116 expert features.
Uses realistic spread, slippage, and commission costs.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train_full_system import FullFeatureEngine
from backtesting.backtest_engine import BacktestEngine, BacktestConfig, print_results

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_full_backtest():
    """Run backtest with full system models."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models', 'full_system')
    data_dir = os.path.join(base_dir, 'data', 'historical')
    output_dir = os.path.join(base_dir, 'results', 'full_system')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("FULL SYSTEM BACKTEST")
    print("Using 116 Expert Features")
    print("=" * 70)

    # Load models
    print("\nLoading full system models...")
    direction_model = joblib.load(os.path.join(model_dir, 'full_direction_predictor.joblib'))
    regime_model = joblib.load(os.path.join(model_dir, 'full_regime_classifier.joblib'))
    quality_model = joblib.load(os.path.join(model_dir, 'full_quality_scorer.joblib'))
    scaler = joblib.load(os.path.join(model_dir, 'full_scaler.joblib'))

    # Load feature names
    with open(os.path.join(model_dir, 'full_feature_names.json'), 'r') as f:
        feature_names = json.load(f)

    print(f"Loaded {len(feature_names)} feature definitions")

    # Initialize feature engine
    feature_engine = FullFeatureEngine()

    # Find test data
    test_file = os.path.join(data_dir, 'EURUSD_H1.parquet')
    if not os.path.exists(test_file):
        print(f"ERROR: Test file not found: {test_file}")
        return

    # Load data
    print(f"\nLoading test data: {test_file}")
    df = pd.read_parquet(test_file)

    # Use last 20% as out-of-sample test
    test_start = int(len(df) * 0.8)
    test_df = df.iloc[test_start:].copy()

    print(f"Test period: {test_df.index[0]} to {test_df.index[-1]}")
    print(f"Test samples: {len(test_df)}")

    # Generate features for test data
    print("\nGenerating 116 expert features...")
    features_df, _ = feature_engine.generate_all_features(test_df, 'EURUSD')

    if len(features_df) == 0:
        print("ERROR: No features generated")
        return

    print(f"Generated {len(features_df)} feature samples")

    # Align features with existing feature names
    # Ensure we have the same features in the same order
    for feat in feature_names:
        if feat not in features_df.columns:
            features_df[feat] = 0.0

    features_df = features_df[feature_names]

    # Scale features
    X = scaler.transform(features_df.values)

    # Generate predictions
    print("\nGenerating predictions...")
    directions = direction_model.predict(X)
    regimes = regime_model.predict(X)
    qualities = quality_model.predict(X)

    # Create signals DataFrame
    signals = pd.DataFrame({
        'direction': directions,
        'quality': qualities,
        'regime': regimes
    }, index=features_df.index)

    # Align test_df with signals
    common_idx = test_df.index.intersection(signals.index)
    test_df_aligned = test_df.loc[common_idx]
    signals = signals.loc[common_idx]

    print(f"Aligned samples: {len(signals)}")

    # Print signal distribution
    print("\nSignal Distribution:")
    print(f"  BUY signals: {(signals['direction'] == 2).sum()}")
    print(f"  SELL signals: {(signals['direction'] == 0).sum()}")
    print(f"  HOLD signals: {(signals['direction'] == 1).sum()}")
    print(f"  Avg Quality: {signals['quality'].mean():.1f}")

    # Configure backtest with realistic costs
    config = BacktestConfig(
        initial_capital=10000,
        spread_pips=1.0,
        commission_per_lot=7.0,
        slippage_pips=0.5,
        risk_per_trade=0.02,
        min_quality_score=50,  # Only trade when quality > 50
        allowed_regimes=[0, 1, 2]  # Exclude HIGH_VOLATILITY (3) and CHOPPY (4)
    )

    # Run backtest
    print("\nRunning backtest with realistic costs...")
    engine = BacktestEngine(config)
    result = engine.run(test_df_aligned, signals, 'EURUSD')

    # Print results
    print_results(result)

    # Save results
    result.equity_curve.to_csv(os.path.join(output_dir, 'equity_curve.csv'))
    result.drawdown_curve.to_csv(os.path.join(output_dir, 'drawdown_curve.csv'))

    trades_df = pd.DataFrame([{
        'entry_time': t.entry_time,
        'exit_time': t.exit_time,
        'type': t.trade_type.value,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'size': t.size,
        'pnl': t.pnl,
        'pnl_pips': t.pnl_pips,
        'exit_reason': t.exit_reason
    } for t in result.trades])
    trades_df.to_csv(os.path.join(output_dir, 'trades.csv'), index=False)

    # Save summary
    summary = {
        'total_return_pct': result.total_return_pct,
        'sharpe_ratio': result.sharpe_ratio,
        'sortino_ratio': result.sortino_ratio,
        'max_drawdown_pct': result.max_drawdown_pct,
        'total_trades': result.total_trades,
        'win_rate': result.win_rate,
        'profit_factor': result.profit_factor,
        'total_commission': result.total_commission,
        'total_slippage': result.total_slippage,
        'test_period_start': str(test_df_aligned.index[0]),
        'test_period_end': str(test_df_aligned.index[-1]),
        'features_used': len(feature_names)
    }

    with open(os.path.join(output_dir, 'backtest_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {output_dir}")

    return result


if __name__ == '__main__':
    run_full_backtest()
