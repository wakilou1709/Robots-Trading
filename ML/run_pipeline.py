"""
Smart AI Complete Pipeline
==========================
Runs the full ML pipeline:
1. Data Collection (5 years from MT5)
2. Label Generation
3. Model Training
4. Backtesting
5. Results Analysis

Usage:
    python run_pipeline.py --full          # Run everything
    python run_pipeline.py --collect       # Only collect data
    python run_pipeline.py --train         # Only train models
    python run_pipeline.py --backtest      # Only run backtest
"""

import os
import sys
import argparse
from datetime import datetime
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_data_collection():
    """Run data collection from MT5."""
    print("\n" + "=" * 70)
    print("STEP 1: DATA COLLECTION")
    print("=" * 70)

    from data_collection.collect_historical_data import MT5DataCollector, CONFIG

    collector = MT5DataCollector()

    if not collector.connect():
        print("\nERROR: Could not connect to MetaTrader 5")
        print("Make sure MT5 is running and you are logged in.")
        return False

    try:
        data = collector.collect_all(
            symbols=CONFIG['symbols'],
            timeframes=['H1', 'H4', 'D1'],
            years=5
        )

        print(f"\nCollected data for {collector.collection_stats['symbols_collected']} symbols")
        print(f"Total bars: {collector.collection_stats['total_bars']:,}")

        return True

    finally:
        collector.disconnect()


def run_label_generation():
    """Generate training labels."""
    print("\n" + "=" * 70)
    print("STEP 2: LABEL GENERATION")
    print("=" * 70)

    from data_collection.generate_labels import process_historical_data

    data_dir = os.path.join(BASE_DIR, 'data', 'historical')
    output_dir = os.path.join(BASE_DIR, 'data', 'training')

    if not os.path.exists(data_dir):
        print(f"\nERROR: Historical data not found in {data_dir}")
        return False

    process_historical_data(data_dir, output_dir, forward_periods=10)

    return True


def run_model_training():
    """Train ML models."""
    print("\n" + "=" * 70)
    print("STEP 3: MODEL TRAINING")
    print("=" * 70)

    from training.train_models import train_all_models

    data_dir = os.path.join(BASE_DIR, 'data', 'training')
    output_dir = os.path.join(BASE_DIR, 'saved_models', 'smart_ai')

    if not os.path.exists(data_dir):
        print(f"\nERROR: Training data not found in {data_dir}")
        return False

    train_all_models(data_dir, output_dir)

    return True


def run_backtest():
    """Run backtesting."""
    print("\n" + "=" * 70)
    print("STEP 4: BACKTESTING")
    print("=" * 70)

    import pandas as pd
    import numpy as np
    import joblib
    from backtesting.backtest_engine import BacktestEngine, BacktestConfig, print_results
    from training.train_models import FeatureEngineering
    from sklearn.preprocessing import StandardScaler

    # Load models
    model_dir = os.path.join(BASE_DIR, 'saved_models', 'smart_ai')
    data_dir = os.path.join(BASE_DIR, 'data', 'historical')

    if not os.path.exists(model_dir):
        print(f"\nERROR: Models not found in {model_dir}")
        return False

    # Load models
    print("\nLoading trained models...")
    direction_model = joblib.load(os.path.join(model_dir, 'direction_predictor.joblib'))
    quality_model = joblib.load(os.path.join(model_dir, 'quality_scorer.joblib'))
    regime_model = joblib.load(os.path.join(model_dir, 'regime_classifier.joblib'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.joblib'))

    # Find test data (use one symbol for demo)
    test_file = None
    for f in os.listdir(data_dir):
        if f.endswith('.parquet') and 'EURUSD' in f and 'H1' in f:
            test_file = os.path.join(data_dir, f)
            break

    if not test_file:
        print("\nERROR: No test data found")
        return False

    print(f"Loading test data: {test_file}")
    df = pd.read_parquet(test_file)

    # Use last 20% as out-of-sample test
    test_start = int(len(df) * 0.8)
    test_df = df.iloc[test_start:].copy()

    # Store original datetime index for backtest
    original_index = test_df.index.copy()
    print(f"Test period: {original_index[0]} to {original_index[-1]}")
    print(f"Test samples: {len(test_df)}")

    # Add indicators needed for feature generation (same as training data)
    # ATR
    high_low = test_df['high'] - test_df['low']
    high_close = abs(test_df['high'] - test_df['close'].shift())
    low_close = abs(test_df['low'] - test_df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    test_df['atr'] = tr.rolling(window=14).mean()

    # ADX
    plus_dm = test_df['high'].diff()
    minus_dm = test_df['low'].diff().abs() * -1
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm > 0] = 0
    minus_dm = minus_dm.abs()
    atr = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / (atr + 1e-10))
    minus_di = 100 * (minus_dm.rolling(14).mean() / (atr + 1e-10))
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    test_df['adx'] = dx.rolling(14).mean()

    # Reset index before feature generation (consistent with training)
    test_df = test_df.reset_index(drop=True)

    # Generate features
    print("\nGenerating features...")
    features_df, feature_names = FeatureEngineering.create_features(test_df)

    # Align
    valid_idx = features_df.index
    features_df = features_df.loc[valid_idx]
    test_df = test_df.loc[valid_idx]

    # Restore datetime index for backtest engine
    valid_datetime_idx = original_index[valid_idx]
    test_df.index = valid_datetime_idx
    features_df.index = valid_datetime_idx

    # Scale and predict
    X = scaler.transform(features_df.values)

    print("Generating predictions...")
    directions = direction_model.predict(X)
    qualities = quality_model.predict(X)
    regimes = regime_model.predict(X)

    # Create signals DataFrame
    signals = pd.DataFrame({
        'direction': directions,
        'quality': qualities,
        'regime': regimes
    }, index=features_df.index)

    # Configure backtest
    config = BacktestConfig(
        initial_capital=10000,
        spread_pips=1.0,
        commission_per_lot=7.0,
        slippage_pips=0.5,
        risk_per_trade=0.02,
        min_quality_score=50,
        allowed_regimes=[0, 1, 2]  # Exclude HIGH_VOLATILITY (3) and CHOPPY (4)
    )

    # Run backtest
    print("\nRunning backtest...")
    engine = BacktestEngine(config)
    result = engine.run(test_df, signals, 'EURUSD')

    # Print results
    print_results(result)

    # Save equity curve
    output_dir = os.path.join(BASE_DIR, 'results')
    os.makedirs(output_dir, exist_ok=True)

    result.equity_curve.to_csv(os.path.join(output_dir, 'equity_curve.csv'))
    result.drawdown_curve.to_csv(os.path.join(output_dir, 'drawdown_curve.csv'))

    # Save trade log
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

    print(f"\nResults saved to {output_dir}")

    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Smart AI ML Pipeline')
    parser.add_argument('--full', action='store_true', help='Run full pipeline')
    parser.add_argument('--collect', action='store_true', help='Only collect data')
    parser.add_argument('--labels', action='store_true', help='Only generate labels')
    parser.add_argument('--train', action='store_true', help='Only train models')
    parser.add_argument('--backtest', action='store_true', help='Only run backtest')

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("SMART AI - ML PIPELINE")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Default to full if no args
    if not any([args.full, args.collect, args.labels, args.train, args.backtest]):
        args.full = True

    success = True

    if args.full or args.collect:
        if not run_data_collection():
            print("\nData collection failed. Cannot continue.")
            success = False

    if success and (args.full or args.labels):
        if not run_label_generation():
            print("\nLabel generation failed. Cannot continue.")
            success = False

    if success and (args.full or args.train):
        if not run_model_training():
            print("\nModel training failed. Cannot continue.")
            success = False

    if success and (args.full or args.backtest):
        if not run_backtest():
            print("\nBacktesting failed.")
            success = False

    print("\n" + "=" * 70)
    print(f"Pipeline {'completed successfully' if success else 'completed with errors'}")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == '__main__':
    main()
