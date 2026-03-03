"""
test_integration.py - Test intégré Robot EA + IA
================================================
Simule ce que fait le robot MT5 pour tester la pipeline complète:
1. Charge les données OHLCV
2. Calcule les features (comme le serveur ML)
3. Fait des prédictions
4. Simule des trades
5. Calcule les métriques

Usage:
    python test_integration.py --symbol EURUSD --type forex
    python test_integration.py --symbol BTCUSDT --type crypto
    python test_integration.py --symbol EURUSD --type binary
"""

import os
import sys
import json
import socket
import argparse
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)


class IntegrationTester:
    """Test complet de l'intégration Robot + IA."""

    def __init__(self, model_type: str = 'forex', server_host: str = '127.0.0.1', server_port: int = 5555):
        self.model_type = model_type
        self.server_host = server_host
        self.server_port = server_port

        # Load unified models
        self.model_dir = os.path.join(SCRIPT_DIR, 'saved_models', f'{model_type}_unified')
        self.feature_engine = None
        self.model = None
        self.scaler = None

        # Trading simulation
        self.trades = []
        self.balance = 10000.0
        self.initial_balance = 10000.0

    def load_models(self, symbol: str) -> bool:
        """Load models for a symbol."""
        try:
            from features.expert_feature_engine import ExpertFeatureEngine
            import joblib
            import xgboost as xgb

            self.feature_engine = ExpertFeatureEngine(include_collectors=False)

            symbol_dir = os.path.join(self.model_dir, symbol.lower())
            if not os.path.exists(symbol_dir):
                logger.error(f"Model directory not found: {symbol_dir}")
                return False

            # Load feature names (to ensure alignment)
            feature_names_path = os.path.join(symbol_dir, 'feature_names.json')
            if os.path.exists(feature_names_path):
                with open(feature_names_path, 'r') as f:
                    self.expected_features = json.load(f)
                logger.info(f"Expecting {len(self.expected_features)} features")
            else:
                self.expected_features = None

            # Load scaler
            scaler_path = os.path.join(symbol_dir, 'scaler.pkl')
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                logger.info(f"Loaded scaler from {scaler_path}")

            # Load XGBoost model
            model_path = os.path.join(symbol_dir, 'xgboost_model.json')
            if os.path.exists(model_path):
                self.model = xgb.XGBClassifier()
                self.model.load_model(model_path)
                logger.info(f"Loaded XGBoost model from {model_path}")
                return True

            # Try LightGBM
            lgb_path = os.path.join(symbol_dir, 'lightgbm_model.txt')
            if os.path.exists(lgb_path):
                import lightgbm as lgb
                self.model = lgb.Booster(model_file=lgb_path)
                logger.info(f"Loaded LightGBM model from {lgb_path}")
                return True

            logger.error("No model found")
            return False

        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False

    def load_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load historical data for testing."""
        data_dir = os.path.join(SCRIPT_DIR, 'data')

        if self.model_type == 'binary':
            data_dir = os.path.join(data_dir, 'binary')

        patterns = [
            os.path.join(data_dir, f'{symbol}_data.csv'),
            os.path.join(data_dir, f'{symbol}_1h.csv'),
            os.path.join(data_dir, f'{symbol}_m5.csv'),
            os.path.join(data_dir, f'{symbol}_15m.csv'),
            os.path.join(SCRIPT_DIR, 'data', f'{symbol}_data.csv'),
            os.path.join(SCRIPT_DIR, 'data', 'crypto', f'{symbol}_15m.csv'),
        ]

        for path in patterns:
            if os.path.exists(path):
                df = pd.read_csv(path)
                df.columns = [c.lower() for c in df.columns]

                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime'])
                    df = df.set_index('datetime')
                elif 'time' in df.columns:
                    df['datetime'] = pd.to_datetime(df['time'])
                    df = df.set_index('datetime')

                logger.info(f"Loaded {len(df)} bars from {path}")
                return df

        logger.error(f"No data found for {symbol}")
        return None

    def simulate_ea_request(self, row: pd.Series, symbol: str) -> Dict:
        """Simule la requête que le robot EA enverrait."""
        return {
            'type': 'PREDICT',
            'symbol': symbol,
            'features': [
                row.get('open', 0),
                row.get('high', 0),
                row.get('low', 0),
                row.get('close', 0),
                row.get('volume', 0),
                row.get('spread', 0) if 'spread' in row else 0
            ],
            'timestamp': str(row.name) if hasattr(row, 'name') else datetime.now().isoformat()
        }

    def predict_offline(self, features_df: pd.DataFrame) -> np.ndarray:
        """Make predictions without server (direct model call)."""
        # Use expected features from model if available
        if self.expected_features:
            feature_cols = self.expected_features
        else:
            feature_cols = self.feature_engine.get_feature_names()

        # Get available features and fill missing with 0
        available_cols = [c for c in feature_cols if c in features_df.columns]
        missing_cols = [c for c in feature_cols if c not in features_df.columns]

        if missing_cols:
            logger.warning(f"Missing {len(missing_cols)} features, filling with 0")
            for col in missing_cols:
                features_df[col] = 0

        X = features_df[feature_cols].values

        if self.scaler:
            X = self.scaler.transform(X)

        # Handle different model types
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)
            return proba[:, 1] if len(proba.shape) > 1 else proba
        else:
            # LightGBM Booster
            return self.model.predict(X)

    def run_simulation(self, symbol: str, threshold: float = 0.55,
                       risk_per_trade: float = 0.02) -> Dict:
        """
        Run full simulation like the EA would trade.

        Args:
            symbol: Trading symbol
            threshold: Confidence threshold for trading
            risk_per_trade: Risk per trade as fraction of balance
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Integration Test: {symbol} ({self.model_type})")
        logger.info(f"{'='*60}")

        # Load model
        if not self.load_models(symbol):
            return {'error': 'Model loading failed'}

        # Load data
        df = self.load_data(symbol)
        if df is None:
            return {'error': 'Data loading failed'}

        # Calculate features
        logger.info("Calculating features...")
        features = self.feature_engine.calculate_features(df, symbol)

        # Remove warmup period
        features = features.iloc[200:]
        df = df.iloc[200:]

        # Make predictions
        logger.info("Making predictions...")
        predictions = self.predict_offline(features)

        # Create labels (for comparison)
        labels = (df['close'].shift(-1) > df['close']).astype(int).values[:-1]
        predictions = predictions[:-1]  # Align with labels

        # Simulate trading
        logger.info("Simulating trades...")
        self.balance = self.initial_balance
        self.trades = []

        wins = 0
        losses = 0
        no_trades = 0

        for i in range(len(predictions)):
            pred = predictions[i]
            actual = labels[i]

            # Determine signal
            if pred > threshold:
                signal = 1  # BUY
            elif pred < (1 - threshold):
                signal = 0  # SELL
            else:
                no_trades += 1
                continue  # NO TRADE

            # Simulate trade
            risk_amount = self.balance * risk_per_trade

            if signal == actual:
                # Win
                profit = risk_amount * 1.5  # 1.5:1 RR
                self.balance += profit
                wins += 1
                self.trades.append({'result': 'WIN', 'profit': profit})
            else:
                # Loss
                self.balance -= risk_amount
                losses += 1
                self.trades.append({'result': 'LOSS', 'profit': -risk_amount})

        # Calculate metrics
        total_trades = wins + losses
        win_rate = wins / total_trades if total_trades > 0 else 0
        profit_pct = (self.balance - self.initial_balance) / self.initial_balance * 100

        # Accuracy
        pred_binary = (predictions > 0.5).astype(int)
        accuracy = np.mean(pred_binary == labels)

        results = {
            'symbol': symbol,
            'model_type': self.model_type,
            'total_bars': len(df),
            'predictions_made': len(predictions),
            'accuracy': accuracy,
            'threshold': threshold,
            'total_trades': total_trades,
            'wins': wins,
            'losses': losses,
            'no_trades': no_trades,
            'win_rate': win_rate,
            'initial_balance': self.initial_balance,
            'final_balance': self.balance,
            'profit_pct': profit_pct,
            'trade_rate': total_trades / len(predictions) if len(predictions) > 0 else 0
        }

        # Print results
        logger.info(f"\n{'='*40}")
        logger.info("RESULTS")
        logger.info(f"{'='*40}")
        logger.info(f"Accuracy (raw): {accuracy:.2%}")
        logger.info(f"Threshold: {threshold}")
        logger.info(f"Total trades: {total_trades} ({results['trade_rate']:.1%} of bars)")
        logger.info(f"No-trade bars: {no_trades}")
        logger.info(f"Win rate: {win_rate:.2%}")
        logger.info(f"Profit: {profit_pct:+.2f}%")
        logger.info(f"Balance: ${self.initial_balance:.2f} -> ${self.balance:.2f}")

        return results

    def test_server_connection(self) -> bool:
        """Test connection to ML server."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            sock.connect((self.server_host, self.server_port))

            # Send ping
            request = json.dumps({'type': 'PING'})
            sock.send(request.encode())

            # Receive response
            response = sock.recv(1024).decode()
            data = json.loads(response)

            sock.close()

            if data.get('status') == 'OK':
                logger.info(f"Server connection OK: {data}")
                return True
            else:
                logger.warning(f"Server response: {data}")
                return False

        except Exception as e:
            logger.warning(f"Server not available: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description='Integration Test - Robot + IA')
    parser.add_argument('--symbol', type=str, default='EURUSD', help='Symbol to test')
    parser.add_argument('--type', type=str, default='forex',
                        choices=['forex', 'crypto', 'binary'], help='Model type')
    parser.add_argument('--threshold', type=float, default=0.55, help='Confidence threshold')
    parser.add_argument('--test-server', action='store_true', help='Test server connection')
    parser.add_argument('--all', action='store_true', help='Test all symbols')

    args = parser.parse_args()

    tester = IntegrationTester(model_type=args.type)

    # Test server if requested
    if args.test_server:
        tester.test_server_connection()
        return

    # Test all symbols
    if args.all:
        if args.type == 'forex':
            symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']
        elif args.type == 'crypto':
            symbols = ['BTCUSDT', 'ETHUSDT']
        else:  # binary
            symbols = ['EURUSD', 'GBPUSD', 'USDJPY']

        all_results = []
        for symbol in symbols:
            results = tester.run_simulation(symbol, threshold=args.threshold)
            all_results.append(results)

        # Summary
        print(f"\n{'='*70}")
        print("SUMMARY - ALL SYMBOLS")
        print(f"{'='*70}")
        print(f"{'Symbol':<10} {'Accuracy':>10} {'WinRate':>10} {'Trades':>10} {'Profit':>12}")
        print("-" * 70)

        for r in all_results:
            if 'error' not in r:
                print(f"{r['symbol']:<10} {r['accuracy']:>10.2%} {r['win_rate']:>10.2%} "
                      f"{r['total_trades']:>10} {r['profit_pct']:>+11.2f}%")

    else:
        # Test single symbol
        results = tester.run_simulation(args.symbol, threshold=args.threshold)
        print(f"\nResults: {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
