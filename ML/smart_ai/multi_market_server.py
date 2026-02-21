"""
Multi-Market ML Server
=======================
Unified server handling predictions for:
- Forex (Traditional trading with SL/TP)
- Crypto (On-chain + whale metrics)
- Binary Options (Direction only)

Each market has specialized:
- Feature engineering
- ML models
- Response format

Ports:
- 5556: Forex (existing)
- 5557: Crypto
- 5558: Binary Options
- 5559: Unified (auto-detect market)
"""

import os
import sys
import json
import socket
import threading
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from typing import Dict, Optional, Any
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import market-specific engines
try:
    from smart_ai.markets.crypto.features.crypto_feature_engine import CryptoFeatureEngine
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False

try:
    from smart_ai.markets.binary.features.binary_feature_engine import BinaryFeatureEngine
    HAS_BINARY = True
except ImportError:
    HAS_BINARY = False

# Import existing forex engine
try:
    from training.train_full_system import FullFeatureEngine
    HAS_FOREX = True
except ImportError:
    HAS_FOREX = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MarketPredictor:
    """Base class for market-specific predictors."""

    def __init__(self, model_dir: str, market_type: str):
        self.model_dir = model_dir
        self.market_type = market_type
        self.models = {}
        self.scaler = None
        self.feature_names = []
        self.loaded = False

    def load_models(self) -> bool:
        raise NotImplementedError

    def predict(self, data: Dict) -> Dict:
        raise NotImplementedError


class ForexPredictor(MarketPredictor):
    """Forex market predictor."""

    def __init__(self, model_dir: str):
        super().__init__(model_dir, 'forex')
        self.feature_engine = FullFeatureEngine() if HAS_FOREX else None

    def load_models(self) -> bool:
        try:
            self.models['direction'] = joblib.load(os.path.join(self.model_dir, 'full_direction_predictor.joblib'))
            self.models['regime'] = joblib.load(os.path.join(self.model_dir, 'full_regime_classifier.joblib'))
            self.models['quality'] = joblib.load(os.path.join(self.model_dir, 'full_quality_scorer.joblib'))
            self.scaler = joblib.load(os.path.join(self.model_dir, 'full_scaler.joblib'))

            with open(os.path.join(self.model_dir, 'full_feature_names.json'), 'r') as f:
                self.feature_names = json.load(f)

            self.loaded = True
            logger.info(f"Forex models loaded: {len(self.feature_names)} features")
            return True
        except Exception as e:
            logger.error(f"Failed to load Forex models: {e}")
            return False

    def predict(self, data: Dict) -> Dict:
        if not self.loaded:
            return {'status': 'ERROR', 'message': 'Models not loaded'}

        try:
            # Extract OHLCV from request
            df = pd.DataFrame(data.get('bars', []))
            if len(df) < 100:
                return {'status': 'ERROR', 'message': 'Insufficient data'}

            symbol = data.get('symbol', 'UNKNOWN')

            # Generate features
            features_df, _ = self.feature_engine.generate_all_features(df, symbol)

            # Align features
            for feat in self.feature_names:
                if feat not in features_df.columns:
                    features_df[feat] = 0
            features_df = features_df[self.feature_names]

            # Get latest row
            X = self.scaler.transform(features_df.iloc[[-1]].values)

            # Predict
            direction = int(self.models['direction'].predict(X)[0])
            regime = int(self.models['regime'].predict(X)[0])
            quality = float(self.models['quality'].predict(X)[0])

            # Direction mapping
            direction_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
            regime_map = {0: 'TREND', 1: 'RANGE', 2: 'VOLATILE', 3: 'HIGH_VOL', 4: 'CHOPPY'}

            return {
                'status': 'OK',
                'market': 'FOREX',
                'symbol': symbol,
                'direction': direction_map.get(direction, 'HOLD'),
                'direction_code': direction,
                'regime': regime_map.get(regime, 'UNKNOWN'),
                'regime_code': regime,
                'quality_score': round(quality, 1),
                'no_trade': quality < 50 or regime in [3, 4],
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Forex prediction error: {e}")
            return {'status': 'ERROR', 'message': str(e)}


class CryptoPredictor(MarketPredictor):
    """Crypto market predictor with on-chain metrics."""

    def __init__(self, model_dir: str):
        super().__init__(model_dir, 'crypto')
        self.feature_engine = CryptoFeatureEngine() if HAS_CRYPTO else None

    def load_models(self) -> bool:
        try:
            self.models['direction'] = joblib.load(os.path.join(self.model_dir, 'crypto_direction.joblib'))
            self.models['regime'] = joblib.load(os.path.join(self.model_dir, 'crypto_regime.joblib'))
            self.models['quality'] = joblib.load(os.path.join(self.model_dir, 'crypto_quality.joblib'))
            self.scaler = joblib.load(os.path.join(self.model_dir, 'crypto_scaler.joblib'))

            with open(os.path.join(self.model_dir, 'crypto_feature_names.json'), 'r') as f:
                self.feature_names = json.load(f)

            self.loaded = True
            logger.info(f"Crypto models loaded: {len(self.feature_names)} features")
            return True
        except Exception as e:
            logger.error(f"Failed to load Crypto models: {e}")
            return False

    def predict(self, data: Dict) -> Dict:
        if not self.loaded:
            return {'status': 'ERROR', 'message': 'Models not loaded'}

        try:
            df = pd.DataFrame(data.get('bars', []))
            if len(df) < 100:
                return {'status': 'ERROR', 'message': 'Insufficient data'}

            symbol = data.get('symbol', 'BTC')

            # Generate crypto-specific features
            features_df, _ = self.feature_engine.generate_all_features(df, symbol)

            # Align features
            for feat in self.feature_names:
                if feat not in features_df.columns:
                    features_df[feat] = 0
            features_df = features_df[self.feature_names]

            X = self.scaler.transform(features_df.iloc[[-1]].values)

            # Predict
            direction = int(self.models['direction'].predict(X)[0])
            regime = int(self.models['regime'].predict(X)[0])
            quality = float(self.models['quality'].predict(X)[0])

            direction_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
            regime_map = {0: 'TREND_UP', 1: 'TREND_DOWN', 2: 'RANGE', 3: 'VOLATILE'}

            # Get additional crypto metrics
            onchain_features = {k: v for k, v in features_df.iloc[-1].items() if k.startswith('onchain_')}
            whale_features = {k: v for k, v in features_df.iloc[-1].items() if k.startswith('whale_')}
            sentiment_features = {k: v for k, v in features_df.iloc[-1].items() if k.startswith('crypto_')}

            return {
                'status': 'OK',
                'market': 'CRYPTO',
                'symbol': symbol,
                'direction': direction_map.get(direction, 'HOLD'),
                'direction_code': direction,
                'regime': regime_map.get(regime, 'UNKNOWN'),
                'regime_code': regime,
                'quality_score': round(quality, 1),
                'no_trade': quality < 50 or regime == 3,
                # Crypto-specific
                'whale_sentiment': float(whale_features.get('whale_sentiment', 0)),
                'fear_greed': float(sentiment_features.get('crypto_fear_greed', 0.5) * 100),
                'onchain_signal': int(onchain_features.get('onchain_flow_signal', 0)),
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Crypto prediction error: {e}")
            return {'status': 'ERROR', 'message': str(e)}


class BinaryPredictor(MarketPredictor):
    """Binary options predictor - direction only."""

    def __init__(self, model_dir: str):
        super().__init__(model_dir, 'binary')
        self.feature_engine = BinaryFeatureEngine() if HAS_BINARY else None

    def load_models(self) -> bool:
        try:
            self.models['direction'] = joblib.load(os.path.join(self.model_dir, 'binary_direction.joblib'))
            self.models['confidence'] = joblib.load(os.path.join(self.model_dir, 'binary_confidence.joblib'))
            self.models['should_trade'] = joblib.load(os.path.join(self.model_dir, 'binary_should_trade.joblib'))
            self.scaler = joblib.load(os.path.join(self.model_dir, 'binary_scaler.joblib'))

            with open(os.path.join(self.model_dir, 'binary_feature_names.json'), 'r') as f:
                self.feature_names = json.load(f)

            self.loaded = True
            logger.info(f"Binary models loaded: {len(self.feature_names)} features")
            return True
        except Exception as e:
            logger.error(f"Failed to load Binary models: {e}")
            return False

    def predict(self, data: Dict) -> Dict:
        if not self.loaded:
            return {'status': 'ERROR', 'message': 'Models not loaded'}

        try:
            df = pd.DataFrame(data.get('bars', []))
            if len(df) < 50:
                return {'status': 'ERROR', 'message': 'Insufficient data'}

            symbol = data.get('symbol', 'EURUSD')
            payout = data.get('payout_rate', 0.80)

            # Generate binary-specific features
            features_df, _ = self.feature_engine.generate_all_features(df, symbol)

            # Align features
            for feat in self.feature_names:
                if feat not in features_df.columns:
                    features_df[feat] = 0
            features_df = features_df[self.feature_names]

            X = self.scaler.transform(features_df.iloc[[-1]].values)

            # Predict direction with probability
            direction_proba = self.models['direction'].predict_proba(X)[0]
            direction = int(direction_proba.argmax())  # 0=PUT, 1=CALL

            confidence = float(self.models['confidence'].predict(X)[0])
            should_trade = bool(self.models['should_trade'].predict(X)[0])

            # Probability of predicted direction
            win_probability = float(direction_proba.max())

            # Calculate expected value
            breakeven = 1 / (1 + payout)
            expected_value = win_probability * payout - (1 - win_probability)

            # Trade recommendation
            trade_recommended = should_trade and win_probability > breakeven and confidence > 50

            return {
                'status': 'OK',
                'market': 'BINARY',
                'symbol': symbol,
                'direction': 'CALL' if direction == 1 else 'PUT',
                'direction_code': direction,
                'win_probability': round(win_probability * 100, 1),
                'confidence_score': round(confidence, 1),
                'expected_value': round(expected_value * 100, 2),
                'payout_rate': payout * 100,
                'breakeven_winrate': round(breakeven * 100, 1),
                'trade_recommended': trade_recommended,
                'no_trade': not trade_recommended,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Binary prediction error: {e}")
            return {'status': 'ERROR', 'message': str(e)}


class MultiMarketServer:
    """
    Multi-market ML server.

    Handles all market types with specialized predictors.
    """

    # Crypto symbols detection
    CRYPTO_SYMBOLS = ['BTC', 'ETH', 'LTC', 'BCH', 'XRP', 'SOL', 'ADA', 'DOT',
                      'BTCUSD', 'ETHUSD', 'BTCUSDT', 'ETHUSDT']

    def __init__(self, base_model_dir: str, ports: Dict[str, int] = None):
        self.base_model_dir = base_model_dir

        self.ports = ports or {
            'forex': 5556,
            'crypto': 5557,
            'binary': 5558,
            'unified': 5559
        }

        # Initialize predictors
        self.predictors = {}
        self._init_predictors()

        self.running = False
        self.threads = []

    def _init_predictors(self):
        """Initialize all market predictors."""
        # Forex
        forex_dir = os.path.join(self.base_model_dir, 'full_system')
        if os.path.exists(forex_dir):
            self.predictors['forex'] = ForexPredictor(forex_dir)
            self.predictors['forex'].load_models()

        # Crypto
        crypto_dir = os.path.join(self.base_model_dir, 'crypto')
        if os.path.exists(crypto_dir):
            self.predictors['crypto'] = CryptoPredictor(crypto_dir)
            self.predictors['crypto'].load_models()

        # Binary
        binary_dir = os.path.join(self.base_model_dir, 'binary')
        if os.path.exists(binary_dir):
            self.predictors['binary'] = BinaryPredictor(binary_dir)
            self.predictors['binary'].load_models()

    def detect_market(self, data: Dict) -> str:
        """Auto-detect market type from request."""
        market = data.get('market', '').upper()
        if market in ['FOREX', 'CRYPTO', 'BINARY']:
            return market.lower()

        symbol = data.get('symbol', '').upper()

        # Check for crypto symbols
        for crypto in self.CRYPTO_SYMBOLS:
            if crypto in symbol:
                return 'crypto'

        # Check for binary mode
        if data.get('binary_mode') or data.get('expiration_time'):
            return 'binary'

        # Default to forex
        return 'forex'

    def handle_request(self, data: Dict, market: str = None) -> Dict:
        """Handle prediction request."""
        if market is None:
            market = self.detect_market(data)

        predictor = self.predictors.get(market)
        if predictor is None or not predictor.loaded:
            # Fallback to forex
            predictor = self.predictors.get('forex')
            if predictor is None or not predictor.loaded:
                return {'status': 'ERROR', 'message': f'No predictor available for {market}'}

        return predictor.predict(data)

    def _run_server(self, port: int, market: str):
        """Run server for specific market."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('127.0.0.1', port))
        server.listen(5)
        server.settimeout(1.0)

        logger.info(f"{market.upper()} server started on port {port}")

        while self.running:
            try:
                client, addr = server.accept()
                threading.Thread(
                    target=self._handle_client,
                    args=(client, market),
                    daemon=True
                ).start()
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    logger.error(f"Server error: {e}")

        server.close()

    def _handle_client(self, client: socket.socket, market: str):
        """Handle client connection."""
        try:
            client.settimeout(30.0)  # 30s timeout on recv
            data = b""
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
                if b'\n' in data:
                    break

            if data:
                request = json.loads(data.decode('utf-8'))
                response = self.handle_request(request, market if market != 'unified' else None)
                client.sendall((json.dumps(response) + '\n').encode('utf-8'))

        except Exception as e:
            error_response = {'status': 'ERROR', 'message': str(e)}
            try:
                client.sendall((json.dumps(error_response) + '\n').encode('utf-8'))
            except Exception:
                logger.debug(f"Failed to send error response: {e}")
        finally:
            client.close()

    def start(self):
        """Start all servers."""
        self.running = True

        for market, port in self.ports.items():
            thread = threading.Thread(
                target=self._run_server,
                args=(port, market),
                daemon=True
            )
            thread.start()
            self.threads.append(thread)

        logger.info("All market servers started")

    def stop(self):
        """Stop all servers."""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=2)
        logger.info("All servers stopped")

    def run_forever(self):
        """Run servers until interrupted."""
        self.start()
        print("\n" + "=" * 60)
        print("MULTI-MARKET ML SERVER")
        print("=" * 60)
        print(f"Forex  : localhost:{self.ports['forex']}")
        print(f"Crypto : localhost:{self.ports['crypto']}")
        print(f"Binary : localhost:{self.ports['binary']}")
        print(f"Unified: localhost:{self.ports['unified']} (auto-detect)")
        print("=" * 60)
        print("Press Ctrl+C to stop...")

        try:
            while True:
                import time
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
            self.stop()


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models')

    server = MultiMarketServer(model_dir)
    server.run_forever()
