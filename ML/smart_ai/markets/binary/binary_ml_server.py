"""
Binary Options ML Server
==========================
Walk-forward binary options prediction server for IQ Option / binary platforms.

Uses BinaryWalkForwardPredictor for 5 forex pairs:
EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD.

Port: 5558 (dedicated for Binary Options)
Protocol: TCP Socket with JSON messages

Pattern: forex_ml_server.py
"""

import os
import socket
import json
import threading
import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import requests

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

try:
    from binary_predictor_wf import BinaryWalkForwardPredictor
except ImportError:
    from .binary_predictor_wf import BinaryWalkForwardPredictor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

ALL_BINARY_PAIRS = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']

DASHBOARD_URL = 'http://localhost:5000/api/binary/prediction'


class BinaryMLServer:
    """
    Binary Options ML Server.

    Features:
    - Multi-pair predictions (5 forex pairs)
    - Walk-forward stacking ensemble (74%+ WR)
    - Session-aware filtering (hours 8-20)
    - SKIP signals when confidence < 58%
    - Dashboard integration
    """

    CONFIDENCE_THRESHOLD = 0.58
    MAX_TRADES_PER_DAY = 6

    def __init__(self, host: str = '127.0.0.1', port: int = 5558):
        self.host = host
        self.port = port
        self.socket = None
        self.running = False

        fred_key = os.environ.get('FRED_API_KEY')
        if fred_key and fred_key == 'your_fred_api_key_here':
            fred_key = None

        # Load predictors for each pair
        self.predictors: Dict[str, BinaryWalkForwardPredictor] = {}
        self.models_loaded: Dict[str, bool] = {}

        logger.info("Loading Walk-Forward Binary Options ML models...")
        for symbol in ALL_BINARY_PAIRS:
            try:
                self.predictors[symbol] = BinaryWalkForwardPredictor(
                    symbol=symbol, fred_api_key=fred_key
                )
                self.models_loaded[symbol] = True
                logger.info(f"  {symbol}: loaded successfully")
            except Exception as e:
                logger.warning(f"  {symbol}: failed to load ({e})")
                self.models_loaded[symbol] = False

        loaded_count = sum(1 for v in self.models_loaded.values() if v)
        logger.info(f"Loaded {loaded_count}/{len(ALL_BINARY_PAIRS)} binary models")

        # Price data buffers (per pair)
        self.price_buffers: Dict[str, deque] = {
            sym: deque(maxlen=300) for sym in ALL_BINARY_PAIRS
        }

        # Daily trade counter
        self._daily_trades: Dict[str, int] = {}
        self._last_trade_day = None

        # Prediction cache
        self._prediction_cache = {}
        self._cache_ttl = 300  # 5 min

        # Stats
        self.stats = {
            'requests': 0,
            'predictions': 0,
            'calls': 0,
            'puts': 0,
            'skips': 0,
            'errors': 0,
            'start_time': None,
            'per_pair': {sym: {'predictions': 0, 'calls': 0, 'puts': 0} for sym in ALL_BINARY_PAIRS}
        }

    def start(self):
        """Start the Binary Options ML server."""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.socket.bind((self.host, self.port))
            self.socket.listen(5)
            self.running = True
            self.stats['start_time'] = datetime.now()

            logger.info(f"{'='*60}")
            logger.info(f"BINARY OPTIONS ML SERVER STARTED")
            logger.info(f"{'='*60}")
            logger.info(f"Host: {self.host}")
            logger.info(f"Port: {self.port}")
            logger.info(f"Pairs: {[s for s, v in self.models_loaded.items() if v]}")
            logger.info(f"Confidence threshold: {self.CONFIDENCE_THRESHOLD:.0%}")
            logger.info(f"Max trades/day: {self.MAX_TRADES_PER_DAY}")
            logger.info(f"Waiting for connections...")
            logger.info(f"{'='*60}")

            while self.running:
                try:
                    client_socket, address = self.socket.accept()
                    logger.info(f"Connection from {address}")
                    client_thread = threading.Thread(
                        target=self._handle_client,
                        args=(client_socket, address),
                        daemon=True
                    )
                    client_thread.start()
                except Exception as e:
                    if self.running:
                        logger.error(f"Accept error: {e}")

        except Exception as e:
            logger.error(f"Server error: {e}")
        finally:
            self.stop()

    def stop(self):
        self.running = False
        if self.socket:
            self.socket.close()
        logger.info("Binary Options ML Server stopped")

    def _handle_client(self, client_socket: socket.socket, address):
        """Handle client connection."""
        try:
            client_socket.settimeout(30)
            buffer = b''
            while True:
                try:
                    chunk = client_socket.recv(65536)
                except socket.timeout:
                    break
                if not chunk:
                    break
                buffer += chunk
                try:
                    decoded = buffer.decode('utf-8').strip()
                    if not decoded:
                        continue
                    end = decoded.rfind('}')
                    if end == -1:
                        continue
                    json_str = decoded[:end + 1]
                    request = json.loads(json_str)
                    break
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if len(buffer) > 500000:
                        break
                    continue

            if not buffer:
                client_socket.close()
                return

            self.stats['requests'] += 1

            try:
                response = self._process_request(request)
                response_json = json.dumps(response, separators=(',', ':')) + '\n'
                client_socket.sendall(response_json.encode('utf-8'))
            except Exception as e:
                logger.error(f"Request processing error: {e}")
                error_response = {"status": "ERROR", "message": str(e)}
                client_socket.sendall((json.dumps(error_response, separators=(',', ':')) + '\n').encode('utf-8'))
                self.stats['errors'] += 1

        except Exception as e:
            if self.running:
                logger.error(f"Client handler error: {e}")
            self.stats['errors'] += 1
        finally:
            try:
                client_socket.settimeout(10)
                client_socket.recv(1)
            except Exception:
                pass
            client_socket.close()

    def _process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process prediction request."""
        action = request.get('action', 'predict')

        if action == 'ping':
            return {
                "status": "OK",
                "message": "Binary Options ML Server is running",
                "models_loaded": self.models_loaded,
                "uptime_seconds": (datetime.now() - self.stats['start_time']).total_seconds()
                    if self.stats['start_time'] else 0
            }

        if action == 'status':
            return {
                "status": "OK",
                "stats": {k: v for k, v in self.stats.items() if k != 'start_time'},
                "models_loaded": self.models_loaded,
                "uptime": str(datetime.now() - self.stats['start_time'])
                    if self.stats['start_time'] else "N/A"
            }

        if action == 'predict':
            return self._make_prediction(request)

        return {"status": "ERROR", "message": f"Unknown action: {action}"}

    def _make_prediction(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Make binary options prediction using walk-forward models."""
        symbol = request.get('symbol', 'EURUSD').upper()

        if symbol not in self.predictors or not self.models_loaded.get(symbol, False):
            return {
                "status": "ERROR",
                "message": f"Models not loaded for {symbol}",
                "direction": "SKIP",
                "no_trade": True
            }

        try:
            # Check cache
            if symbol in self._prediction_cache:
                cached_time, cached_response = self._prediction_cache[symbol]
                age = (datetime.now() - cached_time).total_seconds()
                if age < self._cache_ttl:
                    logger.info(f"Cache hit for {symbol} (age={age:.0f}s)")
                    cached_response['cached'] = True
                    return cached_response

            # Extract data
            data = request.get('data', {})

            df = pd.DataFrame({
                'open': data.get('open', []),
                'high': data.get('high', []),
                'low': data.get('low', []),
                'close': data.get('close', []),
                'volume': data.get('volume', [])
            })

            if len(df) < 250:
                return {
                    "status": "ERROR",
                    "message": f"Insufficient data: {len(df)} bars (need 250+)",
                    "direction": "SKIP",
                    "no_trade": True
                }

            # Add time index
            if 'time' in data:
                df.index = pd.to_datetime(data['time'], unit='s')
            else:
                from datetime import timedelta
                now = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
                idx = pd.date_range(end=now, periods=len(df), freq='h')
                df.index = idx

            # Get prediction
            prediction = self.predictors[symbol].predict(df)

            # Session filter
            current_hour = datetime.utcnow().hour
            in_session = 8 <= current_hour < 20

            # Daily trade limit
            today = datetime.utcnow().date()
            if self._last_trade_day != today:
                self._daily_trades = {}
                self._last_trade_day = today

            pair_trades_today = self._daily_trades.get(symbol, 0)
            at_daily_limit = pair_trades_today >= self.MAX_TRADES_PER_DAY

            # Build no_trade reasons
            no_trade = False
            no_trade_reasons = []

            direction = prediction['direction']

            if direction == 'SKIP':
                no_trade = True
                no_trade_reasons.append('Low confidence')

            if not in_session:
                no_trade = True
                no_trade_reasons.append(f'Outside session (hour={current_hour})')

            if at_daily_limit:
                no_trade = True
                no_trade_reasons.append(f'Daily limit reached ({pair_trades_today})')

            if prediction.get('meta_reject', False):
                no_trade_reasons.append('Meta-model reject')

            # Update stats
            self.stats['predictions'] += 1
            pair_stats = self.stats['per_pair'].get(symbol, {})
            pair_stats['predictions'] = pair_stats.get('predictions', 0) + 1

            if not no_trade and direction in ('CALL', 'PUT'):
                if direction == 'CALL':
                    self.stats['calls'] += 1
                    pair_stats['calls'] = pair_stats.get('calls', 0) + 1
                else:
                    self.stats['puts'] += 1
                    pair_stats['puts'] = pair_stats.get('puts', 0) + 1
                self._daily_trades[symbol] = pair_trades_today + 1
            else:
                self.stats['skips'] += 1
                direction = 'SKIP'

            response = {
                "status": "OK",
                "market": "BINARY",
                "symbol": symbol,
                "direction": direction,
                "confidence": round(prediction['confidence'] * 100, 1),
                "call_probability": round(prediction.get('call_probability', 0.5) * 100, 1),
                "put_probability": round(prediction.get('put_probability', 0.5) * 100, 1),
                "quality_score": prediction.get('quality_score', 0),
                "edge_over_breakeven": round(prediction.get('edge_over_breakeven', 0) * 100, 2),
                "expected_return": round(prediction.get('expected_return', 0) * 100, 2),
                "expiry_bars": prediction.get('expiry_bars', 4),
                "payout_rate": prediction.get('payout_rate', 0.80) * 100,
                "no_trade": no_trade,
                "no_trade_reasons": no_trade_reasons,
                "model_predictions": prediction.get('model_predictions', {}),
                "timestamp": datetime.now().isoformat(),
                "cached": False,
            }

            # Cache the response
            self._prediction_cache[symbol] = (datetime.now(), response)

            # Push to dashboard
            self._push_to_dashboard(response)

            logger.info(
                f"{symbol}: {direction} conf={prediction['confidence']:.1%} "
                f"edge={prediction.get('edge_over_breakeven', 0):.1%} "
                f"{'NO_TRADE' if no_trade else 'TRADE'}"
                f"{' (' + ', '.join(no_trade_reasons) + ')' if no_trade_reasons else ''}"
            )

            return response

        except Exception as e:
            logger.error(f"Binary prediction error for {symbol}: {e}")
            import traceback
            traceback.print_exc()
            self.stats['errors'] += 1
            return {
                "status": "ERROR",
                "message": str(e),
                "direction": "SKIP",
                "no_trade": True
            }

    def _push_to_dashboard(self, prediction: Dict):
        """Push prediction to dashboard."""
        try:
            requests.post(DASHBOARD_URL, json=prediction, timeout=2)
        except Exception:
            pass  # Dashboard might not be running


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Binary Options ML Server')
    parser.add_argument('--port', type=int, default=5558, help='Server port')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Server host')
    args = parser.parse_args()

    server = BinaryMLServer(host=args.host, port=args.port)
    server.start()
