"""
Forex ML Server
================
Multi-pair Forex Trading AI Server for MT5.

Uses walk-forward trained models (ForexWalkForwardPredictor) for 5 pairs:
EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD.

Port: 5555 (dedicated for Forex)
Protocol: TCP Socket with JSON messages

Pattern: gold_ml_server.py
"""

import csv
import os
import socket
import json
import threading
import logging
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import requests

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

try:
    from forex_predictor_wf import ForexWalkForwardPredictor
    from forex_collectors import ForexSessionCollector, ForexCentralBankCollector
except ImportError:
    from .forex_predictor_wf import ForexWalkForwardPredictor
    from .forex_collectors import ForexSessionCollector, ForexCentralBankCollector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

ALL_FOREX_PAIRS = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']


class ForexMLServer:
    """
    Forex ML Server for MT5 Expert Advisors

    Features:
    - Multi-pair predictions (5 forex pairs)
    - Session-aware trading
    - Central bank day avoidance
    - NO_TRADE signals when conditions unfavorable
    - Portfolio constraint: max 2 concurrent forex positions
    """

    CONFIDENCE_THRESHOLD = 0.56
    MAX_CONCURRENT_POSITIONS = 2

    def __init__(self, host: str = '127.0.0.1', port: int = 5555):
        self.host = host
        self.port = port
        self.socket = None
        self.running = False

        # Load FRED API key
        fred_key = os.environ.get('FRED_API_KEY')
        if fred_key and fred_key == 'your_fred_api_key_here':
            fred_key = None

        # Load predictors for each pair
        self.predictors: Dict[str, ForexWalkForwardPredictor] = {}
        self.models_loaded: Dict[str, bool] = {}

        logger.info("Loading Walk-Forward Forex ML models...")
        for symbol in ALL_FOREX_PAIRS:
            try:
                self.predictors[symbol] = ForexWalkForwardPredictor(
                    symbol=symbol, fred_api_key=fred_key
                )
                self.models_loaded[symbol] = True
                logger.info(f"  {symbol}: loaded successfully")
            except Exception as e:
                logger.warning(f"  {symbol}: failed to load ({e})")
                self.models_loaded[symbol] = False

        loaded_count = sum(1 for v in self.models_loaded.values() if v)
        logger.info(f"Loaded {loaded_count}/{len(ALL_FOREX_PAIRS)} forex models")

        # Initialize collectors
        self.session_collector = ForexSessionCollector()
        self.cb_collector = ForexCentralBankCollector()

        # Price data buffers (per pair)
        self.price_buffers: Dict[str, deque] = {
            sym: deque(maxlen=300) for sym in ALL_FOREX_PAIRS
        }

        # Signal logging
        self.signal_log_path = (Path(__file__).parent.parent.parent.parent /
                                "paper_trading" / "forex_signals.csv")
        self.signal_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_signal_log()

        # Active positions tracking (for portfolio constraint)
        self._active_positions: Dict[str, bool] = {}
        self._position_lock = threading.Lock()

        # Prediction cache (avoid repeated slow API calls)
        self._prediction_cache = {}  # symbol -> (timestamp, response)
        self._cache_ttl = 300  # 5 minutes cache

        # Statistics
        self.stats = {
            'requests': 0,
            'predictions': 0,
            'no_trade_signals': 0,
            'errors': 0,
            'start_time': None,
            'per_pair': {sym: {'predictions': 0, 'trades': 0} for sym in ALL_FOREX_PAIRS}
        }

    def start(self):
        """Start the Forex ML server."""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.socket.bind((self.host, self.port))
            self.socket.listen(20)
            self.running = True
            self.stats['start_time'] = datetime.now()

            logger.info(f"{'='*60}")
            logger.info(f"FOREX ML SERVER STARTED")
            logger.info(f"{'='*60}")
            logger.info(f"Host: {self.host}")
            logger.info(f"Port: {self.port}")
            logger.info(f"Pairs: {[s for s, v in self.models_loaded.items() if v]}")
            logger.info(f"Max concurrent positions: {self.MAX_CONCURRENT_POSITIONS}")
            logger.info(f"Waiting for connections...")
            logger.info(f"{'='*60}")

            while self.running:
                try:
                    client_socket, address = self.socket.accept()
                    logger.info(f"Connection from {address}")

                    client_thread = threading.Thread(
                        target=self._handle_client,
                        args=(client_socket, address)
                    )
                    client_thread.daemon = True
                    client_thread.start()

                except Exception as e:
                    if self.running:
                        logger.error(f"Accept error: {e}")

        except Exception as e:
            logger.error(f"Server error: {e}")
        finally:
            self.stop()

    def stop(self):
        """Stop the server."""
        self.running = False
        if self.socket:
            self.socket.close()
        logger.info("Forex ML Server stopped")

    def _handle_client(self, client_socket: socket.socket, address):
        """Handle client connection with robust TCP buffering."""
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
                        logger.error(f"Buffer too large ({len(buffer)} bytes), dropping")
                        break
                    continue

            if not buffer:
                client_socket.close()
                return

            self.stats['requests'] += 1

            try:
                response = self._process_request(request)
                # Compact JSON for MQL5 parser compatibility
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
            # Signal end of data, brief delay for client to read, then close
            try:
                client_socket.shutdown(socket.SHUT_WR)
                import time
                time.sleep(0.5)
            except Exception:
                pass
            client_socket.close()

    def _process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process prediction request."""
        action = request.get('action', 'predict')

        if action == 'ping':
            return {
                "status": "OK",
                "message": "Forex ML Server is running",
                "models_loaded": self.models_loaded,
                "uptime_seconds": (datetime.now() - self.stats['start_time']).total_seconds()
                    if self.stats['start_time'] else 0
            }

        if action == 'status':
            return {
                "status": "OK",
                "stats": {k: v for k, v in self.stats.items() if k != 'start_time'},
                "models_loaded": self.models_loaded,
                "active_positions": dict(self._active_positions),
                "uptime": str(datetime.now() - self.stats['start_time'])
                    if self.stats['start_time'] else "N/A"
            }

        if action == 'context':
            # Return server context without making a prediction
            symbol = request.get('symbol', 'EURUSD')
            session = self.session_collector.get_session_features(symbol=symbol)
            cb = self.cb_collector.get_cb_features(symbol=symbol)
            return {
                "status": "OK",
                "symbol": symbol,
                "session": session,
                "central_bank": cb,
                "model_loaded": self.models_loaded.get(symbol, False),
            }

        if action == 'predict':
            return self._make_prediction(request)

        return {"status": "ERROR", "message": f"Unknown action: {action}"}

    def _make_prediction(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Make trading prediction using walk-forward models."""
        symbol = request.get('symbol', 'EURUSD').upper()

        if symbol not in self.predictors or not self.models_loaded.get(symbol, False):
            return {
                "status": "ERROR",
                "message": f"Models not loaded for {symbol}",
                "no_trade": True
            }

        try:
            # Check cache first (avoid slow API calls on every request)
            if symbol in self._prediction_cache:
                cached_time, cached_response = self._prediction_cache[symbol]
                age = (datetime.now() - cached_time).total_seconds()
                if age < self._cache_ttl:
                    logger.info(f"Cache hit for {symbol} (age={age:.0f}s)")
                    cached_response['cached'] = True
                    return cached_response

            # Extract data
            data = request.get('data', {})
            spread = request.get('spread', 1.5)

            # Convert to DataFrame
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
                    "no_trade": True
                }

            # Add time index (required for session/time features)
            if 'time' in data:
                df.index = pd.to_datetime(data['time'], unit='s')
            else:
                # Generate synthetic hourly DatetimeIndex ending at current time
                from datetime import timedelta
                now = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
                idx = pd.date_range(end=now, periods=len(df), freq='h')
                df.index = idx

            # Get prediction
            prediction = self.predictors[symbol].predict(df)

            # Get session and central bank info
            session_info = self.session_collector.get_session_features(symbol=symbol)
            cb_info = self.cb_collector.get_cb_features(symbol=symbol)

            # Check no-trade conditions
            no_trade, no_trade_reasons = self._check_no_trade_conditions(
                prediction, session_info, cb_info, spread, df, symbol
            )

            quality_score = prediction.get('quality_score', 0)
            direction = prediction['direction']

            # Map for EA compatibility
            ea_direction = direction
            if direction == "BUY":
                ea_direction = "BULLISH"
            elif direction == "SELL":
                ea_direction = "BEARISH"

            response = {
                "status": "OK",
                "symbol": symbol,
                "direction": ea_direction,
                "confidence": round(prediction['confidence'], 4),
                "bullish_prob": round(prediction['bullish_probability'], 4),
                "bearish_prob": round(prediction['bearish_probability'], 4),
                "high_confidence": prediction['high_confidence'],
                "no_trade": no_trade,
                "no_trade_reasons": no_trade_reasons,
                "quality_score": quality_score,
                "regime": prediction.get('regime', 'UNKNOWN'),
                "session": {
                    "london_open": session_info.get('fx_london_session', 0),
                    "ny_open": session_info.get('fx_ny_session', 0),
                    "overlap": session_info.get('fx_overlap_session', 0),
                    "session_quality": session_info.get('fx_session_quality', 0),
                },
                "central_bank": {
                    "any_cb_day": cb_info.get('cb_any_day', 0),
                    "any_cb_week": cb_info.get('cb_any_week', 0),
                },
                "model_predictions": prediction.get('model_predictions', {}),
                "timestamp": datetime.now().isoformat()
            }

            self.stats['predictions'] += 1
            self.stats['per_pair'][symbol]['predictions'] += 1
            if no_trade:
                self.stats['no_trade_signals'] += 1

            # Log signal
            current_price = float(df['close'].iloc[-1]) if len(df) > 0 else 0.0
            self._log_signal(symbol, prediction, current_price, no_trade,
                             no_trade_reasons, quality_score)

            # Push to dashboard
            self._push_to_dashboard(response, current_price)

            logger.info(
                f"[{symbol}] Prediction: {ea_direction} ({prediction['confidence']:.2%}) | "
                f"Quality: {quality_score} | Regime: {prediction.get('regime')} | "
                f"NoTrade: {no_trade}"
            )

            # Cache response
            self._prediction_cache[symbol] = (datetime.now(), response)

            return response

        except Exception as e:
            logger.error(f"Prediction error for {symbol}: {e}")
            import traceback
            traceback.print_exc()
            self.stats['errors'] += 1
            return {
                "status": "ERROR",
                "message": str(e),
                "no_trade": True
            }

    def _check_no_trade_conditions(self, prediction: Dict, session: Dict,
                                    cb: Dict, spread: float,
                                    df: pd.DataFrame, symbol: str) -> tuple:
        """Check if we should avoid trading.
        Only filter for conditions the model wasn't trained on.
        The model already handles confidence thresholds and meta-model filtering."""
        reasons = []

        # 1. Model already decided HOLD (confidence or meta-model)
        if prediction['direction'] == "HOLD":
            reasons.append("MODEL_HOLD")

        # 2. Central bank announcement day — extreme event risk
        if cb.get('cb_any_day', 0):
            reasons.append("CENTRAL_BANK_DAY")

        # 3. High spread (live market condition, not in training data)
        max_spread = 3.0 if 'JPY' in symbol else 2.0
        if spread > max_spread:
            reasons.append("HIGH_SPREAD")

        # 4. Extreme volatility (ATR spike > 3x — crash protection)
        if len(df) > 14:
            current_atr = self._calculate_atr(df, 14).iloc[-1]
            avg_atr = self._calculate_atr(df, 14).rolling(100).mean().iloc[-1]
            if not pd.isna(current_atr) and not pd.isna(avg_atr) and avg_atr > 0:
                if current_atr > 3.0 * avg_atr:
                    reasons.append("EXTREME_VOLATILITY")

        # 5. Weekend approaching (Friday after 20:00 UTC)
        now = datetime.utcnow()
        if now.weekday() == 4 and now.hour >= 20:
            reasons.append("WEEKEND_APPROACHING")

        # 6. Portfolio constraint: max concurrent positions
        with self._position_lock:
            active_count = sum(1 for v in self._active_positions.values() if v)
            if active_count >= self.MAX_CONCURRENT_POSITIONS and prediction['direction'] != "HOLD":
                reasons.append("MAX_POSITIONS_REACHED")

        # NOTE: Removed OFF_SESSION — model was trained with session features.
        # NOTE: Removed META_MODEL_REJECT — already handled by predictor (HOLD).

        no_trade = len(reasons) > 0
        return no_trade, reasons

    def _init_signal_log(self):
        """Initialize signal log CSV."""
        if not self.signal_log_path.exists():
            with open(self.signal_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'symbol', 'price', 'direction', 'confidence',
                    'quality_score', 'regime', 'meta_reject',
                    'no_trade', 'no_trade_reasons',
                    'xgb_prob', 'lgb_prob', 'rf_prob', 'gb_prob'
                ])

    def _log_signal(self, symbol: str, prediction: Dict, price: float,
                    no_trade: bool, no_trade_reasons: list,
                    quality_score: int):
        """Append signal to CSV log."""
        try:
            model_preds = prediction.get('model_predictions', {})
            with open(self.signal_log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    symbol,
                    round(price, 5),
                    prediction['direction'],
                    round(prediction['confidence'], 4),
                    quality_score,
                    prediction.get('regime', ''),
                    prediction.get('meta_reject', False),
                    no_trade,
                    '|'.join(no_trade_reasons) if no_trade_reasons else '',
                    round(model_preds.get('xgboost', 0), 4),
                    round(model_preds.get('lightgbm', 0), 4),
                    round(model_preds.get('random_forest', 0), 4),
                    round(model_preds.get('gradient_boosting', 0), 4),
                ])
        except Exception as e:
            logger.error(f"Failed to log signal: {e}")

    def _push_to_dashboard(self, response: Dict, price: float):
        """Push prediction to dashboard."""
        try:
            dashboard_data = {
                'symbol': response.get('symbol', ''),
                'direction': response.get('direction', 'HOLD'),
                'confidence': response.get('confidence', 0),
                'quality_score': response.get('quality_score', 0),
                'regime': response.get('regime', ''),
                'no_trade': response.get('no_trade', False),
                'no_trade_reasons': response.get('no_trade_reasons', []),
                'price': price,
                'timestamp': response.get('timestamp', datetime.now().isoformat()),
            }
            requests.post(
                'http://localhost:5000/api/forex/prediction',
                json=dashboard_data,
                timeout=2
            )
        except Exception:
            pass  # Dashboard may not be running

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Forex ML Server')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    parser.add_argument('--port', type=int, default=5555, help='Server port')
    args = parser.parse_args()

    server = ForexMLServer(host=args.host, port=args.port)

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()


if __name__ == "__main__":
    main()
