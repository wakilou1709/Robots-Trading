"""
Gold ML Server
Professional Gold Trading AI Server for MT5

Uses walk-forward trained models (WalkForwardPredictor) for production predictions.
Port: 5557 (dedicated for Gold)
Protocol: TCP Socket with JSON messages
"""

import csv
import os
import socket
import json
import threading
import logging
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
    from gold_predictor_wf import WalkForwardPredictor
    from gold_collectors import GoldSessionCollector, GoldSeasonalCollector
except ImportError:
    from .gold_predictor_wf import WalkForwardPredictor
    from .gold_collectors import GoldSessionCollector, GoldSeasonalCollector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GoldMLServer:
    """
    Gold ML Server for MT5 Expert Advisors

    Features:
    - Professional gold trading predictions
    - Session-aware trading (London Fix, COMEX)
    - Seasonal patterns consideration
    - NO_TRADE signals when conditions unfavorable
    - Confidence-based position sizing
    """

    # Confidence threshold matching walk-forward backtest config
    CONFIDENCE_THRESHOLD = 0.55

    def __init__(self, host: str = '127.0.0.1', port: int = 5557):
        """
        Initialize Gold ML Server

        Args:
            host: Server host address
            port: Server port (default 5557 for Gold)
        """
        self.host = host
        self.port = port
        self.socket = None
        self.running = False

        # Load FRED API key
        fred_key = os.environ.get('FRED_API_KEY')
        if fred_key and fred_key == 'your_fred_api_key_here':
            fred_key = None

        # Load walk-forward predictor
        logger.info("Loading Walk-Forward Gold ML models...")
        try:
            self.predictor = WalkForwardPredictor(fred_api_key=fred_key)
            self.models_loaded = True
            logger.info("Walk-forward Gold models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Walk-Forward Gold models: {e}")
            self.predictor = None
            self.models_loaded = False

        # Initialize collectors for real-time data
        self.session_collector = GoldSessionCollector()
        self.seasonal_collector = GoldSeasonalCollector()

        # Price data buffer
        self.price_buffer = {}
        self.buffer_size = 300  # Keep last 300 bars

        # Signal logging
        self.signal_log_path = Path(__file__).parent.parent.parent.parent / "paper_trading" / "gold_signals.csv"
        self.signal_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_signal_log()

        # Prediction cache (avoid repeated 20-30s API calls)
        self._prediction_cache = {}  # symbol -> (timestamp, response)
        self._cache_ttl = 300  # 5 minutes cache

        # Statistics
        self.stats = {
            'requests': 0,
            'predictions': 0,
            'no_trade_signals': 0,
            'errors': 0,
            'start_time': None
        }

    def start(self):
        """Start the Gold ML server"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.socket.bind((self.host, self.port))
            self.socket.listen(20)
            self.running = True
            self.stats['start_time'] = datetime.now()

            logger.info(f"=" * 60)
            logger.info(f"GOLD ML SERVER STARTED")
            logger.info(f"=" * 60)
            logger.info(f"Host: {self.host}")
            logger.info(f"Port: {self.port}")
            logger.info(f"Models loaded: {self.models_loaded}")
            logger.info(f"Waiting for connections...")
            logger.info(f"=" * 60)

            while self.running:
                try:
                    client_socket, address = self.socket.accept()
                    logger.info(f"Connection from {address}")

                    # Handle client in separate thread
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
        """Stop the server"""
        self.running = False
        if self.socket:
            self.socket.close()
        logger.info("Gold ML Server stopped")

    def _handle_client(self, client_socket: socket.socket, address):
        """Handle client connection with robust TCP buffering."""
        try:
            client_socket.settimeout(30)
            while self.running:
                # Buffer incoming data until we have a complete JSON object
                buffer = b''
                while True:
                    try:
                        chunk = client_socket.recv(65536)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    buffer += chunk

                    # Try to parse as JSON - if successful, we have a complete message
                    try:
                        decoded = buffer.decode('utf-8').strip()
                        if not decoded:
                            continue
                        # Find the first complete JSON object (handle trailing data)
                        # MQL5 sockets may send null bytes or extra data after JSON
                        end = decoded.rfind('}')
                        if end == -1:
                            continue  # No closing brace yet, keep reading
                        json_str = decoded[:end + 1]
                        request = json.loads(json_str)
                        break  # Successfully parsed
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        # Incomplete data, keep reading
                        if len(buffer) > 500000:  # Safety limit: 500KB
                            logger.error(f"Buffer too large ({len(buffer)} bytes), dropping")
                            break
                        continue

                if not buffer:
                    break  # Client disconnected

                self.stats['requests'] += 1

                try:
                    # Process request
                    response = self._process_request(request)

                    # Send response (compact JSON for MQL5 parser compatibility)
                    response_json = json.dumps(response, separators=(',', ':')) + '\n'
                    client_socket.sendall(response_json.encode('utf-8'))

                except json.JSONDecodeError as e:
                    logger.error(f"JSON decode error: {e}")
                    error_response = {"status": "ERROR", "message": str(e)}
                    client_socket.sendall((json.dumps(error_response, separators=(',', ':')) + '\n').encode('utf-8'))
                    self.stats['errors'] += 1
                except Exception as e:
                    logger.error(f"Request processing error: {e}")
                    error_response = {"status": "ERROR", "message": str(e)}
                    client_socket.sendall((json.dumps(error_response, separators=(',', ':')) + '\n').encode('utf-8'))
                    self.stats['errors'] += 1

                break  # One request per connection (EA reconnects each time)

        except Exception as e:
            if self.running:
                logger.error(f"Client handler error: {e}")
            self.stats['errors'] += 1
        finally:
            try:
                client_socket.shutdown(socket.SHUT_WR)
                import time
                time.sleep(0.5)
            except Exception:
                pass
            client_socket.close()

    def _process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process prediction request

        Expected request format:
        {
            "action": "predict",
            "symbol": "XAUUSD",
            "timeframe": "H1",
            "data": {
                "open": [1950.0, 1951.0, ...],
                "high": [1952.0, 1953.0, ...],
                "low": [1948.0, 1949.0, ...],
                "close": [1951.0, 1952.0, ...],
                "volume": [1000, 1100, ...],
                "time": [1234567890, 1234567891, ...]
            },
            "spread": 2.5,
            "account_balance": 10000
        }
        """
        action = request.get('action', 'predict')

        if action == 'ping':
            return {
                "status": "OK",
                "message": "Gold ML Server is running",
                "models_loaded": self.models_loaded,
                "uptime_seconds": (datetime.now() - self.stats['start_time']).total_seconds() if self.stats['start_time'] else 0
            }

        if action == 'stats':
            return {
                "status": "OK",
                "stats": self.stats,
                "uptime": str(datetime.now() - self.stats['start_time']) if self.stats['start_time'] else "N/A"
            }

        if action == 'predict':
            return self._make_prediction(request)

        return {"status": "ERROR", "message": f"Unknown action: {action}"}

    def _make_prediction(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Make trading prediction using walk-forward models."""
        if not self.models_loaded:
            return {
                "status": "ERROR",
                "message": "Models not loaded",
                "no_trade": True
            }

        try:
            # Check cache first (avoid 20-30s API calls on every request)
            symbol = request.get('symbol', 'XAUUSD')
            cache_key = symbol
            if cache_key in self._prediction_cache:
                cached_time, cached_response = self._prediction_cache[cache_key]
                age = (datetime.now() - cached_time).total_seconds()
                if age < self._cache_ttl:
                    logger.info(f"Cache hit for {symbol} (age={age:.0f}s)")
                    cached_response['cached'] = True
                    return cached_response

            # Extract data
            data = request.get('data', {})
            spread = request.get('spread', 3.0)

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

            # Get prediction from walk-forward predictor
            prediction = self.predictor.predict(df)

            # Get session info
            session_info = self.session_collector.get_session_features()
            seasonal_info = self.seasonal_collector.get_seasonal_features()

            # Calculate NO_TRADE conditions (server-side filters on top of model)
            no_trade, no_trade_reasons = self._check_no_trade_conditions(
                prediction, session_info, seasonal_info, spread, df
            )

            # Quality score from walk-forward formula (meta-model already handled in predictor)
            quality_score = prediction.get('quality_score', 0)

            # Map direction for EA compatibility (BUY/SELL/HOLD -> BULLISH/BEARISH/HOLD)
            direction = prediction['direction']
            ea_direction = direction
            if direction == "BUY":
                ea_direction = "BULLISH"
            elif direction == "SELL":
                ea_direction = "BEARISH"

            # Build response
            response = {
                "status": "OK",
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
                    "london_open": session_info.get('gold_london_session', 0),
                    "ny_open": session_info.get('gold_ny_session', 0),
                    "london_fix_am": session_info.get('gold_london_fix_am', 0),
                    "london_fix_pm": session_info.get('gold_london_fix_pm', 0),
                    "comex_active": session_info.get('gold_comex_active', 0)
                },
                "seasonal": {
                    "bullish_month": seasonal_info.get('gold_seasonal_bullish', 0),
                    "q1_effect": seasonal_info.get('gold_q1', 0)
                },
                "model_predictions": prediction.get('model_predictions', {}),
                "timestamp": datetime.now().isoformat()
            }

            self.stats['predictions'] += 1
            if no_trade:
                self.stats['no_trade_signals'] += 1

            # Log signal for paper trading analysis
            current_price = float(df['close'].iloc[-1]) if len(df) > 0 else 0.0
            self._log_signal(prediction, current_price, no_trade, no_trade_reasons, quality_score)

            # Push prediction to dashboard for real-time display
            self._push_to_dashboard(response, current_price)

            logger.info(
                f"Prediction: {ea_direction} ({prediction['confidence']:.2%}) | "
                f"Quality: {quality_score} | Regime: {prediction.get('regime')} | "
                f"NoTrade: {no_trade}"
            )

            # Cache the response (avoid 20-30s API calls on subsequent requests)
            self._prediction_cache[cache_key] = (datetime.now(), response)

            return response

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            import traceback
            traceback.print_exc()
            self.stats['errors'] += 1
            return {
                "status": "ERROR",
                "message": str(e),
                "no_trade": True
            }

    def _check_no_trade_conditions(self, prediction: Dict, session: Dict,
                                    seasonal: Dict, spread: float,
                                    df: pd.DataFrame) -> tuple:
        """
        Check if we should avoid trading.
        NOTE: The predictor already handles confidence threshold and meta-model
        rejection internally (returns HOLD). We only add SERVER-SIDE filters
        here for conditions the model wasn't trained on.

        Returns:
            Tuple of (no_trade: bool, reasons: list)
        """
        reasons = []

        # 1. Model already decided HOLD (confidence below threshold or meta-reject)
        # This is the predictor's decision — respect it.
        if prediction['direction'] == "HOLD":
            reasons.append("MODEL_HOLD")

        # 2. High spread (> 5 points for Gold — only in live, not in model)
        if spread > 5.0:
            reasons.append("HIGH_SPREAD")

        # 3. Extreme volatility (ATR spike > 3x average — crash protection)
        if len(df) > 14:
            current_atr = self._calculate_atr(df, 14).iloc[-1]
            avg_atr = self._calculate_atr(df, 14).rolling(100).mean().iloc[-1]
            if not pd.isna(current_atr) and not pd.isna(avg_atr) and avg_atr > 0:
                if current_atr > 3.0 * avg_atr:
                    reasons.append("EXTREME_VOLATILITY")

        # 4. Weekend approaching (Friday after 20:00 UTC)
        now = datetime.utcnow()
        if now.weekday() == 4 and now.hour >= 20:
            reasons.append("WEEKEND_APPROACHING")

        # NOTE: Removed ASIAN_SESSION filter — the model was trained WITH session
        # features and already knows Asian session patterns. Double-filtering
        # suppresses valid Asian breakout signals.
        # NOTE: Removed META_MODEL_REJECT — already handled by predictor (HOLD).
        # NOTE: Removed LONDON_FIX_ACTIVE — model was trained on this data.

        no_trade = len(reasons) > 0
        return no_trade, reasons

    def _init_signal_log(self):
        """Initialize signal log CSV with header if it doesn't exist."""
        if not self.signal_log_path.exists():
            with open(self.signal_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestamp', 'price', 'direction', 'confidence',
                    'quality_score', 'regime', 'meta_reject',
                    'no_trade', 'no_trade_reasons',
                    'xgb_prob', 'lgb_prob', 'rf_prob', 'gb_prob'
                ])

    def _log_signal(self, prediction: Dict, price: float,
                    no_trade: bool, no_trade_reasons: list,
                    quality_score: int):
        """Append signal to CSV log for paper trading analysis."""
        try:
            model_preds = prediction.get('model_predictions', {})
            with open(self.signal_log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    round(price, 2),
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
        """Push prediction to dashboard for real-time display."""
        try:
            dashboard_data = {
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
                'http://localhost:5000/api/gold/prediction',
                json=dashboard_data,
                timeout=2
            )
        except Exception:
            pass  # Dashboard may not be running

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Gold ML Server')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    parser.add_argument('--port', type=int, default=5557, help='Server port')
    args = parser.parse_args()

    server = GoldMLServer(host=args.host, port=args.port)

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()


if __name__ == "__main__":
    main()
