"""
Gold ML Server
Professional Gold Trading AI Server for MT5

Port: 5557 (dedicated for Gold)
Protocol: TCP Socket with JSON messages
"""

import socket
import json
import threading
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

try:
    from train_gold_models import GoldPredictor
    from gold_feature_engine import GoldFeatureEngine
    from gold_collectors import GoldSessionCollector, GoldSeasonalCollector
except ImportError:
    from .train_gold_models import GoldPredictor
    from .gold_feature_engine import GoldFeatureEngine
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

        # Load predictor
        logger.info("Loading Gold ML models...")
        try:
            self.predictor = GoldPredictor()
            self.models_loaded = True
            logger.info("Gold models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Gold models: {e}")
            self.predictor = None
            self.models_loaded = False

        # Initialize collectors for real-time data
        self.session_collector = GoldSessionCollector()
        self.seasonal_collector = GoldSeasonalCollector()

        # Price data buffer
        self.price_buffer = {}
        self.buffer_size = 300  # Keep last 300 bars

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
            self.socket.listen(5)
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
        """Handle client connection"""
        try:
            while self.running:
                # Receive data
                data = client_socket.recv(65536)
                if not data:
                    break

                self.stats['requests'] += 1

                try:
                    # Parse request
                    request = json.loads(data.decode('utf-8'))

                    # Process request
                    response = self._process_request(request)

                    # Send response
                    response_json = json.dumps(response)
                    client_socket.send(response_json.encode('utf-8'))

                except json.JSONDecodeError as e:
                    logger.error(f"JSON decode error: {e}")
                    error_response = {"status": "ERROR", "message": str(e)}
                    client_socket.send(json.dumps(error_response).encode('utf-8'))
                    self.stats['errors'] += 1

        except Exception as e:
            logger.error(f"Client handler error: {e}")
            self.stats['errors'] += 1
        finally:
            client_socket.close()
            logger.info(f"Connection closed: {address}")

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
        """Make trading prediction"""
        if not self.models_loaded:
            return {
                "status": "ERROR",
                "message": "Models not loaded",
                "no_trade": True
            }

        try:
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

            # Add time index
            if 'time' in data:
                df.index = pd.to_datetime(data['time'], unit='s')

            # Get prediction from model
            prediction = self.predictor.predict(df)

            # Get session info
            session_info = self.session_collector.get_session_features()
            seasonal_info = self.seasonal_collector.get_seasonal_features()

            # Calculate NO_TRADE conditions
            no_trade, no_trade_reasons = self._check_no_trade_conditions(
                prediction, session_info, seasonal_info, spread, df
            )

            # Calculate trade quality score
            quality_score = self._calculate_quality_score(
                prediction, session_info, seasonal_info, spread
            )

            # Build response
            response = {
                "status": "OK",
                "direction": prediction['direction'],
                "confidence": round(prediction['confidence'], 4),
                "bullish_prob": round(prediction['bullish_probability'], 4),
                "bearish_prob": round(prediction['bearish_probability'], 4),
                "high_confidence": prediction['high_confidence'],
                "no_trade": no_trade,
                "no_trade_reasons": no_trade_reasons,
                "quality_score": quality_score,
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

            logger.info(f"Prediction: {prediction['direction']} ({prediction['confidence']:.2%}) | "
                       f"Quality: {quality_score} | NoTrade: {no_trade}")

            return response

        except Exception as e:
            logger.error(f"Prediction error: {e}")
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
        Check if we should avoid trading

        Returns:
            Tuple of (no_trade: bool, reasons: list)
        """
        reasons = []

        # 1. Low confidence
        if prediction['confidence'] < 0.55:
            reasons.append("LOW_CONFIDENCE")

        # 2. Unfavorable session (Asian session for Gold)
        asian_session = session.get('gold_asia_session', 0)
        if asian_session and not session.get('gold_london_session', 0):
            reasons.append("ASIAN_SESSION")

        # 3. High spread (> 4 points for Gold)
        if spread > 4.0:
            reasons.append("HIGH_SPREAD")

        # 4. Near London Fix (high volatility period)
        if session.get('gold_london_fix_am', 0) or session.get('gold_london_fix_pm', 0):
            # Don't trade during the fix itself
            reasons.append("LONDON_FIX_ACTIVE")

        # 5. Extreme volatility (ATR spike)
        if len(df) > 14:
            current_atr = self._calculate_atr(df, 14).iloc[-1]
            avg_atr = self._calculate_atr(df, 14).rolling(100).mean().iloc[-1]
            if current_atr > 2.5 * avg_atr:
                reasons.append("EXTREME_VOLATILITY")

        # 6. Conflicting model signals
        model_preds = prediction.get('model_predictions', {})
        if model_preds:
            bullish_votes = sum(1 for p in model_preds.values() if p > 0.5)
            if bullish_votes == 2:  # 2 bullish, 2 bearish = conflict
                reasons.append("CONFLICTING_SIGNALS")

        # 7. Weekend approaching (Friday after 20:00)
        now = datetime.now()
        if now.weekday() == 4 and now.hour >= 20:
            reasons.append("WEEKEND_APPROACHING")

        no_trade = len(reasons) > 0
        return no_trade, reasons

    def _calculate_quality_score(self, prediction: Dict, session: Dict,
                                  seasonal: Dict, spread: float) -> int:
        """
        Calculate trade quality score (0-100)

        Components:
        - Confidence: 0-40 points
        - Session quality: 0-25 points
        - Model agreement: 0-20 points
        - Spread: 0-10 points
        - Seasonal: 0-5 points
        """
        score = 0

        # 1. Confidence (0-40 points)
        conf = prediction['confidence']
        if conf >= 0.70:
            score += 40
        elif conf >= 0.65:
            score += 35
        elif conf >= 0.60:
            score += 30
        elif conf >= 0.55:
            score += 20
        else:
            score += int(conf * 30)

        # 2. Session quality (0-25 points)
        if session.get('gold_london_session', 0) and session.get('gold_ny_session', 0):
            score += 25  # London-NY overlap = best
        elif session.get('gold_london_session', 0):
            score += 20
        elif session.get('gold_ny_session', 0):
            score += 18
        elif session.get('gold_comex_active', 0):
            score += 15
        else:
            score += 5  # Asian session

        # 3. Model agreement (0-20 points)
        model_preds = prediction.get('model_predictions', {})
        if model_preds:
            direction = prediction['direction']
            threshold = 0.5
            if direction == "BULLISH":
                agreeing = sum(1 for p in model_preds.values() if p > threshold)
            else:
                agreeing = sum(1 for p in model_preds.values() if p <= threshold)

            if agreeing == 4:
                score += 20
            elif agreeing == 3:
                score += 15
            else:
                score += 5

        # 4. Spread (0-10 points)
        if spread <= 2.0:
            score += 10
        elif spread <= 3.0:
            score += 7
        elif spread <= 4.0:
            score += 4
        else:
            score += 0

        # 5. Seasonal (0-5 points)
        if seasonal.get('gold_seasonal_bullish', 0):
            if prediction['direction'] == "BULLISH":
                score += 5
        else:
            if prediction['direction'] == "BEARISH":
                score += 5

        return min(100, score)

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
