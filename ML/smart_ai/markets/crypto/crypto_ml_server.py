"""
Crypto ML Server
=================
Multi-pair Crypto Trading AI Server.

Uses walk-forward trained models (CryptoWalkForwardPredictor) for:
BTCUSDT, ETHUSDT.

Port: 5560 (dedicated for Crypto)
Protocol: TCP Socket with JSON messages

Pattern: gold_ml_server.py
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
    from crypto_predictor_wf import CryptoWalkForwardPredictor
    from crypto_collectors_v2 import BinanceFundingCollector, FearGreedCollector, CoinGeckoCollector
except ImportError:
    from .crypto_predictor_wf import CryptoWalkForwardPredictor
    from .crypto_collectors_v2 import BinanceFundingCollector, FearGreedCollector, CoinGeckoCollector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

ALL_CRYPTO_PAIRS = ['BTCUSDT', 'ETHUSDT']


class CryptoMLServer:
    """
    Crypto ML Server for live trading via Binance bridge or any TCP client.

    Features:
    - Per-pair walk-forward models (BTCUSDT, ETHUSDT)
    - Funding rate, OI, LS ratio context
    - Fear & Greed sentiment
    - NO_TRADE signals when conditions unfavorable
    - Confidence-based position sizing
    """

    CONFIDENCE_THRESHOLD = 0.56

    def __init__(self, host: str = '127.0.0.1', port: int = 5560):
        self.host = host
        self.port = port
        self.socket = None
        self.running = False

        # Load per-pair predictors
        logger.info("Loading Walk-Forward Crypto ML models...")
        self.predictors: Dict[str, CryptoWalkForwardPredictor] = {}
        for symbol in ALL_CRYPTO_PAIRS:
            try:
                self.predictors[symbol] = CryptoWalkForwardPredictor(symbol=symbol)
                logger.info(f"  {symbol}: loaded successfully")
            except Exception as e:
                logger.warning(f"  {symbol}: failed to load - {e}")

        logger.info(f"Loaded {len(self.predictors)}/{len(ALL_CRYPTO_PAIRS)} crypto models")

        # Initialize collectors for real-time context
        self.funding_collector = BinanceFundingCollector()
        self.fear_greed_collector = FearGreedCollector()
        self.coingecko_collector = CoinGeckoCollector()

        # Signal logging
        self.signal_log_path = Path(__file__).parent.parent.parent.parent / "paper_trading" / "crypto_signals.csv"
        self.signal_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_signal_log()

        # Statistics
        self.stats = {
            'requests': 0,
            'predictions': 0,
            'no_trade_signals': 0,
            'errors': 0,
            'start_time': None
        }

    def start(self):
        """Start the Crypto ML server"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.socket.bind((self.host, self.port))
            self.socket.listen(20)
            self.running = True
            self.stats['start_time'] = datetime.now()

            logger.info("=" * 60)
            logger.info("CRYPTO ML SERVER STARTED")
            logger.info("=" * 60)
            logger.info(f"Host: {self.host}")
            logger.info(f"Port: {self.port}")
            logger.info(f"Pairs: {list(self.predictors.keys())}")
            logger.info("Waiting for connections...")
            logger.info("=" * 60)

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
        """Stop the server"""
        self.running = False
        if self.socket:
            self.socket.close()
        logger.info("Crypto ML Server stopped")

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
                "message": "Crypto ML Server is running",
                "models_loaded": list(self.predictors.keys()),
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
        symbol = request.get('symbol', 'BTCUSDT').upper()

        if symbol not in self.predictors:
            return {
                "status": "ERROR",
                "message": f"Models not loaded for {symbol}",
                "no_trade": True
            }

        try:
            data = request.get('data', {})
            spread = request.get('spread', 0.0)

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
            else:
                from datetime import timedelta
                now = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
                idx = pd.date_range(end=now, periods=len(df), freq='h')
                df.index = idx

            # Get prediction
            prediction = self.predictors[symbol].predict(df)

            # Get live context
            funding_ctx = self.funding_collector.get_funding_features(symbol)
            fear_greed_ctx = self.fear_greed_collector.get_current()
            dominance_ctx = self.coingecko_collector.get_dominance_features()

            # Check NO_TRADE conditions
            no_trade, no_trade_reasons = self._check_no_trade_conditions(
                prediction, funding_ctx, spread, df
            )

            quality_score = prediction.get('quality_score', 0)

            # Map direction
            direction = prediction['direction']
            if direction == "BUY":
                direction = "BULLISH"
            elif direction == "SELL":
                direction = "BEARISH"

            response = {
                "status": "OK",
                "symbol": symbol,
                "direction": direction,
                "confidence": round(prediction['confidence'], 4),
                "bullish_prob": round(prediction['bullish_probability'], 4),
                "bearish_prob": round(prediction['bearish_probability'], 4),
                "high_confidence": prediction['high_confidence'],
                "no_trade": no_trade,
                "no_trade_reasons": no_trade_reasons,
                "quality_score": quality_score,
                "regime": prediction.get('regime', 'UNKNOWN'),
                "context": {
                    "funding_rate": funding_ctx.get('funding_rate', 0),
                    "oi_change_24h": funding_ctx.get('oi_change_24h', 0),
                    "ls_ratio": funding_ctx.get('ls_ratio', 1.0),
                    "fear_greed": fear_greed_ctx.get('fear_greed_value', 50),
                    "btc_dominance": dominance_ctx.get('btc_dominance', 50),
                },
                "model_predictions": prediction.get('model_predictions', {}),
                "timestamp": datetime.now().isoformat()
            }

            self.stats['predictions'] += 1
            if no_trade:
                self.stats['no_trade_signals'] += 1

            # Log signal
            current_price = float(df['close'].iloc[-1])
            self._log_signal(symbol, prediction, current_price, no_trade, no_trade_reasons, quality_score)

            # Push to dashboard
            self._push_to_dashboard(response, current_price)

            logger.info(
                f"[{symbol}] Prediction: {direction} ({prediction['confidence']:.2%}) | "
                f"Quality: {quality_score} | Regime: {prediction.get('regime')} | "
                f"NoTrade: {no_trade}"
            )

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

    def _check_no_trade_conditions(self, prediction: Dict, funding_ctx: Dict,
                                    spread: float, df: pd.DataFrame) -> tuple:
        """
        Server-side NO_TRADE filters for crypto.
        The predictor already handles confidence + meta-model internally.
        """
        reasons = []

        # 1. Model decided HOLD
        if prediction['direction'] == "HOLD":
            reasons.append("MODEL_HOLD")

        # 2. High spread (> 0.1% of price for BTC)
        if len(df) > 0:
            price = float(df['close'].iloc[-1])
            if price > 0 and spread > price * 0.001:
                reasons.append("HIGH_SPREAD")

        # 3. Extreme volatility (ATR > 3x average)
        if len(df) > 100:
            current_atr = self._calculate_atr(df, 14).iloc[-1]
            avg_atr = self._calculate_atr(df, 14).rolling(100).mean().iloc[-1]
            if not pd.isna(current_atr) and not pd.isna(avg_atr) and avg_atr > 0:
                if current_atr > 3.0 * avg_atr:
                    reasons.append("EXTREME_VOLATILITY")

        # 4. Extreme funding rate (overleveraged market, high liquidation risk)
        funding_rate = funding_ctx.get('funding_rate', 0)
        if abs(funding_rate) > 0.001:  # > 0.1% funding = extreme
            reasons.append("EXTREME_FUNDING")

        # NOTE: No session filter (crypto is 24/7)
        # NOTE: No weekend filter (crypto trades weekends)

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
                    no_trade: bool, no_trade_reasons: list, quality_score: int):
        """Append signal to CSV log."""
        try:
            model_preds = prediction.get('model_predictions', {})
            with open(self.signal_log_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    symbol,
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
        """Push prediction to dashboard."""
        try:
            dashboard_data = {
                'symbol': response.get('symbol', ''),
                'direction': response.get('direction', 'HOLD'),
                'confidence': response.get('confidence', 0),
                'quality_score': response.get('quality_score', 0),
                'regime': response.get('regime', ''),
                'no_trade': response.get('no_trade', False),
                'price': price,
                'timestamp': response.get('timestamp', datetime.now().isoformat()),
            }
            requests.post(
                'http://localhost:5000/api/crypto/prediction',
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

    parser = argparse.ArgumentParser(description='Crypto ML Server')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    parser.add_argument('--port', type=int, default=5560, help='Server port')
    args = parser.parse_args()

    server = CryptoMLServer(host=args.host, port=args.port)

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()


if __name__ == "__main__":
    main()
