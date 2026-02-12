"""
ProTrendEA ML - Socket Server
Real-time prediction server for MT5 communication
"""

import socket
import json
import threading
import time
import logging
import os
from typing import Dict, Optional
from datetime import datetime

from ensemble_model import EnsemblePredictor
from features.feature_engine import FeatureEngine

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MLPredictionServer:
    """
    Socket server for real-time ML predictions.

    Handles communication with MT5 and Binance via TCP sockets.
    Supports both forex and crypto predictions.
    """

    def __init__(self, host: str = '127.0.0.1', port: int = 5555,
                 config_path: Optional[str] = None):
        """
        Initialize ML prediction server.

        Args:
            host: Server host address
            port: Server port
            config_path: Path to configuration file
        """
        self.host = host
        self.port = port
        self.running = False

        # Initialize ensemble for forex
        self.ensemble = EnsemblePredictor(config_path)
        self.feature_engine = FeatureEngine()

        # Initialize crypto ensemble (separate models)
        self.crypto_ensemble = None
        self.crypto_models_loaded = False

        # Server stats
        self.stats = {
            'requests_total': 0,
            'predictions_made': 0,
            'crypto_predictions_made': 0,
            'errors': 0,
            'start_time': None,
            'last_request_time': None
        }

        # Thread safety
        self.lock = threading.Lock()

        logger.info(f"ML Server initialized on {host}:{port}")

    def start(self):
        """Start the prediction server"""
        self.running = True
        self.stats['start_time'] = datetime.now().isoformat()

        # Load forex models if available
        models_path = os.path.join(os.path.dirname(__file__), 'saved_models')
        if os.path.exists(models_path):
            logger.info("Loading forex models...")
            self.ensemble.load_models(models_path)

        # Load crypto models if available
        crypto_models_path = os.path.join(os.path.dirname(__file__), 'saved_models', 'crypto')
        if os.path.exists(crypto_models_path):
            logger.info("Loading crypto models...")
            try:
                self.crypto_ensemble = EnsemblePredictor(None)
                self.crypto_ensemble.load_models(crypto_models_path)
                self.crypto_models_loaded = True
                logger.info("Crypto models loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load crypto models: {e}")
                self.crypto_models_loaded = False
        else:
            logger.info("No crypto models found - using forex models for crypto predictions")

        # Start server
        self._run_server()

    def stop(self):
        """Stop the server"""
        self.running = False
        logger.info("Server stopping...")

    def _run_server(self):
        """Main server loop"""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server.bind((self.host, self.port))
            server.listen(5)
            server.settimeout(1.0)

            logger.info(f"ML Server listening on {self.host}:{self.port}")
            print(f"\n{'='*50}")
            print(f"  ProTrendEA ML Server")
            print(f"  Running on {self.host}:{self.port}")
            print(f"  Press Ctrl+C to stop")
            print(f"{'='*50}\n")

            while self.running:
                try:
                    client, addr = server.accept()
                    logger.debug(f"Connection from {addr}")

                    # Handle client in separate thread
                    handler = threading.Thread(
                        target=self._handle_client,
                        args=(client, addr)
                    )
                    handler.daemon = True
                    handler.start()

                except socket.timeout:
                    continue
                except Exception as e:
                    if self.running:
                        logger.error(f"Server error: {e}")

        except Exception as e:
            logger.error(f"Failed to start server: {e}")
        finally:
            server.close()
            logger.info("Server stopped")

    def _handle_client(self, client: socket.socket, addr):
        """Handle client connection"""
        try:
            # Receive data
            data = b''
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
                if b'}' in chunk:  # Simple JSON end detection
                    break

            if not data:
                return

            # Parse request
            request = json.loads(data.decode('utf-8'))

            with self.lock:
                self.stats['requests_total'] += 1
                self.stats['last_request_time'] = datetime.now().isoformat()

            # Process request
            response = self._process_request(request)

            # Send response
            response_data = json.dumps(response).encode('utf-8')
            client.send(response_data)

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON from {addr}: {e}")
            error_response = {'status': 'ERROR', 'message': f'Invalid JSON: {e}'}
            client.send(json.dumps(error_response).encode('utf-8'))
            with self.lock:
                self.stats['errors'] += 1

        except Exception as e:
            logger.error(f"Error handling client {addr}: {e}")
            error_response = {'status': 'ERROR', 'message': str(e)}
            try:
                client.send(json.dumps(error_response).encode('utf-8'))
            except:
                pass
            with self.lock:
                self.stats['errors'] += 1

        finally:
            client.close()

    def _process_request(self, request: Dict) -> Dict:
        """
        Process incoming request.

        Args:
            request: Request dictionary

        Returns:
            Response dictionary
        """
        request_type = request.get('type', '').upper()

        if request_type == 'PREDICT':
            return self._handle_predict(request)
        elif request_type == 'CRYPTO_PREDICT':
            return self._handle_crypto_predict(request)
        elif request_type == 'FEEDBACK':
            return self._handle_feedback(request)
        elif request_type == 'STATUS':
            return self._handle_status(request)
        elif request_type == 'PING':
            return {'status': 'OK', 'message': 'pong'}
        else:
            return {'status': 'ERROR', 'message': f'Unknown request type: {request_type}'}

    def _handle_predict(self, request: Dict) -> Dict:
        """Handle prediction request"""
        try:
            symbol = request.get('symbol', 'UNKNOWN')
            features_list = request.get('features', [])

            # Parse features from MQL5 format
            raw_features = self.feature_engine.parse_mql5_features(features_list)

            # Get prediction
            start_time = time.time()
            prediction, confidence, details = self.ensemble.predict(raw_features, symbol)
            latency_ms = (time.time() - start_time) * 1000

            with self.lock:
                self.stats['predictions_made'] += 1

            response = {
                'status': 'OK',
                'prediction': prediction,
                'confidence': round(confidence, 4),
                'suggested_score_adjustment': details.get('suggested_score_adjustment', 0),
                'model_scores': details.get('model_scores', {}),
                'latency_ms': round(latency_ms, 2)
            }

            logger.info(f"Prediction for {symbol}: {prediction} ({confidence:.2%})")

            return response

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                'status': 'ERROR',
                'message': str(e),
                'prediction': 'HOLD',
                'confidence': 0.0,
                'suggested_score_adjustment': 0
            }

    def _handle_crypto_predict(self, request: Dict) -> Dict:
        """Handle crypto prediction request from Binance bridge"""
        try:
            symbol = request.get('symbol', 'UNKNOWN')
            features_list = request.get('features', [])

            # Parse features (same format as forex)
            raw_features = self.feature_engine.parse_mql5_features(features_list)

            # Use crypto ensemble if available, otherwise fall back to forex ensemble
            ensemble = self.crypto_ensemble if self.crypto_models_loaded else self.ensemble

            # Get prediction
            start_time = time.time()
            prediction, confidence, details = ensemble.predict(raw_features, symbol)
            latency_ms = (time.time() - start_time) * 1000

            with self.lock:
                self.stats['crypto_predictions_made'] += 1

            # Adjust confidence for crypto volatility (slightly more conservative)
            adjusted_confidence = confidence * 0.95

            response = {
                'status': 'OK',
                'prediction': prediction,
                'confidence': round(adjusted_confidence, 4),
                'suggested_score_adjustment': details.get('suggested_score_adjustment', 0),
                'model_scores': details.get('model_scores', {}),
                'latency_ms': round(latency_ms, 2),
                'crypto_models_used': self.crypto_models_loaded
            }

            logger.info(f"Crypto prediction for {symbol}: {prediction} ({adjusted_confidence:.2%})")

            return response

        except Exception as e:
            logger.error(f"Crypto prediction error: {e}")
            return {
                'status': 'ERROR',
                'message': str(e),
                'prediction': 'HOLD',
                'confidence': 0.0,
                'suggested_score_adjustment': 0
            }

    def _handle_feedback(self, request: Dict) -> Dict:
        """Handle trade feedback for online learning"""
        try:
            trade_data = request.get('trade', {})

            self.ensemble.add_feedback(
                symbol=trade_data.get('symbol', ''),
                features=trade_data.get('entry_features', {}),
                prediction=trade_data.get('ml_prediction', ''),
                outcome=trade_data.get('outcome', ''),
                profit=trade_data.get('profit', 0.0)
            )

            return {'status': 'OK', 'message': 'Feedback recorded'}

        except Exception as e:
            logger.error(f"Feedback error: {e}")
            return {'status': 'ERROR', 'message': str(e)}

    def _handle_status(self, request: Dict) -> Dict:
        """Handle status request"""
        model_status = self.ensemble.get_model_status()

        return {
            'status': 'OK',
            'server_stats': self.stats,
            'model_status': model_status,
            'ensemble_ready': self.ensemble.is_ready(),
            'crypto_models_loaded': self.crypto_models_loaded,
            'crypto_ensemble_ready': self.crypto_ensemble.is_ready() if self.crypto_ensemble else False
        }

    def get_stats(self) -> Dict:
        """Get server statistics"""
        with self.lock:
            return self.stats.copy()


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='ProTrendEA ML Server')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    parser.add_argument('--port', type=int, default=5555, help='Server port')
    parser.add_argument('--config', default=None, help='Config file path')

    args = parser.parse_args()

    # Determine config path
    config_path = args.config
    if config_path is None:
        default_config = os.path.join(os.path.dirname(__file__), 'config', 'model_config.yaml')
        if os.path.exists(default_config):
            config_path = default_config

    server = MLPredictionServer(
        host=args.host,
        port=args.port,
        config_path=config_path
    )

    try:
        server.start()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.stop()


if __name__ == '__main__':
    main()
