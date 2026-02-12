"""
Smart ML Server - Enhanced prediction server for MT5 communication
Runs on port 5556 with extended features
"""

import socket
import json
import threading
import time
import logging
import os
import yaml
from typing import Dict, Optional
from datetime import datetime

from .smart_ensemble import SmartEnsemble, SmartPrediction
from .features import SmartFeatureEngine

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SmartMLServer:
    """
    Smart ML prediction server with enhanced features.

    Provides:
    - Smart predictions with regime, quality, and no-trade signals
    - News sentiment integration
    - Economic calendar awareness
    - Fundamental data analysis
    """

    def __init__(self, host: str = '127.0.0.1', port: int = 5556,
                 config_path: Optional[str] = None):
        """
        Initialize Smart ML server.

        Args:
            host: Server host address
            port: Server port (default: 5556)
            config_path: Path to configuration file
        """
        self.host = host
        self.port = port
        self.running = False

        # Load configuration
        self.config = self._load_config(config_path)

        # Initialize smart ensemble
        self.ensemble = SmartEnsemble(self.config)
        self.feature_engine = SmartFeatureEngine()

        # Server stats
        self.stats = {
            'requests_total': 0,
            'predictions_made': 0,
            'no_trade_signals': 0,
            'errors': 0,
            'start_time': None,
            'last_request_time': None
        }

        # Thread safety
        self.lock = threading.Lock()

        logger.info(f"Smart ML Server initialized on {host}:{port}")

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from file or use defaults."""
        default_config = {
            'newsapi_key': None,
            'fred_api_key': None,
            'news_update_interval': 300,
            'calendar_update_interval': 1800,
            'fundamental_update_interval': 3600,
            'min_quality': 50,
            'direction_model_config': None
        }

        # Try to load API keys
        api_keys_path = os.path.join(
            os.path.dirname(__file__),
            'config', 'api_keys.yaml'
        )
        if os.path.exists(api_keys_path):
            try:
                with open(api_keys_path, 'r') as f:
                    api_keys = yaml.safe_load(f)
                    default_config['newsapi_key'] = api_keys.get('newsapi_key')
                    default_config['fred_api_key'] = api_keys.get('fred_api_key')
            except Exception as e:
                logger.warning(f"Could not load API keys: {e}")

        # Load main config
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                    default_config.update(config)
            except Exception as e:
                logger.warning(f"Could not load config: {e}")

        return default_config

    def start(self):
        """Start the Smart ML server."""
        self.running = True
        self.stats['start_time'] = datetime.now().isoformat()

        # Load saved models
        models_path = os.path.join(
            os.path.dirname(__file__),
            'saved_models'
        )
        if os.path.exists(models_path):
            logger.info("Loading smart models...")
            self.ensemble.load_models(models_path)

        # Start data collectors
        logger.info("Starting data collectors...")
        self.ensemble.start_collectors()

        # Start server
        self._run_server()

    def stop(self):
        """Stop the server."""
        self.running = False
        self.ensemble.stop_collectors()
        logger.info("Server stopping...")

    def _run_server(self):
        """Main server loop."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server.bind((self.host, self.port))
            server.listen(5)
            server.settimeout(1.0)

            logger.info(f"Smart ML Server listening on {self.host}:{self.port}")
            self._print_banner()

            while self.running:
                try:
                    client, addr = server.accept()
                    logger.debug(f"Connection from {addr}")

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

    def _print_banner(self):
        """Print server banner."""
        print(f"\n{'='*60}")
        print("  Smart AI Trading Server")
        print(f"  Running on {self.host}:{self.port}")
        print("")
        print("  Features:")
        print("    - Market Regime Classification (5 classes)")
        print("    - Trade Quality Scoring (0-100)")
        print("    - No-Trade Detection")
        print("    - News Sentiment Analysis")
        print("    - Economic Calendar Awareness")
        print("    - Fundamental Data Integration")
        print("")
        print("  Press Ctrl+C to stop")
        print(f"{'='*60}\n")

    def _handle_client(self, client: socket.socket, addr):
        """Handle client connection."""
        try:
            # Receive data
            data = b''
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
                if b'}' in chunk:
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
        """Process incoming request."""
        request_type = request.get('type', '').upper()

        if request_type == 'SMART_PREDICT':
            return self._handle_smart_predict(request)
        elif request_type == 'PREDICT':
            # Legacy support - redirect to smart predict
            return self._handle_smart_predict(request)
        elif request_type == 'STATUS':
            return self._handle_status(request)
        elif request_type == 'PING':
            return {'status': 'OK', 'message': 'pong', 'server': 'smart'}
        elif request_type == 'MARKET_OVERVIEW':
            return self._handle_market_overview(request)
        elif request_type == 'CALENDAR':
            return self._handle_calendar(request)
        elif request_type == 'SENTIMENT':
            return self._handle_sentiment(request)
        else:
            return {'status': 'ERROR', 'message': f'Unknown request type: {request_type}'}

    def _handle_smart_predict(self, request: Dict) -> Dict:
        """Handle smart prediction request."""
        try:
            symbol = request.get('symbol', 'UNKNOWN')
            features_list = request.get('features', [])
            spread = request.get('spread', 0.0)

            # Parse features from MQL5 format
            raw_features = self.feature_engine.parse_mql5_features(features_list)

            # Get smart prediction
            start_time = time.time()
            prediction = self.ensemble.predict(raw_features, symbol, spread)
            latency_ms = (time.time() - start_time) * 1000

            with self.lock:
                self.stats['predictions_made'] += 1
                if prediction.no_trade:
                    self.stats['no_trade_signals'] += 1

            # Build response
            response = prediction.to_dict()
            response['latency_ms'] = round(latency_ms, 2)

            logger.info(
                f"Smart prediction for {symbol}: "
                f"{prediction.direction} ({prediction.direction_confidence:.1%}) | "
                f"Regime: {prediction.market_regime} | "
                f"Quality: {prediction.trade_quality} | "
                f"NoTrade: {prediction.no_trade}"
            )

            return response

        except Exception as e:
            logger.error(f"Smart prediction error: {e}")
            return {
                'status': 'ERROR',
                'message': str(e),
                'direction': 'HOLD',
                'direction_confidence': 0.0,
                'market_regime': 'UNKNOWN',
                'regime_confidence': 0.0,
                'trade_quality': 0,
                'risk_level': 'HIGH',
                'no_trade': True,
                'no_trade_reason': f'Prediction error: {e}',
                'sentiment_score': 0.0,
                'event_risk': 0.5,
                'suggested_score_adjustment': -15
            }

    def _handle_status(self, request: Dict) -> Dict:
        """Handle status request."""
        ensemble_status = self.ensemble.get_status()

        return {
            'status': 'OK',
            'server_stats': self.stats,
            'ensemble_status': ensemble_status,
            'uptime_seconds': self._calculate_uptime()
        }

    def _handle_market_overview(self, request: Dict) -> Dict:
        """Handle market overview request."""
        symbol = request.get('symbol', 'EURUSD')

        try:
            overview = self.ensemble.get_market_overview(symbol)
            return {
                'status': 'OK',
                'symbol': symbol,
                'overview': overview
            }
        except Exception as e:
            return {'status': 'ERROR', 'message': str(e)}

    def _handle_calendar(self, request: Dict) -> Dict:
        """Handle calendar request."""
        symbol = request.get('symbol')
        hours = request.get('hours', 24)

        try:
            if symbol:
                next_event = self.ensemble.calendar_collector.get_next_high_impact(symbol)
                upcoming = self.ensemble.calendar_collector.get_upcoming_events(
                    hours=hours
                )

                return {
                    'status': 'OK',
                    'symbol': symbol,
                    'next_high_impact': {
                        'event': next_event[0].event_name if next_event else None,
                        'currency': next_event[0].currency if next_event else None,
                        'hours_until': next_event[1] if next_event else None
                    },
                    'upcoming_count': len(upcoming)
                }
            else:
                summary = self.ensemble.calendar_collector.get_calendar_summary()
                return {
                    'status': 'OK',
                    'calendar_summary': summary
                }

        except Exception as e:
            return {'status': 'ERROR', 'message': str(e)}

    def _handle_sentiment(self, request: Dict) -> Dict:
        """Handle sentiment request."""
        symbol = request.get('symbol')

        try:
            if symbol:
                features = self.ensemble.news_collector.get_features(symbol)
                headlines = self.ensemble.news_collector.get_recent_headlines(limit=5)

                return {
                    'status': 'OK',
                    'symbol': symbol,
                    'sentiment_features': features,
                    'recent_headlines': [
                        {
                            'title': h.get('title', ''),
                            'sentiment': h.get('sentiment', {}).get('polarity', 0),
                            'source': h.get('source', '')
                        }
                        for h in headlines
                    ]
                }
            else:
                summary = self.ensemble.news_collector.get_sentiment_summary()
                return {
                    'status': 'OK',
                    'sentiment_summary': summary
                }

        except Exception as e:
            return {'status': 'ERROR', 'message': str(e)}

    def _calculate_uptime(self) -> float:
        """Calculate server uptime in seconds."""
        if self.stats['start_time']:
            start = datetime.fromisoformat(self.stats['start_time'])
            return (datetime.now() - start).total_seconds()
        return 0.0

    def get_stats(self) -> Dict:
        """Get server statistics."""
        with self.lock:
            return self.stats.copy()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Smart AI Trading Server')
    parser.add_argument('--host', default='127.0.0.1', help='Server host')
    parser.add_argument('--port', type=int, default=5556, help='Server port')
    parser.add_argument('--config', default=None, help='Config file path')

    args = parser.parse_args()

    # Determine config path
    config_path = args.config
    if config_path is None:
        default_config = os.path.join(
            os.path.dirname(__file__),
            'config', 'smart_config.yaml'
        )
        if os.path.exists(default_config):
            config_path = default_config

    server = SmartMLServer(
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
