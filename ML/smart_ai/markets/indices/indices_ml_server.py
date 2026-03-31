"""
Indices ML Server
Port: 5559
Provides predictions for US500, US100, US30, DE40, UK100
"""

import os
import sys
import json
import socket
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Optional, Any
from pathlib import Path
import joblib
import threading
import requests

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project path - go up 5 levels: indices -> markets -> smart_ai -> ML -> Robot trading MT5
project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from ML.smart_ai.markets.indices.indices_feature_engine import IndicesFeatureEngine
from ML.smart_ai.markets.indices.indices_collectors import (
    VIXCollector,
    EarningsCollector,
    FedCollector,
    SectorCollector,
    MarketBreadthCollector,
    SessionCollector
)


class IndicesPredictor:
    """Indices prediction using trained ensemble models"""

    SYMBOL_MAP = {
        'US500': 'us500',
        'US100': 'us100',
        'US30': 'us30',
        'DE40': 'de40',
        'UK100': 'uk100',
        # Aliases
        'SPX500': 'us500',
        'SP500': 'us500',
        'NAS100': 'us100',
        'USTEC': 'us100',
        'DJ30': 'us30',
        'DOW30': 'us30',
        'GER40': 'de40',
        'DAX40': 'de40',
        'FTSE100': 'uk100'
    }

    def __init__(self, fred_api_key: Optional[str] = None):
        self.models_dir = project_root / 'ML' / 'saved_models' / 'indices_optimized'
        self.feature_engine = IndicesFeatureEngine(fred_api_key)
        self.models: Dict[str, Dict] = {}
        self.metadata: Dict[str, Dict] = {}
        self._load_models()

    def _load_models(self):
        """Load all trained models (backward-compatible with old 4-model format)"""
        for symbol_dir in self.models_dir.iterdir():
            if symbol_dir.is_dir():
                symbol = symbol_dir.name
                try:
                    self.models[symbol] = {
                        'xgb': joblib.load(symbol_dir / f'{symbol}_xgb.joblib'),
                        'lgb': joblib.load(symbol_dir / f'{symbol}_lgb.joblib'),
                        'rf': joblib.load(symbol_dir / f'{symbol}_rf.joblib'),
                        'gb': joblib.load(symbol_dir / f'{symbol}_gb.joblib')
                    }

                    # Load MLP if available (new 5-model ensemble)
                    mlp_path = symbol_dir / f'{symbol}_mlp.joblib'
                    if mlp_path.exists():
                        self.models[symbol]['mlp'] = joblib.load(mlp_path)
                        logger.info(f"  Loaded MLP for {symbol.upper()}")

                    # Load scaler if available
                    scaler_path = symbol_dir / f'{symbol}_scaler.joblib'
                    if scaler_path.exists():
                        self.models[symbol]['scaler'] = joblib.load(scaler_path)
                        logger.info(f"  Loaded scaler for {symbol.upper()}")

                    with open(symbol_dir / f'{symbol}_metadata.json') as f:
                        self.metadata[symbol] = json.load(f)

                    logger.info(f"Loaded models for {symbol.upper()}")
                except Exception as e:
                    logger.warning(f"Failed to load models for {symbol}: {e}")

    def predict(self, symbol: str, ohlcv_data: Dict) -> Dict[str, Any]:
        """
        Make prediction for a symbol

        Args:
            symbol: Index symbol (e.g., 'US500')
            ohlcv_data: Dict with keys 'open', 'high', 'low', 'close', 'volume' (lists)

        Returns:
            Prediction dict with direction, confidence, etc.
        """
        # Normalize symbol
        symbol_lower = self.SYMBOL_MAP.get(symbol.upper(), symbol.lower())

        if symbol_lower not in self.models:
            return {
                'status': 'ERROR',
                'message': f'No model for {symbol}'
            }

        try:
            # Create DataFrame from OHLCV
            df = pd.DataFrame(ohlcv_data)
            # Ensure columns are strings before lowering
            df.columns = [str(c).lower() for c in df.columns]

            # Generate features
            features_df, feature_names = self.feature_engine.generate_all_features(
                df, symbol.upper()
            )

            # Get expected features from metadata
            expected_features = self.metadata[symbol_lower]['features']

            # Ensure all expected features exist
            for feat in expected_features:
                if feat not in features_df.columns:
                    features_df[feat] = 0

            # Select only expected features in correct order
            X = features_df[expected_features].iloc[-1:].fillna(0)

            # Get models
            models = self.models[symbol_lower]
            weights = np.array(self.metadata[symbol_lower]['weights'])

            # Apply scaler if available
            if 'scaler' in models:
                X_scaled = pd.DataFrame(
                    models['scaler'].transform(X), index=X.index, columns=X.columns
                )
            else:
                X_scaled = X

            # Predictions (4 base models)
            pred_xgb = models['xgb'].predict_proba(X_scaled)[0, 1]
            pred_lgb = models['lgb'].predict_proba(X_scaled)[0, 1]
            pred_rf = models['rf'].predict_proba(X_scaled)[0, 1]
            pred_gb = models['gb'].predict_proba(X_scaled)[0, 1]

            # Include MLP if available (5-model ensemble)
            has_mlp = 'mlp' in models
            if has_mlp:
                pred_mlp = models['mlp'].predict_proba(X_scaled)[0, 1]
                ensemble_proba = (
                    weights[0] * pred_xgb +
                    weights[1] * pred_lgb +
                    weights[2] * pred_rf +
                    weights[3] * pred_gb +
                    weights[4] * pred_mlp
                )
            else:
                pred_mlp = None
                ensemble_proba = (
                    weights[0] * pred_xgb +
                    weights[1] * pred_lgb +
                    weights[2] * pred_rf +
                    weights[3] * pred_gb
                )

            # Direction
            direction = 'BULLISH' if ensemble_proba > 0.5 else 'BEARISH'
            confidence = ensemble_proba if direction == 'BULLISH' else 1 - ensemble_proba

            result = {
                'status': 'OK',
                'symbol': symbol.upper(),
                'direction': direction,
                'confidence': float(confidence),
                'xgb_prob': float(pred_xgb),
                'lgb_prob': float(pred_lgb),
                'rf_prob': float(pred_rf),
                'gb_prob': float(pred_gb),
                'ensemble_prob': float(ensemble_proba)
            }
            if has_mlp:
                result['mlp_prob'] = float(pred_mlp)

            return result

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'status': 'ERROR',
                'message': str(e)
            }


class IndicesMLServer:
    """
    TCP Server for Indices ML predictions
    Port: 5559
    """

    def __init__(self, host: str = '127.0.0.1', port: int = 5559, fred_api_key: Optional[str] = None):
        self.host = host
        self.port = port
        self.fred_api_key = fred_api_key

        # Initialize components
        self.predictor = IndicesPredictor(fred_api_key)
        self.vix_collector = VIXCollector(fred_api_key)
        self.earnings_collector = EarningsCollector()
        self.fed_collector = FedCollector(fred_api_key)
        self.sector_collector = SectorCollector()
        self.breadth_collector = MarketBreadthCollector()
        self.session_collector = SessionCollector()

        self.socket = None
        self.running = False

        # Prediction cache (avoid repeated slow API calls)
        self._prediction_cache = {}  # symbol -> (timestamp, response)
        self._cache_ttl = 300  # 5 minutes

    def _calculate_atr(self, ohlcv_data: Dict, period: int = 14) -> Optional[float]:
        """Calculate ATR from OHLCV data sent by the EA."""
        try:
            df = pd.DataFrame(ohlcv_data)
            df.columns = [str(c).lower() for c in df.columns]
            if len(df) < period + 1:
                return None
            high = df['high']
            low = df['low']
            close = df['close']
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(period).mean()
            return float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else None
        except Exception as e:
            logger.warning(f"ATR calculation error: {e}")
            return None

    def get_market_context(self) -> Dict[str, Any]:
        """Get current market context from collectors"""
        context = {}

        try:
            context['vix'] = self.vix_collector.collect()
        except Exception as e:
            logger.warning(f"VIX collection failed: {e}")
            context['vix'] = {}

        try:
            context['earnings'] = self.earnings_collector.collect()
        except Exception as e:
            context['earnings'] = {}

        try:
            context['fed'] = self.fed_collector.collect()
        except Exception as e:
            context['fed'] = {}

        try:
            context['sector'] = self.sector_collector.collect()
        except Exception as e:
            context['sector'] = {}

        try:
            context['breadth'] = self.breadth_collector.collect()
        except Exception as e:
            context['breadth'] = {}

        try:
            context['session'] = self.session_collector.collect()
        except Exception as e:
            context['session'] = {}

        return context

    def calculate_quality_score(self, prediction: Dict, context: Dict) -> int:
        """Calculate trade quality score (0-100)"""
        score = 50  # Base score

        # 1. Confidence contribution (0-25)
        confidence = prediction.get('confidence', 0.5)
        score += int((confidence - 0.5) * 50)  # -25 to +25

        # 2. VIX contribution (0-15)
        vix_data = context.get('vix', {})
        vix_regime = vix_data.get('vix_regime', 'NORMAL')
        if vix_regime == 'NORMAL':
            score += 15
        elif vix_regime in ['LOW_FEAR', 'ELEVATED']:
            score += 10
        elif vix_regime == 'COMPLACENT':
            score += 5  # Complacency is risky
        elif vix_regime in ['HIGH_FEAR', 'PANIC']:
            score -= 10
        elif vix_regime == 'CRISIS':
            score -= 20

        # 3. Session contribution (0-15)
        session_data = context.get('session', {})
        session_quality = session_data.get('session_quality', 'LOW')
        if session_quality == 'HIGH':
            score += 15
        elif session_quality == 'MEDIUM':
            score += 8
        else:
            score -= 5

        # 4. Fed/Earnings risk (0-10)
        fed_data = context.get('fed', {})
        earnings_data = context.get('earnings', {})

        if fed_data.get('fomc_day', False):
            score -= 15  # High risk on FOMC day
        elif fed_data.get('fomc_week', False):
            score -= 5

        if earnings_data.get('earnings_week', False):
            score -= 5  # More gaps, harder to predict

        # 5. Market breadth (0-10)
        breadth_data = context.get('breadth', {})
        breadth_signal = breadth_data.get('breadth_signal', 'NEUTRAL')
        direction = prediction.get('direction', 'BULLISH')

        if (breadth_signal in ['BULLISH', 'STRONG_BULLISH'] and direction == 'BULLISH') or \
           (breadth_signal in ['BEARISH', 'STRONG_BEARISH'] and direction == 'BEARISH'):
            score += 10  # Breadth confirms direction
        elif (breadth_signal in ['BULLISH', 'STRONG_BULLISH'] and direction == 'BEARISH') or \
             (breadth_signal in ['BEARISH', 'STRONG_BEARISH'] and direction == 'BULLISH'):
            score -= 10  # Breadth contradicts

        # 6. Sector rotation (0-5)
        sector_data = context.get('sector', {})
        risk_appetite = sector_data.get('risk_appetite', 'NEUTRAL')
        if risk_appetite == 'RISK_ON' and direction == 'BULLISH':
            score += 5
        elif risk_appetite == 'RISK_OFF' and direction == 'BEARISH':
            score += 5

        return max(0, min(100, score))

    def check_no_trade(self, context: Dict) -> tuple:
        """Check if we should avoid trading.
        Only filter for conditions the model wasn't trained on.
        The model already has session/time features built in."""
        reasons = []

        # 1. FOMC day — extreme event risk not in normal training data
        fed_data = context.get('fed', {})
        if fed_data.get('fomc_day', False):
            reasons.append('FOMC_DAY')

        # 2. Market closed (weekends + outside 9:30-16:00 ET)
        session_data = context.get('session', {})
        if not session_data.get('market_open', True):
            reasons.append('MARKET_CLOSED')

        # 3. VIX crisis (> 50) — tail risk protection
        vix_data = context.get('vix', {})
        if vix_data.get('vix_regime') == 'CRISIS':
            reasons.append('VIX_CRISIS')

        # NOTE: Removed OVERNIGHT filter — the model was trained with session
        # features and knows overnight patterns. Pre-market moves (4-9:30 ET)
        # are already blocked by MARKET_CLOSED.
        # NOTE: Removed TRIPLE_WITCHING — model can handle elevated volume.

        no_trade = len(reasons) > 0
        return no_trade, reasons

    def handle_request(self, request: Dict) -> Dict:
        """Handle incoming prediction request"""
        action = request.get('action', 'predict')

        if action == 'ping':
            return {'status': 'OK', 'message': 'pong', 'server': 'indices', 'port': self.port}

        elif action == 'predict':
            symbol = request.get('symbol', 'US500')
            ohlcv = request.get('ohlcv', {})

            # Check cache first
            if symbol in self._prediction_cache:
                cached_time, cached_response = self._prediction_cache[symbol]
                age = (datetime.now() - cached_time).total_seconds()
                if age < self._cache_ttl:
                    logger.info(f"Cache hit for {symbol} (age={age:.0f}s)")
                    cached_response['cached'] = True
                    return cached_response

            # Get prediction
            prediction = self.predictor.predict(symbol, ohlcv)

            if prediction.get('status') != 'OK':
                return prediction

            # Calculate ATR from OHLCV data
            atr_value = self._calculate_atr(ohlcv)
            sl_atr_mult = 1.25   # backtest-optimized
            tp_atr_mult = 2.0
            trailing_atr_mult = 1.25  # backtest-optimized

            # Get market context
            context = self.get_market_context()

            # Calculate quality score
            quality_score = self.calculate_quality_score(prediction, context)

            # Check no-trade conditions
            no_trade, no_trade_reasons = self.check_no_trade(context)

            # Build response
            response = {
                'status': 'OK',
                'symbol': prediction.get('symbol'),
                'direction': prediction.get('direction'),
                'direction_confidence': prediction.get('confidence'),
                'trade_quality': quality_score,
                'no_trade': no_trade,
                'no_trade_reasons': no_trade_reasons,
                'vix': context.get('vix', {}).get('vix', 0),
                'vix_regime': context.get('vix', {}).get('vix_regime', 'UNKNOWN'),
                'session': context.get('session', {}).get('session', 'UNKNOWN'),
                'session_quality': context.get('session', {}).get('session_quality', 'UNKNOWN'),
                'market_open': context.get('session', {}).get('market_open', False),
                'fomc_week': context.get('fed', {}).get('fomc_week', False),
                'earnings_week': context.get('earnings', {}).get('earnings_week', False),
                'breadth_signal': context.get('breadth', {}).get('breadth_signal', 'NEUTRAL'),
                'risk_appetite': context.get('sector', {}).get('risk_appetite', 'NEUTRAL'),
                'model_probs': {
                    'xgb': prediction.get('xgb_prob'),
                    'lgb': prediction.get('lgb_prob'),
                    'rf': prediction.get('rf_prob'),
                    'gb': prediction.get('gb_prob')
                },
                'timestamp': datetime.now().isoformat()
            }

            # Add MLP prob if available
            if 'mlp_prob' in prediction:
                response['model_probs']['mlp'] = prediction['mlp_prob']

            # Add ATR-based SL/TP suggestions
            if atr_value is not None and atr_value > 0:
                response['atr_value'] = round(atr_value, 2)
                response['suggested_sl'] = round(sl_atr_mult * atr_value, 2)
                response['suggested_tp'] = round(tp_atr_mult * atr_value, 2)
                response['trailing_activation'] = round(tp_atr_mult * atr_value, 2)
                response['trailing_distance'] = round(trailing_atr_mult * atr_value, 2)

            # === PREDICTION LOGGING ===
            logger.info(
                f"PREDICTION {symbol}: direction={response.get('direction')}, "
                f"confidence={response.get('direction_confidence', 0):.3f}, "
                f"quality={response.get('trade_quality')}, "
                f"no_trade={response.get('no_trade')} "
                f"reasons={response.get('no_trade_reasons')}, "
                f"session={response.get('session')}, "
                f"vix_regime={response.get('vix_regime')}, "
                f"market_open={response.get('market_open')}"
            )

            # Push to dashboard
            self._push_to_dashboard(response, ohlcv)

            # Cache response
            self._prediction_cache[symbol] = (datetime.now(), response)

            return response

        elif action == 'status':
            return {
                'status': 'OK',
                'server': 'IndicesMLServer',
                'port': self.port,
                'models_loaded': list(self.predictor.models.keys()),
                'timestamp': datetime.now().isoformat()
            }

        elif action == 'context':
            return {
                'status': 'OK',
                'context': self.get_market_context()
            }

        else:
            return {'status': 'ERROR', 'message': f'Unknown action: {action}'}

    def _push_to_dashboard(self, response: Dict, ohlcv: Dict):
        """Push prediction to dashboard for real-time display."""
        try:
            close_arr = ohlcv.get('close', [])
            price = float(close_arr[-1]) if close_arr else 0.0
            dashboard_data = {
                'symbol': response.get('symbol', ''),
                'direction': response.get('direction', 'HOLD'),
                'confidence': response.get('direction_confidence', 0),
                'quality_score': response.get('trade_quality', 0),
                'vix_regime': response.get('vix_regime', ''),
                'no_trade': response.get('no_trade', False),
                'no_trade_reasons': response.get('no_trade_reasons', []),
                'price': price,
                'timestamp': response.get('timestamp', datetime.now().isoformat()),
            }
            requests.post(
                'http://localhost:5000/api/indices/prediction',
                json=dashboard_data,
                timeout=2
            )
        except Exception:
            pass  # Dashboard may not be running

    def handle_client(self, client_socket, address):
        """Handle client connection"""
        logger.info(f"Connection from {address}")

        try:
            # Receive data
            client_socket.settimeout(30)
            data = b''
            while True:
                try:
                    chunk = client_socket.recv(65536)
                except socket.timeout:
                    break
                if not chunk:
                    break
                data += chunk
                # Try to parse as JSON (EA may not send \n)
                try:
                    decoded = data.decode('utf-8').strip()
                    end = decoded.rfind('}')
                    if end >= 0:
                        json.loads(decoded[:end + 1])
                        break  # Valid JSON received
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
                if b'\n' in data:
                    break

            if data:
                # Parse JSON request
                request = json.loads(data.decode('utf-8').strip())
                action = request.get('action', 'predict')
                symbol = request.get('symbol', '?')
                logger.info(f"Request: action={action}, symbol={symbol}")

                # Handle request
                response = self.handle_request(request)

                # Send response (compact JSON for MQL5 parser compatibility)
                response_json = json.dumps(response, separators=(',', ':')) + '\n'
                client_socket.sendall(response_json.encode('utf-8'))
                logger.info(f"Response sent: status={response.get('status')}")

        except Exception as e:
            logger.error(f"Error handling client: {e}")
            error_response = json.dumps({'status': 'ERROR', 'message': str(e)}, separators=(',', ':')) + '\n'
            try:
                client_socket.sendall(error_response.encode('utf-8'))
            except Exception:
                logger.debug("Failed to send error response to client")

        finally:
            try:
                client_socket.shutdown(socket.SHUT_WR)
                import time
                time.sleep(0.5)
            except Exception:
                pass
            client_socket.close()

    def start(self):
        """Start the server"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.host, self.port))
        self.socket.listen(20)
        self.running = True

        logger.info(f"Indices ML Server started on {self.host}:{self.port}")
        logger.info(f"Models loaded: {list(self.predictor.models.keys())}")

        while self.running:
            try:
                client_socket, address = self.socket.accept()
                thread = threading.Thread(
                    target=self.handle_client,
                    args=(client_socket, address)
                )
                thread.daemon = True
                thread.start()
            except Exception as e:
                if self.running:
                    logger.error(f"Server error: {e}")

    def stop(self):
        """Stop the server"""
        self.running = False
        if self.socket:
            self.socket.close()
        logger.info("Server stopped")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Indices ML Server')
    parser.add_argument('--host', default='127.0.0.1', help='Host address')
    parser.add_argument('--port', type=int, default=5559, help='Port number')
    args = parser.parse_args()

    fred_api_key = os.environ.get('FRED_API_KEY')

    server = IndicesMLServer(
        host=args.host,
        port=args.port,
        fred_api_key=fred_api_key
    )

    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()


if __name__ == '__main__':
    main()
