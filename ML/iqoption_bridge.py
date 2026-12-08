"""
IQ Option Bridge - ML-Powered Binary Trading
=============================================
Connects to IQ Option and executes trades based on predictions
from the Binary ML Server (port 5558) which uses walk-forward
stacking ensemble models (71-74% WR backtested).

Architecture:
  IQ Option API (candles) → Binary ML Server (port 5558) → predictions
  predictions → IQ Option API (execute trades)
  results → Dashboard (http://localhost:5000)
"""

import os
import sys
import json
import time
import socket
import yaml
import logging
import threading
import requests
from datetime import datetime, timedelta
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('IQBridge')

try:
    from iqoptionapi.stable_api import IQ_Option
    IQ_AVAILABLE = True
except ImportError:
    logger.warning("iqoptionapi non installe. Executez: pip install iqoptionapi")
    IQ_AVAILABLE = False

import pandas as pd


def _secret(name):
    """Variable d'environnement, ou variable utilisateur Windows (setx)."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from darwin.credentials import windows_user_env
        return windows_user_env(name)
    except Exception:
        return None

# ML Server config
ML_SERVER_HOST = '127.0.0.1'
ML_SERVER_PORT = 5558

# Assets traded by ML models (must match binary_ml_server.py)
ML_PAIRS = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']

# IQ Option symbol mapping (IQ Option uses slightly different names)
IQ_SYMBOL_MAP = {
    'EURUSD': 'EURUSD',
    'GBPUSD': 'GBPUSD',
    'USDJPY': 'USDJPY',
    'AUDUSD': 'AUDUSD',
    'USDCAD': 'USDCAD',
}


class IQOptionBridge:
    """
    Bridge between IQ Option and Binary ML Server.

    Flow:
    1. Fetch H1 candles (300 bars) from IQ Option for each pair
    2. Send candles to ML Server (port 5558) for prediction
    3. If ML says CALL/PUT with confidence >= 58%, execute trade
    4. Monitor trade results and push stats to dashboard
    5. Flat staking (2% of balance per trade) - NO martingale
    """

    def __init__(self, config_path=None):
        self.config = self._load_config(config_path)
        self.api = None
        self.connected = False
        self.balance = 0.0
        self.balance_type = "PRACTICE"

        # Stats
        self.trades_today = 0
        self.wins_today = 0
        self.losses_today = 0
        self.daily_profit = 0.0
        self._last_trade_day = None

        # Trading state
        self.trading_enabled = False
        self.last_trade_time = None
        self.consecutive_losses = 0
        self.active_trades = {}

        # Flat staking (from config or 2% default)
        self.stake_pct = self.config.get('trading', {}).get('risk_per_trade_pct', 2.0) / 100
        self.min_amount = self.config.get('trading', {}).get('min_amount', 1.0)
        self.max_amount = self.config.get('trading', {}).get('max_amount', 50.0)

        # Trade limits
        risk_cfg = self.config.get('risk_management', {})
        self.max_trades_per_day = risk_cfg.get('max_trades_per_day', 30)
        self.max_consecutive_losses = risk_cfg.get('max_consecutive_losses', 5)
        self.max_daily_loss_pct = risk_cfg.get('max_daily_loss_pct', 15.0) / 100

        # Expiration (seconds) - 5 min default for binary options
        self.default_expiration = self.config.get('trading', {}).get('default_expiration', 300)

        # Prediction interval (seconds between scan cycles)
        self.prediction_interval = self.config.get('ml', {}).get('prediction_interval', 60)

        # Historique
        self.trade_history = deque(maxlen=200)
        self.predictions = deque(maxlen=100)

        # Thread lock
        self._trades_lock = threading.Lock()

        # Dashboard URL
        self.dashboard_url = self.config.get('dashboard', {}).get('url', 'http://localhost:5000')

        # ML Server connection
        self.ml_server_host = ML_SERVER_HOST
        self.ml_server_port = ML_SERVER_PORT

        logger.info("IQ Option Bridge initialise (ML-powered)")

    def _load_config(self, config_path=None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'config', 'iqoption_config.yaml'
            )
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        logger.warning(f"Config non trouvee: {config_path}")
        return {}

    # =========================================================================
    # IQ OPTION CONNECTION
    # =========================================================================
    def connect(self, email=None, password=None):
        """Connect to IQ Option."""
        if not IQ_AVAILABLE:
            logger.error("iqoptionapi non installe!")
            return False

        # Les identifiants viennent de l'environnement (setx), plus du YAML :
        # ce fichier est suivi par git, et le depot est public.
        email = email or _secret('DARWIN_IQOPTION_EMAIL')             or self.config.get('connection', {}).get('email')
        password = password or _secret('DARWIN_IQOPTION_PASSWORD')             or self.config.get('connection', {}).get('password')

        if not email or not password:
            logger.error("Identifiants manquants : setx DARWIN_IQOPTION_EMAIL et DARWIN_IQOPTION_PASSWORD")
            return False

        logger.info(f"Connexion a IQ Option ({email})...")

        try:
            self.api = IQ_Option(email, password)
            check, reason = self.api.connect()

            if check:
                self.connected = True
                self.balance_type = self.config.get('connection', {}).get('mode', 'PRACTICE')
                self.api.change_balance(self.balance_type)
                self.balance = self.api.get_balance()
                logger.info(f"Connecte! Balance: ${self.balance:.2f} ({self.balance_type})")
                return True
            else:
                logger.error(f"Echec connexion: {reason}")
                return False

        except Exception as e:
            logger.error(f"Erreur connexion: {e}")
            return False

    def disconnect(self):
        if self.api:
            try:
                self.api.api.close()
            except Exception:
                pass
            self.connected = False
            logger.info("Deconnecte de IQ Option")

    def get_balance(self):
        if self.connected and self.api:
            try:
                self.balance = self.api.get_balance()
            except Exception:
                pass
        return self.balance

    # =========================================================================
    # IQ OPTION CANDLE DATA
    # =========================================================================
    def get_candles(self, asset, timeframe=3600, count=300):
        """
        Fetch historical candles from IQ Option.

        Args:
            asset: Symbol (e.g., EURUSD)
            timeframe: Candle duration in seconds (3600 = H1)
            count: Number of candles to fetch
        Returns:
            dict with open/high/low/close/volume/time lists, or None
        """
        if not self.connected:
            return None

        try:
            candles = self.api.get_candles(asset, timeframe, count, time.time())
            if not candles:
                return None

            opens, highs, lows, closes, volumes, times = [], [], [], [], [], []
            for c in candles:
                opens.append(c.get('open', 0))
                highs.append(c.get('max', c.get('high', 0)))
                lows.append(c.get('min', c.get('low', 0)))
                closes.append(c.get('close', 0))
                volumes.append(c.get('volume', 0))
                # IQ Option uses 'from' or 'at' for timestamp
                ts = c.get('from', c.get('at', c.get('id', 0)))
                times.append(ts)

            if len(opens) < 250:
                logger.warning(f"{asset}: Only {len(opens)} candles (need 250+)")
                return None

            return {
                'open': opens,
                'high': highs,
                'low': lows,
                'close': closes,
                'volume': volumes,
                'time': times,
            }

        except Exception as e:
            logger.error(f"Erreur recuperation candles {asset}: {e}")
            return None

    # =========================================================================
    # ML SERVER COMMUNICATION
    # =========================================================================
    def get_ml_prediction(self, symbol, candle_data):
        """
        Send candle data to Binary ML Server and get prediction.

        Args:
            symbol: Pair name (e.g., EURUSD)
            candle_data: dict with open/high/low/close/volume/time lists
        Returns:
            prediction dict or None
        """
        request = {
            'action': 'predict',
            'symbol': symbol,
            'data': candle_data,
        }

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(30)
            s.connect((self.ml_server_host, self.ml_server_port))

            payload = json.dumps(request, separators=(',', ':'))
            s.sendall(payload.encode('utf-8'))
            s.shutdown(socket.SHUT_WR)

            # Receive response
            response_data = b''
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                response_data += chunk

            s.close()

            if response_data:
                response = json.loads(response_data.decode('utf-8').strip())
                return response

        except socket.timeout:
            logger.warning(f"ML Server timeout for {symbol}")
        except ConnectionRefusedError:
            logger.warning("ML Server not running (port 5558)")
        except Exception as e:
            logger.error(f"ML Server error for {symbol}: {e}")

        return None

    def ping_ml_server(self):
        """Check if ML Server is running."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(5)
            s.connect((self.ml_server_host, self.ml_server_port))
            s.sendall(json.dumps({'action': 'ping'}).encode('utf-8'))
            s.shutdown(socket.SHUT_WR)
            data = s.recv(4096)
            s.close()
            if data:
                resp = json.loads(data.decode('utf-8').strip())
                return resp.get('status') == 'OK'
        except Exception:
            pass
        return False

    # =========================================================================
    # TRADE EXECUTION
    # =========================================================================
    def calculate_trade_amount(self):
        """Calculate flat stake amount (2% of balance)."""
        balance = self.get_balance()
        amount = balance * self.stake_pct
        amount = max(amount, self.min_amount)
        amount = min(amount, self.max_amount)
        return round(amount, 2)

    def place_trade(self, asset, direction, amount, expiration):
        """
        Place a binary trade on IQ Option.

        Args:
            asset: IQ Option symbol
            direction: 'call' or 'put'
            amount: Trade amount in account currency
            expiration: Duration in seconds
        """
        if not self.connected or not self.trading_enabled:
            return None

        # Daily limit check
        if self.trades_today >= self.max_trades_per_day:
            logger.warning(f"Limite journaliere atteinte ({self.trades_today})")
            return None

        # Consecutive losses check
        if self.consecutive_losses >= self.max_consecutive_losses:
            logger.warning(f"Trop de pertes consecutives ({self.consecutive_losses}), pause")
            return None

        # Daily loss limit
        balance = self.get_balance()
        if balance > 0 and abs(self.daily_profit) / balance > self.max_daily_loss_pct and self.daily_profit < 0:
            logger.warning(f"Limite de perte journaliere atteinte ({self.daily_profit:.2f})")
            return None

        try:
            logger.info(f"TRADE: {direction.upper()} {asset} ${amount:.2f} exp:{expiration}s")

            check, trade_id = self.api.buy(amount, asset, direction, expiration)

            if check:
                self.trades_today += 1
                self.last_trade_time = datetime.now()

                trade_info = {
                    'id': trade_id,
                    'asset': asset,
                    'direction': direction.upper(),
                    'amount': amount,
                    'expiration': expiration,
                    'timestamp': datetime.now().isoformat(),
                    'status': 'OPEN',
                }

                with self._trades_lock:
                    self.active_trades[trade_id] = trade_info

                logger.info(f"Trade place! ID: {trade_id}")
                return trade_info
            else:
                logger.error(f"Echec placement trade: {trade_id}")
                return None

        except Exception as e:
            logger.error(f"Erreur placement trade: {e}")
            return None

    def check_trade_result(self, trade_id):
        """Check the result of a trade."""
        if not self.connected:
            return None

        try:
            result = self.api.check_win_v4(trade_id)

            if result is not None:
                with self._trades_lock:
                    trade_info = self.active_trades.get(trade_id, {})

                if result > 0:
                    self.wins_today += 1
                    self.daily_profit += result
                    self.consecutive_losses = 0
                    trade_info['result'] = 'WIN'
                    trade_info['profit'] = result
                    logger.info(f"WIN Trade {trade_id}: +${result:.2f}")
                else:
                    self.losses_today += 1
                    self.daily_profit += result
                    self.consecutive_losses += 1
                    trade_info['result'] = 'LOSS'
                    trade_info['profit'] = result
                    logger.info(f"LOSS Trade {trade_id}: ${result:.2f}")

                trade_info['status'] = 'CLOSED'
                self.trade_history.append(trade_info)

                with self._trades_lock:
                    self.active_trades.pop(trade_id, None)

                # Push trade result to dashboard
                self._push_trade_result(trade_info)

                return trade_info

        except Exception as e:
            logger.error(f"Erreur verification trade {trade_id}: {e}")

        return None

    # =========================================================================
    # DASHBOARD COMMUNICATION
    # =========================================================================
    def send_to_dashboard(self, data):
        """Send state update to dashboard."""
        try:
            url = f"{self.dashboard_url}/api/iqoption/update"
            requests.post(url, json=data, timeout=5)
        except Exception:
            pass

    def _push_trade_result(self, trade_info):
        """Push individual trade result notification to dashboard."""
        try:
            url = f"{self.dashboard_url}/api/iqoption/update"
            requests.post(url, json={
                'connected': self.connected,
                'balance': self.balance,
                'mode': self.balance_type,
                'daily_profit': self.daily_profit,
                'trades_today': self.trades_today,
                'wins_today': self.wins_today,
                'losses_today': self.losses_today,
                'trade_result': trade_info,
                'active_trades': list(self.active_trades.values()),
                'trade_history': list(self.trade_history)[-30:],
            }, timeout=5)
        except Exception:
            pass

    def get_state(self):
        """Return current bridge state for dashboard."""
        return {
            'connected': self.connected,
            'balance': self.balance,
            'balance_type': self.balance_type,
            'mode': self.balance_type,
            'trading_enabled': self.trading_enabled,
            'trades_today': self.trades_today,
            'wins_today': self.wins_today,
            'losses_today': self.losses_today,
            'win_rate': (self.wins_today / self.trades_today * 100) if self.trades_today > 0 else 0,
            'daily_profit': self.daily_profit,
            'consecutive_losses': self.consecutive_losses,
            'active_trades': list(self.active_trades.values()),
            'active_signals': list(self.predictions)[-10:],
            'trade_history': list(self.trade_history)[-30:],
            'predictions': list(self.predictions)[-10:],
            'last_update': datetime.now().isoformat(),
        }

    # =========================================================================
    # MAIN TRADING LOOP
    # =========================================================================
    def _reset_daily(self):
        """Reset daily counters if new day."""
        today = datetime.utcnow().date()
        if self._last_trade_day != today:
            if self._last_trade_day is not None:
                logger.info(
                    f"Nouveau jour - Reset stats "
                    f"(hier: {self.trades_today} trades, "
                    f"W:{self.wins_today}/L:{self.losses_today}, "
                    f"P&L: ${self.daily_profit:+.2f})"
                )
            self.trades_today = 0
            self.wins_today = 0
            self.losses_today = 0
            self.daily_profit = 0.0
            self.consecutive_losses = 0
            self._last_trade_day = today

    def run(self):
        """Main trading loop using ML predictions."""
        logger.info("=" * 60)
        logger.info("IQ OPTION BRIDGE - ML POWERED")
        logger.info("=" * 60)
        logger.info(f"Mode: {self.balance_type}")
        logger.info(f"Pairs: {ML_PAIRS}")
        logger.info(f"ML Server: {self.ml_server_host}:{self.ml_server_port}")
        logger.info(f"Stake: {self.stake_pct*100:.1f}% of balance (flat)")
        logger.info(f"Expiration: {self.default_expiration}s")
        logger.info(f"Scan interval: {self.prediction_interval}s")
        logger.info(f"Max trades/day: {self.max_trades_per_day}")
        logger.info("=" * 60)

        # Check ML Server
        if not self.ping_ml_server():
            logger.warning("ML Server (port 5558) not responding! Predictions will fail.")
            logger.warning("Start it with: python smart_ai/markets/binary/binary_ml_server.py")

        reconnect_delay = 10
        max_reconnect_delay = 300
        consecutive_errors = 0

        while True:
            try:
                # Reconnect if needed
                if not self.connected:
                    logger.warning("Non connecte, tentative de reconnexion...")
                    if not self.connect():
                        logger.warning(f"Reconnexion echouee, attente {reconnect_delay}s...")
                        time.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
                        continue
                    reconnect_delay = 10

                # Reset daily counters
                self._reset_daily()

                # Update balance
                self.get_balance()

                # Scan all ML pairs for predictions
                self.predictions.clear()
                best_prediction = None
                best_confidence = 0

                for symbol in ML_PAIRS:
                    iq_symbol = IQ_SYMBOL_MAP.get(symbol, symbol)

                    # Fetch H1 candles from IQ Option (300 bars for ML)
                    candle_data = self.get_candles(iq_symbol, timeframe=3600, count=300)
                    if candle_data is None:
                        logger.debug(f"{symbol}: No candle data")
                        continue

                    # Get ML prediction from Binary ML Server
                    prediction = self.get_ml_prediction(symbol, candle_data)
                    if prediction is None:
                        logger.debug(f"{symbol}: ML Server no response")
                        continue

                    # Store prediction
                    pred_summary = {
                        'symbol': symbol,
                        'signal': prediction.get('direction', 'SKIP'),
                        'confidence': prediction.get('confidence', 0),
                        'edge': prediction.get('edge_over_breakeven', 0),
                        'no_trade': prediction.get('no_trade', True),
                        'timestamp': datetime.now().isoformat(),
                    }
                    self.predictions.append(pred_summary)

                    # Check if this is a valid trade signal
                    direction = prediction.get('direction', 'SKIP')
                    confidence = prediction.get('confidence', 0)
                    no_trade = prediction.get('no_trade', True)

                    if not no_trade and direction in ('CALL', 'PUT') and confidence > best_confidence:
                        best_prediction = prediction
                        best_confidence = confidence

                    logger.info(
                        f"{symbol}: {direction} conf={confidence:.1f}% "
                        f"edge={prediction.get('edge_over_breakeven', 0):.2f}% "
                        f"{'TRADE' if not no_trade and direction in ('CALL', 'PUT') else 'SKIP'}"
                    )

                # Execute best trade if found
                if self.trading_enabled and best_prediction and not best_prediction.get('no_trade', True):
                    direction = best_prediction['direction'].lower()
                    symbol = best_prediction.get('symbol', 'EURUSD')
                    iq_symbol = IQ_SYMBOL_MAP.get(symbol, symbol)
                    amount = self.calculate_trade_amount()

                    trade = self.place_trade(iq_symbol, direction, amount, self.default_expiration)
                    if trade:
                        trade['ml_confidence'] = best_prediction.get('confidence', 0)
                        trade['ml_edge'] = best_prediction.get('edge_over_breakeven', 0)

                # Check results of active trades
                with self._trades_lock:
                    trade_ids = list(self.active_trades.keys())
                for trade_id in trade_ids:
                    self.check_trade_result(trade_id)

                # Push state to dashboard
                self.send_to_dashboard(self.get_state())

                # Reset error counter
                consecutive_errors = 0

                # Wait before next scan
                time.sleep(self.prediction_interval)

            except KeyboardInterrupt:
                logger.info("Arret demande...")
                break
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Erreur boucle principale ({consecutive_errors}): {e}")
                if consecutive_errors >= 20:
                    logger.critical("Trop d'erreurs consecutives, arret.")
                    break
                time.sleep(min(5 * (2 ** min(consecutive_errors, 6)), 300))

        self.disconnect()


def main():
    print("=" * 60)
    print("  IQ OPTION BRIDGE - ML POWERED BINARY TRADING")
    print("=" * 60)
    print()
    print("  This bridge uses the Binary ML Server (port 5558)")
    print("  with walk-forward stacking ensemble models.")
    print("  Backtested WR: 71-74% (breakeven: 55.6%)")
    print()

    bridge = IQOptionBridge()

    # Check ML Server first
    if bridge.ping_ml_server():
        print("  ML Server: CONNECTED (port 5558)")
    else:
        print("  ML Server: NOT RUNNING")
        print("  Start it: python smart_ai/markets/binary/binary_ml_server.py")
        print()

    # Connect to IQ Option
    if not bridge.connect():
        print("\n  Echec de connexion a IQ Option!")
        print("  Verifiez vos identifiants dans config/iqoption_config.yaml")
        return

    print(f"\n  Connecte! Balance: ${bridge.balance:.2f}")
    print(f"  Mode: {bridge.balance_type}")
    print()

    # Enable trading
    bridge.trading_enabled = True

    # Start trading loop
    bridge.run()


if __name__ == '__main__':
    main()
