"""
ProTrendEA - Dashboard de Contrôle en Temps Réel
Interface web pour surveiller et commander le robot de trading
"""

import os
import sys
import json
import threading
import time
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import logging

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import Risk Manager
try:
    from smart_ai.risk_manager import get_risk_manager
    risk_manager = get_risk_manager()
    RISK_MANAGER_AVAILABLE = True
except ImportError:
    risk_manager = None
    RISK_MANAGER_AVAILABLE = False

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY', os.urandom(24).hex())
socketio = SocketIO(app, cors_allowed_origins=[
    "http://localhost:*",
    "http://127.0.0.1:*",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
])

logging.basicConfig(level=logging.INFO)

@app.after_request
def add_no_cache(response):
    """Disable browser cache so dashboard always shows latest version."""
    if 'text/html' in response.content_type:
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response
logger = logging.getLogger(__name__)

# ============================================================================
# ÉTAT TRADING BINAIRE (IQ OPTION)
# ============================================================================
class BinaryTradingState:
    """Etat du trading binaire via IQ Option"""

    def __init__(self):
        # Trading enabled/disabled
        self.binary_enabled = False
        self.mode = "PRACTICE"  # PRACTICE ou REAL

        # Balance
        self.balance = 0.0
        self.practice_balance = 10000.0
        self.real_balance = 0.0

        # Statistiques journalieres
        self.daily_profit = 0.0
        self.trades_today = 0
        self.wins_today = 0
        self.losses_today = 0

        # Signaux actifs
        self.active_signals = []  # Signaux generes par l'IA

        # Trades actifs (options en cours)
        self.active_trades = []

        # Historique des trades
        self.trade_history = []

        # Asset actuel et prix
        self.current_asset = "EURUSD"
        self.assets = {}  # {'EURUSD': {'price': 1.0850, 'payout': 85, 'open': True}, ...}

        # Payout moyen
        self.avg_payout = 85.0

        # Expiration par defaut
        self.default_expiration = 300  # 5 minutes

        # Parametres de trading
        self.trade_amount = 1.0
        self.min_confidence = 0.70

        # Status de connexion
        self.connected = False
        self.connection_status = "Deconnecte"
        self.last_update = None

        # Commandes utilisateur
        self.user_commands = []

    def to_dict(self):
        return {
            'binary_enabled': self.binary_enabled,
            'trading_enabled': self.binary_enabled,
            'mode': self.mode,
            'balance': self.balance,
            'practice_balance': self.practice_balance,
            'real_balance': self.real_balance,
            'daily_profit': self.daily_profit,
            'trades_today': self.trades_today,
            'wins_today': self.wins_today,
            'losses_today': self.losses_today,
            'win_rate': (self.wins_today / self.trades_today * 100) if self.trades_today > 0 else 0,
            'active_signals': self.active_signals[-10:],
            'active_trades': self.active_trades,
            'trade_history': self.trade_history[-30:],
            'current_asset': self.current_asset,
            'assets': self.assets,
            'avg_payout': self.avg_payout,
            'default_expiration': self.default_expiration,
            'trade_amount': self.trade_amount,
            'min_confidence': self.min_confidence,
            'connected': self.connected,
            'connection_status': self.connection_status,
            'last_update': self.last_update.isoformat() if self.last_update else None,
        }


# ============================================================================
# ÉTAT CRYPTO (BINANCE)
# ============================================================================
class CryptoTradingState:
    """Etat du trading crypto via Binance"""

    def __init__(self):
        # Trading enabled/disabled
        self.crypto_enabled = False
        self.paper_trading = True

        # Balances par asset
        self.balances = {}  # {'BTC': {'total': 0.1, 'free': 0.1, 'value_usdt': 5000}, ...}

        # Prix actuels
        self.prices = {}  # {'BTCUSDT': {'price': 50000, 'name': 'Bitcoin', 'shortname': 'BTC'}, ...}

        # Valeur totale du portefeuille
        self.total_value_usdt = 0.0

        # Predictions ML crypto
        self.predictions = []

        # Ordres ouverts
        self.open_orders = []

        # Historique des trades crypto
        self.trade_history = []

        # Statistiques journalieres
        self.daily_profit_usdt = 0.0
        self.trades_today = 0
        self.wins_today = 0
        self.losses_today = 0

        # Status serveur ML
        self.ml_server_status = "Deconnecte"
        self.last_update = None

        # Commandes utilisateur
        self.user_commands = []

    def to_dict(self):
        return {
            'crypto_enabled': self.crypto_enabled,
            'paper_trading': self.paper_trading,
            'balances': self.balances,
            'prices': self.prices,
            'total_value_usdt': self.total_value_usdt,
            'predictions': self.predictions[-10:],
            'open_orders': self.open_orders,
            'trade_history': self.trade_history[-20:],
            'daily_profit_usdt': self.daily_profit_usdt,
            'trades_today': self.trades_today,
            'wins_today': self.wins_today,
            'losses_today': self.losses_today,
            'win_rate_today': (self.wins_today / self.trades_today * 100) if self.trades_today > 0 else 0,
            'ml_server_status': self.ml_server_status,
            'last_update': self.last_update.isoformat() if self.last_update else None,
        }


# ============================================================================
# ÉTAT GLOBAL DU SYSTÈME
# ============================================================================
class TradingState:
    def __init__(self):
        # Objectifs utilisateur
        self.daily_profit_target = 0.0  # En dollars
        self.daily_profit_target_pct = 2.0  # En pourcentage
        self.weekly_profit_target = 0.0
        self.max_daily_loss = 0.0

        # État actuel
        self.current_balance = 0.0  # Mis a jour par MT5
        self.starting_balance = 0.0
        self.daily_profit = 0.0
        self.weekly_profit = 0.0
        self.total_profit = 0.0

        # Statistiques
        self.trades_today = 0
        self.trades_this_week = 0
        self.wins_today = 0
        self.losses_today = 0
        self.consecutive_losses = 0

        # Positions ouvertes
        self.open_positions = []

        # Historique des trades
        self.trade_history = []

        # Prédictions ML
        self.ml_predictions = []
        self.ml_server_status = "Déconnecté"
        self.last_ml_update = None

        # Commandes utilisateur
        self.user_commands = []
        self.trading_enabled = True
        self.pause_until = None

        # Alertes
        self.alerts = []

        # Logs
        self.logs = []

    def to_dict(self):
        return {
            'daily_profit_target': self.daily_profit_target,
            'daily_profit_target_pct': self.daily_profit_target_pct,
            'weekly_profit_target': self.weekly_profit_target,
            'max_daily_loss': self.max_daily_loss,
            'current_balance': self.current_balance,
            'starting_balance': self.starting_balance,
            'daily_profit': self.daily_profit,
            'daily_profit_pct': (self.daily_profit / self.starting_balance * 100) if self.starting_balance > 0 else 0,
            'weekly_profit': self.weekly_profit,
            'total_profit': self.total_profit,
            'trades_today': self.trades_today,
            'trades_this_week': self.trades_this_week,
            'wins_today': self.wins_today,
            'losses_today': self.losses_today,
            'win_rate_today': (self.wins_today / self.trades_today * 100) if self.trades_today > 0 else 0,
            'consecutive_losses': self.consecutive_losses,
            'open_positions': self.open_positions,
            'trade_history': self.trade_history[-20:],  # 20 derniers trades
            'ml_predictions': self.ml_predictions[-10:],  # 10 dernières prédictions
            'ml_server_status': self.ml_server_status,
            'last_ml_update': self.last_ml_update.isoformat() if self.last_ml_update else None,
            'trading_enabled': self.trading_enabled,
            'pause_until': self.pause_until.isoformat() if self.pause_until else None,
            'alerts': self.alerts[-10:],  # 10 dernières alertes
            'logs': self.logs[-50:],  # 50 derniers logs
            'timestamp': datetime.now().isoformat()
        }

    def add_log(self, message, level="INFO"):
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'level': level,
            'message': message
        }
        self.logs.append(log_entry)
        # Garde seulement les 500 derniers logs
        if len(self.logs) > 500:
            self.logs = self.logs[-500:]
        return log_entry

    def add_alert(self, message, alert_type="info"):
        alert = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'message': message,
            'read': False
        }
        self.alerts.append(alert)
        return alert

# Instances globales
trading_state = TradingState()
crypto_state = CryptoTradingState()
binary_state = BinaryTradingState()

# ============================================================================
# ROUTES WEB
# ============================================================================
@app.route('/')
def index():
    ml_servers = _check_ml_servers()
    return render_template('dashboard.html', ml_servers=ml_servers)


@app.route('/unified')
def unified():
    ml_servers = _check_ml_servers()
    active_count = sum(1 for s in ml_servers.values() if s['status'] == 'Connecte')
    return render_template('dashboard_unified.html',
                           ml_servers=ml_servers,
                           active_count=active_count)


@app.route('/crypto')
def crypto():
    return render_template('dashboard_crypto.html')


@app.route('/binary')
def binary():
    return render_template('dashboard_binary.html')


@app.route('/gold')
def gold():
    return render_template('dashboard_gold.html')


@app.route('/indices')
def indices():
    return render_template('dashboard_indices.html')


# ============================================================================
# API FOR GOLD DASHBOARD
# ============================================================================
# Gold-specific state: last prediction + recent signals from CSV
_gold_last_prediction = {}
_gold_signals_cache = []
_gold_cache_time = 0

@app.route('/api/gold/state')
def gold_state():
    """Return gold-specific state for the Gold dashboard."""
    import csv as csv_mod
    global _gold_signals_cache, _gold_cache_time

    result = {
        'last_prediction': _gold_last_prediction,
        'signals': [],
    }

    # Read recent signals from gold_signals.csv (cache for 10s)
    now_ts = time.time()
    if now_ts - _gold_cache_time > 10:
        signal_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'paper_trading', 'gold_signals.csv'
        )
        if os.path.exists(signal_path):
            try:
                with open(signal_path, 'r') as f:
                    reader = csv_mod.DictReader(f)
                    rows = list(reader)
                _gold_signals_cache = rows[-50:] if len(rows) > 50 else rows
                _gold_cache_time = now_ts
            except Exception as e:
                logger.error(f"Error reading gold signals CSV: {e}")

    result['signals'] = _gold_signals_cache
    return jsonify(result)


@app.route('/api/gold/prediction', methods=['POST'])
def gold_prediction_update():
    """Receive prediction updates from Gold ML server."""
    global _gold_last_prediction
    data = request.json

    if data:
        _gold_last_prediction = data
        # Also broadcast to connected Gold dashboard clients
        socketio.emit('gold_prediction', data)

        # Also add to ml_predictions for the main state
        pred_entry = {
            'symbol': 'XAUUSD',
            'prediction': data.get('direction', 'HOLD'),
            'direction': data.get('direction', 'HOLD'),
            'confidence': data.get('confidence', 0),
            'quality_score': data.get('quality_score', 0),
            'regime': data.get('regime', ''),
            'no_trade': data.get('no_trade', False),
            'no_trade_reasons': data.get('no_trade_reasons', []),
            'price': data.get('price', 0),
            'timestamp': data.get('timestamp', datetime.now().isoformat()),
        }
        trading_state.ml_predictions.append(pred_entry)
        # Keep last 100 predictions
        if len(trading_state.ml_predictions) > 100:
            trading_state.ml_predictions = trading_state.ml_predictions[-100:]

    return jsonify({'success': True})


# ============================================================================
# API FOR FOREX DASHBOARD
# ============================================================================
_forex_last_prediction = {}
_forex_signals = []


@app.route('/api/forex/prediction', methods=['POST'])
def forex_prediction_update():
    """Receive prediction updates from Forex ML server."""
    global _forex_last_prediction
    data = request.json

    if data:
        _forex_last_prediction = data
        socketio.emit('forex_prediction', data)

        # Add to ml_predictions for the main state
        pred_entry = {
            'symbol': data.get('symbol', 'FOREX'),
            'prediction': data.get('direction', 'HOLD'),
            'direction': data.get('direction', 'HOLD'),
            'confidence': data.get('confidence', 0),
            'quality_score': data.get('quality_score', 0),
            'regime': data.get('regime', ''),
            'no_trade': data.get('no_trade', False),
            'no_trade_reasons': data.get('no_trade_reasons', []),
            'price': data.get('price', 0),
            'timestamp': data.get('timestamp', datetime.now().isoformat()),
        }
        trading_state.ml_predictions.append(pred_entry)
        if len(trading_state.ml_predictions) > 100:
            trading_state.ml_predictions = trading_state.ml_predictions[-100:]

        # Keep last 50 forex signals
        _forex_signals.append(pred_entry)
        if len(_forex_signals) > 50:
            _forex_signals[:] = _forex_signals[-50:]

    return jsonify({'success': True})


@app.route('/api/forex/state')
def forex_state():
    """Return forex-specific state."""
    return jsonify({
        'last_prediction': _forex_last_prediction,
        'signals': _forex_signals,
    })


# ============================================================================
# API FOR INDICES DASHBOARD (BACKTEST RESULTS)
# ============================================================================
_indices_backtest_cache = None
_indices_backtest_cache_time = 0
_indices_last_prediction = {}


@app.route('/api/indices/backtest')
def indices_backtest():
    """Return indices walk-forward backtest results."""
    import csv as csv_mod
    global _indices_backtest_cache, _indices_backtest_cache_time

    now_ts = time.time()
    if _indices_backtest_cache and (now_ts - _indices_backtest_cache_time < 30):
        return jsonify(_indices_backtest_cache)

    base_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'results', 'indices_walkforward'
    )

    result = {
        'summary': {},
        'trades': [],
        'folds': [],
        'equity_curve': [],
        'drawdown_curve': [],
    }

    # Read summary.json
    summary_path = os.path.join(base_dir, 'summary.json')
    if os.path.exists(summary_path):
        try:
            with open(summary_path, 'r') as f:
                result['summary'] = json.load(f)
        except Exception as e:
            logger.error(f"Error reading indices summary: {e}")

    # Read trades.json
    trades_path = os.path.join(base_dir, 'trades.json')
    if os.path.exists(trades_path):
        try:
            with open(trades_path, 'r') as f:
                result['trades'] = json.load(f)
        except Exception as e:
            logger.error(f"Error reading indices trades: {e}")

    # Read fold_summary.json
    folds_path = os.path.join(base_dir, 'fold_summary.json')
    if os.path.exists(folds_path):
        try:
            with open(folds_path, 'r') as f:
                folds = json.load(f)
                # Handle Infinity values for JSON serialization
                for fold in folds:
                    if isinstance(fold.get('profit_factor'), float) and fold['profit_factor'] == float('inf'):
                        fold['profit_factor'] = 999.99
                result['folds'] = folds
        except Exception as e:
            logger.error(f"Error reading indices folds: {e}")

    # Read and downsample equity_curve.csv (~33K rows -> ~500 points)
    equity_path = os.path.join(base_dir, 'equity_curve.csv')
    if os.path.exists(equity_path):
        try:
            with open(equity_path, 'r') as f:
                reader = csv_mod.DictReader(f)
                rows = list(reader)
            if rows:
                step = max(1, len(rows) // 500)
                sampled = rows[::step]
                # Always include the last point
                if sampled[-1] != rows[-1]:
                    sampled.append(rows[-1])
                result['equity_curve'] = [
                    {'time': r['time'], 'equity': float(r['equity'])}
                    for r in sampled
                ]
        except Exception as e:
            logger.error(f"Error reading indices equity curve: {e}")

    # Read and downsample drawdown_curve.csv
    dd_path = os.path.join(base_dir, 'drawdown_curve.csv')
    if os.path.exists(dd_path):
        try:
            with open(dd_path, 'r') as f:
                reader = csv_mod.DictReader(f)
                rows = list(reader)
            if rows:
                step = max(1, len(rows) // 500)
                sampled = rows[::step]
                if sampled[-1] != rows[-1]:
                    sampled.append(rows[-1])
                result['drawdown_curve'] = [
                    {'time': r['time'], 'equity': float(r['equity'])}
                    for r in sampled
                ]
        except Exception as e:
            logger.error(f"Error reading indices drawdown curve: {e}")

    _indices_backtest_cache = result
    _indices_backtest_cache_time = now_ts
    return jsonify(result)


@app.route('/api/indices/prediction', methods=['POST'])
def indices_prediction_update():
    """Receive prediction updates from Indices ML server."""
    global _indices_last_prediction
    data = request.json

    if data:
        _indices_last_prediction = data
        socketio.emit('indices_prediction', data)

    return jsonify({'success': True})


@app.route('/api/state')
def get_state():
    state = trading_state.to_dict()
    state['crypto'] = crypto_state.to_dict()
    state['binary'] = binary_state.to_dict()
    # Add real-time ML server status
    state['ml_servers'] = _check_ml_servers()
    return jsonify(state)


@app.route('/api/unified/state')
def unified_state():
    """Aggregated state for the unified command center dashboard."""
    ml_servers = _check_ml_servers()
    crypto = crypto_state.to_dict()
    binary = binary_state.to_dict()

    # Count active systems
    active_count = sum(1 for s in ml_servers.values() if s['status'] == 'Connecte')

    # Build per-system info
    systems = {}
    for key in ['forex', 'gold', 'indices', 'crypto']:
        connected = ml_servers.get(key, {}).get('status') == 'Connecte'
        systems[key] = {
            'active': connected,
            'port': ml_servers.get(key, {}).get('port', 0),
        }

    # Forex data from last prediction
    systems['forex']['last_prediction'] = _forex_last_prediction
    systems['forex']['signals_count'] = len(_forex_signals)

    # Gold data
    systems['gold']['last_prediction'] = _gold_last_prediction

    # Indices data
    systems['indices']['last_prediction'] = _indices_last_prediction

    # Crypto data (has real balances)
    systems['crypto']['balance'] = crypto.get('total_value_usdt', 0)
    systems['crypto']['daily_pnl'] = crypto.get('daily_profit_usdt', 0)
    systems['crypto']['trades_today'] = crypto.get('trades_today', 0)
    systems['crypto']['wins_today'] = crypto.get('wins_today', 0)
    systems['crypto']['losses_today'] = crypto.get('losses_today', 0)
    systems['crypto']['win_rate'] = crypto.get('win_rate_today', 0)
    systems['crypto']['predictions'] = crypto.get('predictions', [])
    systems['crypto']['trade_history'] = crypto.get('trade_history', [])
    systems['crypto']['paper_trading'] = crypto.get('paper_trading', True)

    # Binary data (use ML server status + binary state)
    binary_ml_connected = ml_servers.get('binary', {}).get('status') == 'Connecte'
    systems['binary'] = {
        'active': binary_ml_connected or binary.get('connected', False),
        'port': ml_servers.get('binary', {}).get('port', 5558),
        'balance': binary.get('balance', 0),
        'daily_pnl': binary.get('daily_profit', 0),
        'trades_today': binary.get('trades_today', 0),
        'wins_today': binary.get('wins_today', 0),
        'losses_today': binary.get('losses_today', 0),
        'win_rate': binary.get('win_rate_today', 0),
        'mode': binary.get('mode', 'PRACTICE'),
        'predictions': _binary_predictions[-10:] if _binary_predictions else [],
    }

    # MT5 forex state (from EA updates)
    mt5 = trading_state.to_dict()

    # Recent predictions (all systems)
    recent_predictions = mt5.get('ml_predictions', [])[-20:]

    # Summary
    total_capital = crypto.get('total_value_usdt', 0) + binary.get('balance', 0)
    daily_pnl = crypto.get('daily_profit_usdt', 0) + binary.get('daily_profit', 0) + mt5.get('daily_profit', 0)
    total_trades = crypto.get('trades_today', 0) + binary.get('trades_today', 0) + mt5.get('trades_today', 0)
    total_wins = crypto.get('wins_today', 0) + binary.get('wins_today', 0) + mt5.get('wins_today', 0)
    total_losses = crypto.get('losses_today', 0) + binary.get('losses_today', 0) + mt5.get('losses_today', 0)
    win_rate = (total_wins / total_trades * 100) if total_trades > 0 else 0

    return jsonify({
        'systems': systems,
        'summary': {
            'total_capital': total_capital,
            'daily_pnl': daily_pnl,
            'total_trades': total_trades,
            'total_wins': total_wins,
            'total_losses': total_losses,
            'win_rate': win_rate,
            'active_systems': active_count,
        },
        'recent_predictions': recent_predictions,
        'mt5': {
            'balance': mt5.get('current_balance', 0),
            'daily_profit': mt5.get('daily_profit', 0),
            'trades_today': mt5.get('trades_today', 0),
            'trading_enabled': mt5.get('trading_enabled', False),
        },
        'timestamp': datetime.now().isoformat(),
    })


def _check_ml_servers():
    """Check which ML servers are actually running by testing TCP connections."""
    import socket as sock_mod
    servers = {
        'forex': {'port': 5555, 'name': 'Forex ML'},
        'gold': {'port': 5557, 'name': 'Gold ML'},
        'binary': {'port': 5558, 'name': 'Binary ML'},
        'indices': {'port': 5559, 'name': 'Indices ML'},
        'crypto': {'port': 5560, 'name': 'Crypto ML'},
    }
    result = {}
    for key, info in servers.items():
        try:
            s = sock_mod.socket(sock_mod.AF_INET, sock_mod.SOCK_STREAM)
            s.settimeout(1)
            s.connect(('127.0.0.1', info['port']))
            s.close()
            result[key] = {'status': 'Connecte', 'port': info['port'], 'name': info['name']}
        except Exception:
            result[key] = {'status': 'Deconnecte', 'port': info['port'], 'name': info['name']}
    return result


@app.route('/api/servers/status')
def servers_status():
    """Return real-time status of all ML servers."""
    return jsonify(_check_ml_servers())


# Store latest binary predictions
_binary_predictions = []

@app.route('/api/binary/prediction', methods=['POST'])
def binary_prediction():
    """Receive binary options predictions from binary_ml_server."""
    data = request.json
    if not data:
        return jsonify({'status': 'error', 'message': 'No data'}), 400

    # Store prediction
    _binary_predictions.append(data)
    if len(_binary_predictions) > 100:
        _binary_predictions.pop(0)

    # Update binary state
    direction = data.get('direction', 'SKIP')
    if direction in ('CALL', 'PUT') and not data.get('no_trade', True):
        binary_state.trades_today += 1
        binary_state.connected = True

    # Broadcast to unified dashboard
    socketio.emit('binary_prediction', data)

    return jsonify({'status': 'ok'})


@app.route('/api/binary/predictions')
def binary_predictions_list():
    """Get recent binary predictions."""
    return jsonify(_binary_predictions[-50:])


@app.route('/api/command', methods=['POST'])
def send_command():
    data = request.json
    command = data.get('command', '')
    params = data.get('params', {})

    result = process_command(command, params)

    # Broadcast la mise à jour
    socketio.emit('state_update', trading_state.to_dict())

    return jsonify(result)

# ============================================================================
# TRAITEMENT DES COMMANDES
# ============================================================================
def process_command(command, params):
    """Traite les commandes de l'utilisateur"""
    global trading_state

    log_msg = f"Commande reçue: {command} - Params: {params}"
    trading_state.add_log(log_msg)
    logger.info(log_msg)

    result = {'success': False, 'message': 'Commande inconnue'}

    # === OBJECTIFS DE PROFIT ===
    if command == 'set_daily_target_dollars':
        amount = float(params.get('amount', 0))
        trading_state.daily_profit_target = amount
        # Calcule aussi en pourcentage
        if trading_state.starting_balance > 0:
            trading_state.daily_profit_target_pct = (amount / trading_state.starting_balance) * 100
        result = {
            'success': True,
            'message': f"Objectif journalier défini: ${amount:.2f} ({trading_state.daily_profit_target_pct:.2f}%)"
        }
        trading_state.add_alert(f"Nouvel objectif: ${amount:.2f} aujourd'hui", "success")

    elif command == 'set_daily_target_percent':
        pct = float(params.get('percent', 0))
        trading_state.daily_profit_target_pct = pct
        trading_state.daily_profit_target = trading_state.starting_balance * pct / 100
        result = {
            'success': True,
            'message': f"Objectif journalier défini: {pct:.2f}% (${trading_state.daily_profit_target:.2f})"
        }
        trading_state.add_alert(f"Nouvel objectif: {pct:.2f}% aujourd'hui", "success")

    elif command == 'set_max_daily_loss':
        amount = float(params.get('amount', 0))
        trading_state.max_daily_loss = amount
        result = {
            'success': True,
            'message': f"Perte max journalière définie: ${amount:.2f}"
        }
        trading_state.add_alert(f"Perte max définie: ${amount:.2f}", "warning")

    # === CONTRÔLE DU TRADING ===
    elif command == 'enable_trading':
        trading_state.trading_enabled = True
        trading_state.pause_until = None
        result = {'success': True, 'message': "Trading activé"}
        trading_state.add_alert("Trading activé", "success")

    elif command == 'disable_trading':
        trading_state.trading_enabled = False
        result = {'success': True, 'message': "Trading désactivé"}
        trading_state.add_alert("Trading désactivé", "warning")

    elif command == 'pause_trading':
        minutes = int(params.get('minutes', 60))
        trading_state.pause_until = datetime.now() + timedelta(minutes=minutes)
        trading_state.trading_enabled = False
        result = {
            'success': True,
            'message': f"Trading en pause pour {minutes} minutes"
        }
        trading_state.add_alert(f"Pause de {minutes} minutes", "info")

    # === MISE À JOUR DE LA BALANCE ===
    elif command == 'update_balance':
        balance = float(params.get('balance', 0))
        trading_state.current_balance = balance
        trading_state.daily_profit = balance - trading_state.starting_balance
        result = {'success': True, 'message': f"Balance mise à jour: ${balance:.2f}"}

    elif command == 'reset_daily':
        trading_state.starting_balance = trading_state.current_balance
        trading_state.daily_profit = 0
        trading_state.trades_today = 0
        trading_state.wins_today = 0
        trading_state.losses_today = 0
        trading_state.consecutive_losses = 0
        result = {'success': True, 'message': "Compteurs journaliers réinitialisés"}
        trading_state.add_alert("Nouveau jour de trading", "info")

    # === FERMETURE DE POSITIONS ===
    elif command == 'close_all_positions':
        # Envoie la commande au robot MT5
        trading_state.user_commands.append({
            'type': 'CLOSE_ALL',
            'timestamp': datetime.now().isoformat()
        })
        result = {'success': True, 'message': "Commande de fermeture envoyée"}
        trading_state.add_alert("Fermeture de toutes les positions demandée", "warning")

    elif command == 'close_position':
        ticket = params.get('ticket')
        trading_state.user_commands.append({
            'type': 'CLOSE_POSITION',
            'ticket': ticket,
            'timestamp': datetime.now().isoformat()
        })
        result = {'success': True, 'message': f"Fermeture position #{ticket} demandée"}

    # === COMMANDES CRYPTO ===
    elif command == 'enable_crypto':
        crypto_state.crypto_enabled = True
        result = {'success': True, 'message': "Trading crypto active"}
        trading_state.add_alert("Trading crypto active", "success")

    elif command == 'disable_crypto':
        crypto_state.crypto_enabled = False
        result = {'success': True, 'message': "Trading crypto desactive"}
        trading_state.add_alert("Trading crypto desactive", "warning")

    elif command == 'toggle_paper_trading':
        crypto_state.paper_trading = not crypto_state.paper_trading
        mode = "Paper Trading" if crypto_state.paper_trading else "Live Trading"
        result = {'success': True, 'message': f"Mode crypto: {mode}"}
        trading_state.add_alert(f"Mode crypto: {mode}", "info")

    # === COMMANDES BINARY (IQ OPTION) ===
    elif command == 'enable_binary':
        binary_state.binary_enabled = True
        result = {'success': True, 'message': "Trading binaire active"}
        trading_state.add_alert("Trading binaire active", "success")

    elif command == 'disable_binary':
        binary_state.binary_enabled = False
        result = {'success': True, 'message': "Trading binaire desactive"}
        trading_state.add_alert("Trading binaire desactive", "warning")

    elif command == 'set_binary_mode':
        mode = params.get('mode', 'PRACTICE')
        binary_state.mode = mode
        result = {'success': True, 'message': f"Mode binaire: {mode}"}
        trading_state.add_alert(f"Mode binaire: {mode}", "info")

    elif command == 'set_binary_amount':
        amount = float(params.get('amount', 1.0))
        binary_state.trade_amount = amount
        result = {'success': True, 'message': f"Montant binaire: ${amount:.2f}"}

    elif command == 'set_binary_expiration':
        expiration = int(params.get('expiration', 300))
        binary_state.default_expiration = expiration
        result = {'success': True, 'message': f"Expiration: {expiration}s"}

    elif command == 'set_binary_confidence':
        confidence = float(params.get('confidence', 0.70))
        binary_state.min_confidence = confidence
        result = {'success': True, 'message': f"Confiance min: {confidence*100:.0f}%"}

    elif command == 'set_binary_asset':
        asset = params.get('asset', 'EURUSD')
        binary_state.current_asset = asset
        result = {'success': True, 'message': f"Asset: {asset}"}

    elif command == 'binary_manual_trade':
        # Trade manuel envoye au bridge IQ Option
        direction = params.get('direction', 'CALL')
        amount = float(params.get('amount', binary_state.trade_amount))
        expiration = int(params.get('expiration', binary_state.default_expiration))
        asset = params.get('asset', binary_state.current_asset)
        binary_state.user_commands.append({
            'type': 'MANUAL_TRADE',
            'direction': direction,
            'amount': amount,
            'expiration': expiration,
            'asset': asset,
            'timestamp': datetime.now().isoformat()
        })
        result = {'success': True, 'message': f"Trade {direction} {asset} envoye"}
        trading_state.add_alert(f"Trade manuel: {direction} {asset}", "info")

    return result

# ============================================================================
# NOTIFICATION SYSTEM
# ============================================================================
def emit_notification(notif_type, title, message, data=None):
    """Emet une notification vers tous les clients connectes

    Args:
        notif_type: 'signal', 'trade', 'risk', 'info'
        title: Titre de la notification
        message: Message detaille
        data: Donnees additionnelles (optionnel)
    """
    notification = {
        'type': notif_type,
        'title': title,
        'message': message,
        'data': data or {},
        'timestamp': datetime.now().isoformat()
    }
    socketio.emit('notification', notification)
    logger.info(f"Notification emise: [{notif_type}] {title}")

def emit_signal_notification(symbol, prediction, confidence, model=None):
    """Emet une notification de signal de trading"""
    direction = 'ACHAT' if prediction == 'BUY' else 'VENTE' if prediction == 'SELL' else 'HOLD'
    emit_notification(
        'signal',
        f'Signal {direction} - {symbol}',
        f'Confiance: {confidence*100:.1f}% | Modele: {model or "Ensemble"}',
        {'symbol': symbol, 'prediction': prediction, 'confidence': confidence, 'model': model}
    )

def emit_trade_notification(symbol, trade_type, volume, profit, ticket=None):
    """Emet une notification de trade execute"""
    profit_str = f'+${profit:.2f}' if profit >= 0 else f'-${abs(profit):.2f}'
    emit_notification(
        'trade',
        f'Trade {trade_type} - {symbol}',
        f'Volume: {volume} | Profit: {profit_str}',
        {'symbol': symbol, 'type': trade_type, 'volume': volume, 'profit': profit, 'ticket': ticket}
    )

def emit_risk_notification(title, message, data=None):
    """Emet une notification d'alerte de risque"""
    emit_notification('risk', title, message, data)

# ============================================================================
# WEBSOCKET EVENTS
# ============================================================================
@socketio.on('connect')
def handle_connect():
    logger.info("Client connecté au dashboard")
    state = trading_state.to_dict()
    state['crypto'] = crypto_state.to_dict()
    state['binary'] = binary_state.to_dict()
    emit('state_update', state)

@socketio.on('disconnect')
def handle_disconnect():
    logger.info("Client déconnecté du dashboard")

@socketio.on('request_update')
def handle_request_update():
    state = trading_state.to_dict()
    state['crypto'] = crypto_state.to_dict()
    state['binary'] = binary_state.to_dict()
    emit('state_update', state)

@socketio.on('send_command')
def handle_command(data):
    command = data.get('command', '')
    params = data.get('params', {})
    result = process_command(command, params)
    emit('command_result', result)
    state = trading_state.to_dict()
    state['crypto'] = crypto_state.to_dict()
    state['binary'] = binary_state.to_dict()
    emit('state_update', state, broadcast=True)

# ============================================================================
# API POUR LE ROBOT MT5
# ============================================================================
@app.route('/api/mt5/update', methods=['POST'])
def mt5_update():
    """Recoit les mises a jour du robot MT5"""
    global trading_state
    data = request.json

    # Met a jour l'etat depuis le bridge MT5
    if 'balance' in data:
        trading_state.current_balance = data['balance']

    if 'daily_profit' in data:
        trading_state.daily_profit = data['daily_profit']

    if 'trades_today' in data:
        trading_state.trades_today = data['trades_today']

    if 'wins_today' in data:
        trading_state.wins_today = data['wins_today']

    if 'losses_today' in data:
        trading_state.losses_today = data['losses_today']

    if 'positions' in data:
        trading_state.open_positions = data['positions']

    if 'trade_history' in data:
        trading_state.trade_history = data['trade_history']

    if 'ml_server_status' in data:
        trading_state.ml_server_status = data['ml_server_status']
        trading_state.last_ml_update = datetime.now()

    if 'ml_predictions' in data:
        logger.info(f"Received {len(data['ml_predictions'])} ML predictions")
        trading_state.ml_predictions = data['ml_predictions']
        trading_state.last_ml_update = datetime.now()

    if 'trade_closed' in data:
        trade = data['trade_closed']
        trading_state.trade_history.append(trade)
        # Emet notification de trade
        emit_trade_notification(
            symbol=trade.get('symbol', 'N/A'),
            trade_type=trade.get('type', 'UNKNOWN'),
            volume=trade.get('volume', 0),
            profit=trade.get('profit', 0),
            ticket=trade.get('ticket')
        )
        socketio.emit('trade_executed', trade)
        check_objectives()

    # Broadcast aux clients web
    socketio.emit('state_update', trading_state.to_dict())

    # Retourne les commandes en attente
    commands = trading_state.user_commands.copy()
    trading_state.user_commands.clear()

    return jsonify({
        'success': True,
        'commands': commands,
        'trading_enabled': trading_state.trading_enabled
    })

@app.route('/api/ml/update', methods=['POST'])
def ml_update():
    """Reçoit les mises à jour du serveur ML"""
    global trading_state
    data = request.json

    trading_state.ml_server_status = "Connecté"
    trading_state.last_ml_update = datetime.now()

    if 'prediction' in data:
        pred = data['prediction']
        pred['timestamp'] = datetime.now().isoformat()
        trading_state.ml_predictions.append(pred)

        # Emet une notification si confiance elevee (> 65%)
        confidence = pred.get('confidence', 0)
        if confidence > 0.65:
            emit_signal_notification(
                symbol=pred.get('symbol', 'N/A'),
                prediction=pred.get('prediction', 'HOLD'),
                confidence=confidence,
                model=pred.get('model', 'Ensemble')
            )
            # Emit aussi le signal_update pour le frontend
            socketio.emit('signal_update', pred)

    socketio.emit('ml_update', data)

    return jsonify({'success': True})


# ============================================================================
# API POUR BINANCE BRIDGE (CRYPTO)
# ============================================================================
@app.route('/api/binance/update', methods=['POST'])
def binance_update():
    """Recoit les mises a jour du bridge Binance"""
    global crypto_state
    data = request.json

    # Met a jour l'etat crypto
    if 'balances' in data:
        crypto_state.balances = data['balances']

    if 'prices' in data:
        crypto_state.prices = data['prices']

    if 'total_value_usdt' in data:
        crypto_state.total_value_usdt = data['total_value_usdt']

    if 'predictions' in data:
        crypto_state.predictions = data['predictions']
        logger.info(f"Received {len(data['predictions'])} crypto predictions")
        # Emet notifications pour les predictions crypto avec haute confiance
        for pred in data['predictions']:
            confidence = pred.get('confidence', 0)
            if confidence > 0.65:
                emit_signal_notification(
                    symbol=pred.get('symbol', 'CRYPTO'),
                    prediction=pred.get('prediction', 'HOLD'),
                    confidence=confidence,
                    model=pred.get('model', 'Crypto Ensemble')
                )
                socketio.emit('signal_update', pred)

    if 'trade_history' in data:
        crypto_state.trade_history = data['trade_history']
        # Emit trade notifications for new trades
        for trade in data['trade_history']:
            if trade.get('notified'):
                continue
            trade['notified'] = True
            socketio.emit('trade_executed', {
                'symbol': trade.get('symbol', ''),
                'type': trade.get('side', 'BUY'),
                'volume': trade.get('qty', 0),
                'profit': trade.get('pnl', 0),
                'price': trade.get('price', 0),
                'confidence': trade.get('confidence', 0),
            })

    if 'open_orders' in data:
        crypto_state.open_orders = data['open_orders']

    if 'ml_server_status' in data:
        crypto_state.ml_server_status = data['ml_server_status']

    if 'crypto_enabled' in data:
        crypto_state.crypto_enabled = data['crypto_enabled']

    if 'paper_trading' in data:
        crypto_state.paper_trading = data['paper_trading']

    crypto_state.last_update = datetime.now()

    # Prepare les donnees pour le websocket
    crypto_data = crypto_state.to_dict()

    # Broadcast aux clients web
    socketio.emit('crypto_update', crypto_data)

    # Broadcast aussi le state complet
    full_state = trading_state.to_dict()
    full_state['crypto'] = crypto_data
    socketio.emit('state_update', full_state)

    # Retourne les commandes crypto en attente
    commands = crypto_state.user_commands.copy()
    crypto_state.user_commands.clear()

    return jsonify({
        'success': True,
        'commands': commands,
        'crypto_enabled': crypto_state.crypto_enabled,
        'paper_trading': crypto_state.paper_trading
    })

# ============================================================================
# API POUR IQ OPTION BRIDGE (BINARY)
# ============================================================================
@app.route('/api/iqoption/update', methods=['POST'])
def iqoption_update():
    """Recoit les mises a jour du bridge IQ Option"""
    global binary_state
    data = request.json

    # Met a jour l'etat binaire
    if 'connected' in data:
        binary_state.connected = data['connected']
        binary_state.connection_status = "Connecte" if data['connected'] else "Deconnecte"

    # Bridge sends trading_enabled → map to binary_enabled
    if 'trading_enabled' in data:
        binary_state.binary_enabled = data['trading_enabled']

    if 'balance' in data:
        binary_state.balance = data['balance']

    if 'practice_balance' in data:
        binary_state.practice_balance = data['practice_balance']

    if 'real_balance' in data:
        binary_state.real_balance = data['real_balance']

    if 'mode' in data:
        binary_state.mode = data['mode']

    if 'daily_profit' in data:
        binary_state.daily_profit = data['daily_profit']

    if 'trades_today' in data:
        binary_state.trades_today = data['trades_today']

    if 'wins_today' in data:
        binary_state.wins_today = data['wins_today']

    if 'losses_today' in data:
        binary_state.losses_today = data['losses_today']

    if 'active_signals' in data:
        binary_state.active_signals = data['active_signals']
        # Emet notifications pour signaux haute confiance
        for signal in data['active_signals']:
            confidence = signal.get('confidence', 0)
            if confidence >= binary_state.min_confidence:
                direction = signal.get('signal', 'WAIT')
                if direction in ['CALL', 'PUT']:
                    emit_notification(
                        'signal',
                        f'Signal {direction} - {signal.get("asset", "N/A")}',
                        f'Confiance: {confidence*100:.1f}% | Score: {signal.get("score", 0)}/15',
                        signal
                    )
                    socketio.emit('binary_signal', signal)

    if 'active_trades' in data:
        binary_state.active_trades = data['active_trades']

    if 'trade_history' in data:
        binary_state.trade_history = data['trade_history']

    if 'trade_result' in data:
        # Un trade vient de se terminer
        trade = data['trade_result']
        is_win = trade.get('result', 'loss') == 'win'
        profit = trade.get('profit', 0)
        emit_notification(
            'trade',
            f'Trade {"Gagne" if is_win else "Perdu"} - {trade.get("asset", "N/A")}',
            f'{trade.get("direction", "N/A")} | Profit: ${profit:.2f}',
            trade
        )
        socketio.emit('binary_trade_result', trade)

    if 'assets' in data:
        binary_state.assets = data['assets']

    if 'current_asset' in data:
        binary_state.current_asset = data['current_asset']

    binary_state.last_update = datetime.now()

    # Prepare les donnees pour le websocket
    binary_data = binary_state.to_dict()

    # Broadcast aux clients web
    socketio.emit('binary_update', binary_data)

    # Broadcast aussi le state complet
    full_state = trading_state.to_dict()
    full_state['binary'] = binary_data
    socketio.emit('state_update', full_state)

    # Retourne les commandes binaires en attente
    commands = binary_state.user_commands.copy()
    binary_state.user_commands.clear()

    return jsonify({
        'success': True,
        'commands': commands,
        'binary_enabled': binary_state.binary_enabled,
        'mode': binary_state.mode,
        'trade_amount': binary_state.trade_amount,
        'default_expiration': binary_state.default_expiration,
        'min_confidence': binary_state.min_confidence
    })


# ============================================================================
# VÉRIFICATION DES OBJECTIFS
# ============================================================================
def check_objectives():
    """Vérifie si les objectifs sont atteints"""
    global trading_state

    # Objectif de profit atteint
    if trading_state.daily_profit_target > 0:
        if trading_state.daily_profit >= trading_state.daily_profit_target:
            msg = f"Profit: ${trading_state.daily_profit:.2f} - Objectif atteint!"
            trading_state.add_alert(msg, "success")
            emit_notification(
                'info',
                'Objectif Atteint!',
                msg,
                {'profit': trading_state.daily_profit, 'target': trading_state.daily_profit_target}
            )
            # Optionnel: arrêter le trading
            # trading_state.trading_enabled = False

    # Perte max atteinte
    if trading_state.max_daily_loss > 0:
        if trading_state.daily_profit <= -trading_state.max_daily_loss:
            msg = f"Perte: ${abs(trading_state.daily_profit):.2f} - Limite atteinte!"
            trading_state.add_alert(msg, "danger")
            emit_risk_notification(
                'Perte Max Atteinte',
                msg,
                {'loss': abs(trading_state.daily_profit), 'max_loss': trading_state.max_daily_loss}
            )
            trading_state.trading_enabled = False

    # Pertes consécutives
    if trading_state.consecutive_losses >= 3:
        msg = f"{trading_state.consecutive_losses} pertes consecutives - Pause recommandee"
        trading_state.add_alert(msg, "warning")
        emit_risk_notification(
            'Pertes Consecutives',
            msg,
            {'consecutive_losses': trading_state.consecutive_losses}
        )

# ============================================================================
# API POUR RISK MANAGER
# ============================================================================
@app.route('/api/risk/summary')
def risk_summary():
    """Get global risk summary"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    return jsonify(risk_manager.get_risk_summary())

@app.route('/api/risk/can_trade/<system>')
def risk_can_trade(system):
    """Check if a system can trade"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    trade_size = request.args.get('size', 0, type=float)
    allowed, reason = risk_manager.can_trade(system, trade_size)

    return jsonify({
        'system': system,
        'allowed': allowed,
        'reason': reason
    })

@app.route('/api/risk/emergency_stop', methods=['POST'])
def risk_emergency_stop():
    """Trigger emergency stop"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    risk_manager.emergency_stop_all()
    socketio.emit('risk_event', {'type': 'emergency_stop', 'timestamp': datetime.now().isoformat()})

    return jsonify({'success': True, 'message': 'Emergency stop activated'})

@app.route('/api/risk/resume', methods=['POST'])
def risk_resume():
    """Resume trading after emergency stop"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    risk_manager.resume_trading()
    socketio.emit('risk_event', {'type': 'trading_resumed', 'timestamp': datetime.now().isoformat()})

    return jsonify({'success': True, 'message': 'Trading resumed'})

@app.route('/api/risk/pause', methods=['POST'])
def risk_pause():
    """Pause trading temporarily"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    minutes = request.json.get('minutes', 30) if request.json else 30
    risk_manager.pause_trading(minutes)
    socketio.emit('risk_event', {'type': 'trading_paused', 'minutes': minutes, 'timestamp': datetime.now().isoformat()})

    return jsonify({'success': True, 'message': f'Trading paused for {minutes} minutes'})

@app.route('/api/risk/update_system', methods=['POST'])
def risk_update_system():
    """Update system state for risk tracking"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    data = request.json
    system = data.get('system')
    if not system:
        return jsonify({'error': 'System name required'}), 400

    risk_manager.update_system_state(system, data)

    return jsonify({'success': True})

@app.route('/api/risk/set_limits', methods=['POST'])
def risk_set_limits():
    """Update risk limits"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    data = request.json
    limits = risk_manager.limits

    if 'max_total_exposure_pct' in data:
        limits.max_total_exposure_pct = data['max_total_exposure_pct']
    if 'max_system_exposure_pct' in data:
        limits.max_system_exposure_pct = data['max_system_exposure_pct']
    if 'max_daily_loss_pct' in data:
        limits.max_daily_loss_pct = data['max_daily_loss_pct']
    if 'max_drawdown_pct' in data:
        limits.max_drawdown_pct = data['max_drawdown_pct']
    if 'max_consecutive_losses' in data:
        limits.max_consecutive_losses = data['max_consecutive_losses']
    if 'max_trades_per_day' in data:
        limits.max_trades_per_day = data['max_trades_per_day']

    return jsonify({'success': True, 'limits': {
        'max_total_exposure_pct': limits.max_total_exposure_pct,
        'max_system_exposure_pct': limits.max_system_exposure_pct,
        'max_daily_loss_pct': limits.max_daily_loss_pct,
        'max_drawdown_pct': limits.max_drawdown_pct
    }})

@app.route('/api/risk/activate_system', methods=['POST'])
def risk_activate_system():
    """Activate or deactivate a trading system"""
    if not RISK_MANAGER_AVAILABLE:
        return jsonify({'error': 'Risk Manager not available'}), 503

    data = request.json
    system = data.get('system')
    active = data.get('active', True)

    if system in risk_manager.systems:
        risk_manager.systems[system].active = active
        socketio.emit('risk_event', {
            'type': 'system_status_changed',
            'system': system,
            'active': active,
            'timestamp': datetime.now().isoformat()
        })
        return jsonify({'success': True, 'system': system, 'active': active})

    return jsonify({'error': 'Unknown system'}), 400


# ============================================================================
# THREAD DE MISE À JOUR
# ============================================================================
def background_updater():
    """Thread de mise à jour en arrière-plan"""
    while True:
        try:
            # Vérifie si la pause est terminée
            if trading_state.pause_until:
                if datetime.now() >= trading_state.pause_until:
                    trading_state.pause_until = None
                    trading_state.trading_enabled = True
                    trading_state.add_alert("Pause terminée - Trading réactivé", "success")

            # Broadcast périodique
            socketio.emit('state_update', trading_state.to_dict())

            # Broadcast risk summary if available
            if RISK_MANAGER_AVAILABLE:
                socketio.emit('risk_update', risk_manager.get_risk_summary())

        except Exception as e:
            logger.error(f"Erreur updater: {e}")

        time.sleep(5)  # Mise à jour toutes les 5 secondes

# ============================================================================
# MAIN
# ============================================================================
def main():
    # Crée les dossiers nécessaires
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)

    # Lance le thread de mise à jour
    updater_thread = threading.Thread(target=background_updater, daemon=True)
    updater_thread.start()

    # Start Risk Manager monitoring if available
    if RISK_MANAGER_AVAILABLE:
        risk_manager.start_monitoring()
        logger.info("  Risk Manager: Actif")
    else:
        logger.info("  Risk Manager: Non disponible")

    logger.info("="*60)
    logger.info("  ProTrendEA Dashboard - Interface de Contrôle")
    logger.info("="*60)
    logger.info("  Dashboards disponibles:")
    logger.info("    - Command Center: http://localhost:5000/unified")
    logger.info("    - MT5 Forex:      http://localhost:5000")
    logger.info("    - Gold:           http://localhost:5000/gold")
    logger.info("    - Crypto:         http://localhost:5000/crypto")
    logger.info("    - Binary:         http://localhost:5000/binary")
    logger.info("    - Indices:        http://localhost:5000/indices")
    logger.info("="*60)

    # Lance le serveur
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)

if __name__ == '__main__':
    main()
