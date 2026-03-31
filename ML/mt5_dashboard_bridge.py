"""
MT5 → Dashboard Bridge
Reads account info, positions, and trade history from MT5
and pushes updates to the dashboard every 5 seconds.
"""

import time
import json
import logging
import requests
import MetaTrader5 as mt5
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('MT5Bridge')

DASHBOARD_URL = 'http://localhost:5000/api/mt5/update'
UPDATE_INTERVAL = 5  # seconds


def get_account_info():
    """Get MT5 account balance and equity."""
    info = mt5.account_info()
    if info is None:
        return None
    return {
        'balance': info.balance,
        'equity': info.equity,
        'margin': info.margin,
        'free_margin': info.margin_free,
        'profit': info.profit,
        'leverage': info.leverage,
    }


def get_open_positions():
    """Get all open positions from MT5 (only real positions, no reconstruction)."""
    positions = mt5.positions_get()

    if not positions or len(positions) == 0:
        return []

    result = []
    for pos in positions:
        result.append({
            'ticket': pos.ticket,
            'symbol': pos.symbol,
            'type': 'BUY' if pos.type == mt5.ORDER_TYPE_BUY else 'SELL',
            'volume': pos.volume,
            'open_price': pos.price_open,
            'current_price': pos.price_current,
            'sl': pos.sl,
            'tp': pos.tp,
            'profit': pos.profit,
            'swap': pos.swap,
            'magic': pos.magic,
            'time': datetime.fromtimestamp(pos.time).isoformat(),
        })
    return result


def get_today_trades():
    """Get trades closed today (for daily stats)."""
    now = datetime.now()
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    deals = mt5.history_deals_get(start_of_day, now)
    if deals is None:
        return [], 0, 0, 0

    trades = []
    wins = 0
    losses = 0
    daily_profit = 0.0

    for deal in deals:
        if deal.entry == mt5.DEAL_ENTRY_OUT:  # Closing deals only
            profit = deal.profit + deal.swap + deal.commission
            daily_profit += profit
            if profit > 0:
                wins += 1
            elif profit < 0:
                losses += 1

            trades.append({
                'ticket': deal.ticket,
                'symbol': deal.symbol,
                'type': 'BUY' if deal.type == mt5.DEAL_TYPE_BUY else 'SELL',
                'volume': deal.volume,
                'price': deal.price,
                'profit': profit,
                'magic': deal.magic,
                'time': datetime.fromtimestamp(deal.time).isoformat(),
            })

    return trades, wins, losses, daily_profit


def get_recent_trades(days=7):
    """Get closed trades (OUT deals only) from the last N days."""
    now = datetime.now()
    start = now - timedelta(days=days)

    deals = mt5.history_deals_get(start, now)
    if deals is None:
        return []

    # Build map of IN deals for open price reference
    in_deals = {}
    for deal in deals:
        if deal.entry == mt5.DEAL_ENTRY_IN and deal.symbol:
            in_deals[deal.position_id] = deal

    trades = []
    for deal in deals:
        if not deal.symbol:
            continue
        # Only closed trades (OUT)
        if deal.entry != mt5.DEAL_ENTRY_OUT:
            continue

        profit = deal.profit + deal.swap + deal.commission
        # Get the opening price from the matching IN deal
        in_deal = in_deals.get(deal.position_id)
        open_price = in_deal.price if in_deal else 0

        trades.append({
            'ticket': deal.ticket,
            'symbol': deal.symbol,
            'type': 'BUY' if deal.type == mt5.DEAL_TYPE_BUY else 'SELL',
            'volume': deal.volume,
            'open_price': open_price,
            'close_price': deal.price,
            'profit': profit,
            'swap': deal.swap,
            'commission': deal.commission,
            'magic': deal.magic,
            'time': datetime.fromtimestamp(deal.time).isoformat(),
        })

    return trades


import os

HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'mt5_trade_history.json')


def save_history(trades):
    """Save trade history to disk so it persists across restarts."""
    try:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        with open(HISTORY_FILE, 'w') as f:
            json.dump(trades, f)
    except Exception as e:
        logger.warning(f"Failed to save history: {e}")


def load_history():
    """Load saved trade history from disk."""
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load history: {e}")
    return []


def push_to_dashboard(data):
    """Send data to dashboard."""
    try:
        resp = requests.post(DASHBOARD_URL, json=data, timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def connect_mt5():
    """Initialize MT5 connection, retry until success."""
    while True:
        try:
            if mt5.initialize():
                info = mt5.account_info()
                if info:
                    logger.info(f"Connected to: {info.server}")
                    logger.info(f"Account: {info.login} ({info.name})")
                    logger.info(f"Balance: ${info.balance:.2f}")
                    return True
            err = mt5.last_error()
            logger.warning(f"MT5 connection failed: {err} - retrying in 10s...")
        except Exception as e:
            logger.warning(f"MT5 init error: {e} - retrying in 10s...")
        time.sleep(10)


def main():
    logger.info("=" * 60)
    logger.info("MT5 → DASHBOARD BRIDGE")
    logger.info("=" * 60)
    logger.info(f"Pushing to: {DASHBOARD_URL}")
    logger.info(f"Interval: {UPDATE_INTERVAL}s")
    logger.info(f"History file: {HISTORY_FILE}")
    logger.info("=" * 60)

    # Load saved history
    saved_history = load_history()
    if saved_history:
        logger.info(f"Loaded {len(saved_history)} trades from history file")

    connect_mt5()

    consecutive_failures = 0

    try:
        while True:
            # Check MT5 connection
            account = get_account_info()
            if account is None:
                consecutive_failures += 1
                logger.warning(f"Failed to get account info ({consecutive_failures})")

                # If too many failures, MT5 probably restarted - reconnect
                if consecutive_failures >= 3:
                    logger.info("Too many failures, reconnecting to MT5...")
                    mt5.shutdown()
                    connect_mt5()
                    consecutive_failures = 0

                # Push saved history while MT5 is disconnected
                if saved_history:
                    push_to_dashboard({
                        'trade_history': saved_history,
                        'ml_server_status': 'Reconnexion MT5...',
                    })

                time.sleep(UPDATE_INTERVAL)
                continue

            consecutive_failures = 0
            positions = get_open_positions()
            trades, wins, losses, daily_profit = get_today_trades()
            recent_trades = get_recent_trades(days=7)

            # Merge saved history with fresh data (keep unique by ticket)
            if recent_trades:
                saved_history = recent_trades
                save_history(saved_history)
            elif saved_history:
                recent_trades = saved_history

            # Build update payload
            payload = {
                'balance': account['balance'],
                'equity': account['equity'],
                'daily_profit': daily_profit,
                'trades_today': wins + losses,
                'wins_today': wins,
                'losses_today': losses,
                'positions': positions,
                'trade_history': recent_trades,
                'ml_server_status': 'Connecte',
            }

            # Push to dashboard
            success = push_to_dashboard(payload)

            if success:
                pos_count = len(positions)
                logger.debug(
                    f"Updated: balance=${account['balance']:.2f}, "
                    f"P&L=${daily_profit:+.2f}, "
                    f"positions={pos_count}, "
                    f"trades={wins + losses} (W:{wins}/L:{losses})"
                )
            else:
                logger.warning("Failed to push to dashboard")

            time.sleep(UPDATE_INTERVAL)

    except KeyboardInterrupt:
        logger.info("Stopping bridge...")
    finally:
        mt5.shutdown()
        logger.info("MT5 connection closed")


if __name__ == '__main__':
    main()
