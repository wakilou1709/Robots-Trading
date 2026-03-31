"""
Test TCP connectivity to all 3 ML trading servers.

Sends a 'ping' request first (lightweight), then a 'predict' request
with dummy 300-bar OHLCV data to each server.

Servers:
  - Gold:    port 5557  (data key, buffer-until-JSON)
  - Forex:   port 5555  (data key, buffer-until-JSON)
  - Indices: port 5559  (ohlcv key, newline-delimited)
"""

import socket
import json
import numpy as np
import time
import sys


def generate_dummy_ohlcv(base_price: float, n_bars: int = 300,
                          volatility: float = 0.002) -> dict:
    """Generate realistic dummy OHLCV data."""
    np.random.seed(42)
    closes = [base_price]
    for i in range(1, n_bars):
        change = np.random.normal(0, volatility) * base_price
        closes.append(closes[-1] + change)

    opens, highs, lows, volumes = [], [], [], []
    for c in closes:
        o = c * (1 + np.random.uniform(-volatility, volatility))
        h = max(o, c) * (1 + abs(np.random.normal(0, volatility * 0.5)))
        l = min(o, c) * (1 - abs(np.random.normal(0, volatility * 0.5)))
        v = int(np.random.uniform(500, 5000))
        opens.append(round(o, 5))
        highs.append(round(h, 5))
        lows.append(round(l, 5))
        volumes.append(v)

    closes = [round(c, 5) for c in closes]

    # Generate timestamps (hourly, ending now)
    import time as _time
    now = int(_time.time())
    times = [now - (n_bars - 1 - i) * 3600 for i in range(n_bars)]

    return {
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes,
        'time': times
    }


def send_tcp_request(host: str, port: int, request: dict,
                      newline_delimited: bool = False,
                      timeout: float = 10.0) -> dict:
    """
    Send a JSON request over TCP and receive the response.

    Args:
        host: Server host
        port: Server port
        request: Dict to send as JSON
        newline_delimited: If True, append \\n (indices protocol).
                          If False, just send raw JSON (gold/forex protocol).
        timeout: Socket timeout in seconds
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)

    try:
        sock.connect((host, port))

        # Send request
        payload = json.dumps(request, separators=(',', ':'))
        if newline_delimited:
            payload += '\n'
        sock.sendall(payload.encode('utf-8'))

        # For gold/forex: shut down write side so server sees EOF and
        # stops its recv loop, then parses the buffered JSON.
        # For indices: the \n already signals end of message.
        if not newline_delimited:
            sock.shutdown(socket.SHUT_WR)

        # Receive response
        response_data = b''
        while True:
            try:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                response_data += chunk
                # Check if we have a complete JSON response (ends with \n)
                if response_data.endswith(b'\n'):
                    break
            except socket.timeout:
                break

        if response_data:
            decoded = response_data.decode('utf-8').strip()
            return json.loads(decoded)
        else:
            return {'status': 'ERROR', 'message': 'No response received'}

    except ConnectionRefusedError:
        return {'status': 'ERROR', 'message': f'Connection refused on port {port} - server not running'}
    except socket.timeout:
        return {'status': 'ERROR', 'message': f'Connection timed out on port {port}'}
    except Exception as e:
        return {'status': 'ERROR', 'message': f'Error: {e}'}
    finally:
        sock.close()


def test_server(name: str, port: int, symbol: str, base_price: float,
                ohlcv_key: str = 'data', newline: bool = False):
    """Test a single server with ping + predict."""
    print(f"\n{'='*70}")
    print(f"  Testing {name} Server (port {port}) - {symbol}")
    print(f"{'='*70}")

    # --- Test 1: Ping ---
    print(f"\n[1] Sending PING request...")
    ping_request = {'action': 'ping'}
    ping_response = send_tcp_request('127.0.0.1', port, ping_request,
                                      newline_delimited=newline)
    print(f"    Response: {json.dumps(ping_response, indent=2)}")

    if ping_response.get('status') == 'ERROR' and 'Connection refused' in ping_response.get('message', ''):
        print(f"\n    >>> SERVER NOT RUNNING on port {port}. Skipping predict test.")
        return ping_response

    # --- Test 2: Predict ---
    print(f"\n[2] Sending PREDICT request with 300 bars of dummy data...")
    ohlcv = generate_dummy_ohlcv(base_price, n_bars=300)

    predict_request = {
        'action': 'predict',
        'symbol': symbol,
        ohlcv_key: ohlcv,
        'spread': 2.0,
        'account_balance': 10000
    }

    t0 = time.time()
    predict_response = send_tcp_request('127.0.0.1', port, predict_request,
                                         newline_delimited=newline,
                                         timeout=30.0)
    elapsed = time.time() - t0

    # Print response (truncate model_probs for readability)
    display = dict(predict_response)
    print(f"    Response ({elapsed:.2f}s):")
    print(f"    {json.dumps(display, indent=2, default=str)}")

    return predict_response


def main():
    print("=" * 70)
    print("  ML Trading Server Connectivity Test")
    print("  Testing Gold (5557), Forex (5555), Indices (5559)")
    print("=" * 70)

    results = {}

    # 1. Gold server - port 5557, uses 'data' key, no newline delimiter
    results['gold'] = test_server(
        name='Gold',
        port=5557,
        symbol='XAUUSD',
        base_price=2050.0,
        ohlcv_key='data',
        newline=False
    )

    # 2. Forex server - port 5555, uses 'data' key, no newline delimiter
    results['forex'] = test_server(
        name='Forex',
        port=5555,
        symbol='EURUSD',
        base_price=1.0850,
        ohlcv_key='data',
        newline=False
    )

    # 3. Indices server - port 5559, uses 'ohlcv' key, newline delimiter
    results['indices'] = test_server(
        name='Indices',
        port=5559,
        symbol='US500',
        base_price=5200.0,
        ohlcv_key='ohlcv',
        newline=True
    )

    # Summary
    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    for server, resp in results.items():
        status = resp.get('status', 'UNKNOWN')
        msg = resp.get('message', '')
        direction = resp.get('direction', '')
        confidence = resp.get('confidence', resp.get('direction_confidence', ''))
        if status == 'OK' and direction:
            print(f"  {server:10s}: OK - {direction} (confidence={confidence})")
        elif status == 'OK':
            print(f"  {server:10s}: OK (ping) - {msg}")
        else:
            print(f"  {server:10s}: {status} - {msg}")


if __name__ == '__main__':
    main()
