"""
Crypto Data Collectors V2
==========================
Free API-based data collectors for crypto trading:
1. BinanceOHLCVCollector - OHLCV from Binance public API (/api/v3/klines, paginated)
2. BinanceFundingCollector - Funding rates, OI, LS ratio from Binance Futures
3. CoinGeckoCollector - BTC dominance from CoinGecko free API
4. FearGreedCollector - Fear & Greed Index from alternative.me

All APIs are free, no keys required.
Pattern: forex_collectors.py
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logger = logging.getLogger(__name__)


class BinanceOHLCVCollector:
    """
    Collects OHLCV data from Binance public API.
    Supports pagination (1000 bars per request).
    No API key needed.
    """
    BASE_URL = "https://api.binance.com"

    def __init__(self):
        self._session = requests.Session() if HAS_REQUESTS else None
        logger.info("BinanceOHLCVCollector initialized")

    def get_historical_klines(self, symbol: str = 'BTCUSDT',
                               interval: str = '1h',
                               start_date: str = '2020-01-01',
                               end_date: Optional[str] = None,
                               max_bars: int = 50000) -> Optional['pd.DataFrame']:
        """
        Download historical klines with pagination.

        Args:
            symbol: Trading pair (e.g., 'BTCUSDT')
            interval: Kline interval ('1h', '4h', '1d')
            start_date: Start date string 'YYYY-MM-DD'
            end_date: End date string (default: now)
            max_bars: Maximum bars to fetch

        Returns:
            DataFrame with columns: open, high, low, close, volume
        """
        if not HAS_REQUESTS or pd is None:
            logger.error("requests/pandas not available")
            return None

        start_ms = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        if end_date:
            end_ms = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
        else:
            end_ms = int(datetime.utcnow().timestamp() * 1000)

        all_klines = []
        current_start = start_ms
        limit = 1000  # Binance max per request

        while current_start < end_ms and len(all_klines) < max_bars:
            try:
                params = {
                    'symbol': symbol,
                    'interval': interval,
                    'startTime': current_start,
                    'endTime': end_ms,
                    'limit': limit,
                }
                resp = self._session.get(f"{self.BASE_URL}/api/v3/klines", params=params, timeout=10)
                resp.raise_for_status()
                data = resp.json()

                if not data:
                    break

                all_klines.extend(data)
                # Move start to after last candle
                current_start = data[-1][6] + 1  # close_time + 1ms

                if len(data) < limit:
                    break  # No more data

                time.sleep(0.1)  # Rate limit courtesy

            except Exception as e:
                logger.error(f"Binance klines error: {e}")
                break

        if not all_klines:
            return None

        df = pd.DataFrame(all_klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])

        df['time'] = pd.to_datetime(df['open_time'], unit='ms')
        df.set_index('time', inplace=True)

        for col in ['open', 'high', 'low', 'close', 'volume', 'quote_volume',
                     'taker_buy_base', 'taker_buy_quote']:
            df[col] = df[col].astype(float)

        df['trades'] = df['trades'].astype(int)

        # Keep only OHLCV + extras
        df = df[['open', 'high', 'low', 'close', 'volume', 'quote_volume',
                  'trades', 'taker_buy_base', 'taker_buy_quote']]

        # Remove duplicates
        df = df[~df.index.duplicated(keep='last')]
        df = df.sort_index()

        logger.info(f"Downloaded {len(df)} bars of {symbol} {interval} from Binance")
        return df


class BinanceFundingCollector:
    """
    Collects funding rate, open interest, and long/short ratio
    from Binance Futures public API.
    No API key needed.
    """
    FUTURES_URL = "https://fapi.binance.com"

    def __init__(self):
        self._session = requests.Session() if HAS_REQUESTS else None
        self._cache = {}
        self._cache_ttl = 300  # 5 min cache
        logger.info("BinanceFundingCollector initialized")

    def get_funding_features(self, symbol: str = 'BTCUSDT') -> Dict[str, float]:
        """Get live funding rate features."""
        cache_key = f"funding_{symbol}"
        if cache_key in self._cache:
            ts, data = self._cache[cache_key]
            if (datetime.now() - ts).total_seconds() < self._cache_ttl:
                return data

        defaults = self._get_defaults()
        if not HAS_REQUESTS:
            return defaults

        result = dict(defaults)

        # 1. Funding rate
        try:
            resp = self._session.get(
                f"{self.FUTURES_URL}/fapi/v1/fundingRate",
                params={'symbol': symbol, 'limit': 1},
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                if data:
                    result['funding_rate'] = float(data[-1].get('fundingRate', 0))
        except Exception as e:
            logger.debug(f"Funding rate error: {e}")

        # 2. Open interest
        try:
            resp = self._session.get(
                f"{self.FUTURES_URL}/fapi/v1/openInterest",
                params={'symbol': symbol},
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                result['open_interest'] = float(data.get('openInterest', 0))
        except Exception as e:
            logger.debug(f"Open interest error: {e}")

        # 3. Long/Short ratio (top traders)
        try:
            resp = self._session.get(
                f"{self.FUTURES_URL}/futures/data/globalLongShortAccountRatio",
                params={'symbol': symbol, 'period': '1h', 'limit': 2},
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                if data:
                    result['ls_ratio'] = float(data[-1].get('longShortRatio', 1.0))
                    if len(data) >= 2:
                        prev = float(data[-2].get('longShortRatio', 1.0))
                        result['ls_ratio_change'] = result['ls_ratio'] - prev
        except Exception as e:
            logger.debug(f"LS ratio error: {e}")

        # 4. Taker buy/sell ratio
        try:
            resp = self._session.get(
                f"{self.FUTURES_URL}/futures/data/takerlongshortRatio",
                params={'symbol': symbol, 'period': '1h', 'limit': 1},
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                if data:
                    result['taker_buy_ratio'] = float(data[-1].get('buyVol', 0)) / (
                        float(data[-1].get('sellVol', 1)) + 1e-10
                    )
        except Exception as e:
            logger.debug(f"Taker ratio error: {e}")

        # 5. OI history for 24h change
        try:
            resp = self._session.get(
                f"{self.FUTURES_URL}/futures/data/openInterestHist",
                params={'symbol': symbol, 'period': '1h', 'limit': 24},
                timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                if data and len(data) >= 2:
                    current_oi = float(data[-1].get('sumOpenInterest', 0))
                    old_oi = float(data[0].get('sumOpenInterest', 1))
                    if old_oi > 0:
                        result['oi_change_24h'] = (current_oi - old_oi) / old_oi
        except Exception as e:
            logger.debug(f"OI history error: {e}")

        # Derived: derivatives sentiment (-1 to +1)
        # Positive funding + rising OI + high LS ratio = bullish sentiment
        funding_signal = np.clip(result['funding_rate'] * 1000, -1, 1)  # Scale funding
        oi_signal = np.clip(result.get('oi_change_24h', 0) * 10, -1, 1)
        ls_signal = np.clip((result['ls_ratio'] - 1.0) * 2, -1, 1)
        result['derivatives_sentiment'] = (funding_signal + oi_signal + ls_signal) / 3.0

        self._cache[cache_key] = (datetime.now(), result)
        return result

    def get_historical_funding(self, symbol: str = 'BTCUSDT',
                                start_date: str = '2020-01-01',
                                limit: int = 1000) -> Optional['pd.DataFrame']:
        """Get historical funding rates (paginated)."""
        if not HAS_REQUESTS or pd is None:
            return None

        start_ms = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        all_data = []
        current_start = start_ms

        while len(all_data) < limit * 10:  # Safety limit
            try:
                resp = self._session.get(
                    f"{self.FUTURES_URL}/fapi/v1/fundingRate",
                    params={'symbol': symbol, 'startTime': current_start, 'limit': 1000},
                    timeout=10
                )
                if resp.status_code != 200:
                    break
                data = resp.json()
                if not data:
                    break
                all_data.extend(data)
                current_start = data[-1]['fundingTime'] + 1
                if len(data) < 1000:
                    break
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Historical funding error: {e}")
                break

        if not all_data:
            return None

        df = pd.DataFrame(all_data)
        df['time'] = pd.to_datetime(df['fundingTime'], unit='ms')
        df.set_index('time', inplace=True)
        df['fundingRate'] = df['fundingRate'].astype(float)
        return df[['fundingRate']]

    def _get_defaults(self) -> Dict[str, float]:
        return {
            'funding_rate': 0.0,
            'open_interest': 0.0,
            'oi_change_24h': 0.0,
            'ls_ratio': 1.0,
            'ls_ratio_change': 0.0,
            'taker_buy_ratio': 1.0,
            'derivatives_sentiment': 0.0,
        }


class CoinGeckoCollector:
    """
    Collects BTC dominance and market cap data from CoinGecko free API.
    No API key needed. Rate limit: 10-30 req/min.
    """
    BASE_URL = "https://api.coingecko.com/api/v3"

    def __init__(self):
        self._session = requests.Session() if HAS_REQUESTS else None
        self._cache = {}
        self._cache_ttl = 600  # 10 min cache (rate limit friendly)
        logger.info("CoinGeckoCollector initialized")

    def get_dominance_features(self) -> Dict[str, float]:
        """Get BTC dominance and market cap features."""
        cache_key = "dominance"
        if cache_key in self._cache:
            ts, data = self._cache[cache_key]
            if (datetime.now() - ts).total_seconds() < self._cache_ttl:
                return data

        defaults = {'btc_dominance': 50.0, 'total_market_cap_change_24h': 0.0}
        if not HAS_REQUESTS:
            return defaults

        try:
            resp = self._session.get(f"{self.BASE_URL}/global", timeout=10)
            if resp.status_code == 200:
                data = resp.json().get('data', {})
                result = {
                    'btc_dominance': data.get('market_cap_percentage', {}).get('btc', 50.0),
                    'total_market_cap_change_24h': data.get('market_cap_change_percentage_24h_usd', 0.0),
                }
                self._cache[cache_key] = (datetime.now(), result)
                return result
        except Exception as e:
            logger.debug(f"CoinGecko error: {e}")

        return defaults


class FearGreedCollector:
    """
    Collects Crypto Fear & Greed Index from alternative.me.
    Free API, no key needed.
    Scale: 0 (extreme fear) to 100 (extreme greed).
    """
    API_URL = "https://api.alternative.me/fng/"

    def __init__(self):
        self._session = requests.Session() if HAS_REQUESTS else None
        self._cache = {}
        self._cache_ttl = 3600  # 1 hour (updated daily)
        logger.info("FearGreedCollector initialized")

    def get_current(self) -> Dict[str, float]:
        """Get current Fear & Greed value."""
        cache_key = "fng_current"
        if cache_key in self._cache:
            ts, data = self._cache[cache_key]
            if (datetime.now() - ts).total_seconds() < self._cache_ttl:
                return data

        defaults = {'fear_greed_value': 50.0, 'fear_greed_classification': 'Neutral'}
        if not HAS_REQUESTS:
            return defaults

        try:
            resp = self._session.get(self.API_URL, params={'limit': 1}, timeout=10)
            if resp.status_code == 200:
                data = resp.json().get('data', [])
                if data:
                    result = {
                        'fear_greed_value': float(data[0].get('value', 50)),
                        'fear_greed_classification': data[0].get('value_classification', 'Neutral'),
                    }
                    self._cache[cache_key] = (datetime.now(), result)
                    return result
        except Exception as e:
            logger.debug(f"Fear&Greed error: {e}")

        return defaults

    def get_historical(self, days: int = 365) -> Optional['pd.DataFrame']:
        """Get historical Fear & Greed data."""
        if not HAS_REQUESTS or pd is None:
            return None

        try:
            resp = self._session.get(self.API_URL, params={'limit': days}, timeout=15)
            if resp.status_code == 200:
                data = resp.json().get('data', [])
                if data:
                    df = pd.DataFrame(data)
                    df['time'] = pd.to_datetime(df['timestamp'].astype(int), unit='s')
                    df.set_index('time', inplace=True)
                    df['value'] = df['value'].astype(float)
                    df = df.sort_index()
                    return df[['value', 'value_classification']]
        except Exception as e:
            logger.error(f"Historical Fear&Greed error: {e}")

        return None


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    print("\n=== Binance OHLCV ===")
    ohlcv = BinanceOHLCVCollector()
    df = ohlcv.get_historical_klines('BTCUSDT', '1h', '2024-01-01', max_bars=100)
    if df is not None:
        print(f"  Got {len(df)} bars, columns: {list(df.columns)}")
        print(f"  Range: {df.index[0]} to {df.index[-1]}")

    print("\n=== Binance Funding ===")
    funding = BinanceFundingCollector()
    features = funding.get_funding_features('BTCUSDT')
    for k, v in sorted(features.items()):
        print(f"  {k}: {v}")

    print("\n=== CoinGecko Dominance ===")
    cg = CoinGeckoCollector()
    features = cg.get_dominance_features()
    for k, v in features.items():
        print(f"  {k}: {v}")

    print("\n=== Fear & Greed ===")
    fng = FearGreedCollector()
    features = fng.get_current()
    for k, v in features.items():
        print(f"  {k}: {v}")
