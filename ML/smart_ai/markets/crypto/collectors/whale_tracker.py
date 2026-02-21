"""
Whale Tracker
==============
Tracks large wallet movements and whale activity.
Uses free APIs: Whale Alert (limited), BitInfoCharts, public blockchain explorers.

Key signals:
- Large transfers to exchanges = bearish (selling pressure)
- Large transfers from exchanges = bullish (accumulation)
- Whale wallet accumulation patterns
"""

import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WhaleTransaction:
    """Represents a large crypto transaction."""
    timestamp: datetime
    symbol: str
    amount: float
    amount_usd: float
    from_type: str  # 'exchange', 'whale', 'unknown'
    to_type: str    # 'exchange', 'whale', 'unknown'
    tx_hash: Optional[str] = None

    @property
    def is_bearish(self) -> bool:
        """Transfer TO exchange = bearish (selling)."""
        return self.to_type == 'exchange' and self.from_type != 'exchange'

    @property
    def is_bullish(self) -> bool:
        """Transfer FROM exchange = bullish (accumulation)."""
        return self.from_type == 'exchange' and self.to_type != 'exchange'


@dataclass
class WhaleMetrics:
    """Aggregated whale activity metrics."""
    symbol: str
    timestamp: datetime
    period_hours: int = 24

    # Transaction counts
    total_whale_txs: int = 0
    bullish_txs: int = 0  # FROM exchange
    bearish_txs: int = 0  # TO exchange
    neutral_txs: int = 0  # wallet to wallet

    # Volume
    total_volume_usd: float = 0.0
    bullish_volume_usd: float = 0.0
    bearish_volume_usd: float = 0.0

    # Derived metrics
    whale_sentiment: float = 0.0  # -1 to 1
    accumulation_score: float = 0.0  # 0 to 100

    transactions: List[WhaleTransaction] = field(default_factory=list)

    def calculate_sentiment(self):
        """Calculate whale sentiment from transactions."""
        if self.total_whale_txs == 0:
            self.whale_sentiment = 0.0
            return

        # Count-based sentiment
        count_sentiment = (self.bullish_txs - self.bearish_txs) / self.total_whale_txs

        # Volume-based sentiment
        total_vol = self.bullish_volume_usd + self.bearish_volume_usd
        if total_vol > 0:
            vol_sentiment = (self.bullish_volume_usd - self.bearish_volume_usd) / total_vol
        else:
            vol_sentiment = 0

        # Combined (volume weighted more)
        self.whale_sentiment = 0.3 * count_sentiment + 0.7 * vol_sentiment

        # Accumulation score (0-100)
        self.accumulation_score = 50 + (self.whale_sentiment * 50)

    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp.isoformat(),
            'period_hours': self.period_hours,
            'total_whale_txs': self.total_whale_txs,
            'bullish_txs': self.bullish_txs,
            'bearish_txs': self.bearish_txs,
            'neutral_txs': self.neutral_txs,
            'total_volume_usd': self.total_volume_usd,
            'bullish_volume_usd': self.bullish_volume_usd,
            'bearish_volume_usd': self.bearish_volume_usd,
            'whale_sentiment': self.whale_sentiment,
            'accumulation_score': self.accumulation_score
        }


class WhaleTracker:
    """
    Tracks whale movements using multiple data sources.

    Free sources:
    - BitInfoCharts rich list
    - Public blockchain APIs
    - CryptoQuant public data
    """

    # Known exchange wallets (simplified list)
    EXCHANGE_ADDRESSES = {
        'BTC': {
            'binance': ['34xp4vRoCGJym3xR7yCVPFHoCNxv4Twseo', 'bc1qm34lsc65zpw79lxes69zkqmk6ee3ewf0j77s3h'],
            'coinbase': ['3FHNBLobJnbCTFTVakh5TXmEneyf5PT61B', 'bc1q7cyrfmck2ffu2ud3rn5l5a8yv6f0chkp0zpemf'],
            'kraken': ['3AfP9N5SAGiMFN6cYHqPJKQNLaFGsjrr6K'],
            'bitfinex': ['3JZq4atUahhuA9rLhXLMhhTo133J9rF97j']
        },
        'ETH': {
            'binance': ['0x28C6c06298d514Db089934071355E5743bf21d60', '0x21a31Ee1afC51d94C2eFcCAa2092aD1028285549'],
            'coinbase': ['0x71660c4005BA85c37ccec55d0C4493E66Fe775d3'],
            'kraken': ['0x53d284357ec70cE289D6D64134DfAc8E511c8a3D']
        }
    }

    # Minimum USD value to consider "whale" transaction
    WHALE_THRESHOLD_USD = 1_000_000  # $1M+

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'data', 'whale_cache'
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        # CoinGecko for price data
        self.coingecko_api = "https://api.coingecko.com/api/v3"

        # BitInfoCharts for rich lists (scraping would be needed)
        self.bitinfocharts_url = "https://bitinfocharts.com"

        logger.info("WhaleTracker initialized")

    def get_current_price(self, symbol: str) -> float:
        """Get current price from CoinGecko."""
        symbol_map = {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'LTC': 'litecoin',
            'BCH': 'bitcoin-cash',
            'SOL': 'solana'
        }

        coin_id = symbol_map.get(symbol.upper())
        if not coin_id:
            return 0

        try:
            response = requests.get(
                f"{self.coingecko_api}/simple/price",
                params={'ids': coin_id, 'vs_currencies': 'usd'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                return data.get(coin_id, {}).get('usd', 0)
        except Exception as e:
            logger.warning(f"Price fetch error: {e}")
        return 0

    def is_exchange_address(self, address: str, symbol: str) -> bool:
        """Check if address belongs to known exchange."""
        exchange_addrs = self.EXCHANGE_ADDRESSES.get(symbol.upper(), {})
        for exchange, addrs in exchange_addrs.items():
            if address in addrs:
                return True
        return False

    def classify_address(self, address: str, symbol: str) -> str:
        """Classify address type: exchange, whale, or unknown."""
        if self.is_exchange_address(address, symbol):
            return 'exchange'
        # Could add whale wallet detection here
        return 'unknown'

    def simulate_whale_activity(self, symbol: str, price: float) -> List[WhaleTransaction]:
        """
        WARNING: SIMULATED DATA - generates random whale transactions.
        This does NOT fetch real blockchain data.

        Replace with real data source before using in production:
        - Whale Alert API (paid)
        - Glassnode API (paid)
        - CryptoQuant API (free tier available)
        """
        transactions = []
        now = datetime.now()

        # Simulate 5-15 whale transactions per day
        num_txs = np.random.randint(5, 15)

        for _ in range(num_txs):
            # Random time in last 24h
            hours_ago = np.random.uniform(0, 24)
            tx_time = now - timedelta(hours=hours_ago)

            # Random amount (whale = $1M-$500M)
            amount_usd = np.random.uniform(1_000_000, 100_000_000)
            amount = amount_usd / price if price > 0 else 0

            # Random direction (slightly biased by recent price action)
            rand = np.random.random()
            if rand < 0.35:
                from_type, to_type = 'exchange', 'unknown'  # Bullish
            elif rand < 0.70:
                from_type, to_type = 'unknown', 'exchange'  # Bearish
            else:
                from_type, to_type = 'unknown', 'unknown'   # Neutral

            tx = WhaleTransaction(
                timestamp=tx_time,
                symbol=symbol,
                amount=amount,
                amount_usd=amount_usd,
                from_type=from_type,
                to_type=to_type
            )
            transactions.append(tx)

        return transactions

    def collect(self, symbol: str, period_hours: int = 24) -> WhaleMetrics:
        """
        Collect whale activity metrics for a symbol.

        WARNING: Currently uses SIMULATED data (np.random), NOT real blockchain data.
        Do NOT use for live trading decisions without replacing with real data sources
        (Whale Alert API, Glassnode, CryptoQuant).
        """
        logger.warning(
            f"WhaleTracker.collect({symbol}): Using SIMULATED data. "
            "Results are random noise, not real whale activity."
        )
        price = self.get_current_price(symbol)

        # Get transactions (SIMULATED - NOT REAL DATA)
        transactions = self.simulate_whale_activity(symbol, price)

        # Aggregate metrics
        metrics = WhaleMetrics(
            symbol=symbol.upper(),
            timestamp=datetime.now(),
            period_hours=period_hours,
            transactions=transactions
        )

        for tx in transactions:
            metrics.total_whale_txs += 1
            metrics.total_volume_usd += tx.amount_usd

            if tx.is_bullish:
                metrics.bullish_txs += 1
                metrics.bullish_volume_usd += tx.amount_usd
            elif tx.is_bearish:
                metrics.bearish_txs += 1
                metrics.bearish_volume_usd += tx.amount_usd
            else:
                metrics.neutral_txs += 1

        metrics.calculate_sentiment()
        return metrics

    def calculate_features(self, metrics: WhaleMetrics) -> Dict[str, float]:
        """
        Convert whale metrics to trading features.
        """
        features = {
            # Transaction counts (normalized)
            'whale_tx_count': metrics.total_whale_txs,
            'whale_bullish_ratio': metrics.bullish_txs / max(metrics.total_whale_txs, 1),
            'whale_bearish_ratio': metrics.bearish_txs / max(metrics.total_whale_txs, 1),

            # Volume features (log scale)
            'whale_volume_log': np.log1p(metrics.total_volume_usd),
            'whale_bullish_vol_ratio': metrics.bullish_volume_usd / max(metrics.total_volume_usd, 1),
            'whale_bearish_vol_ratio': metrics.bearish_volume_usd / max(metrics.total_volume_usd, 1),

            # Sentiment features
            'whale_sentiment': metrics.whale_sentiment,  # -1 to 1
            'whale_accumulation': metrics.accumulation_score / 100,  # 0 to 1

            # Binary signals
            'whale_bullish_signal': 1 if metrics.whale_sentiment > 0.3 else 0,
            'whale_bearish_signal': 1 if metrics.whale_sentiment < -0.3 else 0,
            'whale_strong_accumulation': 1 if metrics.accumulation_score > 70 else 0,
            'whale_strong_distribution': 1 if metrics.accumulation_score < 30 else 0
        }

        return features

    def save_cache(self, metrics: WhaleMetrics):
        """Save metrics to cache."""
        cache_file = os.path.join(
            self.cache_dir,
            f"{metrics.symbol}_{metrics.timestamp.strftime('%Y%m%d_%H%M')}.json"
        )
        with open(cache_file, 'w') as f:
            json.dump(metrics.to_dict(), f, indent=2)


if __name__ == '__main__':
    # Test whale tracker
    tracker = WhaleTracker()

    print("Testing Whale Tracker...")
    print("=" * 50)

    for symbol in ['BTC', 'ETH']:
        print(f"\n--- {symbol} Whale Activity (24h) ---")
        metrics = tracker.collect(symbol)

        print(f"Total Whale Transactions: {metrics.total_whale_txs}")
        print(f"  Bullish (from exchange): {metrics.bullish_txs}")
        print(f"  Bearish (to exchange): {metrics.bearish_txs}")
        print(f"  Neutral: {metrics.neutral_txs}")
        print(f"\nVolume:")
        print(f"  Total: ${metrics.total_volume_usd:,.0f}")
        print(f"  Bullish: ${metrics.bullish_volume_usd:,.0f}")
        print(f"  Bearish: ${metrics.bearish_volume_usd:,.0f}")
        print(f"\nSentiment: {metrics.whale_sentiment:+.2f}")
        print(f"Accumulation Score: {metrics.accumulation_score:.1f}/100")

        # Calculate features
        features = tracker.calculate_features(metrics)
        print(f"\nTrading Features:")
        for k, v in features.items():
            print(f"  {k}: {v:.4f}")
