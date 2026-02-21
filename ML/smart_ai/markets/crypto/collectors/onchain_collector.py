"""
On-Chain Metrics Collector
===========================
Collects blockchain-specific metrics for crypto trading:
- Active addresses
- Transaction volume
- Hash rate
- Mining difficulty
- NVT Ratio
- MVRV Ratio
- Exchange flows

Uses free APIs: Glassnode (limited), Blockchain.com, CryptoQuant public
"""

import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class OnChainMetrics:
    """On-chain metrics for a crypto asset."""
    symbol: str
    timestamp: datetime

    # Network Activity
    active_addresses: Optional[int] = None
    transaction_count: Optional[int] = None
    transaction_volume_usd: Optional[float] = None

    # Mining (BTC/ETH)
    hash_rate: Optional[float] = None
    difficulty: Optional[float] = None
    block_time: Optional[float] = None

    # Valuation Metrics
    nvt_ratio: Optional[float] = None  # Network Value to Transactions
    mvrv_ratio: Optional[float] = None  # Market Value to Realized Value

    # Exchange Flows
    exchange_inflow: Optional[float] = None
    exchange_outflow: Optional[float] = None
    exchange_netflow: Optional[float] = None

    # Supply Metrics
    circulating_supply: Optional[float] = None
    total_supply: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp.isoformat(),
            'active_addresses': self.active_addresses,
            'transaction_count': self.transaction_count,
            'transaction_volume_usd': self.transaction_volume_usd,
            'hash_rate': self.hash_rate,
            'difficulty': self.difficulty,
            'block_time': self.block_time,
            'nvt_ratio': self.nvt_ratio,
            'mvrv_ratio': self.mvrv_ratio,
            'exchange_inflow': self.exchange_inflow,
            'exchange_outflow': self.exchange_outflow,
            'exchange_netflow': self.exchange_netflow,
            'circulating_supply': self.circulating_supply,
            'total_supply': self.total_supply
        }


class OnChainCollector:
    """
    Collects on-chain metrics from multiple free sources.

    Sources:
    - Blockchain.com API (BTC)
    - CoinGecko (general metrics)
    - Messari (public endpoints)
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'data', 'onchain_cache'
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        # API endpoints
        self.blockchain_api = "https://api.blockchain.info"
        self.coingecko_api = "https://api.coingecko.com/api/v3"
        self.messari_api = "https://data.messari.io/api/v1"

        # Symbol mapping to CoinGecko IDs
        self.symbol_to_coingecko = {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'LTC': 'litecoin',
            'BCH': 'bitcoin-cash',
            'XRP': 'ripple',
            'ADA': 'cardano',
            'DOT': 'polkadot',
            'LINK': 'chainlink',
            'SOL': 'solana',
            'AVAX': 'avalanche-2',
            'MATIC': 'matic-network',
            'DOGE': 'dogecoin'
        }

        logger.info("OnChainCollector initialized")

    def get_btc_blockchain_stats(self) -> Dict:
        """Get BTC stats from blockchain.com API."""
        try:
            response = requests.get(
                f"{self.blockchain_api}/stats",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    'hash_rate': data.get('hash_rate', 0) / 1e12,  # TH/s
                    'difficulty': data.get('difficulty', 0),
                    'block_time': data.get('minutes_between_blocks', 10),
                    'transaction_count': data.get('n_tx', 0),
                    'total_btc': data.get('totalbc', 0) / 1e8,
                    'market_price_usd': data.get('market_price_usd', 0)
                }
        except Exception as e:
            logger.warning(f"Blockchain.com API error: {e}")
        return {}

    def get_coingecko_data(self, symbol: str) -> Dict:
        """Get market data from CoinGecko."""
        coingecko_id = self.symbol_to_coingecko.get(symbol.upper())
        if not coingecko_id:
            return {}

        try:
            response = requests.get(
                f"{self.coingecko_api}/coins/{coingecko_id}",
                params={
                    'localization': 'false',
                    'tickers': 'false',
                    'market_data': 'true',
                    'community_data': 'true',
                    'developer_data': 'false'
                },
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                market = data.get('market_data', {})

                return {
                    'circulating_supply': market.get('circulating_supply', 0),
                    'total_supply': market.get('total_supply', 0),
                    'market_cap': market.get('market_cap', {}).get('usd', 0),
                    'total_volume': market.get('total_volume', {}).get('usd', 0),
                    'price_change_24h': market.get('price_change_percentage_24h', 0),
                    'price_change_7d': market.get('price_change_percentage_7d', 0),
                    'price_change_30d': market.get('price_change_percentage_30d', 0),
                    # Community sentiment
                    'twitter_followers': data.get('community_data', {}).get('twitter_followers', 0),
                    'reddit_subscribers': data.get('community_data', {}).get('reddit_subscribers', 0),
                    'sentiment_up': data.get('sentiment_votes_up_percentage', 50),
                    'sentiment_down': data.get('sentiment_votes_down_percentage', 50)
                }
        except Exception as e:
            logger.warning(f"CoinGecko API error for {symbol}: {e}")
        return {}

    def calculate_nvt_ratio(self, market_cap: float, transaction_volume: float) -> float:
        """
        Calculate NVT (Network Value to Transactions) ratio.
        Lower NVT = undervalued, Higher NVT = overvalued
        """
        if transaction_volume > 0:
            return market_cap / (transaction_volume * 365)  # Annualized
        return 0

    def calculate_features(self, metrics: OnChainMetrics) -> Dict[str, float]:
        """
        Convert on-chain metrics to trading features.
        Returns normalized features for ML model.
        """
        features = {}

        # Network activity features
        if metrics.active_addresses:
            # Normalize active addresses (log scale)
            features['onchain_active_addr_log'] = np.log1p(metrics.active_addresses)

        if metrics.transaction_count:
            features['onchain_tx_count_log'] = np.log1p(metrics.transaction_count)

        if metrics.transaction_volume_usd:
            features['onchain_tx_volume_log'] = np.log1p(metrics.transaction_volume_usd)

        # Mining features (BTC/ETH)
        if metrics.hash_rate:
            features['onchain_hashrate_log'] = np.log1p(metrics.hash_rate)

        if metrics.difficulty:
            features['onchain_difficulty_log'] = np.log1p(metrics.difficulty)

        # Valuation features
        if metrics.nvt_ratio:
            # NVT > 90 = overvalued, < 50 = undervalued
            features['onchain_nvt'] = metrics.nvt_ratio
            features['onchain_nvt_signal'] = 1 if metrics.nvt_ratio < 50 else (-1 if metrics.nvt_ratio > 90 else 0)

        if metrics.mvrv_ratio:
            # MVRV > 3.5 = overvalued, < 1 = undervalued
            features['onchain_mvrv'] = metrics.mvrv_ratio
            features['onchain_mvrv_signal'] = 1 if metrics.mvrv_ratio < 1 else (-1 if metrics.mvrv_ratio > 3.5 else 0)

        # Exchange flow features
        if metrics.exchange_netflow is not None:
            # Negative netflow (outflow) = bullish (accumulation)
            # Positive netflow (inflow) = bearish (selling)
            features['onchain_exchange_netflow'] = metrics.exchange_netflow
            features['onchain_flow_signal'] = -1 if metrics.exchange_netflow > 0 else (1 if metrics.exchange_netflow < 0 else 0)

        # Supply features
        if metrics.circulating_supply and metrics.total_supply:
            features['onchain_supply_ratio'] = metrics.circulating_supply / metrics.total_supply

        return features

    def collect(self, symbol: str) -> OnChainMetrics:
        """Collect all available on-chain metrics for a symbol."""
        timestamp = datetime.now()

        metrics = OnChainMetrics(
            symbol=symbol.upper(),
            timestamp=timestamp
        )

        # Get CoinGecko data (works for all symbols)
        cg_data = self.get_coingecko_data(symbol)
        if cg_data:
            metrics.circulating_supply = cg_data.get('circulating_supply')
            metrics.total_supply = cg_data.get('total_supply')
            metrics.transaction_volume_usd = cg_data.get('total_volume')

            # Calculate NVT
            if cg_data.get('market_cap') and cg_data.get('total_volume'):
                metrics.nvt_ratio = self.calculate_nvt_ratio(
                    cg_data['market_cap'],
                    cg_data['total_volume']
                )

        # Get BTC-specific data from blockchain.com
        if symbol.upper() == 'BTC':
            btc_data = self.get_btc_blockchain_stats()
            if btc_data:
                metrics.hash_rate = btc_data.get('hash_rate')
                metrics.difficulty = btc_data.get('difficulty')
                metrics.block_time = btc_data.get('block_time')
                metrics.transaction_count = btc_data.get('transaction_count')

        return metrics

    def collect_batch(self, symbols: List[str]) -> Dict[str, OnChainMetrics]:
        """Collect metrics for multiple symbols."""
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.collect(symbol)
                logger.info(f"Collected on-chain metrics for {symbol}")
            except Exception as e:
                logger.error(f"Error collecting {symbol}: {e}")
        return results

    def save_cache(self, metrics: OnChainMetrics):
        """Save metrics to cache."""
        cache_file = os.path.join(
            self.cache_dir,
            f"{metrics.symbol}_{metrics.timestamp.strftime('%Y%m%d_%H%M')}.json"
        )
        with open(cache_file, 'w') as f:
            json.dump(metrics.to_dict(), f, indent=2)

    def get_historical_features(self, symbol: str, lookback_days: int = 30) -> pd.DataFrame:
        """
        Load historical on-chain features from cache.
        Returns DataFrame with features indexed by timestamp.
        """
        features_list = []

        # Load cached files
        cache_files = sorted([
            f for f in os.listdir(self.cache_dir)
            if f.startswith(f"{symbol}_") and f.endswith('.json')
        ])

        cutoff_date = datetime.now() - timedelta(days=lookback_days)

        for cache_file in cache_files:
            try:
                with open(os.path.join(self.cache_dir, cache_file), 'r') as f:
                    data = json.load(f)

                timestamp = datetime.fromisoformat(data['timestamp'])
                if timestamp >= cutoff_date:
                    metrics = OnChainMetrics(
                        symbol=data['symbol'],
                        timestamp=timestamp,
                        active_addresses=data.get('active_addresses'),
                        transaction_count=data.get('transaction_count'),
                        transaction_volume_usd=data.get('transaction_volume_usd'),
                        hash_rate=data.get('hash_rate'),
                        difficulty=data.get('difficulty'),
                        nvt_ratio=data.get('nvt_ratio'),
                        mvrv_ratio=data.get('mvrv_ratio'),
                        exchange_netflow=data.get('exchange_netflow'),
                        circulating_supply=data.get('circulating_supply'),
                        total_supply=data.get('total_supply')
                    )
                    features = self.calculate_features(metrics)
                    features['timestamp'] = timestamp
                    features_list.append(features)
            except Exception as e:
                logger.warning(f"Error loading {cache_file}: {e}")

        if features_list:
            df = pd.DataFrame(features_list)
            df.set_index('timestamp', inplace=True)
            return df.sort_index()

        return pd.DataFrame()


if __name__ == '__main__':
    # Test collector
    collector = OnChainCollector()

    print("Testing OnChain Collector...")
    print("=" * 50)

    for symbol in ['BTC', 'ETH', 'SOL']:
        print(f"\n--- {symbol} ---")
        metrics = collector.collect(symbol)
        print(f"Transaction Volume: ${metrics.transaction_volume_usd:,.0f}" if metrics.transaction_volume_usd else "N/A")
        print(f"NVT Ratio: {metrics.nvt_ratio:.2f}" if metrics.nvt_ratio else "N/A")
        print(f"Circulating Supply: {metrics.circulating_supply:,.0f}" if metrics.circulating_supply else "N/A")

        if symbol == 'BTC':
            print(f"Hash Rate: {metrics.hash_rate:.2f} TH/s" if metrics.hash_rate else "N/A")
            print(f"Difficulty: {metrics.difficulty:.2e}" if metrics.difficulty else "N/A")

        # Calculate features
        features = collector.calculate_features(metrics)
        print(f"Features generated: {len(features)}")
        for k, v in features.items():
            print(f"  {k}: {v:.4f}")
