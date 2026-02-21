"""
Crypto Sentiment Collector
===========================
Collects crypto-specific sentiment data:
- Fear & Greed Index
- Social media sentiment (Twitter/Reddit)
- Funding rates
- Long/Short ratio

Uses free APIs: Alternative.me, CoinGecko, public endpoints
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
class CryptoSentiment:
    """Crypto market sentiment data."""
    timestamp: datetime

    # Fear & Greed Index (0-100)
    fear_greed_value: int = 50
    fear_greed_classification: str = "Neutral"  # Extreme Fear, Fear, Neutral, Greed, Extreme Greed

    # Social sentiment
    twitter_sentiment: float = 0.0  # -1 to 1
    reddit_sentiment: float = 0.0  # -1 to 1
    social_volume: int = 0  # mentions count

    # Market sentiment
    btc_dominance: float = 0.0  # BTC market cap %
    altcoin_season_index: int = 50  # 0-100 (>75 = altcoin season)

    # Derivatives sentiment
    funding_rate: float = 0.0  # Positive = longs pay shorts
    long_short_ratio: float = 1.0  # >1 = more longs

    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp.isoformat(),
            'fear_greed_value': self.fear_greed_value,
            'fear_greed_classification': self.fear_greed_classification,
            'twitter_sentiment': self.twitter_sentiment,
            'reddit_sentiment': self.reddit_sentiment,
            'social_volume': self.social_volume,
            'btc_dominance': self.btc_dominance,
            'altcoin_season_index': self.altcoin_season_index,
            'funding_rate': self.funding_rate,
            'long_short_ratio': self.long_short_ratio
        }


class CryptoSentimentCollector:
    """
    Collects crypto sentiment from multiple free sources.

    Sources:
    - Alternative.me Fear & Greed Index
    - CoinGecko global data
    - Public funding rate data
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'data', 'sentiment_cache'
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        # API endpoints
        self.fear_greed_api = "https://api.alternative.me/fng/"
        self.coingecko_api = "https://api.coingecko.com/api/v3"

        logger.info("CryptoSentimentCollector initialized")

    def get_fear_greed_index(self) -> Dict:
        """
        Get Fear & Greed Index from Alternative.me.
        Free, no API key required.
        """
        try:
            response = requests.get(
                self.fear_greed_api,
                params={'limit': 1, 'format': 'json'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                if data.get('data'):
                    fng = data['data'][0]
                    return {
                        'value': int(fng.get('value', 50)),
                        'classification': fng.get('value_classification', 'Neutral'),
                        'timestamp': datetime.fromtimestamp(int(fng.get('timestamp', 0)))
                    }
        except Exception as e:
            logger.warning(f"Fear & Greed API error: {e}")

        return {'value': 50, 'classification': 'Neutral', 'timestamp': datetime.now()}

    def get_fear_greed_history(self, days: int = 30) -> List[Dict]:
        """Get historical Fear & Greed data."""
        try:
            response = requests.get(
                self.fear_greed_api,
                params={'limit': days, 'format': 'json'},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                return [{
                    'value': int(d.get('value', 50)),
                    'classification': d.get('value_classification', 'Neutral'),
                    'timestamp': datetime.fromtimestamp(int(d.get('timestamp', 0)))
                } for d in data.get('data', [])]
        except Exception as e:
            logger.warning(f"Fear & Greed history error: {e}")

        return []

    def get_global_market_data(self) -> Dict:
        """Get global crypto market data from CoinGecko."""
        try:
            response = requests.get(
                f"{self.coingecko_api}/global",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json().get('data', {})
                return {
                    'btc_dominance': data.get('market_cap_percentage', {}).get('btc', 0),
                    'eth_dominance': data.get('market_cap_percentage', {}).get('eth', 0),
                    'total_market_cap': data.get('total_market_cap', {}).get('usd', 0),
                    'total_volume': data.get('total_volume', {}).get('usd', 0),
                    'market_cap_change_24h': data.get('market_cap_change_percentage_24h_usd', 0),
                    'active_cryptocurrencies': data.get('active_cryptocurrencies', 0)
                }
        except Exception as e:
            logger.warning(f"CoinGecko global error: {e}")

        return {}

    def calculate_altcoin_season_index(self, btc_dominance: float, btc_change_30d: float = 0) -> int:
        """
        Calculate altcoin season index.
        >75 = Altcoin Season (alts outperforming BTC)
        <25 = Bitcoin Season (BTC outperforming alts)
        """
        # Lower BTC dominance = more altcoin season
        dominance_score = 100 - btc_dominance

        # Normalize to 0-100
        # BTC dominance typically ranges 40-70%
        if btc_dominance > 60:
            return max(0, int(dominance_score * 1.5))
        elif btc_dominance < 45:
            return min(100, int(dominance_score * 1.2))
        else:
            return int(dominance_score)

    def estimate_funding_sentiment(self) -> Dict:
        """
        ESTIMATED funding rate sentiment derived from Fear & Greed index.

        WARNING: This does NOT use real exchange funding rates.
        For accurate data, use Binance API: GET /fapi/v1/fundingRate
        or Bybit API: GET /v5/market/funding/history
        """
        logger.warning(
            "Funding rate is ESTIMATED from Fear & Greed, not from exchange data. "
            "Use Binance/Bybit API for real funding rates."
        )
        fng = self.get_fear_greed_index()
        value = fng['value']

        # Estimate funding rate from sentiment (NOT ACCURATE)
        # High greed = positive funding (longs pay)
        # High fear = negative funding (shorts pay)
        estimated_funding = (value - 50) / 5000  # -0.01 to 0.01

        # Long/short ratio estimate
        if value > 70:
            ls_ratio = 1.5 + (value - 70) / 30  # 1.5 to 2.5
        elif value < 30:
            ls_ratio = 0.5 + value / 60  # 0.5 to 1.0
        else:
            ls_ratio = 0.8 + value / 100  # 0.8 to 1.5

        return {
            'funding_rate': estimated_funding,
            'long_short_ratio': ls_ratio
        }

    def collect(self) -> CryptoSentiment:
        """Collect all sentiment metrics."""
        timestamp = datetime.now()

        # Fear & Greed
        fng = self.get_fear_greed_index()

        # Global market data
        global_data = self.get_global_market_data()
        btc_dominance = global_data.get('btc_dominance', 50)

        # Altcoin season
        altcoin_index = self.calculate_altcoin_season_index(btc_dominance)

        # Funding/LS ratio
        funding_data = self.estimate_funding_sentiment()

        sentiment = CryptoSentiment(
            timestamp=timestamp,
            fear_greed_value=fng['value'],
            fear_greed_classification=fng['classification'],
            btc_dominance=btc_dominance,
            altcoin_season_index=altcoin_index,
            funding_rate=funding_data['funding_rate'],
            long_short_ratio=funding_data['long_short_ratio']
        )

        return sentiment

    def calculate_features(self, sentiment: CryptoSentiment) -> Dict[str, float]:
        """Convert sentiment to trading features."""
        features = {}

        # Fear & Greed features
        features['crypto_fear_greed'] = sentiment.fear_greed_value / 100  # 0-1
        features['crypto_extreme_fear'] = 1 if sentiment.fear_greed_value < 20 else 0
        features['crypto_extreme_greed'] = 1 if sentiment.fear_greed_value > 80 else 0
        features['crypto_fear_signal'] = 1 if sentiment.fear_greed_value < 30 else 0  # Contrarian buy
        features['crypto_greed_signal'] = -1 if sentiment.fear_greed_value > 70 else 0  # Contrarian sell

        # Market structure features
        features['crypto_btc_dominance'] = sentiment.btc_dominance / 100
        features['crypto_altcoin_season'] = sentiment.altcoin_season_index / 100
        features['crypto_is_altseason'] = 1 if sentiment.altcoin_season_index > 75 else 0
        features['crypto_is_btcseason'] = 1 if sentiment.altcoin_season_index < 25 else 0

        # Derivatives features
        features['crypto_funding_rate'] = sentiment.funding_rate * 100  # Normalize
        features['crypto_ls_ratio'] = sentiment.long_short_ratio
        features['crypto_overleveraged_longs'] = 1 if sentiment.long_short_ratio > 2 else 0
        features['crypto_overleveraged_shorts'] = 1 if sentiment.long_short_ratio < 0.5 else 0

        # Composite sentiment
        # Contrarian: extreme fear = bullish, extreme greed = bearish
        if sentiment.fear_greed_value < 25:
            features['crypto_contrarian_signal'] = 1  # Strong buy
        elif sentiment.fear_greed_value > 75:
            features['crypto_contrarian_signal'] = -1  # Strong sell
        else:
            features['crypto_contrarian_signal'] = 0

        return features

    def save_cache(self, sentiment: CryptoSentiment):
        """Save sentiment to cache."""
        cache_file = os.path.join(
            self.cache_dir,
            f"sentiment_{sentiment.timestamp.strftime('%Y%m%d_%H%M')}.json"
        )
        with open(cache_file, 'w') as f:
            json.dump(sentiment.to_dict(), f, indent=2)


if __name__ == '__main__':
    # Test sentiment collector
    collector = CryptoSentimentCollector()

    print("Testing Crypto Sentiment Collector...")
    print("=" * 50)

    sentiment = collector.collect()

    print(f"\n--- Current Sentiment ---")
    print(f"Fear & Greed Index: {sentiment.fear_greed_value} ({sentiment.fear_greed_classification})")
    print(f"BTC Dominance: {sentiment.btc_dominance:.1f}%")
    print(f"Altcoin Season Index: {sentiment.altcoin_season_index}")
    print(f"Estimated Funding Rate: {sentiment.funding_rate:.4f}")
    print(f"Long/Short Ratio: {sentiment.long_short_ratio:.2f}")

    # Get features
    features = collector.calculate_features(sentiment)
    print(f"\nTrading Features:")
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")

    # Historical data
    print(f"\n--- Historical Fear & Greed (last 7 days) ---")
    history = collector.get_fear_greed_history(7)
    for h in history:
        print(f"  {h['timestamp'].strftime('%Y-%m-%d')}: {h['value']} ({h['classification']})")
