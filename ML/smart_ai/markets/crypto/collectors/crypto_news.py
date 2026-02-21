"""
Crypto News Collector
======================
Collects news from crypto-specific sources:
- CoinDesk RSS
- CoinTelegraph RSS
- The Block RSS
- Decrypt RSS
- Bitcoin Magazine RSS

Different from Forex news - focuses on:
- Protocol updates
- Exchange news
- Regulatory developments
- Whale movements
- DeFi/NFT trends
"""

import os
import json
import feedparser
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import logging
import re

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CryptoNewsItem:
    """Single crypto news item."""
    title: str
    source: str
    published: datetime
    summary: str = ""
    link: str = ""
    sentiment: float = 0.0  # -1 to 1
    impact: str = "LOW"  # LOW, MEDIUM, HIGH
    categories: List[str] = field(default_factory=list)
    coins_mentioned: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'title': self.title,
            'source': self.source,
            'published': self.published.isoformat(),
            'summary': self.summary,
            'link': self.link,
            'sentiment': self.sentiment,
            'impact': self.impact,
            'categories': self.categories,
            'coins_mentioned': self.coins_mentioned
        }


class CryptoNewsCollector:
    """
    Collects and analyzes crypto news from multiple RSS feeds.
    """

    # Crypto-specific RSS feeds
    RSS_FEEDS = {
        'coindesk': 'https://www.coindesk.com/arc/outboundfeeds/rss/',
        'cointelegraph': 'https://cointelegraph.com/rss',
        'theblock': 'https://www.theblock.co/rss.xml',
        'decrypt': 'https://decrypt.co/feed',
        'bitcoinmagazine': 'https://bitcoinmagazine.com/feed'
    }

    # High impact keywords
    HIGH_IMPACT_KEYWORDS = [
        'sec', 'etf', 'regulation', 'ban', 'hack', 'exploit', 'bankruptcy',
        'halving', 'fed', 'interest rate', 'crash', 'surge', 'whale',
        'blackrock', 'grayscale', 'binance', 'coinbase', 'lawsuit'
    ]

    MEDIUM_IMPACT_KEYWORDS = [
        'partnership', 'launch', 'upgrade', 'fork', 'airdrop', 'listing',
        'defi', 'nft', 'staking', 'yield', 'liquidity', 'volume'
    ]

    # Coin detection patterns
    COIN_PATTERNS = {
        'BTC': r'\b(bitcoin|btc)\b',
        'ETH': r'\b(ethereum|eth|ether)\b',
        'SOL': r'\b(solana|sol)\b',
        'XRP': r'\b(ripple|xrp)\b',
        'ADA': r'\b(cardano|ada)\b',
        'DOGE': r'\b(dogecoin|doge)\b',
        'MATIC': r'\b(polygon|matic)\b',
        'AVAX': r'\b(avalanche|avax)\b',
        'LINK': r'\b(chainlink|link)\b',
        'DOT': r'\b(polkadot|dot)\b'
    }

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', 'data', 'crypto_news_cache'
        )
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info("CryptoNewsCollector initialized")

    def fetch_feed(self, source: str, url: str) -> List[CryptoNewsItem]:
        """Fetch and parse a single RSS feed."""
        news_items = []

        try:
            feed = feedparser.parse(url)

            for entry in feed.entries[:20]:  # Last 20 items
                # Parse date
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    published = datetime(*entry.published_parsed[:6])
                else:
                    published = datetime.now()

                # Get summary
                summary = ""
                if hasattr(entry, 'summary'):
                    # Clean HTML
                    summary = re.sub('<[^<]+?>', '', entry.summary)[:500]

                item = CryptoNewsItem(
                    title=entry.get('title', ''),
                    source=source,
                    published=published,
                    summary=summary,
                    link=entry.get('link', '')
                )

                # Analyze
                self._analyze_item(item)
                news_items.append(item)

        except Exception as e:
            logger.warning(f"Error fetching {source}: {e}")

        return news_items

    def _analyze_item(self, item: CryptoNewsItem):
        """Analyze news item for sentiment, impact, and coins."""
        text = f"{item.title} {item.summary}".lower()

        # Detect mentioned coins
        for coin, pattern in self.COIN_PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                item.coins_mentioned.append(coin)

        # Detect impact level
        for keyword in self.HIGH_IMPACT_KEYWORDS:
            if keyword in text:
                item.impact = "HIGH"
                break
        else:
            for keyword in self.MEDIUM_IMPACT_KEYWORDS:
                if keyword in text:
                    item.impact = "MEDIUM"
                    break

        # Categorize
        if any(word in text for word in ['sec', 'regulation', 'lawsuit', 'ban']):
            item.categories.append('regulatory')
        if any(word in text for word in ['hack', 'exploit', 'vulnerability']):
            item.categories.append('security')
        if any(word in text for word in ['etf', 'blackrock', 'grayscale', 'institutional']):
            item.categories.append('institutional')
        if any(word in text for word in ['defi', 'yield', 'lending', 'borrowing']):
            item.categories.append('defi')
        if any(word in text for word in ['nft', 'metaverse', 'gaming']):
            item.categories.append('nft')
        if any(word in text for word in ['upgrade', 'fork', 'protocol']):
            item.categories.append('technical')

        # Sentiment analysis
        if HAS_TEXTBLOB:
            blob = TextBlob(item.title + " " + item.summary)
            item.sentiment = blob.sentiment.polarity
        else:
            # Simple keyword-based sentiment
            positive_words = ['surge', 'rally', 'bullish', 'gain', 'rise', 'approve', 'adoption', 'partnership']
            negative_words = ['crash', 'drop', 'bearish', 'loss', 'fall', 'reject', 'hack', 'ban', 'lawsuit']

            pos_count = sum(1 for w in positive_words if w in text)
            neg_count = sum(1 for w in negative_words if w in text)

            if pos_count + neg_count > 0:
                item.sentiment = (pos_count - neg_count) / (pos_count + neg_count)

    def collect_all(self, hours_back: int = 24) -> List[CryptoNewsItem]:
        """Collect news from all feeds."""
        all_news = []
        cutoff = datetime.now() - timedelta(hours=hours_back)

        for source, url in self.RSS_FEEDS.items():
            logger.info(f"Fetching {source}...")
            items = self.fetch_feed(source, url)
            # Filter by time
            items = [i for i in items if i.published >= cutoff]
            all_news.extend(items)
            logger.info(f"  Got {len(items)} recent items")

        # Sort by time
        all_news.sort(key=lambda x: x.published, reverse=True)
        return all_news

    def collect_for_coin(self, symbol: str, hours_back: int = 24) -> List[CryptoNewsItem]:
        """Collect news mentioning a specific coin."""
        all_news = self.collect_all(hours_back)
        return [n for n in all_news if symbol.upper() in n.coins_mentioned]

    def calculate_features(self, news: List[CryptoNewsItem], symbol: Optional[str] = None) -> Dict[str, float]:
        """
        Calculate trading features from news.
        """
        if symbol:
            news = [n for n in news if symbol.upper() in n.coins_mentioned]

        if not news:
            return {
                'crypto_news_count': 0,
                'crypto_news_sentiment': 0,
                'crypto_news_high_impact': 0,
                'crypto_news_regulatory': 0,
                'crypto_news_bullish': 0,
                'crypto_news_bearish': 0
            }

        features = {}

        # Count features
        features['crypto_news_count'] = len(news)
        features['crypto_news_high_impact'] = sum(1 for n in news if n.impact == "HIGH")
        features['crypto_news_medium_impact'] = sum(1 for n in news if n.impact == "MEDIUM")

        # Sentiment features
        sentiments = [n.sentiment for n in news]
        features['crypto_news_sentiment'] = sum(sentiments) / len(sentiments)
        features['crypto_news_sentiment_std'] = float(
            (sum((s - features['crypto_news_sentiment'])**2 for s in sentiments) / len(sentiments))**0.5
        )

        # Category counts
        features['crypto_news_regulatory'] = sum(1 for n in news if 'regulatory' in n.categories)
        features['crypto_news_security'] = sum(1 for n in news if 'security' in n.categories)
        features['crypto_news_institutional'] = sum(1 for n in news if 'institutional' in n.categories)
        features['crypto_news_defi'] = sum(1 for n in news if 'defi' in n.categories)
        features['crypto_news_technical'] = sum(1 for n in news if 'technical' in n.categories)

        # Binary signals
        features['crypto_news_bullish'] = 1 if features['crypto_news_sentiment'] > 0.2 else 0
        features['crypto_news_bearish'] = 1 if features['crypto_news_sentiment'] < -0.2 else 0
        features['crypto_news_high_risk'] = 1 if features['crypto_news_high_impact'] > 2 else 0

        # Regulatory risk (SEC, bans, etc.)
        features['crypto_regulatory_risk'] = min(1.0, features['crypto_news_regulatory'] / 3)

        return features

    def save_cache(self, news: List[CryptoNewsItem]):
        """Save news to cache."""
        cache_file = os.path.join(
            self.cache_dir,
            f"news_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        )
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump([n.to_dict() for n in news], f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    # Test collector
    collector = CryptoNewsCollector()

    print("Testing Crypto News Collector...")
    print("=" * 60)

    news = collector.collect_all(hours_back=48)
    print(f"\nTotal news items: {len(news)}")

    # Show high impact news
    high_impact = [n for n in news if n.impact == "HIGH"]
    print(f"\nHigh Impact News ({len(high_impact)}):")
    for n in high_impact[:5]:
        print(f"  [{n.source}] {n.title[:60]}...")
        print(f"    Sentiment: {n.sentiment:+.2f}, Coins: {n.coins_mentioned}")

    # Features for BTC
    print("\n--- BTC News Features ---")
    btc_features = collector.calculate_features(news, 'BTC')
    for k, v in btc_features.items():
        print(f"  {k}: {v:.4f}")

    # Features for ETH
    print("\n--- ETH News Features ---")
    eth_features = collector.calculate_features(news, 'ETH')
    for k, v in eth_features.items():
        print(f"  {k}: {v:.4f}")
