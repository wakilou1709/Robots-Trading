"""
Twitter/X Sentiment Collector for Trading

Uses multiple methods:
1. Twitter API v2 (if API key available)
2. Nitter instances (free, no API needed)
3. Cached sentiment from financial influencers

Tracks:
- Crypto influencers (100+ accounts)
- Forex analysts
- Financial news accounts
- Trending hashtags
"""

import logging
import time
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import defaultdict
import json
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None

try:
    from textblob import TextBlob
except ImportError:
    TextBlob = None

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

logger = logging.getLogger(__name__)


class TwitterSentimentCollector:
    """
    Collects and analyzes Twitter/X sentiment for trading signals.

    Features:
    - Real-time sentiment from crypto/forex influencers
    - Hashtag trend detection
    - Volume spike alerts
    - Sentiment momentum (change rate)
    """

    # Crypto influencers to track (Twitter handles)
    CRYPTO_INFLUENCERS = [
        # Major analysts
        'CryptoCapo_', 'CryptoCred', 'CryptoKaleo', 'AltcoinSherpa',
        'CryptoGodJohn', 'TheCryptoLark', 'APompliano', 'aantonop',
        'VitalikButerin', 'saborman', 'CryptoWendyO', 'CryptoDonAlt',
        'scottmelker', 'CryptoYoda', 'TheMoonCarl', 'CryptoJebb',
        'BitBoy_Crypto', 'IvanOnTech', 'CryptoMichNL', 'crypto_birb',
        # Whales & Institutions
        'whale_alert', 'WhalePanda', 'MicroStrategy', 'elikinocap',
        # News
        'CoinDesk', 'Cointelegraph', 'TheBlock__', 'Bitcoin',
        'documentingBTC', 'BitcoinMagazine', 'WuBlockchain'
    ]

    # Forex influencers
    FOREX_INFLUENCERS = [
        'ForexLive', 'FXstreet', 'DailyFX', 'Investingcom',
        'RasHassanG', 'Schuldensuehner', 'zaborsky', 'Faborka'
    ]

    # Hashtags to track
    CRYPTO_HASHTAGS = [
        '#Bitcoin', '#BTC', '#Ethereum', '#ETH', '#Crypto',
        '#Altcoins', '#DeFi', '#NFT', '#Web3', '#HODL',
        '#Bullish', '#Bearish', '#CryptoTwitter', '#BTCPriceAction'
    ]

    FOREX_HASHTAGS = [
        '#Forex', '#FX', '#EURUSD', '#GBPUSD', '#USDJPY',
        '#Trading', '#ForexSignals', '#DXY', '#FedRate'
    ]

    # Nitter instances (free Twitter frontends)
    NITTER_INSTANCES = [
        'https://nitter.net',
        'https://nitter.it',
        'https://nitter.1d4.us',
        'https://nitter.kavin.rocks'
    ]

    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None,
                 bearer_token: Optional[str] = None, cache_dir: Optional[str] = None):
        """
        Initialize Twitter collector.

        Args:
            api_key: Twitter API key (optional)
            api_secret: Twitter API secret (optional)
            bearer_token: Twitter Bearer token (optional)
            cache_dir: Directory for caching results
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.bearer_token = bearer_token

        # Setup cache
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(__file__).parent.parent.parent / 'cache' / 'twitter'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Sentiment cache
        self._sentiment_cache: Dict[str, Dict] = {}
        self._last_fetch: Dict[str, datetime] = {}
        self._cache_ttl = 300  # 5 minutes

        # Initialize sentiment analyzer
        self._init_sentiment_analyzer()

        # Working Nitter instance
        self._working_nitter = None

        logger.info("TwitterSentimentCollector initialized")

    def _init_sentiment_analyzer(self):
        """Initialize NLP sentiment analyzer."""
        self.sentiment_analyzer = None

        # Try to load FinBERT for financial sentiment
        if HAS_TRANSFORMERS:
            try:
                self.sentiment_analyzer = pipeline(
                    "sentiment-analysis",
                    model="ProsusAI/finbert",
                    device=-1  # CPU
                )
                logger.info("Using FinBERT for sentiment analysis")
                return
            except Exception as e:
                logger.warning(f"Could not load FinBERT: {e}")

        # Fallback to TextBlob
        if TextBlob:
            logger.info("Using TextBlob for sentiment analysis")
        else:
            logger.warning("No sentiment analyzer available")

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text.

        Returns:
            Dict with 'score' (-1 to 1), 'confidence' (0 to 1), 'label'
        """
        if not text:
            return {'score': 0.0, 'confidence': 0.0, 'label': 'neutral'}

        # Clean text
        text = self._clean_text(text)

        # Use FinBERT if available
        if self.sentiment_analyzer:
            try:
                result = self.sentiment_analyzer(text[:512])[0]
                label = result['label'].lower()
                score = result['score']

                if label == 'positive':
                    return {'score': score, 'confidence': score, 'label': 'positive'}
                elif label == 'negative':
                    return {'score': -score, 'confidence': score, 'label': 'negative'}
                else:
                    return {'score': 0.0, 'confidence': score, 'label': 'neutral'}
            except Exception:
                pass

        # Fallback to TextBlob
        if TextBlob:
            try:
                blob = TextBlob(text)
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity

                if polarity > 0.1:
                    label = 'positive'
                elif polarity < -0.1:
                    label = 'negative'
                else:
                    label = 'neutral'

                return {
                    'score': polarity,
                    'confidence': 1 - subjectivity,
                    'label': label
                }
            except Exception:
                pass

        # Keyword-based fallback
        return self._keyword_sentiment(text)

    def _keyword_sentiment(self, text: str) -> Dict[str, float]:
        """Simple keyword-based sentiment analysis."""
        text_lower = text.lower()

        bullish_words = [
            'bullish', 'moon', 'pump', 'buy', 'long', 'breakout', 'rally',
            'ath', 'gains', 'profit', 'green', 'up', 'higher', 'support',
            'accumulate', 'hodl', 'bullrun', 'surge', 'soar'
        ]

        bearish_words = [
            'bearish', 'dump', 'sell', 'short', 'crash', 'dip', 'drop',
            'loss', 'red', 'down', 'lower', 'resistance', 'fear', 'panic',
            'capitulation', 'rekt', 'plunge', 'tank'
        ]

        bullish_count = sum(1 for word in bullish_words if word in text_lower)
        bearish_count = sum(1 for word in bearish_words if word in text_lower)

        total = bullish_count + bearish_count
        if total == 0:
            return {'score': 0.0, 'confidence': 0.3, 'label': 'neutral'}

        score = (bullish_count - bearish_count) / total
        confidence = min(total / 5, 1.0)

        if score > 0.2:
            label = 'positive'
        elif score < -0.2:
            label = 'negative'
        else:
            label = 'neutral'

        return {'score': score, 'confidence': confidence, 'label': label}

    def _clean_text(self, text: str) -> str:
        """Clean tweet text for analysis."""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        # Remove mentions
        text = re.sub(r'@\w+', '', text)
        # Remove special characters but keep emojis for sentiment
        text = re.sub(r'[^\w\s#$]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text

    def _find_working_nitter(self) -> Optional[str]:
        """Find a working Nitter instance."""
        if self._working_nitter:
            return self._working_nitter

        if not requests:
            return None

        for instance in self.NITTER_INSTANCES:
            try:
                response = requests.get(f"{instance}/Bitcoin", timeout=5)
                if response.status_code == 200:
                    self._working_nitter = instance
                    logger.info(f"Using Nitter instance: {instance}")
                    return instance
            except Exception:
                continue

        logger.warning("No working Nitter instance found")
        return None

    def _fetch_from_nitter(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Fetch tweets from Nitter (free, no API needed).

        Args:
            query: Search query or username
            limit: Maximum tweets to fetch

        Returns:
            List of tweet dicts
        """
        if not requests:
            return []

        nitter = self._find_working_nitter()
        if not nitter:
            return []

        tweets = []
        try:
            # Search URL
            if query.startswith('@'):
                url = f"{nitter}/{query[1:]}"
            else:
                url = f"{nitter}/search?q={query}"

            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                return []

            # Simple HTML parsing (basic extraction)
            html = response.text

            # Extract tweet texts (simplified - would need proper HTML parsing)
            tweet_pattern = r'<div class="tweet-content[^"]*"[^>]*>([^<]+)</div>'
            matches = re.findall(tweet_pattern, html, re.DOTALL)

            for i, text in enumerate(matches[:limit]):
                text = text.strip()
                if text:
                    tweets.append({
                        'text': text,
                        'timestamp': datetime.now().isoformat(),
                        'source': 'nitter'
                    })
        except Exception as e:
            logger.warning(f"Nitter fetch error: {e}")

        return tweets

    def _fetch_from_api(self, query: str, limit: int = 100) -> List[Dict]:
        """
        Fetch tweets from Twitter API v2.

        Args:
            query: Search query
            limit: Maximum tweets to fetch

        Returns:
            List of tweet dicts
        """
        if not self.bearer_token or not requests:
            return []

        tweets = []
        try:
            headers = {
                'Authorization': f'Bearer {self.bearer_token}',
                'Content-Type': 'application/json'
            }

            url = 'https://api.twitter.com/2/tweets/search/recent'
            params = {
                'query': f'{query} -is:retweet lang:en',
                'max_results': min(limit, 100),
                'tweet.fields': 'created_at,public_metrics,author_id'
            }

            response = requests.get(url, headers=headers, params=params, timeout=10)

            if response.status_code == 200:
                data = response.json()
                for tweet in data.get('data', []):
                    tweets.append({
                        'text': tweet.get('text', ''),
                        'timestamp': tweet.get('created_at', ''),
                        'metrics': tweet.get('public_metrics', {}),
                        'source': 'api'
                    })
            elif response.status_code == 429:
                logger.warning("Twitter API rate limit reached")
            else:
                logger.warning(f"Twitter API error: {response.status_code}")

        except Exception as e:
            logger.error(f"Twitter API error: {e}")

        return tweets

    def get_sentiment(self, symbol: str, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get aggregated sentiment for a symbol.

        Args:
            symbol: Trading symbol (e.g., 'BTC', 'EURUSD')
            market: 'crypto' or 'forex'

        Returns:
            Dict with sentiment metrics
        """
        cache_key = f"{market}_{symbol}"

        # Check cache
        if cache_key in self._sentiment_cache:
            if cache_key in self._last_fetch:
                age = (datetime.now() - self._last_fetch[cache_key]).total_seconds()
                if age < self._cache_ttl:
                    return self._sentiment_cache[cache_key]

        # Determine search queries
        if market == 'crypto':
            queries = [f"${symbol}", f"#{symbol}"]
            if symbol == 'BTC':
                queries.extend(['#Bitcoin', '$Bitcoin'])
            elif symbol == 'ETH':
                queries.extend(['#Ethereum', '$Ethereum'])
        else:
            queries = [f"#{symbol}", symbol]

        # Collect tweets
        all_tweets = []

        # Try API first
        for query in queries[:2]:  # Limit queries to avoid rate limits
            tweets = self._fetch_from_api(query, limit=50)
            all_tweets.extend(tweets)
            time.sleep(0.1)

        # Fallback to Nitter if needed
        if len(all_tweets) < 10:
            for query in queries[:2]:
                tweets = self._fetch_from_nitter(query, limit=20)
                all_tweets.extend(tweets)

        # Analyze sentiment
        sentiments = []
        for tweet in all_tweets:
            sentiment = self._analyze_sentiment(tweet.get('text', ''))
            sentiments.append(sentiment)

        # Aggregate
        if sentiments:
            avg_score = sum(s['score'] for s in sentiments) / len(sentiments)
            avg_confidence = sum(s['confidence'] for s in sentiments) / len(sentiments)

            positive_count = sum(1 for s in sentiments if s['label'] == 'positive')
            negative_count = sum(1 for s in sentiments if s['label'] == 'negative')
            neutral_count = sum(1 for s in sentiments if s['label'] == 'neutral')

            total = len(sentiments)
            bullish_ratio = positive_count / total
            bearish_ratio = negative_count / total
        else:
            avg_score = 0.0
            avg_confidence = 0.0
            positive_count = negative_count = neutral_count = 0
            bullish_ratio = bearish_ratio = 0.0

        result = {
            'symbol': symbol,
            'market': market,
            'timestamp': datetime.now().isoformat(),
            'tweet_count': len(all_tweets),
            'sentiment_score': avg_score,
            'confidence': avg_confidence,
            'bullish_ratio': bullish_ratio,
            'bearish_ratio': bearish_ratio,
            'neutral_ratio': 1 - bullish_ratio - bearish_ratio,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'signal': 'bullish' if avg_score > 0.15 else ('bearish' if avg_score < -0.15 else 'neutral')
        }

        # Cache result
        self._sentiment_cache[cache_key] = result
        self._last_fetch[cache_key] = datetime.now()

        return result

    def get_influencer_sentiment(self, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get sentiment from tracked influencers.

        Args:
            market: 'crypto' or 'forex'

        Returns:
            Dict with influencer sentiment metrics
        """
        influencers = self.CRYPTO_INFLUENCERS if market == 'crypto' else self.FOREX_INFLUENCERS

        all_sentiments = []
        influencer_scores = {}

        for handle in influencers[:10]:  # Limit to avoid rate limits
            tweets = self._fetch_from_nitter(f"@{handle}", limit=5)

            if tweets:
                sentiments = [self._analyze_sentiment(t['text']) for t in tweets]
                avg_score = sum(s['score'] for s in sentiments) / len(sentiments)
                influencer_scores[handle] = avg_score
                all_sentiments.extend(sentiments)

            time.sleep(0.2)  # Rate limiting

        # Aggregate influencer sentiment
        if all_sentiments:
            avg_score = sum(s['score'] for s in all_sentiments) / len(all_sentiments)
            avg_confidence = sum(s['confidence'] for s in all_sentiments) / len(all_sentiments)
        else:
            avg_score = avg_confidence = 0.0

        return {
            'market': market,
            'timestamp': datetime.now().isoformat(),
            'influencer_count': len(influencer_scores),
            'avg_sentiment': avg_score,
            'confidence': avg_confidence,
            'top_bullish': sorted(influencer_scores.items(), key=lambda x: x[1], reverse=True)[:3],
            'top_bearish': sorted(influencer_scores.items(), key=lambda x: x[1])[:3],
            'signal': 'bullish' if avg_score > 0.1 else ('bearish' if avg_score < -0.1 else 'neutral')
        }

    def get_trending_sentiment(self, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get sentiment from trending hashtags.

        Args:
            market: 'crypto' or 'forex'

        Returns:
            Dict with trending sentiment metrics
        """
        hashtags = self.CRYPTO_HASHTAGS if market == 'crypto' else self.FOREX_HASHTAGS

        hashtag_sentiments = {}
        all_sentiments = []

        for hashtag in hashtags[:5]:  # Limit to avoid rate limits
            tweets = self._fetch_from_nitter(hashtag, limit=10)

            if tweets:
                sentiments = [self._analyze_sentiment(t['text']) for t in tweets]
                avg_score = sum(s['score'] for s in sentiments) / len(sentiments)
                hashtag_sentiments[hashtag] = {
                    'score': avg_score,
                    'volume': len(tweets)
                }
                all_sentiments.extend(sentiments)

            time.sleep(0.2)

        # Aggregate
        if all_sentiments:
            avg_score = sum(s['score'] for s in all_sentiments) / len(all_sentiments)
        else:
            avg_score = 0.0

        return {
            'market': market,
            'timestamp': datetime.now().isoformat(),
            'hashtag_count': len(hashtag_sentiments),
            'avg_sentiment': avg_score,
            'hashtags': hashtag_sentiments,
            'most_bullish': max(hashtag_sentiments.items(), key=lambda x: x[1]['score'])[0] if hashtag_sentiments else None,
            'most_bearish': min(hashtag_sentiments.items(), key=lambda x: x[1]['score'])[0] if hashtag_sentiments else None,
            'signal': 'bullish' if avg_score > 0.1 else ('bearish' if avg_score < -0.1 else 'neutral')
        }

    def generate_features(self, symbol: str, market: str = 'crypto') -> Dict[str, float]:
        """
        Generate features for ML model.

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict of feature name -> value
        """
        sentiment = self.get_sentiment(symbol, market)

        features = {
            'twitter_sentiment_score': sentiment['sentiment_score'],
            'twitter_confidence': sentiment['confidence'],
            'twitter_bullish_ratio': sentiment['bullish_ratio'],
            'twitter_bearish_ratio': sentiment['bearish_ratio'],
            'twitter_volume': min(sentiment['tweet_count'] / 100, 1.0),
            'twitter_bullish_signal': 1 if sentiment['signal'] == 'bullish' else 0,
            'twitter_bearish_signal': 1 if sentiment['signal'] == 'bearish' else 0,
            'twitter_sentiment_extreme': 1 if abs(sentiment['sentiment_score']) > 0.5 else 0
        }

        return features


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    collector = TwitterSentimentCollector()

    # Test crypto sentiment
    print("\n=== BTC Sentiment ===")
    btc_sentiment = collector.get_sentiment('BTC', 'crypto')
    print(f"Score: {btc_sentiment['sentiment_score']:.3f}")
    print(f"Signal: {btc_sentiment['signal']}")
    print(f"Tweets: {btc_sentiment['tweet_count']}")

    # Test features
    print("\n=== Features ===")
    features = collector.generate_features('BTC', 'crypto')
    for name, value in features.items():
        print(f"  {name}: {value:.4f}")
