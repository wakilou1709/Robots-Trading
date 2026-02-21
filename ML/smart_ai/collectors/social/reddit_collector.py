"""
Reddit Sentiment Collector for Trading

Monitors key trading subreddits:
- r/cryptocurrency, r/bitcoin, r/ethereum (crypto)
- r/forex, r/wallstreetbets, r/stocks (forex/stocks)

Uses:
1. Reddit API via PRAW (if credentials available)
2. Pushshift API (free, historical data)
3. RSS feeds (free, no API needed)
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
    import praw
    HAS_PRAW = True
except ImportError:
    HAS_PRAW = False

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


class RedditSentimentCollector:
    """
    Collects and analyzes Reddit sentiment for trading signals.

    Features:
    - Subreddit sentiment tracking
    - Post volume analysis
    - Upvote/comment ratio analysis
    - Keyword frequency tracking
    """

    # Crypto subreddits
    CRYPTO_SUBREDDITS = [
        'cryptocurrency',
        'bitcoin',
        'ethereum',
        'cryptomarkets',
        'altcoin',
        'defi',
        'bitcoinmarkets'
    ]

    # Forex/trading subreddits
    FOREX_SUBREDDITS = [
        'forex',
        'wallstreetbets',
        'stocks',
        'trading',
        'daytrading',
        'options'
    ]

    # Keywords indicating bullish sentiment
    BULLISH_KEYWORDS = [
        'buy', 'long', 'bullish', 'moon', 'pump', 'breakout', 'ath',
        'accumulate', 'hodl', 'dip', 'discount', 'undervalued', 'rally',
        'gains', 'profit', 'green', 'up', 'higher', 'support', 'bottom',
        'reversal', '🚀', '💎', '🙌', 'diamond hands', 'to the moon'
    ]

    # Keywords indicating bearish sentiment
    BEARISH_KEYWORDS = [
        'sell', 'short', 'bearish', 'crash', 'dump', 'drop', 'dip',
        'overvalued', 'bubble', 'correction', 'loss', 'red', 'down',
        'lower', 'resistance', 'top', 'fear', 'panic', 'capitulation',
        'rekt', '📉', 'paper hands', 'rug pull', 'scam'
    ]

    def __init__(self, client_id: Optional[str] = None,
                 client_secret: Optional[str] = None,
                 user_agent: str = 'TradingBot/1.0',
                 cache_dir: Optional[str] = None):
        """
        Initialize Reddit collector.

        Args:
            client_id: Reddit API client ID
            client_secret: Reddit API client secret
            user_agent: User agent for API requests
            cache_dir: Directory for caching results
        """
        self.client_id = client_id
        self.client_secret = client_secret
        self.user_agent = user_agent

        # Initialize PRAW if credentials available
        self.reddit = None
        if HAS_PRAW and client_id and client_secret:
            try:
                self.reddit = praw.Reddit(
                    client_id=client_id,
                    client_secret=client_secret,
                    user_agent=user_agent
                )
                logger.info("Reddit API (PRAW) initialized")
            except Exception as e:
                logger.warning(f"Could not initialize PRAW: {e}")

        # Setup cache
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(__file__).parent.parent.parent / 'cache' / 'reddit'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Sentiment cache
        self._sentiment_cache: Dict[str, Dict] = {}
        self._last_fetch: Dict[str, datetime] = {}
        self._cache_ttl = 300  # 5 minutes

        # Initialize sentiment analyzer
        self._init_sentiment_analyzer()

        logger.info("RedditSentimentCollector initialized")

    def _init_sentiment_analyzer(self):
        """Initialize NLP sentiment analyzer."""
        self.sentiment_analyzer = None

        if HAS_TRANSFORMERS:
            try:
                self.sentiment_analyzer = pipeline(
                    "sentiment-analysis",
                    model="ProsusAI/finbert",
                    device=-1
                )
                logger.info("Using FinBERT for Reddit sentiment")
                return
            except Exception as e:
                logger.warning(f"Could not load FinBERT: {e}")

        if TextBlob:
            logger.info("Using TextBlob for Reddit sentiment")

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of text."""
        if not text:
            return {'score': 0.0, 'confidence': 0.0, 'label': 'neutral'}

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

                if polarity > 0.1:
                    label = 'positive'
                elif polarity < -0.1:
                    label = 'negative'
                else:
                    label = 'neutral'

                return {
                    'score': polarity,
                    'confidence': 1 - blob.sentiment.subjectivity,
                    'label': label
                }
            except Exception:
                pass

        # Keyword-based fallback
        return self._keyword_sentiment(text)

    def _keyword_sentiment(self, text: str) -> Dict[str, float]:
        """Keyword-based sentiment analysis."""
        text_lower = text.lower()

        bullish_count = sum(1 for word in self.BULLISH_KEYWORDS if word in text_lower)
        bearish_count = sum(1 for word in self.BEARISH_KEYWORDS if word in text_lower)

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
        """Clean text for analysis."""
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'/u/\w+|/r/\w+', '', text)
        text = re.sub(r'\[.*?\]\(.*?\)', '', text)  # Remove markdown links
        text = re.sub(r'[^\w\s#$]', ' ', text)
        text = ' '.join(text.split())
        return text

    def _fetch_from_praw(self, subreddit: str, limit: int = 50) -> List[Dict]:
        """Fetch posts using PRAW."""
        if not self.reddit:
            return []

        posts = []
        try:
            sub = self.reddit.subreddit(subreddit)

            for post in sub.hot(limit=limit):
                posts.append({
                    'title': post.title,
                    'text': post.selftext[:1000] if post.selftext else '',
                    'score': post.score,
                    'upvote_ratio': post.upvote_ratio,
                    'num_comments': post.num_comments,
                    'created_utc': datetime.fromtimestamp(post.created_utc).isoformat(),
                    'source': 'praw'
                })
        except Exception as e:
            logger.warning(f"PRAW fetch error for r/{subreddit}: {e}")

        return posts

    def _fetch_from_rss(self, subreddit: str, limit: int = 25) -> List[Dict]:
        """Fetch posts using RSS feed (no API needed)."""
        if not requests:
            return []

        posts = []
        try:
            url = f"https://www.reddit.com/r/{subreddit}/hot.json"
            headers = {'User-Agent': self.user_agent}

            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code == 200:
                data = response.json()

                for child in data.get('data', {}).get('children', [])[:limit]:
                    post_data = child.get('data', {})
                    posts.append({
                        'title': post_data.get('title', ''),
                        'text': post_data.get('selftext', '')[:1000],
                        'score': post_data.get('score', 0),
                        'upvote_ratio': post_data.get('upvote_ratio', 0.5),
                        'num_comments': post_data.get('num_comments', 0),
                        'created_utc': datetime.fromtimestamp(
                            post_data.get('created_utc', time.time())
                        ).isoformat(),
                        'source': 'json'
                    })
            elif response.status_code == 429:
                logger.warning("Reddit rate limit reached")
                time.sleep(60)
            else:
                logger.warning(f"Reddit JSON error: {response.status_code}")

        except Exception as e:
            logger.warning(f"Reddit RSS fetch error: {e}")

        return posts

    def get_subreddit_sentiment(self, subreddit: str) -> Dict[str, Any]:
        """
        Get sentiment for a specific subreddit.

        Args:
            subreddit: Subreddit name (without r/)

        Returns:
            Dict with sentiment metrics
        """
        cache_key = f"sub_{subreddit}"

        # Check cache
        if cache_key in self._sentiment_cache:
            if cache_key in self._last_fetch:
                age = (datetime.now() - self._last_fetch[cache_key]).total_seconds()
                if age < self._cache_ttl:
                    return self._sentiment_cache[cache_key]

        # Fetch posts
        posts = self._fetch_from_praw(subreddit, limit=50)
        if len(posts) < 10:
            posts.extend(self._fetch_from_rss(subreddit, limit=25))

        # Analyze sentiment
        sentiments = []
        engagement_scores = []

        for post in posts:
            combined_text = f"{post['title']} {post['text']}"
            sentiment = self._analyze_sentiment(combined_text)

            # Weight by engagement
            engagement = (post.get('score', 0) + post.get('num_comments', 0) * 2) / 100
            engagement = min(engagement, 5.0)

            sentiment['engagement'] = engagement
            sentiments.append(sentiment)
            engagement_scores.append(engagement)

        # Calculate weighted sentiment
        if sentiments:
            total_engagement = sum(engagement_scores) or 1
            weighted_score = sum(s['score'] * s['engagement'] for s in sentiments) / total_engagement
            avg_confidence = sum(s['confidence'] for s in sentiments) / len(sentiments)

            positive_count = sum(1 for s in sentiments if s['label'] == 'positive')
            negative_count = sum(1 for s in sentiments if s['label'] == 'negative')

            bullish_ratio = positive_count / len(sentiments)
            bearish_ratio = negative_count / len(sentiments)
        else:
            weighted_score = avg_confidence = 0.0
            positive_count = negative_count = 0
            bullish_ratio = bearish_ratio = 0.0

        result = {
            'subreddit': subreddit,
            'timestamp': datetime.now().isoformat(),
            'post_count': len(posts),
            'sentiment_score': weighted_score,
            'confidence': avg_confidence,
            'bullish_ratio': bullish_ratio,
            'bearish_ratio': bearish_ratio,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'avg_engagement': sum(engagement_scores) / len(engagement_scores) if engagement_scores else 0,
            'signal': 'bullish' if weighted_score > 0.15 else ('bearish' if weighted_score < -0.15 else 'neutral')
        }

        # Cache
        self._sentiment_cache[cache_key] = result
        self._last_fetch[cache_key] = datetime.now()

        return result

    def get_market_sentiment(self, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get aggregated sentiment across relevant subreddits.

        Args:
            market: 'crypto' or 'forex'

        Returns:
            Dict with market-wide sentiment
        """
        subreddits = self.CRYPTO_SUBREDDITS if market == 'crypto' else self.FOREX_SUBREDDITS

        all_sentiments = []
        subreddit_results = {}

        for subreddit in subreddits[:5]:  # Limit to avoid rate limits
            result = self.get_subreddit_sentiment(subreddit)
            subreddit_results[subreddit] = result

            if result['post_count'] > 0:
                all_sentiments.append({
                    'score': result['sentiment_score'],
                    'weight': result['avg_engagement'] * result['post_count']
                })

            time.sleep(1)  # Rate limiting

        # Weighted average
        if all_sentiments:
            total_weight = sum(s['weight'] for s in all_sentiments) or 1
            weighted_score = sum(s['score'] * s['weight'] for s in all_sentiments) / total_weight
        else:
            weighted_score = 0.0

        return {
            'market': market,
            'timestamp': datetime.now().isoformat(),
            'subreddit_count': len(subreddit_results),
            'sentiment_score': weighted_score,
            'subreddits': subreddit_results,
            'most_bullish': max(subreddit_results.items(),
                               key=lambda x: x[1]['sentiment_score'])[0] if subreddit_results else None,
            'most_bearish': min(subreddit_results.items(),
                               key=lambda x: x[1]['sentiment_score'])[0] if subreddit_results else None,
            'signal': 'bullish' if weighted_score > 0.1 else ('bearish' if weighted_score < -0.1 else 'neutral')
        }

    def get_symbol_mentions(self, symbol: str, market: str = 'crypto') -> Dict[str, Any]:
        """
        Track mentions of a specific symbol across subreddits.

        Args:
            symbol: Trading symbol (e.g., 'BTC', 'EURUSD')
            market: 'crypto' or 'forex'

        Returns:
            Dict with mention metrics
        """
        subreddits = self.CRYPTO_SUBREDDITS[:3] if market == 'crypto' else self.FOREX_SUBREDDITS[:3]

        mentions = []
        total_mentions = 0
        total_engagement = 0

        symbol_patterns = [
            symbol.upper(),
            symbol.lower(),
            f"${symbol}",
            f"#{symbol}"
        ]

        if symbol.upper() == 'BTC':
            symbol_patterns.extend(['bitcoin', 'Bitcoin', 'BITCOIN'])
        elif symbol.upper() == 'ETH':
            symbol_patterns.extend(['ethereum', 'Ethereum', 'ETHEREUM'])

        for subreddit in subreddits:
            posts = self._fetch_from_rss(subreddit, limit=50)

            for post in posts:
                text = f"{post['title']} {post['text']}"

                if any(pattern in text for pattern in symbol_patterns):
                    sentiment = self._analyze_sentiment(text)
                    mentions.append({
                        'subreddit': subreddit,
                        'title': post['title'][:100],
                        'sentiment': sentiment['score'],
                        'engagement': post.get('score', 0) + post.get('num_comments', 0)
                    })
                    total_mentions += 1
                    total_engagement += post.get('score', 0) + post.get('num_comments', 0)

            time.sleep(1)

        # Calculate average sentiment
        if mentions:
            avg_sentiment = sum(m['sentiment'] for m in mentions) / len(mentions)
        else:
            avg_sentiment = 0.0

        return {
            'symbol': symbol,
            'market': market,
            'timestamp': datetime.now().isoformat(),
            'total_mentions': total_mentions,
            'total_engagement': total_engagement,
            'avg_sentiment': avg_sentiment,
            'top_mentions': sorted(mentions, key=lambda x: x['engagement'], reverse=True)[:5],
            'mention_velocity': total_mentions / len(subreddits),
            'signal': 'bullish' if avg_sentiment > 0.15 else ('bearish' if avg_sentiment < -0.15 else 'neutral')
        }

    def get_wsb_sentiment(self) -> Dict[str, Any]:
        """
        Get WallStreetBets specific sentiment (FOMO/Fear indicator).

        Returns:
            Dict with WSB-specific metrics
        """
        result = self.get_subreddit_sentiment('wallstreetbets')

        # WSB-specific keywords
        posts = self._fetch_from_rss('wallstreetbets', limit=50)

        fomo_count = 0
        fear_count = 0
        yolo_count = 0
        diamond_hands = 0
        paper_hands = 0

        fomo_keywords = ['fomo', 'buy', 'moon', 'calls', 'yolo', '🚀', 'tendies']
        fear_keywords = ['puts', 'crash', 'sell', 'bear', 'dump', 'rug', 'rekt']

        for post in posts:
            text = f"{post['title']} {post['text']}".lower()

            if any(kw in text for kw in fomo_keywords):
                fomo_count += 1
            if any(kw in text for kw in fear_keywords):
                fear_count += 1
            if 'yolo' in text:
                yolo_count += 1
            if 'diamond' in text or '💎' in text:
                diamond_hands += 1
            if 'paper' in text:
                paper_hands += 1

        total = len(posts) or 1

        result['wsb_metrics'] = {
            'fomo_ratio': fomo_count / total,
            'fear_ratio': fear_count / total,
            'yolo_count': yolo_count,
            'diamond_hands': diamond_hands,
            'paper_hands': paper_hands,
            'greed_index': (fomo_count - fear_count) / total
        }

        return result

    def generate_features(self, symbol: str, market: str = 'crypto') -> Dict[str, float]:
        """
        Generate features for ML model.

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict of feature name -> value
        """
        # Get market-wide sentiment
        market_sentiment = self.get_market_sentiment(market)

        # Get symbol-specific mentions
        symbol_mentions = self.get_symbol_mentions(symbol, market)

        features = {
            'reddit_market_sentiment': market_sentiment['sentiment_score'],
            'reddit_symbol_sentiment': symbol_mentions['avg_sentiment'],
            'reddit_mention_count': min(symbol_mentions['total_mentions'] / 50, 1.0),
            'reddit_mention_velocity': min(symbol_mentions['mention_velocity'] / 10, 1.0),
            'reddit_engagement': min(symbol_mentions['total_engagement'] / 1000, 1.0),
            'reddit_bullish_signal': 1 if market_sentiment['signal'] == 'bullish' else 0,
            'reddit_bearish_signal': 1 if market_sentiment['signal'] == 'bearish' else 0,
            'reddit_sentiment_extreme': 1 if abs(market_sentiment['sentiment_score']) > 0.4 else 0
        }

        # Add WSB features for stocks/forex
        if market in ['forex', 'stocks']:
            wsb = self.get_wsb_sentiment()
            features['reddit_wsb_greed'] = wsb['wsb_metrics']['greed_index']
            features['reddit_wsb_fomo'] = wsb['wsb_metrics']['fomo_ratio']
            features['reddit_wsb_fear'] = wsb['wsb_metrics']['fear_ratio']

        return features


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    collector = RedditSentimentCollector()

    # Test crypto sentiment
    print("\n=== Crypto Market Sentiment ===")
    crypto = collector.get_market_sentiment('crypto')
    print(f"Score: {crypto['sentiment_score']:.3f}")
    print(f"Signal: {crypto['signal']}")

    # Test symbol mentions
    print("\n=== BTC Mentions ===")
    btc = collector.get_symbol_mentions('BTC', 'crypto')
    print(f"Mentions: {btc['total_mentions']}")
    print(f"Sentiment: {btc['avg_sentiment']:.3f}")

    # Test features
    print("\n=== Features ===")
    features = collector.generate_features('BTC', 'crypto')
    for name, value in features.items():
        print(f"  {name}: {value:.4f}")
