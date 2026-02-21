"""
News Collector - Collects news and sentiment data from multiple sources
Sources: NewsAPI, FXStreet RSS, ForexLive RSS, DailyFX RSS
"""

import logging
import re
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import hashlib

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

from .base_collector import BaseCollector, DataBuffer

logger = logging.getLogger(__name__)


# Currency keywords for relevance detection
CURRENCY_KEYWORDS = {
    'USD': ['usd', 'dollar', 'fed', 'federal reserve', 'powell', 'fomc', 'us economy', 'american'],
    'EUR': ['eur', 'euro', 'ecb', 'lagarde', 'eurozone', 'european central bank', 'germany', 'france'],
    'GBP': ['gbp', 'pound', 'sterling', 'boe', 'bank of england', 'uk', 'britain', 'bailey'],
    'JPY': ['jpy', 'yen', 'boj', 'bank of japan', 'japan', 'kuroda', 'ueda'],
    'AUD': ['aud', 'aussie', 'rba', 'reserve bank of australia', 'australia'],
    'CAD': ['cad', 'loonie', 'boc', 'bank of canada', 'canada', 'oil'],
    'CHF': ['chf', 'franc', 'snb', 'swiss national bank', 'switzerland'],
    'NZD': ['nzd', 'kiwi', 'rbnz', 'reserve bank of new zealand', 'new zealand']
}

# RSS Feed URLs
RSS_FEEDS = {
    'fxstreet': 'https://www.fxstreet.com/rss/news',
    'forexlive': 'https://www.forexlive.com/feed',
    'dailyfx': 'https://www.dailyfx.com/feeds/market-news',
    'investing': 'https://www.investing.com/rss/news.rss'
}

# Sentiment keywords
BULLISH_KEYWORDS = [
    'surge', 'rally', 'jump', 'soar', 'rise', 'gain', 'bullish', 'hawkish',
    'strong', 'beat', 'exceed', 'growth', 'recovery', 'optimism', 'positive',
    'higher', 'improve', 'boom', 'advance', 'upgrade', 'outperform'
]

BEARISH_KEYWORDS = [
    'drop', 'fall', 'plunge', 'decline', 'sink', 'bearish', 'dovish',
    'weak', 'miss', 'disappoint', 'recession', 'crisis', 'concern', 'negative',
    'lower', 'worsen', 'crash', 'retreat', 'downgrade', 'underperform', 'slump'
]


class NewsCollector(BaseCollector):
    """
    Collects and analyzes forex news from multiple sources.
    Provides sentiment scores and relevance filtering per currency.
    """

    def __init__(self, api_key: Optional[str] = None,
                 update_interval: int = 300,
                 daily_api_limit: int = 100):
        """
        Initialize news collector.

        Args:
            api_key: NewsAPI key (optional)
            update_interval: Update interval in seconds (default: 5 min)
            daily_api_limit: Daily NewsAPI request limit
        """
        super().__init__('NewsCollector', update_interval)

        self.api_key = api_key
        self.daily_api_limit = daily_api_limit
        self.newsapi_base = 'https://newsapi.org/v2'

        # News buffer
        self._news_buffer = DataBuffer(maxlen=500)

        # Sentiment cache per symbol
        self._sentiment_cache: Dict[str, Dict] = {}

        # Track processed articles to avoid duplicates
        self._processed_ids: set = set()

        # Check dependencies
        if not HAS_FEEDPARSER:
            logger.warning("feedparser not installed - RSS feeds disabled")
        if not HAS_TEXTBLOB:
            logger.warning("textblob not installed - basic sentiment only")

    def _fetch_data(self, **kwargs) -> Dict[str, Any]:
        """Fetch news from all sources."""
        all_news = []

        # Fetch from RSS feeds (free, unlimited)
        if HAS_FEEDPARSER:
            for source, url in RSS_FEEDS.items():
                try:
                    news = self._fetch_rss(url, source)
                    all_news.extend(news)
                except Exception as e:
                    logger.warning(f"RSS fetch failed for {source}: {e}")

        # Fetch from NewsAPI (limited)
        if self.api_key and HAS_REQUESTS:
            if self._check_rate_limit(requests_per_minute=5, daily_limit=self.daily_api_limit):
                try:
                    news = self._fetch_newsapi()
                    all_news.extend(news)
                    self._record_request()
                except Exception as e:
                    logger.warning(f"NewsAPI fetch failed: {e}")

        # Process and deduplicate
        processed_news = self._process_news(all_news)

        # Update buffer
        for article in processed_news:
            self._news_buffer.append(article)

        # Update sentiment cache
        self._update_sentiment_cache(processed_news)

        return {
            'news_count': len(processed_news),
            'sources': list(set(n.get('source', 'unknown') for n in processed_news)),
            'timestamp': datetime.now().isoformat()
        }

    def _fetch_rss(self, url: str, source: str) -> List[Dict]:
        """Fetch news from RSS feed."""
        news = []

        try:
            feed = feedparser.parse(url)

            for entry in feed.entries[:20]:  # Limit to recent 20
                article = {
                    'id': self._generate_id(entry.get('link', entry.get('title', ''))),
                    'title': entry.get('title', ''),
                    'summary': entry.get('summary', entry.get('description', '')),
                    'link': entry.get('link', ''),
                    'source': source,
                    'published': self._parse_date(entry.get('published', '')),
                    'fetch_time': datetime.now()
                }
                news.append(article)

        except Exception as e:
            logger.error(f"RSS parse error for {source}: {e}")

        return news

    def _fetch_newsapi(self) -> List[Dict]:
        """Fetch news from NewsAPI."""
        news = []

        if not self.api_key:
            return news

        try:
            # Search for forex-related news
            params = {
                'q': 'forex OR currency OR "central bank" OR "interest rate"',
                'language': 'en',
                'sortBy': 'publishedAt',
                'pageSize': 20,
                'apiKey': self.api_key
            }

            response = requests.get(
                f'{self.newsapi_base}/everything',
                params=params,
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                for article in data.get('articles', []):
                    news.append({
                        'id': self._generate_id(article.get('url', '')),
                        'title': article.get('title', ''),
                        'summary': article.get('description', ''),
                        'link': article.get('url', ''),
                        'source': 'newsapi',
                        'published': self._parse_date(article.get('publishedAt', '')),
                        'fetch_time': datetime.now()
                    })
            else:
                logger.warning(f"NewsAPI response: {response.status_code}")

        except Exception as e:
            logger.error(f"NewsAPI error: {e}")

        return news

    def _process_news(self, news: List[Dict]) -> List[Dict]:
        """Process and enrich news articles."""
        processed = []

        for article in news:
            article_id = article.get('id')

            # Skip duplicates
            if article_id in self._processed_ids:
                continue
            self._processed_ids.add(article_id)

            # Clean up old IDs (keep last 1000)
            if len(self._processed_ids) > 1000:
                self._processed_ids = set(list(self._processed_ids)[-500:])

            # Analyze sentiment
            text = f"{article.get('title', '')} {article.get('summary', '')}"
            article['sentiment'] = self._analyze_sentiment(text)

            # Detect relevant currencies
            article['currencies'] = self._detect_currencies(text)

            # Calculate impact score
            article['impact_score'] = self._calculate_impact(article)

            processed.append(article)

        return processed

    def _analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text.

        Returns:
            Dict with 'polarity' (-1 to 1), 'subjectivity' (0 to 1), 'confidence'
        """
        text_lower = text.lower()

        # Count keyword matches
        bullish_count = sum(1 for kw in BULLISH_KEYWORDS if kw in text_lower)
        bearish_count = sum(1 for kw in BEARISH_KEYWORDS if kw in text_lower)

        # Basic keyword-based sentiment
        keyword_sentiment = 0.0
        total_keywords = bullish_count + bearish_count
        if total_keywords > 0:
            keyword_sentiment = (bullish_count - bearish_count) / total_keywords

        # Use TextBlob if available for more nuanced analysis
        if HAS_TEXTBLOB:
            try:
                blob = TextBlob(text)
                textblob_polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity

                # Combine keyword and TextBlob sentiment
                polarity = 0.6 * keyword_sentiment + 0.4 * textblob_polarity

                return {
                    'polarity': round(polarity, 3),
                    'subjectivity': round(subjectivity, 3),
                    'confidence': round(min(1.0, total_keywords / 3 + 0.3), 3)
                }
            except:
                pass

        # Fallback to keyword-only
        return {
            'polarity': round(keyword_sentiment, 3),
            'subjectivity': 0.5,
            'confidence': round(min(1.0, total_keywords / 3), 3)
        }

    def _detect_currencies(self, text: str) -> List[str]:
        """Detect which currencies are mentioned in text."""
        text_lower = text.lower()
        detected = []

        for currency, keywords in CURRENCY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    detected.append(currency)
                    break

        return list(set(detected))

    def _calculate_impact(self, article: Dict) -> float:
        """Calculate news impact score (0-1)."""
        score = 0.3  # Base score

        # Sentiment strength increases impact
        sentiment = article.get('sentiment', {})
        score += abs(sentiment.get('polarity', 0)) * 0.3

        # Multiple currencies increases impact
        currencies = article.get('currencies', [])
        score += min(0.2, len(currencies) * 0.1)

        # Confidence affects impact
        score += sentiment.get('confidence', 0) * 0.2

        return round(min(1.0, score), 3)

    def _update_sentiment_cache(self, news: List[Dict]):
        """Update sentiment cache for each currency pair."""
        # Get recent news (last hour)
        recent = self._news_buffer.get_recent(seconds=3600)

        for currency in CURRENCY_KEYWORDS.keys():
            relevant_news = [
                n for n in recent
                if currency in n.get('currencies', [])
            ]

            if not relevant_news:
                continue

            # Calculate aggregate sentiment
            polarities = [n['sentiment']['polarity'] for n in relevant_news]
            confidences = [n['sentiment']['confidence'] for n in relevant_news]
            impacts = [n.get('impact_score', 0.5) for n in relevant_news]

            # Weighted average by impact
            total_impact = sum(impacts) or 1
            weighted_polarity = sum(p * i for p, i in zip(polarities, impacts)) / total_impact

            self._sentiment_cache[currency] = {
                'sentiment_score': round(weighted_polarity, 3),
                'news_count': len(relevant_news),
                'avg_confidence': round(sum(confidences) / len(confidences), 3),
                'avg_impact': round(total_impact / len(relevant_news), 3),
                'last_update': datetime.now().isoformat()
            }

    def _generate_id(self, text: str) -> str:
        """Generate unique ID for article."""
        return hashlib.md5(text.encode()).hexdigest()[:16]

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse various date formats."""
        if not date_str:
            return datetime.now()

        formats = [
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S%z',
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S GMT'
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except:
                continue

        return datetime.now()

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get sentiment features for a trading symbol.

        Args:
            symbol: Trading pair (e.g., 'EURUSD')

        Returns:
            Dict with sentiment features
        """
        features = {
            'news_sentiment_base': 0.0,
            'news_sentiment_quote': 0.0,
            'news_sentiment_combined': 0.0,
            'news_confidence': 0.0,
            'news_count_1h': 0,
            'news_impact_avg': 0.0
        }

        # Extract base and quote currencies
        if len(symbol) >= 6:
            base = symbol[:3].upper()
            quote = symbol[3:6].upper()
        else:
            return features

        # Get sentiment for base currency
        base_data = self._sentiment_cache.get(base, {})
        features['news_sentiment_base'] = base_data.get('sentiment_score', 0.0)

        # Get sentiment for quote currency
        quote_data = self._sentiment_cache.get(quote, {})
        features['news_sentiment_quote'] = quote_data.get('sentiment_score', 0.0)

        # Combined sentiment (base vs quote)
        # Positive = bullish for base, bearish for quote
        features['news_sentiment_combined'] = (
            features['news_sentiment_base'] - features['news_sentiment_quote']
        )

        # Average confidence
        base_conf = base_data.get('avg_confidence', 0)
        quote_conf = quote_data.get('avg_confidence', 0)
        features['news_confidence'] = (base_conf + quote_conf) / 2

        # News count
        features['news_count_1h'] = (
            base_data.get('news_count', 0) + quote_data.get('news_count', 0)
        )

        # Average impact
        base_impact = base_data.get('avg_impact', 0)
        quote_impact = quote_data.get('avg_impact', 0)
        features['news_impact_avg'] = (base_impact + quote_impact) / 2

        return features

    def get_recent_headlines(self, currency: Optional[str] = None,
                             limit: int = 10) -> List[Dict]:
        """Get recent news headlines."""
        recent = self._news_buffer.get_recent(seconds=3600)

        if currency:
            recent = [n for n in recent if currency in n.get('currencies', [])]

        # Sort by publish time (handle timezone-aware/naive datetime mix)
        def get_sort_time(item):
            pub = item.get('published')
            if pub is None:
                return datetime.min
            # Convert to naive datetime for comparison
            if hasattr(pub, 'tzinfo') and pub.tzinfo is not None:
                return pub.replace(tzinfo=None)
            return pub

        recent.sort(key=get_sort_time, reverse=True)

        return recent[:limit]

    def get_sentiment_summary(self) -> Dict[str, Any]:
        """Get sentiment summary for all currencies."""
        return {
            'currencies': self._sentiment_cache.copy(),
            'total_news_1h': len(self._news_buffer.get_recent(seconds=3600)),
            'sources_active': len(RSS_FEEDS) + (1 if self.api_key else 0),
            'last_update': datetime.now().isoformat()
        }
