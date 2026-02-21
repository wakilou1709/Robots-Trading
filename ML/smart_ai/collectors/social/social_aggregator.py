"""
Social Sentiment Aggregator

Combines signals from multiple social media sources:
- Twitter/X
- Reddit
- (Future: Discord, Telegram, YouTube)

Provides unified sentiment features for ML models.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np

from .twitter_collector import TwitterSentimentCollector
from .reddit_collector import RedditSentimentCollector

logger = logging.getLogger(__name__)


class SocialSentimentAggregator:
    """
    Aggregates sentiment from multiple social media sources.

    Features:
    - Weighted sentiment combination
    - Cross-platform signal confirmation
    - Sentiment momentum tracking
    - Divergence detection (social vs price)
    """

    # Source weights (based on signal quality)
    SOURCE_WEIGHTS = {
        'twitter': 0.45,   # Fast, real-time
        'reddit': 0.55     # More detailed discussions
    }

    def __init__(self, twitter_bearer_token: Optional[str] = None,
                 reddit_client_id: Optional[str] = None,
                 reddit_client_secret: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        Initialize social sentiment aggregator.

        Args:
            twitter_bearer_token: Twitter API bearer token
            reddit_client_id: Reddit API client ID
            reddit_client_secret: Reddit API client secret
            cache_dir: Cache directory
        """
        # Initialize collectors
        self.twitter = TwitterSentimentCollector(
            bearer_token=twitter_bearer_token,
            cache_dir=cache_dir
        )

        self.reddit = RedditSentimentCollector(
            client_id=reddit_client_id,
            client_secret=reddit_client_secret,
            cache_dir=cache_dir
        )

        # Historical sentiment for momentum
        self._sentiment_history: Dict[str, List[Dict]] = {}
        self._max_history = 100

        logger.info("SocialSentimentAggregator initialized")

    def get_aggregated_sentiment(self, symbol: str, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get aggregated sentiment from all sources.

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict with aggregated sentiment metrics
        """
        # Collect from all sources
        twitter_sentiment = self.twitter.get_sentiment(symbol, market)
        reddit_mentions = self.reddit.get_symbol_mentions(symbol, market)
        reddit_market = self.reddit.get_market_sentiment(market)

        # Calculate weighted sentiment
        twitter_score = twitter_sentiment['sentiment_score']
        reddit_score = (reddit_mentions['avg_sentiment'] + reddit_market['sentiment_score']) / 2

        weighted_score = (
            twitter_score * self.SOURCE_WEIGHTS['twitter'] +
            reddit_score * self.SOURCE_WEIGHTS['reddit']
        )

        # Confidence based on data availability
        twitter_conf = min(twitter_sentiment['tweet_count'] / 20, 1.0)
        reddit_conf = min(reddit_mentions['total_mentions'] / 10, 1.0)
        overall_confidence = (twitter_conf + reddit_conf) / 2

        # Signal agreement
        twitter_signal = twitter_sentiment['signal']
        reddit_signal = reddit_market['signal']

        signals_agree = twitter_signal == reddit_signal

        # Determine final signal
        if signals_agree:
            final_signal = twitter_signal
            signal_strength = 'strong'
        elif weighted_score > 0.2:
            final_signal = 'bullish'
            signal_strength = 'moderate'
        elif weighted_score < -0.2:
            final_signal = 'bearish'
            signal_strength = 'moderate'
        else:
            final_signal = 'neutral'
            signal_strength = 'weak'

        result = {
            'symbol': symbol,
            'market': market,
            'timestamp': datetime.now().isoformat(),

            # Aggregated metrics
            'sentiment_score': weighted_score,
            'confidence': overall_confidence,
            'signal': final_signal,
            'signal_strength': signal_strength,
            'signals_agree': signals_agree,

            # Source breakdown
            'twitter': {
                'score': twitter_score,
                'signal': twitter_signal,
                'volume': twitter_sentiment['tweet_count']
            },
            'reddit': {
                'score': reddit_score,
                'signal': reddit_signal,
                'mentions': reddit_mentions['total_mentions']
            },

            # Additional metrics
            'total_volume': twitter_sentiment['tweet_count'] + reddit_mentions['total_mentions'],
            'bullish_ratio': (twitter_sentiment['bullish_ratio'] +
                            (1 if reddit_signal == 'bullish' else 0)) / 2,
            'bearish_ratio': (twitter_sentiment['bearish_ratio'] +
                            (1 if reddit_signal == 'bearish' else 0)) / 2
        }

        # Track history
        self._update_history(symbol, market, result)

        return result

    def _update_history(self, symbol: str, market: str, sentiment: Dict):
        """Update sentiment history for momentum tracking."""
        key = f"{market}_{symbol}"

        if key not in self._sentiment_history:
            self._sentiment_history[key] = []

        self._sentiment_history[key].append({
            'timestamp': datetime.now(),
            'score': sentiment['sentiment_score'],
            'volume': sentiment['total_volume']
        })

        # Trim history
        if len(self._sentiment_history[key]) > self._max_history:
            self._sentiment_history[key] = self._sentiment_history[key][-self._max_history:]

    def get_sentiment_momentum(self, symbol: str, market: str = 'crypto',
                               periods: int = 5) -> Dict[str, float]:
        """
        Calculate sentiment momentum (rate of change).

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'
            periods: Number of periods for momentum calculation

        Returns:
            Dict with momentum metrics
        """
        key = f"{market}_{symbol}"
        history = self._sentiment_history.get(key, [])

        if len(history) < periods + 1:
            return {
                'momentum': 0.0,
                'acceleration': 0.0,
                'volume_change': 0.0
            }

        recent = history[-periods:]
        scores = [h['score'] for h in recent]
        volumes = [h['volume'] for h in recent]

        # Momentum = current - previous average
        current_score = scores[-1]
        prev_avg = np.mean(scores[:-1])
        momentum = current_score - prev_avg

        # Acceleration = momentum change
        if len(scores) >= 3:
            prev_momentum = scores[-2] - np.mean(scores[:-2])
            acceleration = momentum - prev_momentum
        else:
            acceleration = 0.0

        # Volume change
        current_volume = volumes[-1]
        prev_volume_avg = np.mean(volumes[:-1]) if len(volumes) > 1 else current_volume
        volume_change = (current_volume - prev_volume_avg) / (prev_volume_avg or 1)

        return {
            'momentum': momentum,
            'acceleration': acceleration,
            'volume_change': volume_change
        }

    def detect_sentiment_extreme(self, symbol: str, market: str = 'crypto',
                                  threshold: float = 0.5) -> Dict[str, Any]:
        """
        Detect extreme sentiment conditions (potential reversal signals).

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'
            threshold: Extreme threshold (0-1)

        Returns:
            Dict with extreme detection results
        """
        sentiment = self.get_aggregated_sentiment(symbol, market)
        momentum = self.get_sentiment_momentum(symbol, market)

        score = sentiment['sentiment_score']

        is_extreme_bullish = score > threshold
        is_extreme_bearish = score < -threshold

        # Check for exhaustion (extreme sentiment + slowing momentum)
        bullish_exhaustion = is_extreme_bullish and momentum['momentum'] < 0
        bearish_exhaustion = is_extreme_bearish and momentum['momentum'] > 0

        return {
            'symbol': symbol,
            'market': market,
            'sentiment_score': score,
            'is_extreme_bullish': is_extreme_bullish,
            'is_extreme_bearish': is_extreme_bearish,
            'bullish_exhaustion': bullish_exhaustion,
            'bearish_exhaustion': bearish_exhaustion,
            'contrarian_signal': 'sell' if bullish_exhaustion else ('buy' if bearish_exhaustion else None),
            'momentum': momentum['momentum'],
            'confidence': sentiment['confidence']
        }

    def get_cross_platform_divergence(self, symbol: str, market: str = 'crypto') -> Dict[str, Any]:
        """
        Detect divergence between platforms (can indicate uncertainty).

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict with divergence metrics
        """
        sentiment = self.get_aggregated_sentiment(symbol, market)

        twitter_score = sentiment['twitter']['score']
        reddit_score = sentiment['reddit']['score']

        divergence = abs(twitter_score - reddit_score)

        # Direction agreement
        same_direction = (twitter_score > 0 and reddit_score > 0) or \
                        (twitter_score < 0 and reddit_score < 0) or \
                        (abs(twitter_score) < 0.1 and abs(reddit_score) < 0.1)

        return {
            'symbol': symbol,
            'market': market,
            'divergence_score': divergence,
            'same_direction': same_direction,
            'twitter_leads': abs(twitter_score) > abs(reddit_score),
            'high_divergence': divergence > 0.3,
            'interpretation': self._interpret_divergence(twitter_score, reddit_score, divergence)
        }

    def _interpret_divergence(self, twitter: float, reddit: float, divergence: float) -> str:
        """Interpret divergence between platforms."""
        if divergence < 0.1:
            return "Strong consensus across platforms"
        elif divergence < 0.3:
            return "Moderate agreement with some divergence"
        else:
            if twitter > 0 and reddit < 0:
                return "Twitter bullish but Reddit bearish - retail uncertainty"
            elif twitter < 0 and reddit > 0:
                return "Twitter bearish but Reddit bullish - possible contrarian setup"
            else:
                return "High uncertainty - mixed signals across platforms"

    def generate_features(self, symbol: str, market: str = 'crypto') -> Dict[str, float]:
        """
        Generate all social sentiment features for ML model.

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict of feature name -> value
        """
        # Get all sentiment data
        sentiment = self.get_aggregated_sentiment(symbol, market)
        momentum = self.get_sentiment_momentum(symbol, market)
        extreme = self.detect_sentiment_extreme(symbol, market)
        divergence = self.get_cross_platform_divergence(symbol, market)

        features = {
            # Aggregated sentiment
            'social_sentiment_score': sentiment['sentiment_score'],
            'social_confidence': sentiment['confidence'],
            'social_volume_norm': min(sentiment['total_volume'] / 100, 1.0),
            'social_bullish_ratio': sentiment['bullish_ratio'],
            'social_bearish_ratio': sentiment['bearish_ratio'],

            # Platform-specific
            'twitter_sentiment': sentiment['twitter']['score'],
            'reddit_sentiment': sentiment['reddit']['score'],
            'twitter_volume_norm': min(sentiment['twitter']['volume'] / 50, 1.0),
            'reddit_mentions_norm': min(sentiment['reddit']['mentions'] / 20, 1.0),

            # Signal strength
            'social_signals_agree': 1 if sentiment['signals_agree'] else 0,
            'social_signal_bullish': 1 if sentiment['signal'] == 'bullish' else 0,
            'social_signal_bearish': 1 if sentiment['signal'] == 'bearish' else 0,
            'social_signal_strong': 1 if sentiment['signal_strength'] == 'strong' else 0,

            # Momentum
            'social_momentum': momentum['momentum'],
            'social_acceleration': momentum['acceleration'],
            'social_volume_change': momentum['volume_change'],

            # Extremes
            'social_extreme_bullish': 1 if extreme['is_extreme_bullish'] else 0,
            'social_extreme_bearish': 1 if extreme['is_extreme_bearish'] else 0,
            'social_bullish_exhaustion': 1 if extreme['bullish_exhaustion'] else 0,
            'social_bearish_exhaustion': 1 if extreme['bearish_exhaustion'] else 0,

            # Divergence
            'social_divergence': divergence['divergence_score'],
            'social_same_direction': 1 if divergence['same_direction'] else 0,
            'social_high_divergence': 1 if divergence['high_divergence'] else 0,

            # Contrarian signals
            'social_contrarian_buy': 1 if extreme['contrarian_signal'] == 'buy' else 0,
            'social_contrarian_sell': 1 if extreme['contrarian_signal'] == 'sell' else 0
        }

        return features

    def get_trading_recommendation(self, symbol: str, market: str = 'crypto') -> Dict[str, Any]:
        """
        Get trading recommendation based on social sentiment.

        Args:
            symbol: Trading symbol
            market: 'crypto' or 'forex'

        Returns:
            Dict with trading recommendation
        """
        sentiment = self.get_aggregated_sentiment(symbol, market)
        extreme = self.detect_sentiment_extreme(symbol, market)

        score = sentiment['sentiment_score']
        confidence = sentiment['confidence']

        # Base recommendation on sentiment
        if score > 0.3 and confidence > 0.5:
            base_recommendation = 'BUY'
            base_strength = min(score, 1.0)
        elif score < -0.3 and confidence > 0.5:
            base_recommendation = 'SELL'
            base_strength = min(abs(score), 1.0)
        else:
            base_recommendation = 'HOLD'
            base_strength = 0.5

        # Adjust for extremes (contrarian)
        if extreme['bullish_exhaustion']:
            recommendation = 'CAUTION_SELL'
            reason = "Extreme bullish sentiment with slowing momentum - possible reversal"
        elif extreme['bearish_exhaustion']:
            recommendation = 'CAUTION_BUY'
            reason = "Extreme bearish sentiment with improving momentum - possible reversal"
        else:
            recommendation = base_recommendation
            reason = f"Sentiment score: {score:.2f}, Confidence: {confidence:.2f}"

        return {
            'symbol': symbol,
            'market': market,
            'recommendation': recommendation,
            'strength': base_strength,
            'confidence': confidence,
            'reason': reason,
            'sentiment_score': score,
            'signals_agree': sentiment['signals_agree'],
            'twitter_signal': sentiment['twitter']['signal'],
            'reddit_signal': sentiment['reddit']['signal']
        }


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    aggregator = SocialSentimentAggregator()

    # Test aggregated sentiment
    print("\n=== BTC Aggregated Sentiment ===")
    sentiment = aggregator.get_aggregated_sentiment('BTC', 'crypto')
    print(f"Score: {sentiment['sentiment_score']:.3f}")
    print(f"Signal: {sentiment['signal']} ({sentiment['signal_strength']})")
    print(f"Signals agree: {sentiment['signals_agree']}")

    # Test features
    print("\n=== Social Features ===")
    features = aggregator.generate_features('BTC', 'crypto')
    for name, value in sorted(features.items()):
        print(f"  {name}: {value:.4f}")

    # Test recommendation
    print("\n=== Trading Recommendation ===")
    rec = aggregator.get_trading_recommendation('BTC', 'crypto')
    print(f"Recommendation: {rec['recommendation']}")
    print(f"Reason: {rec['reason']}")
