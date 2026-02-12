"""
collector_features.py - Unified Collector Feature Engine
=========================================================
Combines features from all collectors (News, Calendar, Fundamental)
for use in Crypto and Binary models.

Provides:
- Real-time features for inference
- Historical simulation for training
"""

import os
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Import collectors
try:
    from ..collectors.news_collector import NewsCollector
    from ..collectors.calendar_collector import CalendarCollector, EventImpact
    from ..collectors.fundamental_collector import FundamentalCollector
    HAS_COLLECTORS = True
except ImportError:
    try:
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from collectors.news_collector import NewsCollector
        from collectors.calendar_collector import CalendarCollector, EventImpact
        from collectors.fundamental_collector import FundamentalCollector
        HAS_COLLECTORS = True
    except ImportError:
        HAS_COLLECTORS = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CollectorFeatureEngine:
    """
    Unified feature engine that combines all collector features.

    Features added:
    - News sentiment (5 features)
    - Calendar events (8 features)
    - Fundamentals (11 features)

    Total: ~24 additional features per symbol
    """

    # Default values when collectors unavailable
    DEFAULT_NEWS_FEATURES = {
        'news_sentiment_base': 0.0,
        'news_sentiment_quote': 0.0,
        'news_sentiment_combined': 0.0,
        'news_confidence': 0.0,
        'news_count_1h': 0,
        'news_impact_avg': 0.0
    }

    DEFAULT_CALENDAR_FEATURES = {
        'hours_to_high_impact_base': 168.0,
        'hours_to_high_impact_quote': 168.0,
        'hours_to_any_event_base': 168.0,
        'hours_to_any_event_quote': 168.0,
        'high_impact_count_24h': 0,
        'event_risk_score': 0.0,
        'is_pre_event': 0.0,
        'is_post_event': 0.0
    }

    DEFAULT_FUNDAMENTAL_FEATURES = {
        'rate_differential': 0.0,
        'rate_base': 0.0,
        'rate_quote': 0.0,
        'gdp_diff': 0.0,
        'cpi_diff': 0.0,
        'unemp_diff': 0.0,
        'vix_level': 15.0,
        'vix_normalized': 0.1,
        'yield_spread': 0.0,
        'dxy_index': 100.0,
        'fundamental_score': 0.0
    }

    # Crypto-specific mappings (crypto doesn't have traditional fundamentals)
    CRYPTO_FUNDAMENTALS = {
        'BTCUSD': {'dominance': 0.45, 'halving_proximity': 0.0},
        'ETHUSD': {'dominance': 0.18, 'staking_yield': 0.04},
        'BTCUSDT': {'dominance': 0.45, 'halving_proximity': 0.0},
        'ETHUSDT': {'dominance': 0.18, 'staking_yield': 0.04},
    }

    def __init__(self,
                 newsapi_key: Optional[str] = None,
                 fred_api_key: Optional[str] = None,
                 use_fallbacks: bool = True):
        """
        Initialize collector feature engine.

        Args:
            newsapi_key: NewsAPI key (optional)
            fred_api_key: FRED API key (optional)
            use_fallbacks: Use fallback data when collectors unavailable
        """
        self.use_fallbacks = use_fallbacks

        # Initialize collectors
        self.news_collector = None
        self.calendar_collector = None
        self.fundamental_collector = None

        if HAS_COLLECTORS:
            try:
                self.news_collector = NewsCollector(api_key=newsapi_key)
                logger.info("NewsCollector initialized")
            except Exception as e:
                logger.warning(f"NewsCollector init failed: {e}")

            try:
                self.calendar_collector = CalendarCollector()
                logger.info("CalendarCollector initialized")
            except Exception as e:
                logger.warning(f"CalendarCollector init failed: {e}")

            try:
                self.fundamental_collector = FundamentalCollector(api_key=fred_api_key)
                logger.info("FundamentalCollector initialized")
            except Exception as e:
                logger.warning(f"FundamentalCollector init failed: {e}")
        else:
            logger.warning("Collectors not available - using fallback features")

    def get_realtime_features(self, symbol: str) -> Dict[str, float]:
        """
        Get real-time features from all collectors.

        Args:
            symbol: Trading pair (e.g., 'EURUSD', 'BTCUSD')

        Returns:
            Dict with all collector features
        """
        features = {}

        # News features
        if self.news_collector:
            try:
                self.news_collector.update()
                news_features = self.news_collector.get_features(symbol)
                features.update(news_features)
            except Exception as e:
                logger.warning(f"News features failed: {e}")
                features.update(self.DEFAULT_NEWS_FEATURES)
        else:
            features.update(self.DEFAULT_NEWS_FEATURES)

        # Calendar features
        if self.calendar_collector:
            try:
                self.calendar_collector.update()
                calendar_features = self.calendar_collector.get_features(symbol)
                features.update(calendar_features)
            except Exception as e:
                logger.warning(f"Calendar features failed: {e}")
                features.update(self.DEFAULT_CALENDAR_FEATURES)
        else:
            features.update(self.DEFAULT_CALENDAR_FEATURES)

        # Fundamental features
        if self.fundamental_collector:
            try:
                self.fundamental_collector.update()
                fundamental_features = self.fundamental_collector.get_features(symbol)
                features.update(fundamental_features)
            except Exception as e:
                logger.warning(f"Fundamental features failed: {e}")
                features.update(self.DEFAULT_FUNDAMENTAL_FEATURES)
        else:
            features.update(self.DEFAULT_FUNDAMENTAL_FEATURES)

        # Add crypto-specific features if applicable
        if self._is_crypto(symbol):
            features.update(self._get_crypto_features(symbol))

        return features

    def _is_crypto(self, symbol: str) -> bool:
        """Check if symbol is a cryptocurrency."""
        crypto_bases = ['BTC', 'ETH', 'XRP', 'LTC', 'ADA', 'DOT', 'SOL', 'DOGE']
        return any(symbol.upper().startswith(c) for c in crypto_bases)

    def _get_crypto_features(self, symbol: str) -> Dict[str, float]:
        """Get crypto-specific features."""
        base = symbol[:3].upper() + symbol[3:].upper()

        if base in self.CRYPTO_FUNDAMENTALS:
            return {
                'crypto_dominance': self.CRYPTO_FUNDAMENTALS[base].get('dominance', 0.0),
                'crypto_specific': self.CRYPTO_FUNDAMENTALS[base].get('halving_proximity',
                                   self.CRYPTO_FUNDAMENTALS[base].get('staking_yield', 0.0))
            }

        return {'crypto_dominance': 0.0, 'crypto_specific': 0.0}

    def simulate_historical_features(self,
                                     df: pd.DataFrame,
                                     symbol: str) -> pd.DataFrame:
        """
        Simulate collector features for historical data.

        Since we can't get historical news/calendar data easily,
        we simulate plausible values based on:
        - Time of day (session effects)
        - Day of week (news patterns)
        - Volatility (risk sentiment proxy)

        Args:
            df: DataFrame with datetime index and OHLCV data
            symbol: Trading pair

        Returns:
            DataFrame with simulated collector features
        """
        features = pd.DataFrame(index=df.index)

        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'datetime' in df.columns:
                df = df.set_index('datetime')
            else:
                df.index = pd.to_datetime(df.index)

        dt_index = df.index

        # =============================================
        # SIMULATED NEWS FEATURES
        # =============================================

        # Sentiment follows a random walk with mean reversion
        np.random.seed(42)  # Reproducibility
        n = len(df)

        # Base sentiment (random walk)
        sentiment_noise = np.random.normal(0, 0.1, n)
        base_sentiment = np.cumsum(sentiment_noise)
        base_sentiment = base_sentiment - base_sentiment.mean()  # Center
        base_sentiment = np.clip(base_sentiment / base_sentiment.std() * 0.3, -1, 1)

        features['news_sentiment_base'] = base_sentiment
        features['news_sentiment_quote'] = -base_sentiment * 0.5 + np.random.normal(0, 0.1, n)
        features['news_sentiment_combined'] = features['news_sentiment_base'] - features['news_sentiment_quote']

        # News count varies by session
        hour = dt_index.hour
        features['news_count_1h'] = np.where(
            (hour >= 8) & (hour <= 16),
            np.random.poisson(3, n),  # More news during London
            np.random.poisson(1, n)   # Less during Asia
        )

        features['news_confidence'] = np.clip(features['news_count_1h'] / 5, 0, 1)
        features['news_impact_avg'] = np.random.uniform(0.3, 0.7, n)

        # =============================================
        # SIMULATED CALENDAR FEATURES
        # =============================================

        # Events more likely on certain days/times
        day_of_week = dt_index.dayofweek

        # High impact events (simulate ~2-3 per week)
        event_probability = np.where(
            (day_of_week >= 1) & (day_of_week <= 4) & (hour >= 12) & (hour <= 15),
            0.02,  # Higher probability during US session on weekdays
            0.005
        )
        has_event = np.random.random(n) < event_probability

        # Hours to next high impact (simulated)
        hours_to_event = np.random.exponential(48, n)  # Average 48h between events
        hours_to_event = np.clip(hours_to_event, 0.5, 168)

        features['hours_to_high_impact_base'] = hours_to_event
        features['hours_to_high_impact_quote'] = hours_to_event * np.random.uniform(0.8, 1.2, n)
        features['hours_to_any_event_base'] = hours_to_event * 0.5
        features['hours_to_any_event_quote'] = hours_to_event * 0.6

        features['high_impact_count_24h'] = np.random.poisson(0.5, n)

        # Event risk score based on proximity
        features['event_risk_score'] = np.clip(1 - hours_to_event / 24, 0, 1)
        features['is_pre_event'] = (hours_to_event < 2).astype(float)
        features['is_post_event'] = has_event.astype(float)

        # =============================================
        # SIMULATED FUNDAMENTAL FEATURES
        # =============================================

        # Use actual rates if we know them, otherwise simulate
        base_ccy = symbol[:3].upper()
        quote_ccy = symbol[3:6].upper() if len(symbol) >= 6 else 'USD'

        # Approximate current rates (these would be updated periodically)
        rates = {
            'USD': 5.25, 'EUR': 4.50, 'GBP': 5.25, 'JPY': 0.10,
            'AUD': 4.35, 'CAD': 5.00, 'CHF': 1.75, 'NZD': 5.50,
            'BTC': 0.0, 'ETH': 0.0  # Crypto has no interest rate
        }

        base_rate = rates.get(base_ccy, 3.0)
        quote_rate = rates.get(quote_ccy, 3.0)

        features['rate_base'] = base_rate
        features['rate_quote'] = quote_rate
        features['rate_differential'] = base_rate - quote_rate

        # GDP, CPI differences (relatively stable)
        features['gdp_diff'] = np.random.normal(0.5, 0.2, n)
        features['cpi_diff'] = np.random.normal(0.0, 0.3, n)
        features['unemp_diff'] = np.random.normal(0.0, 0.5, n)

        # VIX proxy (use volatility if available)
        if 'close' in df.columns:
            returns = df['close'].pct_change()
            rolling_vol = returns.rolling(20).std() * np.sqrt(252) * 100
            features['vix_level'] = rolling_vol.fillna(15)
            features['vix_normalized'] = np.clip((features['vix_level'] - 10) / 40, 0, 1)
        else:
            features['vix_level'] = 15.0
            features['vix_normalized'] = 0.1

        features['yield_spread'] = np.random.normal(-0.3, 0.2, n)
        features['dxy_index'] = 100 + np.cumsum(np.random.normal(0, 0.1, n))

        # Fundamental score
        features['fundamental_score'] = (
            0.4 * features['rate_differential'] / 5 +
            0.2 * features['gdp_diff'] / 3 +
            0.2 * features['news_sentiment_combined'] +
            0.2 * (1 - features['event_risk_score'])
        )
        features['fundamental_score'] = np.clip(features['fundamental_score'], -1, 1)

        # =============================================
        # CRYPTO-SPECIFIC FEATURES
        # =============================================

        if self._is_crypto(symbol):
            features['crypto_dominance'] = self.CRYPTO_FUNDAMENTALS.get(
                symbol.upper(), {}
            ).get('dominance', 0.3)
            features['crypto_specific'] = np.random.uniform(0, 0.1, n)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        return features

    def get_feature_names(self) -> List[str]:
        """Get list of all collector feature names."""
        names = []
        names.extend(self.DEFAULT_NEWS_FEATURES.keys())
        names.extend(self.DEFAULT_CALENDAR_FEATURES.keys())
        names.extend(self.DEFAULT_FUNDAMENTAL_FEATURES.keys())
        names.extend(['crypto_dominance', 'crypto_specific'])
        return names

    def get_feature_count(self) -> int:
        """Get total number of collector features."""
        return len(self.get_feature_names())


# Convenience function for training scripts
def add_collector_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Add collector features to a DataFrame for training.

    Args:
        df: DataFrame with OHLCV data
        symbol: Trading pair

    Returns:
        DataFrame with original + collector features
    """
    engine = CollectorFeatureEngine(use_fallbacks=True)
    collector_features = engine.simulate_historical_features(df, symbol)

    # Combine with original
    result = pd.concat([df, collector_features], axis=1)

    return result


if __name__ == "__main__":
    # Test
    print("CollectorFeatureEngine Test")
    print("=" * 50)

    engine = CollectorFeatureEngine()

    # Test real-time features
    print("\nReal-time features for EURUSD:")
    features = engine.get_realtime_features("EURUSD")
    for name, value in list(features.items())[:10]:
        print(f"  {name}: {value:.4f}")

    # Test historical simulation
    print("\nSimulated historical features:")
    test_df = pd.DataFrame({
        'datetime': pd.date_range('2024-01-01', periods=100, freq='1h'),
        'open': np.random.uniform(1.08, 1.10, 100),
        'high': np.random.uniform(1.09, 1.11, 100),
        'low': np.random.uniform(1.07, 1.09, 100),
        'close': np.random.uniform(1.08, 1.10, 100),
        'volume': np.random.uniform(1000, 5000, 100)
    }).set_index('datetime')

    hist_features = engine.simulate_historical_features(test_df, "EURUSD")
    print(f"  Generated {len(hist_features.columns)} features for {len(hist_features)} rows")
    print(f"  Features: {list(hist_features.columns)[:5]}...")

    print(f"\nTotal feature count: {engine.get_feature_count()}")
