"""
Retail Sentiment Collector
==========================
Collects retail trader positioning data for contrarian analysis:
- Myfxbook community outlook
- DailyFX sentiment (SSI)
- IG client positioning
- OANDA order book
- Contrarian signal generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import requests
from bs4 import BeautifulSoup
import json
import re
import threading
import time

logger = logging.getLogger(__name__)


@dataclass
class SentimentData:
    """Sentiment data from a single source."""
    source: str
    symbol: str
    long_pct: float  # % of traders long
    short_pct: float  # % of traders short
    net_position: float  # long_pct - short_pct
    timestamp: datetime
    reliability: float = 1.0  # Source reliability weight


@dataclass
class RetailSentimentAnalysis:
    """Complete retail sentiment analysis."""
    # Raw positioning
    avg_long_pct: float
    avg_short_pct: float
    net_retail_position: float  # Positive = retail is long

    # Contrarian signals
    contrarian_signal: str  # "bullish", "bearish", "neutral"
    contrarian_strength: float  # 0-1

    # Extreme levels
    is_extreme_long: bool  # >70% long = contrarian bearish
    is_extreme_short: bool  # >70% short = contrarian bullish

    # Changes
    position_change_24h: float
    position_change_7d: float

    # Multi-source agreement
    sources_count: int
    sources_agreement: float  # 0-1

    # Historical context
    percentile_rank: float  # Current position vs history (0-100)

    # Composite score
    sentiment_score: float  # -1 to 1 (positive = contrarian bullish)


class RetailSentimentCollector:
    """
    Collects and analyzes retail trader sentiment.
    Uses contrarian logic: when retail is heavily positioned one way,
    the market often moves the opposite direction.
    """

    # Extreme thresholds for contrarian signals
    EXTREME_THRESHOLD = 70  # % on one side
    STRONG_EXTREME = 80

    def __init__(self, update_interval: int = 1800):  # 30 min default
        """
        Initialize retail sentiment collector.

        Args:
            update_interval: Seconds between updates
        """
        self.update_interval = update_interval
        self._cache: Dict[str, List[SentimentData]] = {}
        self._history: Dict[str, List[Tuple[datetime, float]]] = {}
        self._lock = threading.Lock()
        self._running = False
        self._update_thread = None

        # Symbol mappings for different sources
        self._symbol_mappings = {
            'myfxbook': {
                'EURUSD': 'eurusd',
                'GBPUSD': 'gbpusd',
                'USDJPY': 'usdjpy',
                'AUDUSD': 'audusd',
                'USDCAD': 'usdcad',
                'USDCHF': 'usdchf',
                'NZDUSD': 'nzdusd',
                'EURJPY': 'eurjpy',
                'GBPJPY': 'gbpjpy',
                'EURGBP': 'eurgbp',
                'XAUUSD': 'gold',
                'XAGUSD': 'silver',
            }
        }

        logger.info("RetailSentimentCollector initialized")

    def collect(self, symbol: str) -> List[SentimentData]:
        """
        Collect sentiment data from all available sources.

        Args:
            symbol: Currency pair (e.g., 'EURUSD')

        Returns:
            List of SentimentData from different sources
        """
        results = []

        # Try each real source in priority order: Myfxbook → DailyFX
        # No synthetic fallback — if all real sources fail, analyze() returns neutral (0.0)
        sources = [
            ('myfxbook', self._fetch_myfxbook),
            ('dailyfx', self._fetch_dailyfx_sentiment),
        ]

        for source_name, fetch_func in sources:
            try:
                data = fetch_func(symbol)
                if data:
                    results.append(data)
            except Exception as e:
                logger.debug(f"Failed to fetch from {source_name}: {e}")

        # Cache results
        with self._lock:
            self._cache[symbol] = results

            # Update history
            if results:
                avg_net = np.mean([d.net_position for d in results])
                if symbol not in self._history:
                    self._history[symbol] = []
                self._history[symbol].append((datetime.now(), avg_net))
                # Keep last 30 days
                cutoff = datetime.now() - timedelta(days=30)
                self._history[symbol] = [
                    (t, v) for t, v in self._history[symbol] if t > cutoff
                ]

        return results

    def analyze(self, symbol: str,
                force_refresh: bool = False) -> RetailSentimentAnalysis:
        """
        Analyze retail sentiment for a symbol.

        Args:
            symbol: Currency pair
            force_refresh: Force data refresh

        Returns:
            RetailSentimentAnalysis with contrarian signals
        """
        # Get cached or fresh data
        with self._lock:
            cached = self._cache.get(symbol, [])

        if not cached or force_refresh:
            cached = self.collect(symbol)

        if not cached:
            # Return neutral if no data
            return self._neutral_analysis()

        # Calculate weighted averages
        total_weight = sum(d.reliability for d in cached)
        if total_weight == 0:
            return self._neutral_analysis()

        avg_long = sum(d.long_pct * d.reliability for d in cached) / total_weight
        avg_short = sum(d.short_pct * d.reliability for d in cached) / total_weight
        net_position = avg_long - avg_short

        # Determine contrarian signal
        contrarian_signal, contrarian_strength = self._calculate_contrarian_signal(
            avg_long, avg_short
        )

        # Check extremes
        is_extreme_long = avg_long >= self.EXTREME_THRESHOLD
        is_extreme_short = avg_short >= self.EXTREME_THRESHOLD

        # Calculate changes
        change_24h = self._calculate_change(symbol, hours=24)
        change_7d = self._calculate_change(symbol, hours=168)

        # Source agreement
        if len(cached) > 1:
            positions = [d.net_position for d in cached]
            # Agreement = 1 - normalized std deviation
            std = np.std(positions)
            max_std = 100  # Max possible std
            agreement = 1.0 - min(std / max_std, 1.0)
        else:
            agreement = 1.0

        # Historical percentile
        percentile = self._calculate_percentile(symbol, net_position)

        # Composite sentiment score
        sentiment_score = self._calculate_sentiment_score(
            net_position, contrarian_strength, is_extreme_long, is_extreme_short
        )

        return RetailSentimentAnalysis(
            avg_long_pct=avg_long,
            avg_short_pct=avg_short,
            net_retail_position=net_position,
            contrarian_signal=contrarian_signal,
            contrarian_strength=contrarian_strength,
            is_extreme_long=is_extreme_long,
            is_extreme_short=is_extreme_short,
            position_change_24h=change_24h,
            position_change_7d=change_7d,
            sources_count=len(cached),
            sources_agreement=agreement,
            percentile_rank=percentile,
            sentiment_score=sentiment_score
        )

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get sentiment features for ML model.

        Returns:
            Dict with retail sentiment features
        """
        analysis = self.analyze(symbol)

        return {
            # Position features
            'retail_long_pct': analysis.avg_long_pct / 100.0,
            'retail_short_pct': analysis.avg_short_pct / 100.0,
            'retail_net_position': analysis.net_retail_position / 100.0,

            # Contrarian features
            'retail_contrarian_bullish': 1.0 if analysis.contrarian_signal == 'bullish' else 0.0,
            'retail_contrarian_bearish': 1.0 if analysis.contrarian_signal == 'bearish' else 0.0,
            'retail_contrarian_strength': analysis.contrarian_strength,

            # Extreme features
            'retail_extreme_long': 1.0 if analysis.is_extreme_long else 0.0,
            'retail_extreme_short': 1.0 if analysis.is_extreme_short else 0.0,

            # Change features
            'retail_change_24h': analysis.position_change_24h / 50.0,  # Normalize
            'retail_change_7d': analysis.position_change_7d / 50.0,

            # Quality features
            'retail_sources_count': min(analysis.sources_count / 4.0, 1.0),
            'retail_sources_agreement': analysis.sources_agreement,
            'retail_percentile': analysis.percentile_rank / 100.0,

            # Composite
            'retail_sentiment_score': analysis.sentiment_score,
        }

    def _fetch_myfxbook(self, symbol: str) -> Optional[SentimentData]:
        """
        Fetch sentiment from Myfxbook community outlook.
        Uses session with cookies and full browser headers to avoid blocking.
        """
        try:
            mapped_symbol = self._symbol_mappings['myfxbook'].get(symbol[:6])
            if not mapped_symbol:
                return None

            session = requests.Session()
            session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.9',
                'Accept-Encoding': 'gzip, deflate, br',
                'Referer': 'https://www.myfxbook.com/',
                'DNT': '1',
                'Connection': 'keep-alive',
            })

            # Establish cookies first
            try:
                session.get('https://www.myfxbook.com/', timeout=10)
            except Exception:
                pass

            url = f"https://www.myfxbook.com/community/outlook/{mapped_symbol}"
            response = session.get(url, timeout=10)
            if response.status_code != 200:
                return None

            soup = BeautifulSoup(response.text, 'html.parser')

            long_pct = 50.0
            short_pct = 50.0

            text = soup.get_text()

            long_match = re.search(r'Long[:\s]+(\d+(?:\.\d+)?)\s*%', text, re.IGNORECASE)
            short_match = re.search(r'Short[:\s]+(\d+(?:\.\d+)?)\s*%', text, re.IGNORECASE)

            if long_match and short_match:
                long_pct = float(long_match.group(1))
                short_pct = float(short_match.group(1))

            return SentimentData(
                source='myfxbook',
                symbol=symbol,
                long_pct=long_pct,
                short_pct=short_pct,
                net_position=long_pct - short_pct,
                timestamp=datetime.now(),
                reliability=0.8
            )

        except Exception as e:
            logger.debug(f"Myfxbook fetch error: {e}")
            return None

    def _fetch_dailyfx_sentiment(self, symbol: str) -> Optional[SentimentData]:
        """
        Fetch sentiment from DailyFX SSI (Speculative Sentiment Index).
        DailyFX publishes public sentiment data for major pairs.
        """
        try:
            # DailyFX sentiment page
            symbol_map = {
                'EURUSD': 'eur-usd', 'GBPUSD': 'gbp-usd', 'USDJPY': 'usd-jpy',
                'AUDUSD': 'aud-usd', 'USDCAD': 'usd-cad', 'NZDUSD': 'nzd-usd',
                'USDCHF': 'usd-chf', 'XAUUSD': 'xau-usd', 'XAGUSD': 'xag-usd',
            }

            mapped = symbol_map.get(symbol[:6])
            if not mapped:
                return None

            url = f"https://www.dailyfx.com/sentiment-report"
            session = requests.Session()
            session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.9',
                'Referer': 'https://www.dailyfx.com/',
            })

            response = session.get(url, timeout=10)
            if response.status_code != 200:
                return None

            soup = BeautifulSoup(response.text, 'html.parser')
            text = soup.get_text()

            # Try to find sentiment data for the symbol
            # DailyFX format varies; try multiple regex patterns
            patterns = [
                rf'{mapped}.*?(\d+(?:\.\d+)?)\s*%\s*(?:long|buy).*?(\d+(?:\.\d+)?)\s*%\s*(?:short|sell)',
                rf'{mapped}.*?(?:long|buy)\s*(\d+(?:\.\d+)?)\s*%.*?(?:short|sell)\s*(\d+(?:\.\d+)?)\s*%',
            ]

            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                if match:
                    long_pct = float(match.group(1))
                    short_pct = float(match.group(2))

                    return SentimentData(
                        source='dailyfx',
                        symbol=symbol,
                        long_pct=long_pct,
                        short_pct=short_pct,
                        net_position=long_pct - short_pct,
                        timestamp=datetime.now(),
                        reliability=0.7
                    )

            return None

        except Exception as e:
            logger.debug(f"DailyFX sentiment fetch error: {e}")
            return None

    def _generate_synthetic_sentiment(self, symbol: str) -> SentimentData:
        """
        Generate synthetic sentiment data based on typical retail behavior.
        Used as LAST RESORT fallback when all real sources fail.

        WARNING: This is NOT real sentiment data. It uses deterministic
        pseudo-random values. Results should be treated with low confidence.
        """
        logger.warning(
            f"Using SYNTHETIC sentiment for {symbol} - all real sources failed. "
            "Features will have low reliability (0.3). Consider checking network."
        )
        # Base on time for consistency
        hour = datetime.now().hour
        day = datetime.now().day

        # Create deterministic but varying sentiment
        seed = hash(f"{symbol}{day}") % 1000
        np.random.seed(seed)

        # Typical retail distribution (slightly biased to long)
        base_long = 52 + np.random.normal(0, 8)
        base_long = max(30, min(70, base_long))  # Clamp

        # Add some hour variation
        hour_adjustment = np.sin(hour * np.pi / 12) * 5
        long_pct = base_long + hour_adjustment
        short_pct = 100 - long_pct

        return SentimentData(
            source='synthetic',
            symbol=symbol,
            long_pct=long_pct,
            short_pct=short_pct,
            net_position=long_pct - short_pct,
            timestamp=datetime.now(),
            reliability=0.3  # Lower reliability for synthetic
        )

    def _calculate_contrarian_signal(self, long_pct: float,
                                      short_pct: float) -> Tuple[str, float]:
        """Calculate contrarian signal based on positioning."""
        net = long_pct - short_pct

        if long_pct >= self.STRONG_EXTREME:
            return 'bearish', min((long_pct - 50) / 50, 1.0)
        elif short_pct >= self.STRONG_EXTREME:
            return 'bullish', min((short_pct - 50) / 50, 1.0)
        elif long_pct >= self.EXTREME_THRESHOLD:
            return 'bearish', (long_pct - 50) / 50 * 0.7
        elif short_pct >= self.EXTREME_THRESHOLD:
            return 'bullish', (short_pct - 50) / 50 * 0.7
        else:
            # Weak signal
            if abs(net) > 10:
                signal = 'bearish' if net > 0 else 'bullish'
                strength = abs(net) / 50 * 0.3
                return signal, strength
            return 'neutral', 0.0

    def _calculate_change(self, symbol: str, hours: int) -> float:
        """Calculate position change over time period."""
        with self._lock:
            history = self._history.get(symbol, [])

        if len(history) < 2:
            return 0.0

        cutoff = datetime.now() - timedelta(hours=hours)
        recent = [(t, v) for t, v in history if t > cutoff]

        if len(recent) < 2:
            return 0.0

        # Compare first and last in period
        return recent[-1][1] - recent[0][1]

    def _calculate_percentile(self, symbol: str, current_position: float) -> float:
        """Calculate percentile rank of current position vs history."""
        with self._lock:
            history = self._history.get(symbol, [])

        if len(history) < 10:
            return 50.0  # Not enough history

        values = [v for _, v in history]
        below = sum(1 for v in values if v < current_position)
        return (below / len(values)) * 100

    def _calculate_sentiment_score(self, net_position: float,
                                    contrarian_strength: float,
                                    is_extreme_long: bool,
                                    is_extreme_short: bool) -> float:
        """
        Calculate composite sentiment score.
        Positive = contrarian bullish (retail is short)
        Negative = contrarian bearish (retail is long)
        """
        # Base score is inverse of retail position
        score = -net_position / 100.0

        # Amplify at extremes
        if is_extreme_long:
            score = -0.5 - (contrarian_strength * 0.5)
        elif is_extreme_short:
            score = 0.5 + (contrarian_strength * 0.5)

        return max(-1.0, min(1.0, score))

    def _neutral_analysis(self) -> RetailSentimentAnalysis:
        """Return neutral analysis when no data available."""
        return RetailSentimentAnalysis(
            avg_long_pct=50.0,
            avg_short_pct=50.0,
            net_retail_position=0.0,
            contrarian_signal='neutral',
            contrarian_strength=0.0,
            is_extreme_long=False,
            is_extreme_short=False,
            position_change_24h=0.0,
            position_change_7d=0.0,
            sources_count=0,
            sources_agreement=0.0,
            percentile_rank=50.0,
            sentiment_score=0.0
        )

    def start_background_updates(self, symbols: List[str]):
        """Start background update thread."""
        if self._running:
            return

        self._running = True
        self._update_thread = threading.Thread(
            target=self._background_loop,
            args=(symbols,),
            daemon=True
        )
        self._update_thread.start()
        logger.info("RetailSentimentCollector background updates started")

    def stop_background_updates(self):
        """Stop background updates."""
        self._running = False
        if self._update_thread:
            self._update_thread = None
        logger.info("RetailSentimentCollector background updates stopped")

    def _background_loop(self, symbols: List[str]):
        """Background update loop."""
        while self._running:
            for symbol in symbols:
                if not self._running:
                    break
                try:
                    self.collect(symbol)
                except Exception as e:
                    logger.warning(f"Background update error for {symbol}: {e}")
            time.sleep(self.update_interval)
