"""
COT Data Collector - Commitment of Traders Reports
===================================================
Fetches and analyzes COT data from CFTC:
- Commercial vs Non-Commercial positioning
- Extreme positioning detection
- Net positioning changes
- Positioning divergences
"""

import os
import json
import logging
import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# COT codes for forex futures
COT_CODES = {
    'EUR': '099741',  # Euro FX
    'GBP': '096742',  # British Pound
    'JPY': '097741',  # Japanese Yen
    'CHF': '092741',  # Swiss Franc
    'CAD': '090741',  # Canadian Dollar
    'AUD': '232741',  # Australian Dollar
    'NZD': '112741',  # New Zealand Dollar
    'MXN': '095741',  # Mexican Peso
    'GOLD': '088691', # Gold
    'OIL': '067651',  # Crude Oil
}


@dataclass
class COTData:
    """COT data for a single currency."""
    currency: str
    report_date: datetime

    # Positioning
    commercial_long: int
    commercial_short: int
    commercial_net: int

    noncommercial_long: int
    noncommercial_short: int
    noncommercial_net: int

    # Open Interest
    open_interest: int
    open_interest_change: int

    # Calculated metrics
    commercial_pct: float  # Commercial % of OI
    noncomm_pct: float     # Non-commercial % of OI
    net_change: int        # Weekly change in net position

    # Historical extremes
    net_percentile: float  # 0-100, where current net sits historically
    is_extreme_long: bool  # Net > 90th percentile
    is_extreme_short: bool # Net < 10th percentile


@dataclass
class COTAnalysis:
    """Complete COT analysis for a currency pair."""
    base_cot: Optional[COTData]
    quote_cot: Optional[COTData]

    # Relative positioning
    positioning_bias: str  # "long_base", "short_base", "neutral"
    positioning_strength: float  # 0-1

    # Signals
    commercial_divergence: bool  # Commercials positioning opposite to trend
    extreme_positioning: bool    # Either currency at extreme
    positioning_shift: bool      # Significant weekly change

    # Scores
    cot_score: float  # -1 to 1, positive = bullish for base


class COTCollector:
    """
    Collects and analyzes COT (Commitment of Traders) data.
    Uses CFTC public API for weekly positioning data.
    """

    def __init__(self, cache_dir: Optional[str] = None,
                 history_weeks: int = 52):
        """
        Initialize COT collector.

        Args:
            cache_dir: Directory for caching data
            history_weeks: Weeks of history for percentile calculation
        """
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), '..', 'cache', 'cot'
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        self.history_weeks = history_weeks
        self._cot_data: Dict[str, List[COTData]] = {}
        self._last_fetch: Dict[str, datetime] = {}
        self._using_fallback = False

        # CFTC API base URL
        self.api_url = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"

        logger.info("COTCollector initialized")

    def collect(self, currencies: List[str] = None) -> Dict[str, any]:
        """
        Collect COT data for currencies.

        Args:
            currencies: List of currencies to fetch (default: all forex)

        Returns:
            Dict with collection results
        """
        if currencies is None:
            currencies = ['EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD']

        success = 0
        errors = 0

        for currency in currencies:
            try:
                if self._should_fetch(currency):
                    data = self._fetch_cot(currency)
                    if data:
                        self._cot_data[currency] = data
                        self._save_cache(currency, data)
                        success += 1
                else:
                    # Load from cache
                    cached = self._load_cache(currency)
                    if cached:
                        self._cot_data[currency] = cached
                        success += 1
            except Exception as e:
                logger.warning(f"COT fetch error for {currency}: {e}")
                # Try loading cache on error
                cached = self._load_cache(currency)
                if cached:
                    self._cot_data[currency] = cached
                errors += 1

        return {
            'currencies_fetched': success,
            'errors': errors,
            'timestamp': datetime.now().isoformat()
        }

    def analyze(self, symbol: str) -> COTAnalysis:
        """
        Analyze COT data for a currency pair.

        Args:
            symbol: Trading pair (e.g., 'EURUSD')

        Returns:
            COTAnalysis with positioning insights
        """
        if len(symbol) < 6:
            return self._empty_analysis()

        base = symbol[:3].upper()
        quote = symbol[3:6].upper()

        # Get COT data for both currencies
        base_cot = self._get_latest_cot(base)
        quote_cot = self._get_latest_cot(quote)

        if base_cot is None and quote_cot is None:
            return self._empty_analysis()

        # Analyze positioning
        bias, strength = self._calculate_positioning_bias(base_cot, quote_cot)

        # Check for commercial divergence
        comm_div = self._check_commercial_divergence(base_cot, quote_cot)

        # Check for extreme positioning
        extreme = self._check_extreme_positioning(base_cot, quote_cot)

        # Check for positioning shift
        shift = self._check_positioning_shift(base_cot, quote_cot)

        # Calculate overall COT score
        cot_score = self._calculate_cot_score(base_cot, quote_cot)

        return COTAnalysis(
            base_cot=base_cot,
            quote_cot=quote_cot,
            positioning_bias=bias,
            positioning_strength=strength,
            commercial_divergence=comm_div,
            extreme_positioning=extreme,
            positioning_shift=shift,
            cot_score=cot_score
        )

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get COT features for ML model.

        Returns:
            Dict with COT features (all 0.0 if using fallback data)
        """
        # Return neutral features when using fallback to prevent
        # model learning on constant 50000/50000 positions
        if self._using_fallback:
            return {
                'cot_score': 0.0, 'cot_strength': 0.0,
                'cot_long_base': 0.0, 'cot_short_base': 0.0,
                'cot_commercial_divergence': 0.0,
                'cot_extreme_positioning': 0.0,
                'cot_positioning_shift': 0.0,
                'cot_base_net_pct': 0.0, 'cot_base_extreme_long': 0.0,
                'cot_base_extreme_short': 0.0, 'cot_base_commercial_pct': 0.0,
                'cot_quote_net_pct': 0.0, 'cot_quote_extreme_long': 0.0,
                'cot_quote_extreme_short': 0.0, 'cot_quote_commercial_pct': 0.0,
            }

        analysis = self.analyze(symbol)

        features = {
            # Positioning features
            'cot_score': analysis.cot_score,
            'cot_strength': analysis.positioning_strength,
            'cot_long_base': 1.0 if analysis.positioning_bias == 'long_base' else 0.0,
            'cot_short_base': 1.0 if analysis.positioning_bias == 'short_base' else 0.0,

            # Signal features
            'cot_commercial_divergence': 1.0 if analysis.commercial_divergence else 0.0,
            'cot_extreme_positioning': 1.0 if analysis.extreme_positioning else 0.0,
            'cot_positioning_shift': 1.0 if analysis.positioning_shift else 0.0,
        }

        # Add base currency features
        if analysis.base_cot:
            features.update({
                'cot_base_net_pct': analysis.base_cot.net_percentile / 100,
                'cot_base_extreme_long': 1.0 if analysis.base_cot.is_extreme_long else 0.0,
                'cot_base_extreme_short': 1.0 if analysis.base_cot.is_extreme_short else 0.0,
                'cot_base_commercial_pct': analysis.base_cot.commercial_pct,
            })
        else:
            features.update({
                'cot_base_net_pct': 0.5,
                'cot_base_extreme_long': 0.0,
                'cot_base_extreme_short': 0.0,
                'cot_base_commercial_pct': 0.5,
            })

        # Add quote currency features
        if analysis.quote_cot:
            features.update({
                'cot_quote_net_pct': analysis.quote_cot.net_percentile / 100,
                'cot_quote_extreme_long': 1.0 if analysis.quote_cot.is_extreme_long else 0.0,
                'cot_quote_extreme_short': 1.0 if analysis.quote_cot.is_extreme_short else 0.0,
                'cot_quote_commercial_pct': analysis.quote_cot.commercial_pct,
            })
        else:
            features.update({
                'cot_quote_net_pct': 0.5,
                'cot_quote_extreme_long': 0.0,
                'cot_quote_extreme_short': 0.0,
                'cot_quote_commercial_pct': 0.5,
            })

        return features

    def _fetch_cot(self, currency: str) -> List[COTData]:
        """Fetch COT data from CFTC API."""
        code = COT_CODES.get(currency)
        if not code:
            logger.warning(f"No COT code for {currency}")
            return self._generate_fallback_data(currency)

        try:
            # Query CFTC API
            params = {
                'cftc_contract_market_code': code,
                '$order': 'report_date_as_yyyy_mm_dd DESC',
                '$limit': self.history_weeks
            }

            response = requests.get(self.api_url, params=params, timeout=30)

            if response.status_code != 200:
                logger.warning(f"CFTC API returned {response.status_code}")
                return self._generate_fallback_data(currency)

            data = response.json()

            if not data:
                return self._generate_fallback_data(currency)

            # Parse data
            cot_list = []
            for row in data:
                try:
                    cot = self._parse_cot_row(row, currency)
                    if cot:
                        cot_list.append(cot)
                except Exception as e:
                    continue

            if cot_list:
                # Calculate percentiles
                self._calculate_percentiles(cot_list)
                self._last_fetch[currency] = datetime.now()

            return cot_list

        except Exception as e:
            logger.error(f"CFTC API error: {e}")
            return self._generate_fallback_data(currency)

    def _parse_cot_row(self, row: Dict, currency: str) -> Optional[COTData]:
        """Parse a single COT data row."""
        try:
            report_date = datetime.strptime(
                row.get('report_date_as_yyyy_mm_dd', ''),
                '%Y-%m-%d'
            )

            comm_long = int(row.get('comm_positions_long_all', 0))
            comm_short = int(row.get('comm_positions_short_all', 0))
            noncomm_long = int(row.get('noncomm_positions_long_all', 0))
            noncomm_short = int(row.get('noncomm_positions_short_all', 0))
            open_interest = int(row.get('open_interest_all', 1))
            oi_change = int(row.get('change_in_open_interest_all', 0))

            return COTData(
                currency=currency,
                report_date=report_date,
                commercial_long=comm_long,
                commercial_short=comm_short,
                commercial_net=comm_long - comm_short,
                noncommercial_long=noncomm_long,
                noncommercial_short=noncomm_short,
                noncommercial_net=noncomm_long - noncomm_short,
                open_interest=open_interest,
                open_interest_change=oi_change,
                commercial_pct=(comm_long + comm_short) / (2 * open_interest) if open_interest > 0 else 0.5,
                noncomm_pct=(noncomm_long + noncomm_short) / (2 * open_interest) if open_interest > 0 else 0.5,
                net_change=0,  # Calculated later
                net_percentile=50.0,  # Calculated later
                is_extreme_long=False,
                is_extreme_short=False
            )
        except Exception as e:
            return None

    def _calculate_percentiles(self, cot_list: List[COTData]):
        """Calculate historical percentiles for positioning."""
        if len(cot_list) < 2:
            return

        # Get non-commercial net positions
        nets = [c.noncommercial_net for c in cot_list]

        for i, cot in enumerate(cot_list):
            # Percentile
            lower_count = sum(1 for n in nets if n < cot.noncommercial_net)
            cot.net_percentile = (lower_count / len(nets)) * 100

            # Extremes
            cot.is_extreme_long = cot.net_percentile > 90
            cot.is_extreme_short = cot.net_percentile < 10

            # Net change from previous week
            if i < len(cot_list) - 1:
                cot.net_change = cot.noncommercial_net - cot_list[i + 1].noncommercial_net

    def _generate_fallback_data(self, currency: str) -> List[COTData]:
        """Generate fallback COT data when API unavailable."""
        self._using_fallback = True
        logger.warning(
            f"COT API unavailable for {currency} - using neutral fallback data. "
            "COT features will be returned as 0.0 to prevent model "
            "learning on constant 50000/50000 positions."
        )
        # Generate neutral positioning data
        fallback = []
        base_date = datetime.now()

        for i in range(self.history_weeks):
            report_date = base_date - timedelta(weeks=i)

            fallback.append(COTData(
                currency=currency,
                report_date=report_date,
                commercial_long=50000,
                commercial_short=50000,
                commercial_net=0,
                noncommercial_long=100000,
                noncommercial_short=100000,
                noncommercial_net=0,
                open_interest=200000,
                open_interest_change=0,
                commercial_pct=0.5,
                noncomm_pct=0.5,
                net_change=0,
                net_percentile=50.0,
                is_extreme_long=False,
                is_extreme_short=False
            ))

        return fallback

    def _get_latest_cot(self, currency: str) -> Optional[COTData]:
        """Get latest COT data for a currency."""
        data = self._cot_data.get(currency)
        if data and len(data) > 0:
            return data[0]
        return None

    def _calculate_positioning_bias(self, base_cot: Optional[COTData],
                                   quote_cot: Optional[COTData]) -> Tuple[str, float]:
        """Calculate relative positioning bias."""
        if base_cot is None and quote_cot is None:
            return 'neutral', 0.0

        base_pct = base_cot.net_percentile if base_cot else 50.0
        quote_pct = quote_cot.net_percentile if quote_cot else 50.0

        diff = base_pct - quote_pct
        strength = abs(diff) / 100

        if diff > 20:
            return 'long_base', strength
        elif diff < -20:
            return 'short_base', strength
        else:
            return 'neutral', strength

    def _check_commercial_divergence(self, base_cot: Optional[COTData],
                                     quote_cot: Optional[COTData]) -> bool:
        """Check if commercials are positioning opposite to speculators."""
        if base_cot is None:
            return False

        # Divergence: commercials and non-commercials on opposite sides
        comm_bullish = base_cot.commercial_net > 0
        spec_bullish = base_cot.noncommercial_net > 0

        return comm_bullish != spec_bullish

    def _check_extreme_positioning(self, base_cot: Optional[COTData],
                                   quote_cot: Optional[COTData]) -> bool:
        """Check if either currency has extreme positioning."""
        base_extreme = base_cot and (base_cot.is_extreme_long or base_cot.is_extreme_short)
        quote_extreme = quote_cot and (quote_cot.is_extreme_long or quote_cot.is_extreme_short)
        return base_extreme or quote_extreme

    def _check_positioning_shift(self, base_cot: Optional[COTData],
                                 quote_cot: Optional[COTData]) -> bool:
        """Check for significant weekly positioning change."""
        if base_cot is None:
            return False

        # Significant if change > 10% of open interest
        threshold = base_cot.open_interest * 0.05
        return abs(base_cot.net_change) > threshold

    def _calculate_cot_score(self, base_cot: Optional[COTData],
                            quote_cot: Optional[COTData]) -> float:
        """Calculate overall COT score (-1 to 1)."""
        score = 0.0

        if base_cot:
            # Non-commercial positioning (follow the trend)
            base_score = (base_cot.net_percentile - 50) / 50
            score += base_score * 0.4

            # Extreme positioning (contrarian at extremes)
            if base_cot.is_extreme_long:
                score -= 0.2  # Potential reversal
            elif base_cot.is_extreme_short:
                score += 0.2

        if quote_cot:
            # Opposite for quote currency
            quote_score = (quote_cot.net_percentile - 50) / 50
            score -= quote_score * 0.4

        return max(-1.0, min(1.0, score))

    def _should_fetch(self, currency: str) -> bool:
        """Check if we should fetch new data."""
        last = self._last_fetch.get(currency)
        if last is None:
            return True
        # COT data updates weekly, fetch if > 6 hours old
        return datetime.now() - last > timedelta(hours=6)

    def _save_cache(self, currency: str, data: List[COTData]):
        """Save data to cache."""
        cache_file = os.path.join(self.cache_dir, f"{currency}_cot.json")
        try:
            cache_data = []
            for d in data:
                cache_data.append({
                    'currency': d.currency,
                    'report_date': d.report_date.isoformat(),
                    'commercial_long': d.commercial_long,
                    'commercial_short': d.commercial_short,
                    'noncommercial_long': d.noncommercial_long,
                    'noncommercial_short': d.noncommercial_short,
                    'open_interest': d.open_interest,
                })
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f)
        except Exception as e:
            logger.warning(f"Cache save error: {e}")

    def _load_cache(self, currency: str) -> List[COTData]:
        """Load data from cache."""
        cache_file = os.path.join(self.cache_dir, f"{currency}_cot.json")
        try:
            if os.path.exists(cache_file):
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)

                cot_list = []
                for row in cache_data:
                    cot = COTData(
                        currency=row['currency'],
                        report_date=datetime.fromisoformat(row['report_date']),
                        commercial_long=row['commercial_long'],
                        commercial_short=row['commercial_short'],
                        commercial_net=row['commercial_long'] - row['commercial_short'],
                        noncommercial_long=row['noncommercial_long'],
                        noncommercial_short=row['noncommercial_short'],
                        noncommercial_net=row['noncommercial_long'] - row['noncommercial_short'],
                        open_interest=row['open_interest'],
                        open_interest_change=0,
                        commercial_pct=0.5,
                        noncomm_pct=0.5,
                        net_change=0,
                        net_percentile=50.0,
                        is_extreme_long=False,
                        is_extreme_short=False
                    )
                    cot_list.append(cot)

                if cot_list:
                    self._calculate_percentiles(cot_list)
                return cot_list
        except Exception as e:
            logger.warning(f"Cache load error: {e}")

        return self._generate_fallback_data(currency)

    def _empty_analysis(self) -> COTAnalysis:
        """Return empty analysis."""
        return COTAnalysis(
            base_cot=None,
            quote_cot=None,
            positioning_bias='neutral',
            positioning_strength=0.0,
            commercial_divergence=False,
            extreme_positioning=False,
            positioning_shift=False,
            cot_score=0.0
        )
