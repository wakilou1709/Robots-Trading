"""
Fundamental Collector - Collects macroeconomic data from FRED API
Provides interest rates, GDP, CPI, unemployment data for major currencies
"""

import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass

try:
    from fredapi import Fred
    HAS_FREDAPI = True
except ImportError:
    HAS_FREDAPI = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

from .base_collector import BaseCollector

logger = logging.getLogger(__name__)


# FRED series IDs for key economic indicators
FRED_SERIES = {
    # Interest Rates
    'USD_RATE': 'FEDFUNDS',           # Fed Funds Rate
    'EUR_RATE': 'ECBMRRFR',           # ECB Main Refinancing Rate
    'GBP_RATE': 'IR3TIB01GBM156N',    # UK 3-Month Interbank Rate
    'JPY_RATE': 'IRSTCI01JPM156N',    # Japan Short-term Rate
    'AUD_RATE': 'IRSTCI01AUM156N',    # Australia Short-term Rate
    'CAD_RATE': 'IRSTCB01CAM156N',    # Canada Short-term Rate
    'CHF_RATE': 'IRSTCI01CHM156N',    # Switzerland Short-term Rate
    'NZD_RATE': 'IRSTCI01NZM156N',    # New Zealand Short-term Rate

    # GDP Growth (Quarterly)
    'USD_GDP': 'A191RO1Q156NBEA',     # US Real GDP Growth
    'EUR_GDP': 'CLVMNACSCAB1GQEA19',  # Eurozone GDP
    'GBP_GDP': 'UKNGDP',              # UK GDP
    'JPY_GDP': 'JPNRGDPEXP',          # Japan GDP

    # Inflation (CPI)
    'USD_CPI': 'CPIAUCSL',            # US CPI
    'EUR_CPI': 'CP0000EZ19M086NEST',  # Eurozone CPI
    'GBP_CPI': 'GBRCPIALLMINMEI',     # UK CPI
    'JPY_CPI': 'JPNCPIALLMINMEI',     # Japan CPI

    # Unemployment
    'USD_UNEMP': 'UNRATE',            # US Unemployment
    'EUR_UNEMP': 'LRHUTTTTEZM156S',   # Eurozone Unemployment
    'GBP_UNEMP': 'LMUNRRTTGBM156S',   # UK Unemployment
    'JPY_UNEMP': 'LRUNTTTTJPM156S',   # Japan Unemployment

    # Treasury Yields
    'USD_10Y': 'DGS10',               # US 10-Year Treasury
    'USD_2Y': 'DGS2',                 # US 2-Year Treasury
    'USD_YIELD_SPREAD': 'T10Y2Y',     # 10Y-2Y Spread (Recession indicator)

    # Market Indicators
    'VIX': 'VIXCLS',                  # VIX Volatility Index
    'DXY': 'DTWEXBGS'                 # Trade Weighted US Dollar Index
}


@dataclass
class EconomicData:
    """Container for economic data point."""
    series_id: str
    name: str
    currency: str
    value: float
    date: datetime
    previous_value: Optional[float] = None
    change: Optional[float] = None
    change_pct: Optional[float] = None


class FundamentalCollector(BaseCollector):
    """
    Collects fundamental economic data from FRED API.
    Provides normalized features for ML models.
    """

    def __init__(self, api_key: Optional[str] = None,
                 update_interval: int = 3600):  # 1 hour default
        """
        Initialize fundamental collector.

        Args:
            api_key: FRED API key (get free at https://fred.stlouisfed.org/docs/api/api_key.html)
            update_interval: Update interval in seconds
        """
        super().__init__('FundamentalCollector', update_interval)

        self.api_key = api_key
        self._fred = None
        self._using_fallback = False

        # Data storage
        self._data: Dict[str, EconomicData] = {}
        self._rate_differentials: Dict[str, float] = {}

        # Initialize FRED client
        if api_key and HAS_FREDAPI:
            try:
                self._fred = Fred(api_key=api_key)
                logger.info("FRED API initialized")
            except Exception as e:
                logger.error(f"FRED initialization failed: {e}")
        elif not HAS_FREDAPI:
            logger.warning("fredapi not installed - using fallback data")

    def _fetch_data(self, **kwargs) -> Dict[str, Any]:
        """Fetch fundamental data: FRED → yfinance → constants."""
        if self._fred:
            return self._fetch_from_fred()
        elif HAS_YFINANCE:
            result = self._fetch_from_yfinance()
            if result.get('series_fetched', 0) > 0:
                return result
            return self._use_fallback_data()
        else:
            return self._use_fallback_data()

    def _fetch_from_fred(self) -> Dict[str, Any]:
        """Fetch data from FRED API."""
        success_count = 0
        error_count = 0

        for series_name, series_id in FRED_SERIES.items():
            try:
                # Parse series name for currency
                parts = series_name.split('_')
                currency = parts[0] if len(parts) > 1 else 'USD'
                indicator = parts[1] if len(parts) > 1 else series_name

                # Fetch data
                data = self._fred.get_series(
                    series_id,
                    observation_start=datetime.now() - timedelta(days=365)
                )

                if data is not None and len(data) > 0:
                    # Get latest and previous values
                    latest_value = float(data.iloc[-1])
                    previous_value = float(data.iloc[-2]) if len(data) > 1 else None
                    latest_date = data.index[-1]

                    # Calculate change
                    change = None
                    change_pct = None
                    if previous_value is not None and previous_value != 0:
                        change = latest_value - previous_value
                        change_pct = (change / abs(previous_value)) * 100

                    self._data[series_name] = EconomicData(
                        series_id=series_id,
                        name=series_name,
                        currency=currency,
                        value=latest_value,
                        date=latest_date.to_pydatetime() if hasattr(latest_date, 'to_pydatetime') else latest_date,
                        previous_value=previous_value,
                        change=change,
                        change_pct=change_pct
                    )
                    success_count += 1

            except Exception as e:
                logger.warning(f"Failed to fetch {series_name}: {e}")
                error_count += 1

        # Calculate rate differentials
        self._calculate_rate_differentials()

        return {
            'series_fetched': success_count,
            'errors': error_count,
            'timestamp': datetime.now().isoformat()
        }

    def is_real_data(self) -> bool:
        """Check if we have real FRED data (not fallback constants)."""
        return not self._using_fallback

    def _fetch_from_yfinance(self) -> Dict[str, Any]:
        """
        Fetch key market data from Yahoo Finance as a fallback.
        Covers: VIX, 10Y Treasury, 3M Treasury, DXY.
        """
        if not HAS_YFINANCE:
            return {'series_fetched': 0, 'source': 'yfinance_unavailable'}

        logger.info("FRED unavailable, trying yfinance for market data...")
        success_count = 0

        yf_mapping = {
            # ticker: (series_name, currency)
            '^VIX': ('VIX', 'USD'),
            '^TNX': ('USD_10Y', 'USD'),       # 10Y Treasury Yield
            '^IRX': ('USD_2Y', 'USD'),         # 13-week T-bill (proxy for short rate)
            'DX-Y.NYB': ('DXY', 'USD'),        # US Dollar Index
        }

        for ticker, (series_name, currency) in yf_mapping.items():
            try:
                data = yf.download(ticker, period='5d', progress=False, timeout=10)
                if data is not None and len(data) > 0:
                    latest_value = float(data['Close'].iloc[-1])
                    previous_value = float(data['Close'].iloc[-2]) if len(data) > 1 else None

                    change = None
                    change_pct = None
                    if previous_value is not None and previous_value != 0:
                        change = latest_value - previous_value
                        change_pct = (change / abs(previous_value)) * 100

                    self._data[series_name] = EconomicData(
                        series_id=ticker,
                        name=series_name,
                        currency=currency,
                        value=latest_value,
                        date=datetime.now(),
                        previous_value=previous_value,
                        change=change,
                        change_pct=change_pct
                    )
                    success_count += 1
                    logger.info(f"  yfinance: {series_name} = {latest_value:.2f}")
            except Exception as e:
                logger.warning(f"yfinance fetch failed for {ticker}: {e}")

        # Derive yield spread if we have both yields
        if 'USD_10Y' in self._data and 'USD_2Y' in self._data:
            spread = self._data['USD_10Y'].value - self._data['USD_2Y'].value
            self._data['USD_YIELD_SPREAD'] = EconomicData(
                series_id='DERIVED',
                name='USD_YIELD_SPREAD',
                currency='USD',
                value=spread,
                date=datetime.now()
            )
            success_count += 1

        if success_count > 0:
            self._using_fallback = False
            logger.info(f"yfinance provided {success_count} real market data series")
        else:
            logger.warning("yfinance returned no data, will fall back to constants")

        self._calculate_rate_differentials()

        return {
            'series_fetched': success_count,
            'source': 'yfinance',
            'timestamp': datetime.now().isoformat()
        }

    def _use_fallback_data(self) -> Dict[str, Any]:
        """Use fallback hardcoded data when API unavailable."""
        self._using_fallback = True
        logger.warning(
            "FRED API and yfinance both unavailable - using hardcoded fallback "
            "constants (2026 neutral estimates). Features will be returned as "
            "neutral (0.0) to prevent model learning on stale constants. "
            "Get a free FRED key at https://fred.stlouisfed.org/docs/api/api_key.html "
            "or install yfinance: pip install yfinance"
        )
        # Neutral estimates as of early 2026 (update periodically)
        fallback = {
            'USD_RATE': 4.25,
            'EUR_RATE': 3.25,
            'GBP_RATE': 4.25,
            'JPY_RATE': 0.50,
            'AUD_RATE': 3.85,
            'CAD_RATE': 3.75,
            'CHF_RATE': 1.25,
            'NZD_RATE': 4.25,
            'USD_GDP': 2.0,
            'EUR_GDP': 1.0,
            'GBP_GDP': 1.2,
            'JPY_GDP': 1.0,
            'USD_CPI': 2.5,
            'EUR_CPI': 2.2,
            'GBP_CPI': 2.8,
            'JPY_CPI': 2.0,
            'USD_UNEMP': 4.2,
            'EUR_UNEMP': 6.3,
            'GBP_UNEMP': 4.5,
            'JPY_UNEMP': 2.6,
            'VIX': 18.0,
            'USD_10Y': 4.00,
            'USD_2Y': 3.80,
            'USD_YIELD_SPREAD': 0.20
        }

        for series_name, value in fallback.items():
            parts = series_name.split('_')
            currency = parts[0] if len(parts) > 1 else 'USD'

            self._data[series_name] = EconomicData(
                series_id=FRED_SERIES.get(series_name, series_name),
                name=series_name,
                currency=currency,
                value=value,
                date=datetime.now()
            )

        self._calculate_rate_differentials()

        return {
            'series_fetched': len(fallback),
            'source': 'fallback',
            'timestamp': datetime.now().isoformat()
        }

    def _calculate_rate_differentials(self):
        """Calculate interest rate differentials between currency pairs."""
        currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']

        for base in currencies:
            for quote in currencies:
                if base == quote:
                    continue

                base_rate = self._data.get(f'{base}_RATE')
                quote_rate = self._data.get(f'{quote}_RATE')

                if base_rate and quote_rate:
                    differential = base_rate.value - quote_rate.value
                    self._rate_differentials[f'{base}{quote}'] = differential

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get fundamental features for a trading symbol.

        Args:
            symbol: Trading pair (e.g., 'EURUSD')

        Returns:
            Dict with fundamental features (all 0.0 if using fallback data)
        """
        neutral_features = {
            'rate_differential': 0.0,
            'rate_base': 0.0,
            'rate_quote': 0.0,
            'gdp_diff': 0.0,
            'cpi_diff': 0.0,
            'unemp_diff': 0.0,
            'vix_level': 0.0,
            'vix_normalized': 0.0,
            'yield_spread': 0.0,
            'dxy_index': 0.0,
            'fundamental_score': 0.0
        }

        # Return neutral features when using fallback to prevent
        # model learning on hardcoded 2024 constants
        if self._using_fallback:
            return neutral_features

        if len(symbol) < 6:
            return neutral_features

        features = neutral_features.copy()

        base = symbol[:3].upper()
        quote = symbol[3:6].upper()

        # Interest rate differential
        features['rate_differential'] = self._rate_differentials.get(f'{base}{quote}', 0.0)

        # Individual rates
        base_rate = self._data.get(f'{base}_RATE')
        quote_rate = self._data.get(f'{quote}_RATE')
        if base_rate:
            features['rate_base'] = base_rate.value
        if quote_rate:
            features['rate_quote'] = quote_rate.value

        # GDP differential
        base_gdp = self._data.get(f'{base}_GDP')
        quote_gdp = self._data.get(f'{quote}_GDP')
        if base_gdp and quote_gdp:
            features['gdp_diff'] = base_gdp.value - quote_gdp.value

        # CPI differential
        base_cpi = self._data.get(f'{base}_CPI')
        quote_cpi = self._data.get(f'{quote}_CPI')
        if base_cpi and quote_cpi:
            features['cpi_diff'] = base_cpi.value - quote_cpi.value

        # Unemployment differential (inverted - lower is better)
        base_unemp = self._data.get(f'{base}_UNEMP')
        quote_unemp = self._data.get(f'{quote}_UNEMP')
        if base_unemp and quote_unemp:
            features['unemp_diff'] = quote_unemp.value - base_unemp.value

        # VIX
        vix = self._data.get('VIX')
        if vix:
            features['vix_level'] = vix.value
            # Normalize VIX (typical range 10-80)
            features['vix_normalized'] = min(1.0, max(0.0, (vix.value - 10) / 70))

        # Yield spread (recession indicator)
        yield_spread = self._data.get('USD_YIELD_SPREAD')
        if yield_spread:
            features['yield_spread'] = yield_spread.value

        # DXY (USD index) - relevant for USD pairs
        dxy = self._data.get('DXY')
        if dxy:
            features['dxy_index'] = dxy.value

        # Calculate fundamental score (-1 to 1, positive = bullish for base)
        features['fundamental_score'] = self._calculate_fundamental_score(features, base, quote)

        return features

    def _calculate_fundamental_score(self, features: Dict[str, float],
                                     base: str, quote: str) -> float:
        """
        Calculate overall fundamental score.

        Positive score = fundamentally bullish for base currency
        """
        score = 0.0

        # Rate differential is the primary driver
        # Higher rates attract capital flows
        rate_diff = features['rate_differential']
        if abs(rate_diff) > 0:
            score += 0.4 * (rate_diff / 5.0)  # Normalize by typical max diff

        # GDP growth differential
        gdp_diff = features['gdp_diff']
        if abs(gdp_diff) > 0:
            score += 0.2 * (gdp_diff / 3.0)

        # CPI differential (lower inflation is better)
        cpi_diff = features['cpi_diff']
        if abs(cpi_diff) > 0:
            score -= 0.15 * (cpi_diff / 5.0)

        # Unemployment differential (already inverted)
        unemp_diff = features['unemp_diff']
        if abs(unemp_diff) > 0:
            score += 0.15 * (unemp_diff / 5.0)

        # VIX effect (high VIX favors safe havens)
        vix = features['vix_normalized']
        safe_havens = ['USD', 'JPY', 'CHF']
        if vix > 0.5:
            if base in safe_havens and quote not in safe_havens:
                score += 0.1 * (vix - 0.5)
            elif quote in safe_havens and base not in safe_havens:
                score -= 0.1 * (vix - 0.5)

        # Clamp to -1 to 1
        return max(-1.0, min(1.0, score))

    def get_rate(self, currency: str) -> Optional[float]:
        """Get interest rate for a currency."""
        data = self._data.get(f'{currency}_RATE')
        return data.value if data else None

    def get_gdp(self, currency: str) -> Optional[float]:
        """Get GDP growth for a currency."""
        data = self._data.get(f'{currency}_GDP')
        return data.value if data else None

    def get_cpi(self, currency: str) -> Optional[float]:
        """Get CPI for a currency."""
        data = self._data.get(f'{currency}_CPI')
        return data.value if data else None

    def get_vix(self) -> Optional[float]:
        """Get VIX level."""
        data = self._data.get('VIX')
        return data.value if data else None

    def get_all_rates(self) -> Dict[str, float]:
        """Get all interest rates."""
        return {
            curr: self._data[f'{curr}_RATE'].value
            for curr in ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
            if f'{curr}_RATE' in self._data
        }

    def get_fundamental_summary(self) -> Dict[str, Any]:
        """Get summary of all fundamental data."""
        return {
            'rates': self.get_all_rates(),
            'rate_differentials': self._rate_differentials.copy(),
            'vix': self.get_vix(),
            'yield_spread': self._data.get('USD_YIELD_SPREAD', {}).value if 'USD_YIELD_SPREAD' in self._data else None,
            'series_available': len(self._data),
            'last_update': self._stats.get('last_update')
        }

    def is_high_vix_environment(self, threshold: float = 25.0) -> bool:
        """Check if VIX indicates high volatility environment."""
        vix = self.get_vix()
        return vix is not None and vix > threshold

    def is_recession_warning(self) -> bool:
        """Check if yield curve signals recession (inverted)."""
        spread = self._data.get('USD_YIELD_SPREAD')
        return spread is not None and spread.value < 0
