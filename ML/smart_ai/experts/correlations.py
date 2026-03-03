"""
Inter-Market Correlations Analyzer
==================================
Analyzes correlations between forex and other markets:
- DXY (Dollar Index) for USD pairs
- VIX (Fear Index) for risk sentiment
- Bond Yields (US10Y, DE10Y) for rate differentials
- Gold/Oil for commodity correlations
- Stock Indices (SPX, DAX) for risk-on/risk-off
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

logger = logging.getLogger(__name__)


# Correlation symbols
CORRELATION_SYMBOLS = {
    'DXY': 'DX-Y.NYB',      # Dollar Index
    'VIX': '^VIX',          # Volatility Index
    'US10Y': '^TNX',        # US 10-Year Yield
    'US02Y': '^IRX',        # US 2-Year (proxy)
    'SPX': '^GSPC',         # S&P 500
    'DAX': '^GDAXI',        # German DAX
    'GOLD': 'GC=F',         # Gold Futures
    'OIL': 'CL=F',          # Crude Oil Futures
    'USDJPY': 'USDJPY=X',   # USD/JPY
    'EURUSD': 'EURUSD=X',   # EUR/USD
}

# Expected correlations (positive = move together)
EXPECTED_CORRELATIONS = {
    'EURUSD': {'DXY': -0.95, 'GOLD': 0.5, 'SPX': 0.3},
    'GBPUSD': {'DXY': -0.90, 'GOLD': 0.4, 'SPX': 0.3},
    'USDJPY': {'DXY': 0.6, 'VIX': -0.5, 'SPX': 0.4, 'US10Y': 0.6},
    'USDCHF': {'DXY': 0.85, 'VIX': 0.3, 'GOLD': -0.5},
    'AUDUSD': {'DXY': -0.85, 'GOLD': 0.6, 'OIL': 0.4, 'SPX': 0.5},
    'USDCAD': {'DXY': 0.7, 'OIL': -0.6},
    'NZDUSD': {'DXY': -0.85, 'GOLD': 0.5, 'SPX': 0.4},
}


@dataclass
class CorrelationData:
    """Correlation data for a market."""
    symbol: str
    current_value: float
    change_1d: float
    change_1w: float
    percentile_52w: float  # Where current value sits in 52-week range
    trend: str  # "up", "down", "sideways"


@dataclass
class CorrelationAnalysis:
    """Complete correlation analysis."""
    # Market data
    dxy: Optional[CorrelationData]
    vix: Optional[CorrelationData]
    us10y: Optional[CorrelationData]
    spx: Optional[CorrelationData]
    gold: Optional[CorrelationData]
    oil: Optional[CorrelationData]

    # Analysis
    risk_sentiment: str  # "risk_on", "risk_off", "neutral"
    risk_score: float  # -1 (risk_off) to 1 (risk_on)

    # Dollar analysis
    dollar_trend: str
    dollar_strength: float  # 0-1

    # Yield analysis
    yield_curve_slope: float  # Positive = normal, negative = inverted
    yield_trend: str

    # Correlation signals
    correlation_alignment: float  # 0-1, how aligned markets are
    divergence_detected: bool
    divergence_type: Optional[str]

    # Composite scores
    bullish_for_pair: bool  # Based on correlations
    confidence: float


class InterMarketCorrelations:
    """
    Inter-market correlation analyzer.
    Tracks DXY, VIX, yields, and other markets for forex correlation.
    """

    def __init__(self, lookback_days: int = 20,
                 update_interval: int = 3600):
        """
        Initialize correlation analyzer.

        Args:
            lookback_days: Days for correlation calculation
            update_interval: Seconds between data updates
        """
        self.lookback_days = lookback_days
        self.update_interval = update_interval

        self._market_data: Dict[str, pd.DataFrame] = {}
        self._last_update: datetime = datetime.min
        self._data_available = False

        if not HAS_YFINANCE:
            logger.warning(
                "yfinance not installed - correlation features will be neutral (0.0). "
                "Install with: pip install yfinance"
            )

        logger.info("InterMarketCorrelations initialized")

    def update_data(self) -> Dict[str, any]:
        """Update market data from sources."""
        if datetime.now() - self._last_update < timedelta(seconds=self.update_interval):
            return {'cached': True}

        success = 0
        errors = 0

        if HAS_YFINANCE:
            for name, symbol in CORRELATION_SYMBOLS.items():
                try:
                    data = yf.download(
                        symbol,
                        period=f"{self.lookback_days * 2}d",
                        interval="1d",
                        progress=False
                    )
                    if len(data) > 0:
                        self._market_data[name] = data
                        success += 1
                except Exception as e:
                    logger.debug(f"Failed to fetch {name}: {e}")
                    errors += 1
            if success > 0:
                self._data_available = True
        else:
            logger.warning(
                "yfinance not available - skipping correlation data. "
                "All correlation features will be neutral (0.0)."
            )

        self._last_update = datetime.now()

        return {
            'markets_updated': success,
            'errors': errors,
            'timestamp': datetime.now().isoformat()
        }

    def analyze(self, symbol: str) -> CorrelationAnalysis:
        """
        Analyze correlations for a forex pair.

        Args:
            symbol: Trading pair (e.g., 'EURUSD')

        Returns:
            CorrelationAnalysis with market insights
        """
        # Update data if needed
        self.update_data()

        # Get correlation data for each market
        dxy = self._get_correlation_data('DXY')
        vix = self._get_correlation_data('VIX')
        us10y = self._get_correlation_data('US10Y')
        spx = self._get_correlation_data('SPX')
        gold = self._get_correlation_data('GOLD')
        oil = self._get_correlation_data('OIL')

        # Analyze risk sentiment
        risk_sentiment, risk_score = self._analyze_risk_sentiment(vix, spx)

        # Analyze dollar
        dollar_trend, dollar_strength = self._analyze_dollar(dxy)

        # Analyze yields
        yield_slope, yield_trend = self._analyze_yields(us10y)

        # Check correlation alignment
        alignment, divergence, div_type = self._check_alignment(
            symbol, dxy, vix, gold, oil, spx
        )

        # Determine if bullish for pair
        bullish, confidence = self._determine_direction(
            symbol, dxy, vix, risk_score, gold, oil
        )

        return CorrelationAnalysis(
            dxy=dxy,
            vix=vix,
            us10y=us10y,
            spx=spx,
            gold=gold,
            oil=oil,
            risk_sentiment=risk_sentiment,
            risk_score=risk_score,
            dollar_trend=dollar_trend,
            dollar_strength=dollar_strength,
            yield_curve_slope=yield_slope,
            yield_trend=yield_trend,
            correlation_alignment=alignment,
            divergence_detected=divergence,
            divergence_type=div_type,
            bullish_for_pair=bullish,
            confidence=confidence
        )

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get correlation features for ML model.

        Returns:
            Dict with correlation features (all 0.0 if no real data available)
        """
        # Ensure data is fetched
        self.update_data()

        if not self._data_available:
            return {
                'corr_risk_score': 0.0, 'corr_risk_on': 0.0, 'corr_risk_off': 0.0,
                'corr_dollar_strength': 0.0, 'corr_dollar_up': 0.0, 'corr_dollar_down': 0.0,
                'corr_yield_slope': 0.0, 'corr_yield_up': 0.0,
                'corr_alignment': 0.0, 'corr_divergence': 0.0,
                'corr_bullish': 0.0, 'corr_confidence': 0.0,
            }

        analysis = self.analyze(symbol)

        features = {
            # Risk sentiment
            'corr_risk_score': analysis.risk_score,
            'corr_risk_on': 1.0 if analysis.risk_sentiment == 'risk_on' else 0.0,
            'corr_risk_off': 1.0 if analysis.risk_sentiment == 'risk_off' else 0.0,

            # Dollar
            'corr_dollar_strength': analysis.dollar_strength,
            'corr_dollar_up': 1.0 if analysis.dollar_trend == 'up' else 0.0,
            'corr_dollar_down': 1.0 if analysis.dollar_trend == 'down' else 0.0,

            # Yields
            'corr_yield_slope': analysis.yield_curve_slope,
            'corr_yield_up': 1.0 if analysis.yield_trend == 'up' else 0.0,

            # Alignment
            'corr_alignment': analysis.correlation_alignment,
            'corr_divergence': 1.0 if analysis.divergence_detected else 0.0,

            # Direction
            'corr_bullish': 1.0 if analysis.bullish_for_pair else 0.0,
            'corr_confidence': analysis.confidence,
        }

        # Add individual market features
        if analysis.dxy:
            features['corr_dxy_change'] = analysis.dxy.change_1d
            features['corr_dxy_percentile'] = analysis.dxy.percentile_52w

        if analysis.vix:
            features['corr_vix_level'] = min(analysis.vix.current_value / 50, 1.0)
            features['corr_vix_change'] = analysis.vix.change_1d
            features['corr_vix_elevated'] = 1.0 if analysis.vix.current_value > 20 else 0.0

        if analysis.gold:
            features['corr_gold_trend'] = 1.0 if analysis.gold.trend == 'up' else (
                -1.0 if analysis.gold.trend == 'down' else 0.0
            )

        if analysis.spx:
            features['corr_spx_trend'] = 1.0 if analysis.spx.trend == 'up' else (
                -1.0 if analysis.spx.trend == 'down' else 0.0
            )

        return features

    def _get_correlation_data(self, name: str) -> Optional[CorrelationData]:
        """Get processed correlation data for a market."""
        data = self._market_data.get(name)
        if data is None or len(data) < 5:
            return None

        try:
            current = float(data['Close'].iloc[-1])
            prev_1d = float(data['Close'].iloc[-2])
            prev_1w = float(data['Close'].iloc[-5]) if len(data) >= 5 else prev_1d

            change_1d = (current - prev_1d) / prev_1d * 100
            change_1w = (current - prev_1w) / prev_1w * 100

            # 52-week percentile
            high_52w = data['Close'].max()
            low_52w = data['Close'].min()
            if high_52w != low_52w:
                percentile = (current - low_52w) / (high_52w - low_52w) * 100
            else:
                percentile = 50.0

            # Trend
            sma_5 = data['Close'].iloc[-5:].mean()
            sma_20 = data['Close'].iloc[-20:].mean() if len(data) >= 20 else sma_5

            if current > sma_5 > sma_20:
                trend = 'up'
            elif current < sma_5 < sma_20:
                trend = 'down'
            else:
                trend = 'sideways'

            return CorrelationData(
                symbol=name,
                current_value=current,
                change_1d=change_1d,
                change_1w=change_1w,
                percentile_52w=percentile,
                trend=trend
            )
        except Exception as e:
            logger.debug(f"Error processing {name}: {e}")
            return None

    def _analyze_risk_sentiment(self, vix: Optional[CorrelationData],
                                spx: Optional[CorrelationData]) -> Tuple[str, float]:
        """Analyze overall risk sentiment."""
        score = 0.0

        if vix:
            # VIX below 15 = risk on, above 25 = risk off
            if vix.current_value < 15:
                score += 0.4
            elif vix.current_value > 25:
                score -= 0.4
            elif vix.current_value > 20:
                score -= 0.2

            # VIX falling = risk on
            if vix.change_1d < -5:
                score += 0.2
            elif vix.change_1d > 5:
                score -= 0.2

        if spx:
            # SPX up = risk on
            if spx.trend == 'up':
                score += 0.3
            elif spx.trend == 'down':
                score -= 0.3

        if score > 0.3:
            sentiment = 'risk_on'
        elif score < -0.3:
            sentiment = 'risk_off'
        else:
            sentiment = 'neutral'

        return sentiment, max(-1.0, min(1.0, score))

    def _analyze_dollar(self, dxy: Optional[CorrelationData]) -> Tuple[str, float]:
        """Analyze dollar trend and strength."""
        if dxy is None:
            return 'sideways', 0.5

        trend = dxy.trend
        strength = dxy.percentile_52w / 100

        return trend, strength

    def _analyze_yields(self, us10y: Optional[CorrelationData]) -> Tuple[float, str]:
        """Analyze yield curve."""
        if us10y is None:
            return 0.0, 'neutral'

        # Simplified yield analysis
        slope = 0.5  # Assume normal curve without full data
        trend = us10y.trend

        return slope, trend

    def _check_alignment(self, symbol: str,
                        dxy: Optional[CorrelationData],
                        vix: Optional[CorrelationData],
                        gold: Optional[CorrelationData],
                        oil: Optional[CorrelationData],
                        spx: Optional[CorrelationData]) -> Tuple[float, bool, Optional[str]]:
        """Check if correlated markets are aligned."""
        expected = EXPECTED_CORRELATIONS.get(symbol[:6], {})

        aligned = 0
        total = 0
        divergence = False
        div_type = None

        # Check DXY alignment
        if dxy and 'DXY' in expected:
            total += 1
            exp_corr = expected['DXY']
            if (exp_corr < 0 and dxy.trend == 'down') or (exp_corr > 0 and dxy.trend == 'up'):
                aligned += 1
            elif (exp_corr < 0 and dxy.trend == 'up') or (exp_corr > 0 and dxy.trend == 'down'):
                divergence = True
                div_type = 'dxy_divergence'

        # Check GOLD alignment
        if gold and 'GOLD' in expected:
            total += 1
            exp_corr = expected['GOLD']
            if (exp_corr > 0 and gold.trend == 'up') or (exp_corr < 0 and gold.trend == 'down'):
                aligned += 1

        # Check SPX alignment
        if spx and 'SPX' in expected:
            total += 1
            exp_corr = expected['SPX']
            if (exp_corr > 0 and spx.trend == 'up') or (exp_corr < 0 and spx.trend == 'down'):
                aligned += 1

        alignment = aligned / total if total > 0 else 0.5

        return alignment, divergence, div_type

    def _determine_direction(self, symbol: str,
                            dxy: Optional[CorrelationData],
                            vix: Optional[CorrelationData],
                            risk_score: float,
                            gold: Optional[CorrelationData],
                            oil: Optional[CorrelationData]) -> Tuple[bool, float]:
        """Determine if correlations suggest bullish for pair."""
        expected = EXPECTED_CORRELATIONS.get(symbol[:6], {})
        score = 0.0
        factors = 0

        # DXY impact
        if dxy and 'DXY' in expected:
            dxy_corr = expected['DXY']
            if dxy.trend == 'up':
                score += dxy_corr * 0.5  # Negative corr = bearish when DXY up
            else:
                score -= dxy_corr * 0.5
            factors += 1

        # Risk sentiment impact for risk-sensitive pairs
        if symbol[:6] in ['AUDUSD', 'NZDUSD', 'USDJPY']:
            if symbol[:6] in ['AUDUSD', 'NZDUSD']:
                score += risk_score * 0.3  # Risk on = bullish for AUD/NZD
            else:
                score += risk_score * 0.2  # Risk on = bullish for USDJPY
            factors += 1

        # Gold impact
        if gold and 'GOLD' in expected:
            gold_corr = expected['GOLD']
            if gold.trend == 'up':
                score += gold_corr * 0.2
            factors += 1

        bullish = score > 0
        confidence = min(1.0, abs(score) * 2) if factors > 0 else 0.3

        return bullish, confidence

    def _generate_fallback_data(self):
        """DISABLED: No longer generates random fallback data.

        Previously generated random.uniform() data which polluted models.
        Now returns nothing - get_features() returns neutral 0.0 values instead.
        """
        logger.warning(
            "Correlation fallback data generation is disabled. "
            "Random data was polluting ML models. Install yfinance for real data."
        )
