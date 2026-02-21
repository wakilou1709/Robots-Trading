"""
Advanced Risk Management
=========================
Institutional-grade risk management techniques:
- Value at Risk (VaR)
- Expected Shortfall (CVaR)
- Maximum Drawdown prediction
- Stress Testing
- Monte Carlo simulations
- Portfolio correlation risk
- Tail risk analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RiskMetrics:
    """Comprehensive risk metrics."""
    # Value at Risk
    var_95: float = 0.0  # 95% VaR (daily)
    var_99: float = 0.0  # 99% VaR (daily)

    # Expected Shortfall (Conditional VaR)
    cvar_95: float = 0.0
    cvar_99: float = 0.0

    # Drawdown metrics
    current_drawdown: float = 0.0
    max_drawdown: float = 0.0
    avg_drawdown: float = 0.0
    drawdown_duration: int = 0  # bars in drawdown

    # Volatility
    realized_volatility: float = 0.0
    volatility_regime: str = "NORMAL"  # LOW, NORMAL, HIGH, EXTREME

    # Tail risk
    skewness: float = 0.0
    kurtosis: float = 0.0
    tail_risk_score: float = 0.0  # 0-100

    # Portfolio
    correlation_risk: float = 0.0
    concentration_risk: float = 0.0

    # Overall
    risk_score: float = 50.0  # 0-100 (higher = more risk)
    suggested_position_size: float = 1.0  # multiplier

    def to_dict(self) -> Dict:
        return {
            'var_95': self.var_95,
            'var_99': self.var_99,
            'cvar_95': self.cvar_95,
            'cvar_99': self.cvar_99,
            'current_drawdown': self.current_drawdown,
            'max_drawdown': self.max_drawdown,
            'realized_volatility': self.realized_volatility,
            'volatility_regime': self.volatility_regime,
            'skewness': self.skewness,
            'kurtosis': self.kurtosis,
            'tail_risk_score': self.tail_risk_score,
            'risk_score': self.risk_score,
            'suggested_position_size': self.suggested_position_size
        }


class AdvancedRiskManager:
    """
    Institutional-grade risk management.

    Used by top hedge funds for:
    - Portfolio risk assessment
    - Position sizing under uncertainty
    - Tail risk protection
    - Stress testing
    """

    def __init__(self,
                 confidence_levels: List[float] = [0.95, 0.99],
                 lookback_period: int = 252,  # 1 year daily
                 monte_carlo_sims: int = 10000):

        self.confidence_levels = confidence_levels
        self.lookback_period = lookback_period
        self.monte_carlo_sims = monte_carlo_sims

        # Volatility regime thresholds (annualized)
        self.vol_regimes = {
            'LOW': 0.08,      # <8%
            'NORMAL': 0.15,   # 8-15%
            'HIGH': 0.25,     # 15-25%
            'EXTREME': 1.0    # >25%
        }

        logger.info("AdvancedRiskManager initialized")

    def calculate_var(self, returns: pd.Series, confidence: float = 0.95,
                      method: str = 'historical') -> float:
        """
        Calculate Value at Risk.

        Methods:
        - historical: Empirical distribution
        - parametric: Assumes normal distribution
        - cornish_fisher: Adjusts for skew/kurtosis
        """
        if len(returns) < 30:
            return 0.0

        if method == 'historical':
            var = np.percentile(returns, (1 - confidence) * 100)

        elif method == 'parametric':
            mu = returns.mean()
            sigma = returns.std()
            var = mu + sigma * stats.norm.ppf(1 - confidence)

        elif method == 'cornish_fisher':
            # Cornish-Fisher expansion for non-normal returns
            mu = returns.mean()
            sigma = returns.std()
            skew = returns.skew()
            kurt = returns.kurtosis()

            z = stats.norm.ppf(1 - confidence)

            # Cornish-Fisher adjustment
            z_cf = (z + (z**2 - 1) * skew / 6 +
                    (z**3 - 3*z) * kurt / 24 -
                    (2*z**3 - 5*z) * skew**2 / 36)

            var = mu + sigma * z_cf

        else:
            var = np.percentile(returns, (1 - confidence) * 100)

        return float(var)

    def calculate_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR).
        Average loss when VaR is exceeded.
        """
        if len(returns) < 30:
            return 0.0

        var = self.calculate_var(returns, confidence)
        # Average of returns below VaR
        cvar = returns[returns <= var].mean()

        return float(cvar) if not np.isnan(cvar) else var

    def calculate_drawdown(self, equity_curve: pd.Series) -> Dict[str, float]:
        """Calculate drawdown metrics."""
        if len(equity_curve) < 2:
            return {'current': 0, 'max': 0, 'avg': 0, 'duration': 0}

        # Running maximum
        running_max = equity_curve.expanding().max()

        # Drawdown series
        drawdown = (equity_curve - running_max) / running_max

        # Current drawdown
        current_dd = float(drawdown.iloc[-1])

        # Maximum drawdown
        max_dd = float(drawdown.min())

        # Average drawdown (when in drawdown)
        dd_values = drawdown[drawdown < 0]
        avg_dd = float(dd_values.mean()) if len(dd_values) > 0 else 0

        # Duration of current drawdown
        duration = 0
        for i in range(len(drawdown) - 1, -1, -1):
            if drawdown.iloc[i] < 0:
                duration += 1
            else:
                break

        return {
            'current': current_dd,
            'max': max_dd,
            'avg': avg_dd,
            'duration': duration
        }

    def classify_volatility_regime(self, returns: pd.Series) -> str:
        """Classify current volatility regime."""
        if len(returns) < 20:
            return 'NORMAL'

        # Annualized volatility
        vol = returns.std() * np.sqrt(252)

        if vol < self.vol_regimes['LOW']:
            return 'LOW'
        elif vol < self.vol_regimes['NORMAL']:
            return 'NORMAL'
        elif vol < self.vol_regimes['HIGH']:
            return 'HIGH'
        else:
            return 'EXTREME'

    def calculate_tail_risk(self, returns: pd.Series) -> Dict[str, float]:
        """Calculate tail risk metrics."""
        if len(returns) < 30:
            return {'skewness': 0, 'kurtosis': 0, 'score': 50}

        skewness = float(returns.skew())
        kurtosis = float(returns.kurtosis())

        # Tail risk score (0-100)
        # Higher kurtosis and negative skew = higher tail risk
        tail_score = 50

        # Adjust for kurtosis (fat tails)
        if kurtosis > 3:
            tail_score += min(25, (kurtosis - 3) * 5)
        elif kurtosis < 3:
            tail_score -= min(15, (3 - kurtosis) * 3)

        # Adjust for negative skew
        if skewness < -0.5:
            tail_score += min(25, abs(skewness) * 20)
        elif skewness > 0.5:
            tail_score -= min(15, skewness * 10)

        tail_score = max(0, min(100, tail_score))

        return {
            'skewness': skewness,
            'kurtosis': kurtosis,
            'score': tail_score
        }

    def monte_carlo_var(self, returns: pd.Series,
                        horizon: int = 1,
                        confidence: float = 0.95) -> Dict[str, float]:
        """
        Monte Carlo simulation for VaR estimation.
        Better captures non-linear risks.
        """
        if len(returns) < 30:
            return {'var': 0, 'cvar': 0, 'worst': 0, 'best': 0}

        mu = returns.mean()
        sigma = returns.std()

        # Simulate paths
        simulated_returns = np.random.normal(
            mu * horizon,
            sigma * np.sqrt(horizon),
            self.monte_carlo_sims
        )

        var = np.percentile(simulated_returns, (1 - confidence) * 100)
        cvar = simulated_returns[simulated_returns <= var].mean()

        return {
            'var': float(var),
            'cvar': float(cvar),
            'worst': float(simulated_returns.min()),
            'best': float(simulated_returns.max())
        }

    def stress_test(self, returns: pd.Series,
                    scenarios: Dict[str, float] = None) -> Dict[str, float]:
        """
        Stress testing under extreme scenarios.

        Default scenarios based on historical events.
        """
        if scenarios is None:
            scenarios = {
                'flash_crash': -0.10,      # -10% flash crash
                'black_swan': -0.20,       # -20% black swan
                'lehman_style': -0.30,     # -30% financial crisis
                'covid_shock': -0.35,      # -35% covid-style shock
                'worst_case': -0.50        # -50% catastrophic
            }

        results = {}
        current_vol = returns.std() if len(returns) > 0 else 0.02

        for scenario_name, shock in scenarios.items():
            # Estimate probability of scenario
            z_score = shock / (current_vol * np.sqrt(1))
            probability = stats.norm.cdf(z_score)

            results[scenario_name] = {
                'impact': shock,
                'probability': float(probability),
                'expected_loss': shock * probability
            }

        return results

    def calculate_portfolio_correlation_risk(self,
                                             returns_matrix: pd.DataFrame) -> float:
        """
        Calculate portfolio concentration/correlation risk.
        High correlation = less diversification = higher risk.
        """
        if returns_matrix.shape[1] < 2:
            return 0.0

        # Correlation matrix
        corr_matrix = returns_matrix.corr()

        # Average pairwise correlation (excluding diagonal)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        avg_correlation = corr_matrix.where(mask).stack().mean()

        # Higher correlation = higher risk (0 to 1 scale)
        correlation_risk = float(abs(avg_correlation))

        return correlation_risk

    def calculate_risk_metrics(self,
                               returns: pd.Series,
                               equity_curve: pd.Series = None) -> RiskMetrics:
        """
        Calculate comprehensive risk metrics.
        """
        metrics = RiskMetrics()

        if len(returns) < 30:
            return metrics

        # VaR calculations
        metrics.var_95 = self.calculate_var(returns, 0.95, 'cornish_fisher')
        metrics.var_99 = self.calculate_var(returns, 0.99, 'cornish_fisher')

        # CVaR calculations
        metrics.cvar_95 = self.calculate_cvar(returns, 0.95)
        metrics.cvar_99 = self.calculate_cvar(returns, 0.99)

        # Drawdown
        if equity_curve is not None and len(equity_curve) > 0:
            dd = self.calculate_drawdown(equity_curve)
            metrics.current_drawdown = dd['current']
            metrics.max_drawdown = dd['max']
            metrics.avg_drawdown = dd['avg']
            metrics.drawdown_duration = dd['duration']

        # Volatility
        metrics.realized_volatility = float(returns.std() * np.sqrt(252))
        metrics.volatility_regime = self.classify_volatility_regime(returns)

        # Tail risk
        tail = self.calculate_tail_risk(returns)
        metrics.skewness = tail['skewness']
        metrics.kurtosis = tail['kurtosis']
        metrics.tail_risk_score = tail['score']

        # Overall risk score (0-100)
        risk_score = 50

        # Adjust for volatility regime
        vol_adjustments = {'LOW': -15, 'NORMAL': 0, 'HIGH': 15, 'EXTREME': 30}
        risk_score += vol_adjustments.get(metrics.volatility_regime, 0)

        # Adjust for tail risk
        risk_score += (metrics.tail_risk_score - 50) * 0.3

        # Adjust for drawdown
        if metrics.current_drawdown < -0.10:
            risk_score += 15
        elif metrics.current_drawdown < -0.05:
            risk_score += 8

        metrics.risk_score = max(0, min(100, risk_score))

        # Suggested position size based on risk
        if metrics.risk_score > 80:
            metrics.suggested_position_size = 0.25  # Cut to 25%
        elif metrics.risk_score > 65:
            metrics.suggested_position_size = 0.50  # Cut to 50%
        elif metrics.risk_score > 50:
            metrics.suggested_position_size = 0.75  # Cut to 75%
        else:
            metrics.suggested_position_size = 1.0   # Full size

        return metrics

    def generate_features(self, returns: pd.Series,
                          equity_curve: pd.Series = None) -> Dict[str, float]:
        """Generate ML features from risk metrics."""
        metrics = self.calculate_risk_metrics(returns, equity_curve)

        features = {
            'risk_var_95': metrics.var_95,
            'risk_var_99': metrics.var_99,
            'risk_cvar_95': metrics.cvar_95,
            'risk_cvar_99': metrics.cvar_99,
            'risk_current_dd': metrics.current_drawdown,
            'risk_max_dd': metrics.max_drawdown,
            'risk_volatility': metrics.realized_volatility,
            'risk_vol_regime_low': 1 if metrics.volatility_regime == 'LOW' else 0,
            'risk_vol_regime_high': 1 if metrics.volatility_regime == 'HIGH' else 0,
            'risk_vol_regime_extreme': 1 if metrics.volatility_regime == 'EXTREME' else 0,
            'risk_skewness': metrics.skewness,
            'risk_kurtosis': metrics.kurtosis,
            'risk_tail_score': metrics.tail_risk_score / 100,
            'risk_overall_score': metrics.risk_score / 100,
            'risk_position_multiplier': metrics.suggested_position_size
        }

        return features


if __name__ == '__main__':
    # Test risk manager
    print("Testing Advanced Risk Manager...")
    print("=" * 60)

    rm = AdvancedRiskManager()

    # Generate sample returns (with fat tails)
    np.random.seed(42)
    normal_returns = np.random.normal(0.0005, 0.015, 500)
    # Add some extreme events
    normal_returns[100] = -0.08  # 8% drop
    normal_returns[250] = -0.12  # 12% drop
    normal_returns[400] = 0.10   # 10% gain

    returns = pd.Series(normal_returns)
    equity = (1 + returns).cumprod() * 10000

    # Calculate metrics
    metrics = rm.calculate_risk_metrics(returns, equity)

    print(f"\n--- Risk Metrics ---")
    print(f"VaR 95%: {metrics.var_95*100:.2f}%")
    print(f"VaR 99%: {metrics.var_99*100:.2f}%")
    print(f"CVaR 95%: {metrics.cvar_95*100:.2f}%")
    print(f"CVaR 99%: {metrics.cvar_99*100:.2f}%")
    print(f"Current Drawdown: {metrics.current_drawdown*100:.2f}%")
    print(f"Max Drawdown: {metrics.max_drawdown*100:.2f}%")
    print(f"Volatility Regime: {metrics.volatility_regime}")
    print(f"Realized Vol (ann.): {metrics.realized_volatility*100:.1f}%")
    print(f"Skewness: {metrics.skewness:.2f}")
    print(f"Kurtosis: {metrics.kurtosis:.2f}")
    print(f"Tail Risk Score: {metrics.tail_risk_score:.1f}/100")
    print(f"Overall Risk Score: {metrics.risk_score:.1f}/100")
    print(f"Suggested Position Size: {metrics.suggested_position_size*100:.0f}%")

    # Stress test
    print(f"\n--- Stress Test Results ---")
    stress = rm.stress_test(returns)
    for scenario, result in stress.items():
        print(f"  {scenario}: {result['impact']*100:+.1f}% (prob: {result['probability']*100:.2f}%)")

    # Monte Carlo
    print(f"\n--- Monte Carlo VaR ---")
    mc = rm.monte_carlo_var(returns, horizon=5, confidence=0.95)
    print(f"  5-day VaR 95%: {mc['var']*100:.2f}%")
    print(f"  5-day CVaR 95%: {mc['cvar']*100:.2f}%")
    print(f"  Worst case: {mc['worst']*100:.2f}%")
    print(f"  Best case: {mc['best']*100:.2f}%")

    # Features
    print(f"\n--- ML Features ---")
    features = rm.generate_features(returns, equity)
    for k, v in features.items():
        print(f"  {k}: {v:.4f}")
