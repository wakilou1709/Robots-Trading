"""
Portfolio Combiner
==================
Combines multiple strategy equity curves into a diversified portfolio.
Discovers strategies dynamically: gold_walkforward, indices_walkforward,
gold_h4_walkforward.

Methods:
- Volatility targeting (normalize each strategy to 15% annual vol)
- Inverse-volatility weighting (lower vol strategy gets higher weight)
- Portfolio Sharpe boost via imperfect correlation

All equity curves are resampled to daily before combining so that
ann_factor = sqrt(252) is correct regardless of original bar frequency.

Math:
  For N strategies with avg correlation rho:
    portfolio_sharpe ~= avg_sharpe * sqrt(N / (1 + (N-1)*rho))

Usage:
    cd ML
    python -m backtesting.portfolio_combiner
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from datetime import datetime


BASE_DIR = Path(__file__).parent.parent

# All strategies that the combiner can discover
STRATEGY_DIRS = {
    'gold_h1': 'gold_walkforward',
    'indices': 'indices_walkforward',
    'gold_h4': 'gold_h4_walkforward',
}


def load_equity_curve(results_dir: Path) -> Optional[pd.Series]:
    """Load equity curve from a results directory.

    Args:
        results_dir: Path containing equity_curve.csv

    Returns:
        pd.Series with DatetimeIndex and equity values, or None if not found.
    """
    eq_path = results_dir / "equity_curve.csv"
    if not eq_path.exists():
        print(f"  WARNING: {eq_path} not found")
        return None

    df = pd.read_csv(eq_path, index_col=0, parse_dates=True)

    # Handle both single-column and multi-column formats
    if isinstance(df, pd.DataFrame):
        if 'equity' in df.columns:
            series = df['equity']
        else:
            series = df.iloc[:, 0]
    else:
        series = df

    series = series.dropna()
    series.index = pd.to_datetime(series.index)
    series = series[~series.index.duplicated(keep='last')].sort_index()

    print(f"  Loaded {len(series)} equity points from {results_dir.name}")
    print(f"    Date range: {series.index[0]} to {series.index[-1]}")
    print(f"    Start: ${series.iloc[0]:,.2f} -> End: ${series.iloc[-1]:,.2f}")

    return series


def resample_to_daily(equity: pd.Series) -> pd.Series:
    """Resample an equity curve (any frequency) to daily end-of-day values.

    This normalizes H1, H4, and daily curves to a common frequency so that
    annualization factor sqrt(252) applies uniformly.
    """
    daily = equity.resample('D').last().dropna()
    return daily


def volatility_target(equity: pd.Series, target_vol: float = 0.15,
                      lookback: int = 252) -> pd.Series:
    """Volatility-target an equity curve to a specified annual volatility.

    Expects daily-frequency equity curve (use resample_to_daily first).
    Annualization factor: sqrt(252) for daily data.
    """
    returns = equity.pct_change().dropna()

    if len(returns) < 20:
        print("  WARNING: Too few returns for vol targeting, returning raw equity")
        return equity

    ann_factor = np.sqrt(252)
    rolling_vol = returns.rolling(lookback, min_periods=20).std() * ann_factor

    # Scale factor: target_vol / realized_vol
    scale = target_vol / rolling_vol.replace(0, np.nan)
    scale = scale.clip(0.1, 5.0)  # Limit leverage 0.1x to 5x
    scale = scale.fillna(1.0)

    # Apply scaling to returns
    scaled_returns = returns * scale

    # Reconstruct equity curve
    scaled_equity = (1 + scaled_returns).cumprod() * equity.iloc[0]
    scaled_equity = pd.concat([equity.iloc[:1], scaled_equity])

    actual_vol = scaled_returns.std() * ann_factor
    print(f"    Vol-targeted: realized vol {actual_vol:.1%} (target {target_vol:.0%})")

    return scaled_equity


def combine_strategies(curves: Dict[str, pd.Series],
                       method: str = 'inverse_vol',
                       target_vol: float = 0.15) -> Tuple[pd.Series, Dict]:
    """Combine multiple equity curves into a portfolio.

    All curves should already be resampled to daily frequency.

    Args:
        curves: Dict of {strategy_name: daily_equity_curve}
        method: Weighting method ('inverse_vol' or 'equal')
        target_vol: Target vol for vol-targeting step

    Returns:
        Tuple of (portfolio_equity, stats_dict)
    """
    if not curves:
        raise ValueError("No equity curves provided")

    print(f"\n{'='*70}")
    print("PORTFOLIO COMBINATION")
    print(f"{'='*70}")
    print(f"Strategies: {list(curves.keys())} ({len(curves)} total)")
    print(f"Method: {method}")
    print(f"Target vol: {target_vol:.0%}")

    # Step 1: Vol-target each curve
    print(f"\n--- Step 1: Volatility Targeting ---")
    targeted = {}
    for name, curve in curves.items():
        print(f"  {name}:")
        targeted[name] = volatility_target(curve, target_vol=target_vol)

    # Step 2: Align on common dates and compute returns
    print(f"\n--- Step 2: Align & Compute Returns ---")
    all_returns = {}
    for name, curve in targeted.items():
        rets = curve.pct_change().dropna()
        all_returns[name] = rets

    returns_df = pd.DataFrame(all_returns)
    returns_df = returns_df.dropna()
    print(f"  Common period: {len(returns_df)} trading days")
    print(f"  Date range: {returns_df.index[0]} to {returns_df.index[-1]}")

    if len(returns_df) < 60:
        print("  WARNING: Very short common period (<60 days), results may be unreliable")

    # Step 3: Compute weights
    print(f"\n--- Step 3: Portfolio Weights ---")
    ann_factor = np.sqrt(252)  # Daily data

    if method == 'inverse_vol':
        vols = returns_df.std() * ann_factor
        inv_vols = 1.0 / vols.replace(0, np.nan)
        weights = inv_vols / inv_vols.sum()
    elif method == 'equal':
        n = len(curves)
        weights = pd.Series({name: 1.0 / n for name in curves})
    else:
        raise ValueError(f"Unknown method: {method}")

    weights = weights.fillna(1.0 / len(curves))

    for name, w in weights.items():
        print(f"  {name}: {w:.1%}")

    # Step 4: Combine
    print(f"\n--- Step 4: Portfolio Construction ---")
    portfolio_returns = (returns_df * weights).sum(axis=1)

    # Use first strategy's starting capital as reference
    first_curve = list(curves.values())[0]
    initial_capital = first_curve.iloc[0]
    portfolio_equity = (1 + portfolio_returns).cumprod() * initial_capital

    # Step 5: Compute stats
    print(f"\n--- Step 5: Portfolio Statistics ---")

    # Annualized return
    days = (portfolio_equity.index[-1] - portfolio_equity.index[0]).days
    years = days / 365.25 if days > 0 else 1
    total_return = portfolio_equity.iloc[-1] / initial_capital - 1
    ann_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # Sharpe (daily data, annualized with sqrt(252))
    if len(portfolio_returns) > 0 and portfolio_returns.std() > 0:
        sharpe = portfolio_returns.mean() / portfolio_returns.std() * ann_factor
    else:
        sharpe = 0

    # Sortino
    downside = portfolio_returns[portfolio_returns < 0]
    if len(downside) > 0 and downside.std() > 0:
        sortino = portfolio_returns.mean() / downside.std() * ann_factor
    else:
        sortino = 0

    # Max drawdown
    peak = portfolio_equity.expanding().max()
    dd = (portfolio_equity - peak) / peak
    max_dd = abs(dd.min()) * 100

    # Calmar
    calmar = (ann_return * 100) / max_dd if max_dd > 0 else 0

    # Correlation matrix
    corr_matrix = returns_df.corr()

    # Per-strategy stats
    strategy_stats = {}
    for name in curves:
        rets = returns_df[name]
        s_sharpe = rets.mean() / rets.std() * ann_factor if rets.std() > 0 else 0
        s_vol = rets.std() * ann_factor
        strategy_stats[name] = {
            'sharpe': round(s_sharpe, 3),
            'annual_vol': round(s_vol * 100, 1),
        }

    stats = {
        'portfolio_sharpe': round(sharpe, 3),
        'portfolio_sortino': round(sortino, 3),
        'portfolio_ann_return': round(ann_return * 100, 2),
        'portfolio_max_dd': round(max_dd, 2),
        'portfolio_calmar': round(calmar, 3),
        'portfolio_total_return': round(total_return * 100, 2),
        'years': round(years, 1),
        'n_strategies': len(curves),
        'n_days': len(portfolio_returns),
        'weights': {k: round(v, 4) for k, v in weights.items()},
        'correlation_matrix': corr_matrix.to_dict(),
        'strategy_stats': strategy_stats,
        'method': method,
        'target_vol': target_vol,
    }

    # Print results
    print(f"\n{'='*70}")
    print("PORTFOLIO RESULTS")
    print(f"{'='*70}")
    print(f"  Initial Capital:   ${initial_capital:,.2f}")
    print(f"  Final Capital:     ${portfolio_equity.iloc[-1]:,.2f}")
    print(f"  Total Return:      {total_return*100:+.2f}%")
    print(f"  Annualized Return: {ann_return*100:.2f}%")
    print(f"  Sharpe Ratio:      {sharpe:.3f}")
    print(f"  Sortino Ratio:     {sortino:.3f}")
    print(f"  Max Drawdown:      {max_dd:.2f}%")
    print(f"  Calmar Ratio:      {calmar:.3f}")
    print(f"  Duration:          {years:.1f} years ({len(portfolio_returns)} trading days)")

    print(f"\n--- Correlation Matrix ---")
    print(corr_matrix.to_string())

    print(f"\n--- Per-Strategy (vol-targeted, daily) ---")
    for name, ss in strategy_stats.items():
        print(f"  {name}: Sharpe={ss['sharpe']:.3f}, Vol={ss['annual_vol']:.1f}%")

    # Diversification benefit
    avg_individual_sharpe = np.mean([ss['sharpe'] for ss in strategy_stats.values()])
    if avg_individual_sharpe > 0:
        diversification_ratio = sharpe / avg_individual_sharpe
        print(f"\n  Diversification ratio: {diversification_ratio:.2f}x")
        print(f"  (1.0 = no benefit, >1.0 = diversification adds value)")

    # Theoretical check for N strategies
    n_strats = len(corr_matrix)
    if n_strats >= 2:
        # Average pairwise correlation
        corr_values = []
        for i in range(n_strats):
            for j in range(i+1, n_strats):
                corr_values.append(corr_matrix.iloc[i, j])
        avg_rho = np.mean(corr_values)

        theoretical_boost = np.sqrt(n_strats / (1 + (n_strats - 1) * max(avg_rho, 0)))
        print(f"\n  Avg pairwise correlation: {avg_rho:.3f}")
        print(f"  Theoretical Sharpe boost ({n_strats} strategies): {theoretical_boost:.2f}x")

        # Print all pairwise correlations
        names = list(corr_matrix.columns)
        for i in range(n_strats):
            for j in range(i+1, n_strats):
                print(f"    {names[i]} vs {names[j]}: rho={corr_matrix.iloc[i,j]:.3f}")

    # Verdict
    print(f"\n{'='*70}")
    if sharpe >= 1.0:
        print(f"STRONG PORTFOLIO: Sharpe={sharpe:.2f}, DD={max_dd:.1f}%")
        print("Target achieved! Ready for paper trading.")
    elif sharpe >= 0.7:
        print(f"GOOD PORTFOLIO: Sharpe={sharpe:.2f}, DD={max_dd:.1f}%")
        print("Close to target. Consider adding more uncorrelated strategies.")
    elif sharpe >= 0.5:
        print(f"VIABLE PORTFOLIO: Sharpe={sharpe:.2f}, DD={max_dd:.1f}%")
    else:
        print(f"WEAK PORTFOLIO: Sharpe={sharpe:.2f}, DD={max_dd:.1f}%")
    print(f"{'='*70}")

    return portfolio_equity, stats


def save_portfolio_results(portfolio_equity: pd.Series, stats: Dict,
                           output_dir: Path):
    """Save portfolio results to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)

    portfolio_equity.to_csv(output_dir / "portfolio_equity.csv")

    # Convert correlation matrix for JSON serialization
    stats_serializable = stats.copy()
    with open(output_dir / "portfolio_stats.json", 'w') as f:
        json.dump(stats_serializable, f, indent=2, default=str)

    print(f"\nPortfolio results saved to: {output_dir}")


def main():
    """Discover and combine all available strategy equity curves."""
    print(f"\n{'='*70}")
    print("MULTI-STRATEGY PORTFOLIO COMBINER")
    print(f"{'='*70}")

    # Dynamically discover available strategies
    results_base = BASE_DIR / "results"

    print(f"\n--- Discovering Strategies ---")
    curves = {}
    for name, dirname in STRATEGY_DIRS.items():
        path = results_base / dirname
        if not path.exists():
            print(f"  {name}: not found ({dirname}/)")
            continue

        curve = load_equity_curve(path)
        if curve is not None and len(curve) > 100:
            # Resample to daily before combining
            daily_curve = resample_to_daily(curve)
            print(f"    Resampled to {len(daily_curve)} daily points")
            curves[name] = daily_curve
        else:
            print(f"  Skipping {name}: insufficient data")

    print(f"\n  Found {len(curves)} viable strategies: {list(curves.keys())}")

    if len(curves) < 2:
        print(f"\nNeed at least 2 strategies, found {len(curves)}.")
        print("Run backtests first:")
        print("  cd ML && python -m backtesting.run_gold_walkforward_backtest")
        print("  cd ML && python -m backtesting.run_indices_walkforward_backtest")
        print("  cd ML && python -m backtesting.run_gold_h4_walkforward_backtest")

        if len(curves) == 1:
            name = list(curves.keys())[0]
            print(f"\nShowing {name} standalone stats instead:")
            curve = curves[name]
            returns = curve.pct_change().dropna()
            ann_factor = np.sqrt(252)
            sharpe = returns.mean() / returns.std() * ann_factor if returns.std() > 0 else 0
            print(f"  {name} Sharpe (daily): {sharpe:.3f}")
        return

    # Combine with inverse-vol weighting
    portfolio_equity, stats = combine_strategies(
        curves, method='inverse_vol', target_vol=0.15
    )

    # Save
    output_dir = results_base / "portfolio"
    save_portfolio_results(portfolio_equity, stats, output_dir)


if __name__ == "__main__":
    main()
