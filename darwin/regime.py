"""
regime.py - Une seule definition du regime de marche, pour tout le systeme
===========================================================================

Les jeux de donnees du depot portent chacun leur propre `regime_label`,
avec des conventions differentes (run_crypto_walkforward dit 0=TRENDING,
run_gold_walkforward autre chose, le parquet labellise une troisieme).
Impossible de comparer des strategies sur des regimes qui ne veulent pas
dire la meme chose d'un symbole a l'autre.

Darwin tranche : il mesure le regime lui-meme, a partir de deux grandeurs
observables sur les prix -- la volatilite realisee et la force de la
tendance. Une definition, ecrite une fois, appliquee partout.

Le moteur de backtest, lui, continue d'utiliser le `regime` du jeu de
donnees pour son filtre `allowed_regimes` : on ne touche pas a son
comportement.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from darwin.contracts import MarketRegime, RegimeReading

#: Au-dela de ce percentile de volatilite, on parle de crise.
CRISIS_VOL_PERCENTILE = 0.97

#: Au-dela de ce percentile, le marche est considere volatil.
VOLATILE_VOL_PERCENTILE = 0.70

#: Percentile de force de tendance au-dela duquel la direction est jugee nette.
#:
#: Volontairement un percentile et non un seuil d'ADX en dur. L'ADX des
#: parquets du depot a une moyenne de 37 et une mediane de 36, tres
#: au-dessus de la distribution classique : la regle d'ecole « ADX > 25 »
#: y classerait 73 % des barres en tendance, ce qui n'est plus un
#: discriminant mais une constante. Un percentile s'adapte a l'echelle
#: reelle de l'indicateur, quel que soit le symbole ou le jeu de donnees.
TREND_PERCENTILE = 0.60

#: Fenetre de calcul de la volatilite realisee, en barres.
VOL_WINDOW = 48

#: Historique sur lequel la volatilite du moment est situee en percentile.
VOL_PERCENTILE_LOOKBACK = 2000


def _annualised_vol(returns: pd.Series, bars_per_year: float) -> pd.Series:
    return returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std() * np.sqrt(bars_per_year)


def bars_per_year(timeframe: str) -> float:
    """Nombre approximatif de barres par an, pour annualiser la volatilite."""
    table = {"M1": 372_000, "M5": 74_400, "M15": 24_800, "M30": 12_400,
             "H1": 6_200, "H4": 1_550, "D1": 260, "W1": 52}
    return table.get(timeframe.upper(), 6_200)


def _raw_trend(df: pd.DataFrame) -> pd.Series:
    """
    Mesure brute de directionnalite, dans l'unite que fournit la source.
    L'ADX quand il est present (parquets labellises), sinon l'ecart
    relatif entre EMA rapide et lente.
    """
    if "adx" in df.columns and df["adx"].notna().any():
        return df["adx"]

    if {"ema_fast", "ema_slow"}.issubset(df.columns):
        fast, slow = df["ema_fast"], df["ema_slow"]
    else:
        fast = df["close"].ewm(span=12, adjust=False).mean()
        slow = df["close"].ewm(span=50, adjust=False).mean()
    return (fast - slow).abs() / df["close"].replace(0, np.nan)


def _trend_strength(df: pd.DataFrame) -> pd.Series:
    """
    Force de tendance ramenee en percentile glissant (0..1) : « a quel
    point ce marche est-il directionnel en ce moment, compare a ce qu'il
    a ete recemment ». Sans unite, donc comparable entre symboles et
    insensible a l'echelle propre de l'indicateur source.
    """
    raw = _raw_trend(df)
    return raw.rolling(VOL_PERCENTILE_LOOKBACK, min_periods=200).rank(pct=True)


def classify_bars(df: pd.DataFrame, timeframe: str = "H1") -> pd.DataFrame:
    """
    Etiquette chaque barre avec son regime, plus les mesures qui ont mene
    a cette etiquette.

    Rien dans ce calcul ne regarde le futur : volatilite et tendance sont
    des fenetres glissantes qui ne voient que le passe. C'est ce qui
    autorise a s'en servir pour attribuer les trades a un regime.

    Retourne un DataFrame indexe comme `df`, colonnes :
    regime, realized_vol, vol_percentile, trend_strength.
    """
    if "close" not in df.columns:
        raise ValueError("classify_bars attend au moins une colonne 'close'")

    returns = df["close"].pct_change()
    vol = _annualised_vol(returns, bars_per_year(timeframe))

    # Percentile glissant : ou se situe la volatilite du moment par rapport
    # a ce que ce marche a connu recemment. min_periods laisse les
    # premieres barres a NaN plutot que de les juger sur trois points.
    vol_pct = vol.rolling(VOL_PERCENTILE_LOOKBACK, min_periods=200).rank(pct=True)

    trend = _trend_strength(df)

    regime = pd.Series(MarketRegime.CALM_RANGE.value, index=df.index, dtype=object)
    is_trending = trend >= TREND_PERCENTILE
    is_volatile = vol_pct >= VOLATILE_VOL_PERCENTILE
    is_crisis = vol_pct >= CRISIS_VOL_PERCENTILE

    regime[is_volatile & is_trending] = MarketRegime.VOLATILE_TREND.value
    regime[is_volatile & ~is_trending] = MarketRegime.VOLATILE_RANGE.value
    regime[~is_volatile & is_trending] = MarketRegime.CALM_TREND.value
    regime[is_crisis] = MarketRegime.CRISIS.value

    # Tant qu'on n'a pas assez d'historique pour situer la volatilite, on
    # ne pretend pas connaitre le regime.
    regime[vol_pct.isna()] = MarketRegime.CALM_RANGE.value

    return pd.DataFrame({
        "regime": regime,
        "realized_vol": vol,
        "vol_percentile": vol_pct,
        "trend_strength": trend,
    }, index=df.index)


def read_regime(df: pd.DataFrame,
                timeframe: str = "H1",
                mean_correlation: float = 0.0,
                tail_bars: int = 48) -> RegimeReading:
    """
    Lit le regime courant : l'etiquette dominante sur les `tail_bars`
    dernieres barres, avec sa nettete.

    La confiance est la part des barres recentes qui s'accordent sur la
    meme etiquette. Un marche qui hesite entre deux regimes produit une
    confiance basse -- et le cerveau doit alors allouer prudemment.
    """
    classified = classify_bars(df, timeframe)
    tail = classified.tail(max(tail_bars, 1))
    if tail.empty:
        return RegimeReading(MarketRegime.CALM_RANGE, 0.0, 0.0, 0.0, 0.0,
                             mean_correlation, notes="aucune barre a lire")

    counts = tail["regime"].value_counts()
    dominant = MarketRegime(counts.index[0])
    confidence = float(counts.iloc[0] / len(tail))

    def _last(col: str) -> float:
        series = tail[col].dropna()
        return float(series.iloc[-1]) if len(series) else 0.0

    return RegimeReading(
        regime=dominant,
        confidence=round(confidence, 4),
        realized_vol=round(_last("realized_vol"), 6),
        vol_percentile=round(_last("vol_percentile"), 4),
        trend_strength=round(_last("trend_strength"), 4),
        mean_correlation=round(mean_correlation, 4),
        notes=f"{counts.iloc[0]}/{len(tail)} barres recentes en « {dominant.label_fr} »",
    )
