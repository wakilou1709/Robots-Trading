"""
Options binaires : mesurer AVANT de parier.

Un pari binaire paie environ 80 % du montant s'il est gagne et en perd
100 % sinon. Il faut donc gagner plus de 1 / 1,8 = 55,6 % des paris
rien que pour ne pas perdre. Au-dessous, chaque pari est une perte
attendue, quelle que soit la gestion de mise (martingale comprise).

Ce module mesure, sans tricher, si un modele fait mieux que ce seuil :

- l'expiration du pari est EXACTEMENT l'horizon que le modele a appris
  (l'ancien systeme apprenait 4 heures et pariait sur 5 minutes) ;
- reentrainement mensuel sur le seul passe, avec une coupure de
  `expiry` barres avant le mois teste (les etiquettes de fin
  d'entrainement regardent sinon dans le mois teste) ;
- un pari est verdict a la cloture de la barre `t + expiry` ; prix
  egal = mise rendue (regle IQ Option) ;
- on rapporte la borne BASSE de l'intervalle de confiance a 95 % du
  taux de reussite : un 57 % sur 200 paris n'est pas une preuve.

    python -m darwin.binary --symbols EURUSD,GBPUSD --timeframe M15 --expiry 1
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "ML", _ROOT / "ML" / "data_collection"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from darwin.live_signals import _bars_with_features, _features  # noqa: E402

PAYOUT = 0.80
MODEL_PARAMS = dict(n_estimators=150, max_depth=6, min_samples_leaf=50,
                    n_jobs=-1, random_state=42)
MIN_TRAIN_BARS = 5_000

#: Les donnees MT5 sont des prix BID. Au passage de nuit le spread
#: s'elargit (x10), le bid chute puis remonte : une « hausse » previsible
#: a 70 %, qui n'existe pas chez IQ Option. Premiere mesure : 333 des 600
#: paris « gagnants » de GBPUSD tombaient a minuit. On exclut donc la
#: variable spread du modele, et tout pari dont l'entree ou l'expiration
#: tombe sur une barre a spread anormal.
WIDE_SPREAD = 3.0      # x la mediane glissante


def breakeven(payout: float = PAYOUT) -> float:
    return 1.0 / (1.0 + payout)


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    """Borne basse de l'intervalle de Wilson : prudente sur peu de paris."""
    if n == 0:
        return 0.0
    p = wins / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def binary_labels(close: pd.Series, expiry: int) -> pd.Series:
    """1 si le prix est plus haut a l'expiration, 0 s'il est plus bas,
    NaN si egal (mise rendue) ou si l'expiration est hors des donnees."""
    future = close.shift(-expiry)
    label = pd.Series(np.where(future > close, 1.0, np.where(future < close, 0.0, np.nan)),
                      index=close.index)
    label[future.isna()] = np.nan
    return label


def clean_bars(frame: pd.DataFrame, expiry: int) -> pd.Series:
    """Vrai si ni la barre d'entree ni celles jusqu'a l'expiration n'ont
    un spread anormal (passage de nuit, annonce, marche ferme)."""
    if "spread" not in frame.columns or not (frame["spread"] > 0).any():
        return pd.Series(True, index=frame.index)
    spread = frame["spread"].astype(float)
    normal = spread.rolling(24 * 20, min_periods=50).median().bfill()
    wide = spread > WIDE_SPREAD * normal.clip(lower=1)
    span = wide.copy()
    for k in range(1, expiry + 1):
        span |= wide.shift(-k, fill_value=True)
    return ~span


def walk_forward_probabilities(frame: pd.DataFrame, expiry: int,
                               start: Optional[pd.Timestamp] = None,
                               model_params: Optional[dict] = None) -> pd.Series:
    """
    Probabilite de hausse a l'expiration, calculee mois par mois par un
    modele qui n'a vu que les barres dont le verdict etait CONNU avant
    le debut du mois.
    """
    from sklearn.ensemble import RandomForestClassifier

    X = _features(frame).drop(columns=["spread"], errors="ignore")
    y = binary_labels(frame["close"], expiry)
    y[~clean_bars(frame, expiry)] = np.nan       # on n'apprend pas l'artefact
    proba = pd.Series(np.nan, index=frame.index)
    months = frame.index.to_period("M").unique()
    for month in months:
        m_start = month.start_time
        if start is not None and m_start < start:
            continue
        in_month = (frame.index >= m_start) & (frame.index < (month + 1).start_time)
        before = np.flatnonzero(frame.index < m_start)
        if len(before) <= expiry + MIN_TRAIN_BARS:
            continue
        cut = before[: len(before) - expiry]            # verdicts connus avant le mois
        train = y.iloc[cut].notna()
        Xt, yt = X.iloc[cut][train.values], y.iloc[cut][train.values]
        if yt.nunique() < 2:
            continue
        model = RandomForestClassifier(**(model_params or MODEL_PARAMS))
        model.fit(Xt.values, yt.values.astype(int))
        up = list(model.classes_).index(1)
        proba[in_month] = model.predict_proba(X[in_month].values)[:, up]
    return proba


@dataclass
class BinaryReport:
    symbol: str
    timeframe: str
    expiry: int
    threshold: float
    bets: int
    wins: int
    refunds: int
    payout: float = PAYOUT
    by_year: Dict[int, float] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        return self.wins / self.bets if self.bets else 0.0

    @property
    def lower_bound(self) -> float:
        return wilson_lower(self.wins, self.bets)

    @property
    def edge_per_bet(self) -> float:
        """Gain moyen par unite misee (0,02 = +2 % de la mise par pari)."""
        return self.win_rate * self.payout - (1 - self.win_rate) if self.bets else 0.0

    @property
    def proven(self) -> bool:
        """Rentable meme a la borne basse, ET chaque annee au-dessus du seuil."""
        return (self.bets >= 300 and self.lower_bound > breakeven(self.payout)
                and all(r > breakeven(self.payout) for r in self.by_year.values()))

    def line(self) -> str:
        verdict = "PROUVE" if self.proven else "non"
        years = " ".join(f"{y}:{r:.1%}" for y, r in sorted(self.by_year.items()))
        return (f"{self.symbol} {self.timeframe} exp={self.expiry} seuil={self.threshold:.2f} | "
                f"{self.bets} paris, {self.win_rate:.1%} gagnes (borne basse "
                f"{self.lower_bound:.1%}, seuil {breakeven(self.payout):.1%}) | "
                f"{self.edge_per_bet:+.1%}/pari | {verdict} | {years}")


def score(frame: pd.DataFrame, proba: pd.Series, expiry: int, threshold: float,
          symbol: str = "", timeframe: str = "", payout: float = PAYOUT,
          hours: Optional[Sequence[int]] = None) -> BinaryReport:
    """Paris pris quand la confiance depasse le seuil ; un pari a la fois."""
    close = frame["close"].values
    p = proba.where(clean_bars(frame, expiry)).values
    idx = frame.index
    bets = wins = refunds = 0
    per_year: Dict[int, List[int]] = {}
    busy_until = -1
    for i in range(len(frame) - expiry):
        if i <= busy_until or np.isnan(p[i]):
            continue
        if hours is not None and idx[i].hour not in hours:
            continue
        conf = max(p[i], 1 - p[i])
        if conf < threshold:
            continue
        call = p[i] >= 0.5
        move = close[i + expiry] - close[i]
        busy_until = i + expiry - 1
        if move == 0:
            refunds += 1
            continue
        won = (move > 0) == call
        bets += 1
        wins += won
        per_year.setdefault(idx[i].year, []).append(int(won))
    by_year = {y: sum(v) / len(v) for y, v in per_year.items() if len(v) >= 30}
    return BinaryReport(symbol, timeframe, expiry, threshold, bets, wins, refunds,
                        payout, by_year)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Mesure honnete d'un modele d'options binaires.")
    p.add_argument("--symbols", default="EURUSD,GBPUSD,USDJPY,AUDUSD,USDCAD")
    p.add_argument("--timeframe", default="H1")
    p.add_argument("--expiry", type=int, default=1, help="expiration, en barres")
    p.add_argument("--thresholds", default="0.50,0.55,0.58,0.60,0.65")
    p.add_argument("--payout", type=float, default=PAYOUT)
    p.add_argument("--start", default=None, help="premier mois teste (AAAA-MM)")
    args = p.parse_args(argv)

    thresholds = [float(t) for t in args.thresholds.split(",")]
    start = pd.Timestamp(args.start) if args.start else None
    proven = 0
    for symbol in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        frame = _bars_with_features(symbol, args.timeframe)
        proba = walk_forward_probabilities(frame, args.expiry, start=start)
        for t in thresholds:
            r = score(frame, proba, args.expiry, t, symbol, args.timeframe, args.payout)
            proven += r.proven
            print(r.line(), flush=True)
    print(f"\nseuil de rentabilite a {args.payout:.0%} de gain : {breakeven(args.payout):.1%}")
    print(f"configurations prouvees : {proven}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
