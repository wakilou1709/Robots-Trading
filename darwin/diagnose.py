"""
diagnose.py - Ou est le plafond ?
==================================

Quand rien n'atteint la production, il y a trois causes possibles et une
seule bonne reponse pour chacune. Les confondre fait perdre des mois.

  1. LE MODELE NE PREDIT RIEN. Les signaux valent un tirage au sort.
     Aucun reglage d'execution ne sauve ca -- il faut de meilleures
     features ou une meilleure cible.

  2. LES COUTS MANGENT TOUT. Le modele a un edge, mais le spread, le
     slippage et les commissions le devorent. Reponse : trader moins
     souvent, viser plus loin, ou changer d'instrument.

  3. L'EXECUTION EST MAUVAISE. Modele correct, couts supportables, mais
     les stops, les cibles ou le dimensionnement gachent l'edge. C'est
     la que l'evolution sert a quelque chose.

Ce module mesure les trois, dans cet ordre, et dit lequel bloque.

L'outil decisif est l'oracle : on rejoue le MEME monde avec des signaux
parfaits. Si une strategie ne gagne pas d'argent meme en connaissant le
futur, le probleme n'est pas le modele -- il est en aval.

Usage :
    python3 -m darwin.diagnose
    python3 -m darwin.diagnose --symbol GBPJPY --timeframe H1
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.arena import Arena, OracleSignals, WalkForwardSignals  # noqa: E402
from darwin.contracts import Evaluation, Genome, WorldSpec  # noqa: E402

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"


@dataclass
class SignalQuality:
    """Ce que vaut le modele de signaux, hors de toute execution."""

    accuracy: float = 0.0             # part de predictions correctes, 3 classes
    baseline: float = 0.0             # part de la classe majoritaire
    directional_accuracy: float = 0.0  # LE chiffre qui compte, voir ci-dessous
    directional_count: int = 0
    coverage: float = 0.0             # part des barres ou il ose un signal
    sell_bias: float = 0.0            # part des signaux directionnels qui sont des ventes

    @property
    def edge(self) -> float:
        """Points de pourcentage au-dessus du hasard eclaire."""
        return self.accuracy - self.baseline

    @property
    def has_edge(self) -> bool:
        """
        Un edge directionnel reel. Le seuil de 52 % n'est pas arbitraire :
        en dessous, les couts de transaction consomment la marge avant
        qu'elle n'arrive au compte.
        """
        return self.directional_accuracy > 0.52 and self.directional_count >= 100

    @property
    def is_inverted(self) -> bool:
        """
        Se tromper systematiquement est une information exploitable :
        il suffit d'inverser les signaux. Se tromper au hasard ne l'est
        pas. Le seuil est symetrique de `has_edge`.
        """
        return self.directional_accuracy < 0.48 and self.directional_count >= 100


@dataclass
class Diagnosis:
    world: str
    signals: SignalQuality
    honest: Evaluation
    oracle: Evaluation
    cost_drag: float = 0.0            # couts / |PnL brut|

    @property
    def verdict(self) -> Tuple[str, str]:
        """(cause, que faire) -- en francais, sans detour."""
        if self.oracle.trade_count == 0:
            return ("indetermine",
                    "Meme avec des signaux parfaits, aucun trade n'a ete pris. "
                    "Les filtres d'entree rejettent tout : verifier "
                    "min_quality_score et allowed_regimes avant tout le reste.")

        oracle_profitable = self.oracle.total_return > 0.10

        if not oracle_profitable:
            return ("couts",
                    "Meme en connaissant le futur, cette configuration ne gagne "
                    "pas d'argent. Le probleme n'est pas le modele : les couts "
                    "ou les regles de sortie detruisent l'edge avant qu'il "
                    "n'arrive au compte. Viser des mouvements plus amples "
                    "(timeframe superieur, TP plus lointain) ou un instrument "
                    "moins couteux.")

        if self.signals.is_inverted:
            return ("modele_inverse",
                    f"Le modele se trompe systematiquement : "
                    f"{self.signals.directional_accuracy:.1%} de sens correct sur "
                    f"{self.signals.directional_count} cas comparables. Se tromper "
                    f"avec constance est exploitable -- verifier d'abord qu'aucune "
                    f"etiquette n'est inversee dans la preparation des donnees, "
                    f"puis tester l'inversion des signaux sur une periode tenue a "
                    f"l'ecart.")

        if not self.signals.has_edge:
            bias = ""
            if self.signals.sell_bias > 0.65 or self.signals.sell_bias < 0.35:
                side = "ventes" if self.signals.sell_bias > 0.5 else "achats"
                bias = (f" Le modele penche en outre vers les {side} "
                        f"({max(self.signals.sell_bias, 1 - self.signals.sell_bias):.0%} "
                        f"de ses signaux) alors que la realite est equilibree : "
                        f"il a appris un biais, pas un signal.")
            return ("modele",
                    f"L'execution tient la route : avec des signaux parfaits, "
                    f"ce monde rapporte {self.oracle.total_return:+.1%}. Mais le "
                    f"modele donne le bon sens dans "
                    f"{self.signals.directional_accuracy:.1%} des cas -- un tirage "
                    f"au sort.{bias} Aucun reglage d'execution ne compensera : il "
                    f"faut de meilleures features, un horizon plus long, ou une "
                    f"cible mieux posee.")

        return ("execution",
                f"Le modele a un edge ({self.signals.directional_accuracy:.1%} "
                f"de direction correcte) et l'execution est viable "
                f"({self.oracle.total_return:+.1%} avec signaux parfaits). "
                f"L'ecart se joue sur les stops, les cibles et le "
                f"dimensionnement : c'est exactement ce que l'evolution "
                f"optimise. Faire tourner plus de generations.")


def measure_signals(signals: pd.DataFrame, truth: pd.Series) -> SignalQuality:
    """
    Compare les signaux produits aux etiquettes reelles.

    On ne juge que les barres ou le modele a reellement predit -- la
    premiere tranche walk-forward n'a pas de modele et reste en attente ;
    la compter comme « correcte » ou « fausse » fausserait tout.
    """
    aligned = truth.reindex(signals.index)
    predicted = signals["direction"].astype(int)

    # La tranche 0 n'a recu aucune prediction : direction 1 (attente)
    # partout ET quality a zero. On la reconnait a la qualite nulle.
    evaluated = signals["quality"] > 0
    if not evaluated.any():
        return SignalQuality()

    pred = predicted[evaluated]
    real = aligned[evaluated]
    valid = real.notna()
    pred, real = pred[valid], real[valid].astype(int)

    if len(pred) == 0:
        return SignalQuality()

    accuracy = float((pred == real).mean())
    baseline = float(real.value_counts(normalize=True).max())

    predicts_direction = pred != 1

    # LE chiffre qui compte : quand le modele ET la realite sont tous
    # deux directionnels, le sens est-il le bon ?
    #
    # Comparer sur « le modele est directionnel » seulement est trompeur :
    # predire VENTE alors que la realite etait ATTENTE compte alors comme
    # une erreur de direction, ce qui gonfle le taux d'echec et laisse
    # croire a un edge inverse exploitable la ou il n'y a que du bruit.
    # Sur EURUSD H1 l'ecart entre les deux mesures etait de 35,7 % contre
    # 50,5 % -- un diagnostic entierement different.
    comparable = predicts_direction & (real != 1)
    directional_count = int(comparable.sum())
    directional_accuracy = (float((pred[comparable] == real[comparable]).mean())
                            if directional_count else 0.0)

    sells = int((pred == 0).sum())
    sell_bias = (sells / int(predicts_direction.sum())
                 if predicts_direction.any() else 0.0)

    return SignalQuality(
        accuracy=round(accuracy, 4),
        baseline=round(baseline, 4),
        directional_accuracy=round(directional_accuracy, 4),
        directional_count=directional_count,
        coverage=round(float(predicts_direction.mean()), 4),
        sell_bias=round(sell_bias, 4),
    )


def diagnose(symbol: str = "EURUSD", timeframe: str = "H1",
             start: str = "2021-02-15", end: str = "2026-02-12",
             capital: float = 100_000.0, seed: int = 42) -> Diagnosis:
    """Mesure les trois causes possibles sur un meme marche."""
    logging.getLogger("backtesting.backtest_engine").setLevel(logging.ERROR)
    logging.getLogger("darwin.arena").setLevel(logging.ERROR)

    base = WorldSpec(symbol, timeframe, start, end,
                     initial_capital=capital, seed=seed)
    control = Genome.from_config_defaults()

    honest_arena = Arena(base, WalkForwardSignals(n_folds=5, seed=seed))
    honest_world = honest_arena.build()
    honest = honest_arena.evaluate(control)

    quality = measure_signals(honest_arena._signals,
                              honest_arena._df["direction_label"])

    oracle_arena = Arena(base, OracleSignals())
    oracle_arena.build()
    oracle = oracle_arena.evaluate(control)

    gross = abs(honest.total_return * capital) + honest.total_costs
    drag = honest.total_costs / gross if gross > 0 else 0.0

    return Diagnosis(world=honest_world.describe(), signals=quality,
                     honest=honest, oracle=oracle, cost_drag=round(drag, 4))


def report(result: Diagnosis) -> None:
    print(f"\n{BOLD}{'=' * 78}{RESET}")
    print(f"{BOLD}  DIAGNOSTIC — {result.world}{RESET}")
    print(f"{BOLD}{'=' * 78}{RESET}\n")

    q = result.signals
    print(f"{BOLD}1. LE MODELE PREDIT-IL QUELQUE CHOSE ?{RESET}")
    print(f"   exactitude globale      {q.accuracy:>7.1%}   "
          f"{DIM}(classe majoritaire : {q.baseline:.1%}){RESET}")
    colour = GREEN if q.has_edge else (YELLOW if q.is_inverted else RED)
    print(f"   bon sens, cas comparables {colour}{q.directional_accuracy:>5.1%}{RESET}   "
          f"{DIM}sur {q.directional_count} cas — 50 % = pile ou face{RESET}")
    print(f"   couverture              {q.coverage:>7.1%}   "
          f"{DIM}part des barres ou il ose un signal{RESET}")
    print(f"   penchant vendeur        {q.sell_bias:>7.1%}   "
          f"{DIM}part de ventes parmi ses signaux{RESET}")
    if q.has_edge:
        state = GREEN + "edge reel" + RESET
    elif q.is_inverted:
        state = YELLOW + "se trompe avec constance — exploitable" + RESET
    else:
        state = RED + "pile ou face — rien a convertir" + RESET
    print(f"   -> {state}\n")

    print(f"{BOLD}2. LES COUTS LAISSENT-ILS PASSER L'EDGE ?{RESET}")
    print(f"   couts payes             {result.honest.total_costs:>10,.0f}")
    print(f"   part du flux brut       {result.cost_drag:>9.1%}")
    print(f"   trades                  {result.honest.trade_count:>10d}\n")

    print(f"{BOLD}3. L'EXECUTION TIENT-ELLE AVEC DES SIGNAUX PARFAITS ?{RESET}")
    print(f"   {'':24}{'honnete':>12}{'oracle':>14}")
    for label, attribute, fmt in (("rendement", "total_return", "{:+.2%}"),
                                  ("drawdown", "max_drawdown", "{:.2%}"),
                                  ("trades", "trade_count", "{:d}"),
                                  ("fitness", "fitness", "{:.4f}")):
        h = getattr(result.honest, attribute)
        o = getattr(result.oracle, attribute)
        print(f"   {label:<24}{fmt.format(h):>12}{fmt.format(o):>14}")
    print(f"\n   {DIM}L'oracle connait le futur : ces chiffres sont un plafond "
          f"theorique,{RESET}\n   {DIM}jamais atteignable. Ils ne disent pas combien "
          f"on peut gagner,{RESET}\n   {DIM}seulement si l'execution est capable de "
          f"convertir un edge.{RESET}\n")

    cause, advice = result.verdict
    colours = {"modele": RED, "modele_inverse": YELLOW, "couts": RED,
               "execution": GREEN, "indetermine": YELLOW}
    print(f"{BOLD}{'─' * 78}{RESET}")
    print(f"{BOLD}  VERDICT : {colours.get(cause, '')}{cause.upper()}{RESET}")
    print(f"{BOLD}{'─' * 78}{RESET}")
    for line in _wrap(advice, 76):
        print(f"  {line}")
    print()


def _wrap(text: str, width: int) -> List[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dit si le plafond est dans le modele, les couts ou l'execution.")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--start", default="2021-02-15")
    parser.add_argument("--end", default="2026-02-12")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)
    try:
        report(diagnose(args.symbol, args.timeframe, args.start, args.end,
                        args.capital, args.seed))
    except FileNotFoundError as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
