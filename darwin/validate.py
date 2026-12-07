"""
validate.py - Un edge mesure est-il un edge qui dure ?
=======================================================

Un balayage sur vingt marches produit des gagnants par pur hasard. Et
meme un gagnant reel peut n'etre que la trace d'un episode : si les
paires JPY ressortent ensemble, ce n'est probablement pas six edges
independants mais un seul phenomene -- la divergence de politique
monetaire de 2022-2024 -- que le modele a appris et qui ne se repetera
pas a l'identique.

Ce module coupe la periode en tranches chronologiques et mesure l'edge
dans chacune. Trois issues :

  PERSISTANT  l'edge tient sur la plupart des tranches, y compris la
              plus recente. C'est le seul cas qui justifie d'engager
              du capital.

  EPISODIQUE  l'edge est concentre sur une ou deux tranches et absent
              ailleurs. Le modele a appris un episode. Il rapportera
              encore si l'episode revient, ce qu'on ne sait pas.

  DISPARU     l'edge existait et n'existe plus sur la tranche recente.
              C'est le cas le plus dangereux : un backtest global
              flatteur, un present vide.

La tranche la plus recente pese plus que les autres : c'est la seule
qui ressemble a ce qu'on va trader.

Usage :
    python3 -m darwin.validate --symbol USDJPY --timeframe H4
    python3 -m darwin.validate --symbols USDJPY GBPJPY EURJPY --timeframe H4
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.arena import Arena, WalkForwardSignals, rolling_worlds  # noqa: E402
from darwin.contracts import WorldSpec  # noqa: E402
from darwin.diagnose import measure_signals  # noqa: E402

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"

#: Seuil sous lequel les couts consomment la marge avant le compte.
EDGE_THRESHOLD = 0.52

#: En dessous, la proportion mesuree est trop bruitee pour conclure.
#: L'ecart-type d'une proportion sur n tirages vaut ~0.5/sqrt(n) : a
#: 400 tirages il est de 2,5 points, soit l'ordre de grandeur de l'edge
#: qu'on cherche.
MIN_SAMPLE_PER_SLICE = 400


@dataclass
class Slice:
    start: str
    end: str
    accuracy: float = 0.0
    sample: int = 0
    bars: int = 0
    error: str = ""

    @property
    def usable(self) -> bool:
        return not self.error and self.sample >= MIN_SAMPLE_PER_SLICE

    @property
    def has_edge(self) -> bool:
        return self.usable and self.accuracy >= EDGE_THRESHOLD


@dataclass
class Validation:
    symbol: str
    timeframe: str
    slices: List[Slice] = field(default_factory=list)

    @property
    def usable_slices(self) -> List[Slice]:
        return [s for s in self.slices if s.usable]

    @property
    def recent(self) -> Optional[Slice]:
        """La tranche la plus recente : la seule qui ressemble au present."""
        usable = self.usable_slices
        return usable[-1] if usable else None

    @property
    def mean_accuracy(self) -> float:
        usable = self.usable_slices
        return statistics.fmean(s.accuracy for s in usable) if usable else 0.0

    @property
    def spread(self) -> float:
        """Ecart-type entre tranches. Eleve = edge instable."""
        usable = self.usable_slices
        if len(usable) < 2:
            return 0.0
        return statistics.stdev(s.accuracy for s in usable)

    @property
    def winning_slices(self) -> int:
        return sum(1 for s in self.usable_slices if s.has_edge)

    def verdict(self) -> tuple[str, str]:
        usable = self.usable_slices
        if len(usable) < 3:
            return ("indetermine",
                    f"{len(usable)} tranche(s) exploitable(s) seulement : "
                    f"pas de quoi juger la persistance.")

        recent = self.recent
        share = self.winning_slices / len(usable)

        if recent is not None and not recent.has_edge:
            if self.winning_slices:
                return ("disparu",
                        f"L'edge tenait sur {self.winning_slices}/{len(usable)} "
                        f"tranches mais PAS sur la plus recente "
                        f"({recent.accuracy:.1%} sur {recent.start}→{recent.end}). "
                        f"Un backtest global flatteur et un present vide : "
                        f"c'est le cas le plus dangereux.")
            return ("absent",
                    f"Aucune tranche ne depasse {EDGE_THRESHOLD:.0%}. "
                    f"Le resultat global etait du bruit agrege.")

        if share >= 0.6:
            return ("persistant",
                    f"L'edge tient sur {self.winning_slices}/{len(usable)} tranches, "
                    f"la plus recente comprise ({recent.accuracy:.1%}). "
                    f"Moyenne {self.mean_accuracy:.1%}, dispersion "
                    f"{self.spread:.1%}. C'est le seul cas qui justifie "
                    f"d'engager du capital.")

        return ("episodique",
                f"L'edge n'apparait que sur {self.winning_slices}/{len(usable)} "
                f"tranches (moyenne {self.mean_accuracy:.1%}, dispersion "
                f"{self.spread:.1%}). Le modele a appris un episode. Il "
                f"rapportera si l'episode revient, ce qu'on ne sait pas.")


def validate(symbol: str, timeframe: str,
             start: str = "2021-02-15", end: str = "2026-02-12",
             slices: int = 5, seed: int = 42,
             overlap: float = 0.0) -> Validation:
    """
    Mesure l'edge tranche par tranche, chronologiquement.

    Chaque tranche a son propre walk-forward : le modele d'une tranche
    n'a jamais vu les barres des tranches suivantes.
    """
    result = Validation(symbol=symbol, timeframe=timeframe)
    base = WorldSpec(symbol, timeframe, start, end, seed=seed)

    for window in rolling_worlds(base, slices, overlap=overlap):
        row = Slice(start=window.start, end=window.end)
        try:
            arena = Arena(window, WalkForwardSignals(n_folds=4, seed=seed,
                                                     min_train_bars=400))
            sealed = arena.build()
            row.bars = sealed.bar_count
            quality = measure_signals(arena._signals,
                                      arena._df["direction_label"])
            row.accuracy = quality.directional_accuracy
            row.sample = quality.directional_count
        except Exception as exc:                      # noqa: BLE001
            row.error = f"{type(exc).__name__}: {exc}"[:70]
        result.slices.append(row)

    return result


def report(results: Sequence[Validation]) -> None:
    colours = {"persistant": GREEN, "episodique": YELLOW,
               "disparu": RED, "absent": RED, "indetermine": DIM}

    for result in results:
        print(f"\n{BOLD}{'─' * 80}{RESET}")
        print(f"{BOLD}  {result.symbol} {result.timeframe} — l'edge tient-il "
              f"dans le temps ?{RESET}")
        print(f"{BOLD}{'─' * 80}{RESET}\n")
        print(f"  {'periode':<26}{'bon sens':>11}{'echantillon':>13}  ")
        print(f"  {'-' * 54}")

        for index, row in enumerate(result.slices):
            label = f"{row.start} → {row.end}"
            if row.error:
                print(f"  {label:<26}{RED}{'erreur':>11}{RESET}   {DIM}{row.error}{RESET}")
                continue
            if not row.usable:
                print(f"  {label:<26}{DIM}{row.accuracy:>10.1%}{RESET}"
                      f"{row.sample:>13}   {DIM}echantillon trop mince{RESET}")
                continue
            colour = GREEN if row.has_edge else RED
            marker = "  ← la plus recente" if index == len(result.slices) - 1 else ""
            print(f"  {label:<26}{colour}{row.accuracy:>10.1%}{RESET}"
                  f"{row.sample:>13}{DIM}{marker}{RESET}")

        verdict, explanation = result.verdict()
        colour = colours.get(verdict, "")
        print(f"\n  {BOLD}verdict : {colour}{verdict.upper()}{RESET}")
        for line in _wrap(explanation, 74):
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
        description="Dit si un edge mesure persiste, ou n'etait qu'un episode.")
    parser.add_argument("--symbols", nargs="+", default=["USDJPY"])
    parser.add_argument("--timeframe", default="H4")
    parser.add_argument("--start", default="2021-02-15")
    parser.add_argument("--end", default="2026-02-12")
    parser.add_argument("--slices", type=int, default=5)
    parser.add_argument("--overlap", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("backtesting.backtest_engine").setLevel(logging.ERROR)
    logging.getLogger("darwin.arena").setLevel(logging.ERROR)

    results = []
    for symbol in args.symbols:
        print(f"  mesure de {symbol} {args.timeframe}...", flush=True)
        results.append(validate(symbol, args.timeframe, args.start, args.end,
                                args.slices, args.seed, args.overlap))
    report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
