"""
sweep.py - Ou un edge existe-t-il, et ou n'y a-t-il rien ?
===========================================================

Faire tourner l'evolution sur un marche sans edge coute du temps et ne
produit rien : l'usine optimise la conversion d'un signal qui n'existe
pas. Ce balayage dit, avant d'investir ce temps, sur quels marches il y
a quelque chose a convertir.

Il mesure la meme chose que diagnose.py, mais sur toute la grille
disponible, et classe les marches par qualite de signal.

Ce qui compte est une seule colonne : le pourcentage de bon sens quand
le modele ET la realite sont directionnels. 50 % est une piece lancee.
52 % est le seuil en dessous duquel les couts consomment la marge avant
qu'elle n'arrive au compte.

Usage :
    python3 -m darwin.sweep
    python3 -m darwin.sweep --timeframes H4 --min-edge 0.52
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.arena import DATA_ROOT, Arena, WalkForwardSignals  # noqa: E402
from darwin.contracts import Genome, WorldSpec  # noqa: E402
from darwin.diagnose import SignalQuality, measure_signals  # noqa: E402

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"


@dataclass
class MarketResult:
    symbol: str
    timeframe: str
    bars: int = 0
    signals: Optional[SignalQuality] = None
    control_return: float = 0.0
    control_trades: int = 0
    error: str = ""
    seconds: float = 0.0

    @property
    def accuracy(self) -> float:
        return self.signals.directional_accuracy if self.signals else 0.0

    @property
    def sample(self) -> int:
        return self.signals.directional_count if self.signals else 0

    @property
    def usable(self) -> bool:
        """
        Assez d'echantillon pour que le chiffre veuille dire quelque
        chose. En dessous, l'ecart-type sur une proportion depasse
        l'ecart qu'on cherche a mesurer.
        """
        return not self.error and self.sample >= 500

    def verdict(self, threshold: float) -> str:
        if self.error:
            return "erreur"
        if not self.usable:
            return "echantillon insuffisant"
        if self.accuracy >= threshold:
            return "edge"
        if self.accuracy <= 1.0 - threshold:
            return "inverse"
        return "pile ou face"


def available_markets(data_root: Optional[Path] = None) -> List[tuple]:
    root = Path(data_root) if data_root else DATA_ROOT
    found = []
    for path in sorted(root.glob("labeled_*.parquet")):
        if path.stat().st_size < 10_000:          # pointeur Git LFS non resolu
            continue
        stem = path.stem.replace("labeled_", "")
        symbol, _, timeframe = stem.rpartition("_")
        if symbol and timeframe:
            found.append((symbol, timeframe))
    return found


def measure(symbol: str, timeframe: str, start: str, end: str,
            seed: int = 42, folds: int = 5) -> MarketResult:
    """Mesure la qualite du signal sur un marche, sans faire evoluer quoi que ce soit."""
    result = MarketResult(symbol=symbol, timeframe=timeframe)
    started = time.time()
    try:
        arena = Arena(WorldSpec(symbol, timeframe, start, end),
                      WalkForwardSignals(n_folds=folds, seed=seed))
        world = arena.build()
        result.bars = world.bar_count
        result.signals = measure_signals(arena._signals,
                                         arena._df["direction_label"])

        # Le temoin sert de repere : un marche ou meme les reglages
        # actuels gagnent merite un second regard.
        evaluation = arena.evaluate(Genome.from_config_defaults())
        result.control_return = evaluation.total_return
        result.control_trades = evaluation.trade_count
    except Exception as exc:                          # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"[:80]
    result.seconds = round(time.time() - started, 1)
    return result


def report(results: Sequence[MarketResult], threshold: float) -> None:
    ranked = sorted(results, key=lambda r: (-r.accuracy if r.usable else 1, r.symbol))

    print(f"\n{BOLD}{'=' * 86}{RESET}")
    print(f"{BOLD}  OU UN EDGE EXISTE-T-IL ?{RESET}")
    print(f"{BOLD}{'=' * 86}{RESET}\n")
    print(f"  {'marche':<16}{'barres':>8}{'bon sens':>11}{'echantillon':>13}"
          f"{'temoin':>10}{'trades':>8}   verdict")
    print(f"  {'-' * 82}")

    for row in ranked:
        if row.error:
            print(f"  {row.symbol + ' ' + row.timeframe:<16}{'':>8}"
                  f"{RED}{'erreur':>11}{RESET}   {DIM}{row.error[:40]}{RESET}")
            continue

        verdict = row.verdict(threshold)
        colour = {"edge": GREEN, "inverse": YELLOW}.get(verdict, RED)
        if not row.usable:
            colour = DIM

        print(f"  {row.symbol + ' ' + row.timeframe:<16}{row.bars:>8}"
              f"{colour}{row.accuracy:>10.1%}{RESET}{row.sample:>13}"
              f"{row.control_return:>9.1%}{row.control_trades:>8}   {colour}{verdict}{RESET}")

    usable = [r for r in ranked if r.usable]
    winners = [r for r in usable if r.accuracy >= threshold]

    print(f"\n  {BOLD}{len(winners)} marche(s) au-dessus de {threshold:.0%}{RESET} "
          f"sur {len(usable)} exploitable(s), {len(results)} testes.\n")

    if winners:
        print(f"  A faire evoluer en priorite :")
        for row in winners[:5]:
            print(f"    python3 -m darwin.run_cycle --symbol {row.symbol} "
                  f"--timeframe {row.timeframe} --generations 8 "
                  f"--population 40 --overlap 0.5")
    else:
        print(f"  {RED}Aucun marche ne depasse le seuil.{RESET}")
        print(f"  Faire evoluer l'execution ne servira a rien tant que le")
        print(f"  signal reste une piece lancee : le probleme est dans les")
        print(f"  features ou dans la cible, pas dans les reglages de sortie.")
    print()

    # Honnetete statistique : un seul marche au-dessus du seuil sur
    # vingt testes est le resultat attendu du pur hasard.
    if usable and winners:
        expected = len(usable) * 0.5 ** 1          # approximation grossiere
        if len(winners) <= max(1, len(usable) * 0.1):
            print(f"  {YELLOW}Prudence : {len(winners)} marche(s) sur {len(usable)} "
                  f"testes.{RESET}")
            print(f"  {DIM}Tester vingt marches et en retenir un ou deux produit des")
            print(f"  « gagnants » par pur hasard. Confirmer sur une periode tenue")
            print(f"  a l'ecart avant d'y engager quoi que ce soit.{RESET}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dit sur quels marches un edge existe avant d'y investir du temps.")
    parser.add_argument("--timeframes", nargs="*", default=["H1", "H4"],
                        help="horizons a tester (D1 a trop peu de barres)")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--start", default="2021-02-15")
    parser.add_argument("--end", default="2026-02-12")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-edge", type=float, default=0.52,
                        help="seuil sous lequel les couts mangent la marge")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("backtesting.backtest_engine").setLevel(logging.ERROR)
    logging.getLogger("darwin.arena").setLevel(logging.ERROR)

    markets = [(s, t) for s, t in available_markets()
               if t in args.timeframes
               and (args.symbols is None or s in args.symbols)]

    if not markets:
        print("Aucun marche a tester. Les donnees sont-elles en place "
              "(git lfs pull --include='ML/data/**') ?", file=sys.stderr)
        return 1

    print(f"\n  {len(markets)} marche(s) a mesurer...", flush=True)
    results = []
    for index, (symbol, timeframe) in enumerate(markets, 1):
        print(f"    [{index}/{len(markets)}] {symbol} {timeframe}", end="", flush=True)
        row = measure(symbol, timeframe, args.start, args.end, args.seed)
        results.append(row)
        print(f"  — {row.accuracy:.1%} ({row.seconds}s)", flush=True)

    report(results, args.min_edge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
