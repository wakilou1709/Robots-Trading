"""
conformance.py - Le contrat qui empeche les deux cerveaux de diverger
======================================================================

La logique d'allocation existe deux fois : en Python (brain.py, utilisee
en simulation) et en Java (brain-service, qui tourne en production). Deux
implementations de la meme regle, c'est une derive garantie : l'une est
corrigee, l'autre non, et plus personne ne sait laquelle decide.

Ce module produit des cas de reference -- des entrees et la sortie
attendue -- que les DEUX implementations doivent reproduire a
l'identique. Le Python les genere, le Java les rejoue dans ses tests. Si
quelqu'un change une regle d'un cote sans l'autre, la suite Java casse.

Regenerer apres toute modification deliberee des regles :

    python3 -m darwin.conformance --write
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from darwin.brain import Brain, RiskPolicy
from darwin.contracts import (
    Allocation,
    Evaluation,
    Genome,
    LifecycleStage,
    MarketRegime,
    RegimeReading,
    StrategyRecord,
    WorldSpec,
)

FIXTURES = Path(__file__).resolve().parents[1] / "darwin" / "conformance_cases.json"

#: Tolerance de comparaison des fractions entre Python et Java.
#: Les deux arrondissent a 1e-6 ; on laisse une marge d'un ulp.
TOLERANCE = 1e-9

_WORLD = WorldSpec("EURUSD", "H1", "2021-01-01", "2023-12-31").world_id


def _strategy(name: str, symbol: str, stage: LifecycleStage,
              cagr: float = 0.25, dd: float = 0.10, trades: int = 200,
              by_regime: Dict[str, float] | None = None,
              regime_trades: Dict[str, int] | None = None,
              error: str = "") -> StrategyRecord:
    """Construit une strategie de test avec un genome_id stable."""
    genome = Genome.from_config_defaults()
    genome.genome_id = name            # deterministe : le Java doit retrouver le meme id
    record = StrategyRecord(genome=genome, symbol=symbol, stage=stage)
    record.evaluations.append(Evaluation(
        genome_id=name, world_id=_WORLD, cagr=cagr, max_drawdown=dd,
        trade_count=trades, error=error,
        return_by_regime=by_regime or {},
        trades_by_regime=regime_trades or {},
    ))
    return record


def _reading(regime: MarketRegime, confidence: float = 1.0,
             correlation: float = 0.2) -> RegimeReading:
    return RegimeReading(regime=regime, confidence=confidence, realized_vol=0.09,
                         vol_percentile=0.4, trend_strength=0.6,
                         mean_correlation=correlation)


def _case(name: str, description: str, reading: RegimeReading,
          strategies: List[StrategyRecord],
          policy: RiskPolicy | None = None,
          capital: float = 100_000.0) -> Dict[str, Any]:
    """Joue un cas dans le cerveau Python et fige entrees + sortie."""
    policy = policy or RiskPolicy()
    allocation: Allocation = Brain(policy, capital).allocate(strategies, reading)

    return {
        "name": name,
        "description": description,
        "policy": asdict(policy),
        "total_capital": capital,
        "reading": reading.to_dict(),
        "strategies": [
            {
                "strategy_id": s.strategy_id,
                "genome_id": s.genome.genome_id,
                "symbol": s.symbol,
                "stage": s.stage.value,
                "fitness": s.fitness,
                "latest": s.latest.to_dict() if s.latest else None,
            }
            for s in strategies
        ],
        "expected": {
            "cash_fraction": allocation.cash_fraction,
            "invested_fraction": round(allocation.invested_fraction, 9),
            "exposure_budget": Brain(policy, capital).exposure_budget(reading),
            "slices": [
                {"strategy_id": sl.strategy_id, "symbol": sl.symbol,
                 "fraction": sl.fraction}
                for sl in allocation.slices
            ],
        },
    }


def build_cases() -> List[Dict[str, Any]]:
    """
    Les situations que les deux cerveaux doivent trancher pareil.

    Chaque cas cible une regle precise, de sorte qu'un echec Java designe
    directement la regle violee plutot qu'un ecart vague.
    """
    calm = _reading(MarketRegime.CALM_TREND)
    cases: List[Dict[str, Any]] = []

    cases.append(_case(
        "empty_population",
        "Sans aucune strategie, tout le capital reste en reserve.",
        calm, []))

    cases.append(_case(
        "paper_gets_no_real_capital",
        "Une strategie en paper trading ne recoit jamais d'argent reel.",
        calm, [_strategy("paper1", "EURUSD", LifecycleStage.PAPER,
                         by_regime={"calm_trend": 0.2},
                         regime_trades={"calm_trend": 120})]))

    cases.append(_case(
        "candidate_gets_no_real_capital",
        "Une candidate non plus.",
        calm, [_strategy("cand1", "EURUSD", LifecycleStage.CANDIDATE,
                         by_regime={"calm_trend": 0.2},
                         regime_trades={"calm_trend": 120})]))

    cases.append(_case(
        "single_live_strategy_is_capped",
        "Une seule strategie en production ne depasse pas le plafond individuel.",
        calm, [_strategy("live1", "EURUSD", LifecycleStage.LIVE,
                         by_regime={"calm_trend": 0.2},
                         regime_trades={"calm_trend": 120})]))

    cases.append(_case(
        "regime_proven_outranks_untested",
        "Eprouvee dans le regime courant > jamais testee dedans.",
        calm, [
            _strategy("proven", "EURUSD", LifecycleStage.LIVE,
                      by_regime={"calm_trend": 0.2}, regime_trades={"calm_trend": 120}),
            _strategy("untested", "XAUUSD", LifecycleStage.LIVE,
                      by_regime={"crisis": 0.2}, regime_trades={"crisis": 120}),
        ]))

    cases.append(_case(
        "loser_in_this_regime_gets_nothing",
        "Une strategie qui perd dans le regime courant est ecartee.",
        calm, [
            _strategy("winner", "EURUSD", LifecycleStage.LIVE,
                      by_regime={"calm_trend": 0.2}, regime_trades={"calm_trend": 120}),
            _strategy("loser", "XAUUSD", LifecycleStage.LIVE,
                      by_regime={"calm_trend": -0.15}, regime_trades={"calm_trend": 90}),
        ]))

    cases.append(_case(
        "anecdotal_regime_history_is_ignored",
        "Moins de 10 trades dans un regime : anecdote, pas une mesure. "
        "La strategie retombe sur sa fitness globale, minoree.",
        calm, [_strategy("thin", "EURUSD", LifecycleStage.LIVE,
                         by_regime={"calm_trend": 0.9},
                         regime_trades={"calm_trend": 4})]))

    cases.append(_case(
        "symbol_cap_limits_a_crowd",
        "Quatre strategies sur EURUSD restent un seul pari sur EURUSD.",
        calm, [_strategy(f"crowd{i}", "EURUSD", LifecycleStage.LIVE,
                         by_regime={"calm_trend": 0.2},
                         regime_trades={"calm_trend": 120}) for i in range(4)]))

    cases.append(_case(
        "crisis_collapses_exposure",
        "En crise, l'exposition s'effondre malgre de bons resultats.",
        _reading(MarketRegime.CRISIS, correlation=0.9),
        [_strategy("live1", "EURUSD", LifecycleStage.LIVE,
                   by_regime={"crisis": 0.2}, regime_trades={"crisis": 120})]))

    cases.append(_case(
        "unclear_regime_reduces_exposure",
        "Une lecture de regime floue reduit l'exposition.",
        _reading(MarketRegime.CALM_TREND, confidence=0.0),
        [_strategy("live1", "EURUSD", LifecycleStage.LIVE,
                   by_regime={"calm_trend": 0.2}, regime_trades={"calm_trend": 120})]))

    damped = _reading(MarketRegime.CALM_TREND, confidence=0.46)
    damped.exposure_multiplier = 0.4
    cases.append(_case(
        "external_reduction_applies_in_full",
        "Une reduction decidee hors marche (contexte, derive) multiplie le "
        "budget tel quel : 0.40 donne 40 % du budget, la confiance n'est "
        "pas touchee.",
        damped,
        [_strategy("live1", "EURUSD", LifecycleStage.LIVE,
                   by_regime={"calm_trend": 0.2}, regime_trades={"calm_trend": 120}),
         _strategy("live2", "XAUUSD", LifecycleStage.LIVE,
                   by_regime={"calm_trend": 0.15}, regime_trades={"calm_trend": 90})]))

    cases.append(_case(
        "ruined_strategy_is_not_credible",
        "Un drawdown ruineux rend le resultat inexploitable, quel que soit le gain.",
        calm, [_strategy("ruined", "EURUSD", LifecycleStage.LIVE,
                         cagr=1.5, dd=0.95, trades=3000,
                         by_regime={"calm_trend": 0.5},
                         regime_trades={"calm_trend": 900})]))

    cases.append(_case(
        "thin_sample_is_not_credible",
        "Trop peu de trades pour conclure : pas de capital.",
        calm, [_strategy("tiny", "EURUSD", LifecycleStage.LIVE, trades=7,
                         by_regime={"calm_trend": 0.2},
                         regime_trades={"calm_trend": 7})]))

    cases.append(_case(
        "failed_evaluation_gets_nothing",
        "Une evaluation en erreur ne finance rien.",
        calm, [_strategy("broken", "EURUSD", LifecycleStage.LIVE,
                         error="RuntimeError: moteur indisponible")]))

    cases.append(_case(
        "crumbs_are_not_opened",
        "Une ligne sous le seuil utile n'est pas ouverte : elle paierait "
        "surtout des couts de transaction.",
        _reading(MarketRegime.VOLATILE_RANGE, confidence=0.3),
        [_strategy(f"many{i}", f"SYM{i}", LifecycleStage.LIVE,
                   by_regime={"volatile_range": 0.05},
                   regime_trades={"volatile_range": 50}) for i in range(12)]))

    cases.append(_case(
        "every_regime_has_a_budget",
        "Chaque regime connu produit un plan equilibre.",
        _reading(MarketRegime.VOLATILE_TREND, confidence=0.75),
        [_strategy("live1", "EURUSD", LifecycleStage.LIVE,
                   by_regime={"volatile_trend": 0.18},
                   regime_trades={"volatile_trend": 60}),
         _strategy("live2", "XAUUSD", LifecycleStage.LIVE,
                   by_regime={"volatile_trend": 0.09},
                   regime_trades={"volatile_trend": 45})]))

    return cases


def write(path: Path = FIXTURES) -> Path:
    cases = build_cases()
    path.write_text(
        json.dumps({"tolerance": TOLERANCE, "cases": cases},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return path


def load(path: Path = FIXTURES) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Genere les cas de conformite partages Python/Java.")
    parser.add_argument("--write", action="store_true",
                        help="ecrit le fichier de cas")
    args = parser.parse_args(argv)

    cases = build_cases()
    if args.write:
        path = write()
        print(f"{len(cases)} cas ecrits dans {path}")
    else:
        print(f"{len(cases)} cas :")
        for case in cases:
            expected = case["expected"]
            print(f"  {case['name']:<38} reserve {expected['cash_fraction']:>7.1%} "
                  f"| {len(expected['slices'])} ligne(s)")
        print("\n--write pour les figer sur disque.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
