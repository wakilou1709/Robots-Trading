"""
brain.py - Le systeme nerveux : ou va le capital, et pourquoi
==============================================================

Le cerveau ne demande pas « quelle strategie est la meilleure » mais
« laquelle est la meilleure dans le regime ou nous sommes ».

La difference n'est pas rhetorique. Une strategie de suivi de tendance
affiche une excellente moyenne sur cinq ans parce qu'elle a gagne
enormement pendant deux marches directionnels, tout en saignant le reste
du temps. La moyenne recommande de lui donner du capital en permanence.
L'attribution par regime dit de lui en donner quand le marche est
directionnel, et de le lui retirer sinon.

Trois principes :

1. Ce qu'on ignore ne merite pas de capital plein. Une strategie sans
   historique dans le regime courant est financee avec prudence, pas
   avec son beau score global.

2. Le budget de risque depend du regime, pas de l'enthousiasme. En
   crise, l'exposition maximale s'effondre meme si tout le monde affiche
   de bons chiffres -- surtout si tout le monde affiche de bons chiffres.

3. Ne pas investir est une decision, pas un echec. Si rien ne merite le
   capital, il reste en reserve, et le journal dit pourquoi.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from darwin.contracts import (
    Allocation,
    AllocationSlice,
    LifecycleStage,
    MarketRegime,
    RegimeReading,
    StrategyRecord,
)

logger = logging.getLogger(__name__)


#: Part maximale du capital investissable selon le regime.
#:
#: Ce ne sont pas des previsions de rendement mais des budgets de risque :
#: en marche hache ou en crise, les correlations montent et les couts
#: d'execution explosent, donc on reduit la surface exposee quelles que
#: soient les performances passees.
EXPOSURE_BUDGET: Dict[MarketRegime, float] = {
    MarketRegime.CALM_TREND: 0.90,
    MarketRegime.CALM_RANGE: 0.60,
    MarketRegime.VOLATILE_TREND: 0.55,
    MarketRegime.VOLATILE_RANGE: 0.35,
    MarketRegime.CRISIS: 0.10,
}


@dataclass
class RiskPolicy:
    """Les limites que l'allocation ne franchit jamais."""

    #: Part maximale du capital total sur une seule strategie.
    max_per_strategy: float = 0.25

    #: Part maximale sur un meme symbole, toutes strategies confondues.
    #: Trois strategies sur EURUSD restent un pari sur EURUSD.
    max_per_symbol: float = 0.40

    #: Facteur applique au score d'une strategie sans historique dans le
    #: regime courant : elle peut participer, mais a voix reduite.
    unknown_regime_discount: float = 0.35

    #: En dessous de cette part, la ligne n'est pas ouverte : des miettes
    #: paient surtout des couts de transaction.
    minimum_meaningful_slice: float = 0.02

    #: Si la lecture du regime est floue, on reduit l'exposition.
    #: budget *= (floor + (1 - floor) * confiance)
    confidence_floor: float = 0.5


class Brain:
    """Transforme un classement de strategies en plan de capital."""

    def __init__(self, policy: Optional[RiskPolicy] = None,
                 total_capital: float = 100_000.0):
        self.policy = policy or RiskPolicy()
        self.total_capital = total_capital

    # -- scoring -----------------------------------------------------------

    def _score(self, record: StrategyRecord,
               regime: MarketRegime) -> tuple[float, str]:
        """
        Note une strategie pour le regime courant, et dit sur quoi la note
        repose. Une note nulle signifie : pas de capital.
        """
        latest = record.latest
        if latest is None or latest.error:
            return 0.0, "aucune evaluation exploitable"

        if not latest.is_credible:
            return 0.0, f"preuves insuffisantes ({latest.trade_count} trades)"

        if latest.fitness <= 0:
            return 0.0, "fitness globale negative"

        # Les deux branches partent de la MEME grandeur, la fitness, et le
        # regime n'agit que comme multiplicateur.
        #
        # Les faire partir de grandeurs differentes etait un piege : un
        # rendement par regime (0,20 = +20 % de capital) se retrouvait
        # compare a une fitness bornee par tanh (0,68). Une strategie
        # jamais eprouvee ici obtenait 0,68 x 0,35 = 0,24, soit plus
        # qu'une strategie eprouvee a 0,20 -- la decote produisait
        # exactement l'inverse de son intention.
        regime_return = record.fitness_in(regime)

        if regime_return is None:
            discounted = latest.fitness * self.policy.unknown_regime_discount
            return discounted, (f"jamais eprouvee en regime « {regime.label_fr} » : "
                                f"fitness {latest.fitness:.3f} minoree")

        if regime_return <= 0:
            return 0.0, (f"perd en regime « {regime.label_fr} » "
                         f"({regime_return:+.2%})")

        trades = latest.trades_by_regime.get(regime.value, 0)
        return latest.fitness, (f"gagne {regime_return:+.2%} en regime "
                                f"« {regime.label_fr} » sur {trades} trades")

    def exposure_budget(self, reading: RegimeReading) -> float:
        """
        Part maximale investissable, compte tenu du regime et de la
        nettete de sa lecture, puis de la reduction decidee hors marche
        (contexte, derive), appliquee a plein : un multiplicateur de 0.40
        donne 40 % du budget.
        """
        base = EXPOSURE_BUDGET.get(reading.regime, 0.30)
        floor = self.policy.confidence_floor
        scaled = base * (floor + (1.0 - floor) * reading.confidence)
        # Borne ici aussi : une valeur hors [0, 1] ne doit jamais pouvoir
        # GONFLER le budget, d'ou qu'elle vienne.
        multiplier = min(1.0, max(0.0, reading.exposure_multiplier))
        scaled *= multiplier
        return round(min(1.0, max(0.0, scaled)), 4)

    # -- allocation --------------------------------------------------------

    def allocate(self, records: Sequence[StrategyRecord],
                 reading: RegimeReading) -> Allocation:
        """
        Construit le plan de capital.

        Seules les strategies en production recoivent de l'argent reel.
        Celles en paper trading continuent de courir a cote, sans
        capital : c'est ainsi qu'elles font leurs preuves.
        """
        eligible = [r for r in records if r.stage is LifecycleStage.LIVE]
        budget = self.exposure_budget(reading)

        if not eligible:
            return Allocation(
                regime=reading, slices=[], cash_fraction=1.0,
                total_capital=self.total_capital,
                rationale=("Aucune strategie en production : tout le capital reste "
                           "en reserve. Les candidates et le paper trading "
                           "continuent de courir sans argent reel."))

        scored: List[tuple[StrategyRecord, float, str]] = []
        rejected: List[tuple[StrategyRecord, str]] = []
        for record in eligible:
            score, why = self._score(record, reading.regime)
            if score > 0:
                scored.append((record, score, why))
            else:
                rejected.append((record, why))

        if not scored:
            reasons = "; ".join(f"{r.strategy_id} : {w}" for r, w in rejected[:3])
            return Allocation(
                regime=reading, slices=[], cash_fraction=1.0,
                total_capital=self.total_capital,
                rationale=(f"Aucune strategie ne merite de capital en regime "
                           f"« {reading.regime.label_fr} ». {reasons}"))

        total_score = sum(s for _, s, _ in scored)
        raw = {rec.strategy_id: (score / total_score) * budget
               for rec, score, _ in scored}

        capped = self._apply_caps(raw, {rec.strategy_id: rec for rec, _, _ in scored})

        slices: List[AllocationSlice] = []
        for record, score, why in scored:
            fraction = capped.get(record.strategy_id, 0.0)
            if fraction < self.policy.minimum_meaningful_slice:
                continue
            slices.append(AllocationSlice(
                strategy_id=record.strategy_id,
                symbol=record.symbol,
                fraction=round(fraction, 6),
                previous_fraction=record.allocated_fraction,
                reason=why,
            ))

        invested = sum(s.fraction for s in slices)
        allocation = Allocation(
            regime=reading,
            slices=slices,
            cash_fraction=round(1.0 - invested, 6),
            total_capital=self.total_capital,
            rationale=self._rationale(reading, budget, slices, rejected),
        )

        for record in records:
            match = next((s for s in slices if s.strategy_id == record.strategy_id), None)
            record.allocated_fraction = match.fraction if match else 0.0

        return allocation

    def _apply_caps(self, raw: Dict[str, float],
                    owners: Dict[str, StrategyRecord]) -> Dict[str, float]:
        """
        Fait respecter les plafonds par strategie puis par symbole.

        Le capital retire par un plafond n'est pas redistribue : il part
        en reserve. Le redistribuer reviendrait a concentrer davantage ce
        que le plafond cherchait justement a disperser.
        """
        capped = {sid: min(f, self.policy.max_per_strategy) for sid, f in raw.items()}

        by_symbol: Dict[str, List[str]] = {}
        for sid in capped:
            by_symbol.setdefault(owners[sid].symbol, []).append(sid)

        for symbol, ids in by_symbol.items():
            total = sum(capped[sid] for sid in ids)
            if total > self.policy.max_per_symbol and total > 0:
                scale = self.policy.max_per_symbol / total
                for sid in ids:
                    capped[sid] = round(capped[sid] * scale, 6)
                logger.info("plafond symbole atteint sur %s : %.1f%% ramene a %.1f%%",
                            symbol, total * 100, self.policy.max_per_symbol * 100)

        return capped

    def _rationale(self, reading: RegimeReading, budget: float,
                   slices: Sequence[AllocationSlice],
                   rejected: Sequence[tuple]) -> str:
        parts = [
            f"Regime « {reading.regime.label_fr} » lu avec {reading.confidence:.0%} "
            f"de confiance : budget d'exposition plafonne a {budget:.0%}."
        ]
        if slices:
            parts.append(f"{len(slices)} strategie(s) financee(s).")
        if rejected:
            parts.append(f"{len(rejected)} ecartee(s) faute de merite dans ce regime.")
        if reading.regime is MarketRegime.CRISIS:
            parts.append("En crise, l'exposition est reduite independamment "
                         "des performances affichees.")
        return " ".join(parts)
