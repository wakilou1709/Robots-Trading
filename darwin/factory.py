"""
factory.py - La population de strategies : naissance, selection, promotion
===========================================================================

L'usine ne cherche pas LA strategie. Elle entretient une population qui
se renouvelle : des genomes naissent, l'arene les juge, les meilleurs se
reproduisent, les autres sont retires. Un edge qui meurt est remplace
sans intervention.

Deux regles tiennent tout le reste :

1. Le temoin fait foi. Le genome qui reproduit les reglages actuels du
   depot court dans chaque generation. Une strategie ne gagne du capital
   qu'en le battant -- sinon l'evolution n'a rien apporte et il faut le
   dire plutot que de celebrer un progres imaginaire.

2. On monte lentement, on descend vite. Promouvoir demande plusieurs
   evaluations credibles d'affilee ; une seule mauvaise suffit a
   retrograder. L'asymetrie est voulue : se tromper en promouvant coute
   de l'argent reel, se tromper en retrogradant ne coute qu'une
   opportunite.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from darwin.contracts import (
    Evaluation,
    Genome,
    LifecycleStage,
    StrategyRecord,
    Verdict,
)

logger = logging.getLogger(__name__)

#: Un verdict decide pour une strategie : (record, verdict, raison).
Decision = Tuple[StrategyRecord, Verdict, str]

#: Garde-fou optionnel appele sur toutes les decisions d'une generation
#: avant qu'elles soient appliquees. Il rend les decisions (eventuellement
#: adoucies) et un objet d'audit pour le rapport. Contrat : il ne peut
#: que FREINER -- transformer un PROMOTE en HOLD -- jamais l'inverse.
#: Exemple : strategy_reviewer.filter_promotions_for_live.
PromotionGate = Callable[[Sequence[Decision]], Tuple[Sequence[Decision], Any]]


@dataclass
class EvolutionSettings:
    """Les reglages de l'evolution, tous a un seul endroit."""

    population_size: int = 24
    elite_fraction: float = 0.25        # part conservee telle quelle
    crossover_rate: float = 0.5         # part des enfants issus d'un croisement
    mutation_rate: float = 0.4          # chance qu'un gene bouge chez un enfant
    tournament_size: int = 3

    #: Deux genomes plus proches que cela sont consideres comme des
    #: doublons. Une population clonee obtient le meme score partout et
    #: s'effondre ensemble au premier changement de regime.
    min_genetic_distance: float = 0.04

    #: Fitness minimale pour pretendre monter d'un cran.
    promotion_fitness: float = 0.05

    #: En dessous, la strategie redescend.
    demotion_fitness: float = 0.0

    #: Evaluations credibles consecutives exigees pour passer en PAPER.
    evaluations_for_paper: int = 2

    #: Evaluations credibles consecutives exigees pour passer en LIVE.
    evaluations_for_live: int = 3

    #: Echecs consecutifs au-dela desquels la strategie est retiree.
    failures_before_retirement: int = 3

    #: Drawdown au-dela duquel on retire sans discuter, quel que soit le gain.
    intolerable_drawdown: float = 0.30


@dataclass
class GenerationReport:
    """Ce qu'une generation a produit, pour le journal et l'affichage."""

    generation: int
    evaluated: int = 0
    promotions: List[Tuple[str, str, str]] = field(default_factory=list)
    demotions: List[Tuple[str, str, str]] = field(default_factory=list)
    retirements: List[Tuple[str, str]] = field(default_factory=list)
    births: int = 0
    best_fitness: float = 0.0
    control_fitness: float = 0.0
    diversity: float = 0.0
    #: Ce qu'a rendu le garde-fou de promotion (ReviewBatch du
    #: strategy_reviewer), None si aucun garde-fou n'est branche.
    live_audit: Optional[Any] = None

    @property
    def evolution_earned_its_keep(self) -> bool:
        """L'evolution a-t-elle produit mieux que les reglages actuels ?"""
        return self.best_fitness > self.control_fitness

    def summary_fr(self) -> str:
        verdict = ("l'evolution bat le temoin"
                   if self.evolution_earned_its_keep
                   else "le temoin reste le meilleur : l'evolution n'a rien apporte")
        return (f"Generation {self.generation} : {self.evaluated} evaluations, "
                f"{self.births} naissances, {len(self.promotions)} promotions, "
                f"{len(self.demotions)} retrogradations, {len(self.retirements)} retraits. "
                f"Meilleure fitness {self.best_fitness:.4f} contre temoin "
                f"{self.control_fitness:.4f} -- {verdict}. "
                f"Diversite genetique {self.diversity:.3f}.")


class Factory:
    """Entretient la population et decide qui monte, qui descend, qui part."""

    #: Etiquette du genome temoin, exclu de la reproduction et du retrait.
    CONTROL_LABEL = "temoin"

    def __init__(self, symbol: str,
                 settings: Optional[EvolutionSettings] = None,
                 seed: int = 42,
                 promotion_gate: Optional[PromotionGate] = None):
        self.symbol = symbol
        self.settings = settings or EvolutionSettings()
        self.promotion_gate = promotion_gate
        self.rng = random.Random(seed)
        self.population: List[StrategyRecord] = []
        self.generation = 0

    # -- naissance ---------------------------------------------------------

    def seed_population(self) -> List[StrategyRecord]:
        """
        Cree la population initiale : le temoin, puis des genomes tires au
        hasard jusqu'a remplir l'effectif.
        """
        control = StrategyRecord(
            genome=Genome.from_config_defaults(),
            symbol=self.symbol,
            label=self.CONTROL_LABEL,
        )
        self.population = [control]

        while len(self.population) < self.settings.population_size:
            candidate = Genome.random(self.rng, generation=0)
            if self._is_novel(candidate):
                self.population.append(
                    StrategyRecord(genome=candidate, symbol=self.symbol))

        logger.info("population initiale : %d genomes sur %s",
                    len(self.population), self.symbol)
        return self.population

    def _is_novel(self, genome: Genome,
                  against: Optional[Sequence[StrategyRecord]] = None) -> bool:
        """Vrai si le genome est assez different de ceux deja en lice."""
        pool = against if against is not None else self.population
        floor = self.settings.min_genetic_distance
        return all(genome.distance(rec.genome) >= floor for rec in pool)

    # -- jugement ----------------------------------------------------------

    @property
    def control(self) -> Optional[StrategyRecord]:
        for rec in self.population:
            if rec.label == self.CONTROL_LABEL:
                return rec
        return None

    def _streak(self, record: StrategyRecord) -> int:
        """Evaluations credibles et rentables consecutives, en partant de la fin."""
        streak = 0
        for ev in reversed(record.evaluations):
            if ev.is_credible and ev.fitness >= self.settings.promotion_fitness:
                streak += 1
            else:
                break
        return streak

    def judge(self, record: StrategyRecord) -> Tuple[Verdict, str]:
        """
        Decide du sort d'une strategie au vu de son historique.

        Retourne le verdict et sa justification en francais -- la raison
        va au journal, et c'est elle qu'on relira dans six mois.
        """
        latest = record.latest
        if latest is None:
            return Verdict.HOLD, "aucune evaluation disponible."

        if latest.error:
            return (Verdict.RETIRE if record.consecutive_failures + 1
                    >= self.settings.failures_before_retirement else Verdict.DEMOTE,
                    f"evaluation en echec ({latest.error}).")

        if latest.max_drawdown >= self.settings.intolerable_drawdown:
            return Verdict.RETIRE, (
                f"drawdown de {latest.max_drawdown:.1%}, au-dela du seuil "
                f"intolerable de {self.settings.intolerable_drawdown:.0%}.")

        if record.consecutive_failures >= self.settings.failures_before_retirement:
            return Verdict.RETIRE, (
                f"{record.consecutive_failures} echecs consecutifs.")

        if latest.fitness <= self.settings.demotion_fitness:
            return Verdict.DEMOTE, (
                f"fitness {latest.fitness:.4f} au niveau ou sous le plancher "
                f"de {self.settings.demotion_fitness:.2f}.")

        if not latest.is_credible:
            return Verdict.HOLD, f"{latest.credibility_note}."

        streak = self._streak(record)
        needed = (self.settings.evaluations_for_paper
                  if record.stage is LifecycleStage.CANDIDATE
                  else self.settings.evaluations_for_live)

        if record.stage is LifecycleStage.LIVE:
            return Verdict.HOLD, (
                f"deja en production, fitness {latest.fitness:.4f} maintenue.")

        if streak >= needed:
            return Verdict.PROMOTE, (
                f"{streak} evaluations credibles consecutives au-dessus de "
                f"{self.settings.promotion_fitness:.2f}.")

        return Verdict.HOLD, (
            f"{streak}/{needed} evaluations credibles consecutives : "
            f"il en faut davantage pour monter.")

    @staticmethod
    def _next_stage(stage: LifecycleStage, verdict: Verdict) -> LifecycleStage:
        ladder = [LifecycleStage.RETIRED, LifecycleStage.CANDIDATE,
                  LifecycleStage.PAPER, LifecycleStage.LIVE]
        if verdict is Verdict.RETIRE:
            return LifecycleStage.RETIRED
        index = ladder.index(stage)
        if verdict is Verdict.PROMOTE:
            return ladder[min(index + 1, len(ladder) - 1)]
        if verdict is Verdict.DEMOTE:
            # Sous CANDIDATE il n'y a pas de cran plus bas, seulement la
            # mort. Retrograder une candidate la tuait donc des sa
            # premiere generation faible -- avant qu'elle ait pu
            # constituer la serie de deux evaluations que la promotion
            # exige. Plus personne ne montait jamais. Une candidate
            # reste candidate et perd sa serie ; c'est le compteur
            # d'echecs consecutifs qui finit par la retirer.
            if stage is LifecycleStage.CANDIDATE:
                return LifecycleStage.CANDIDATE
            return ladder[max(index - 1, 0)]
        return stage

    def apply_verdicts(self, report: GenerationReport) -> GenerationReport:
        """
        Applique le verdict a chaque strategie et consigne les mouvements.

        Le temoin est juge comme les autres mais jamais retire : c'est la
        reference, elle doit rester comparable meme quand elle est
        mauvaise.

        Si un garde-fou de promotion est branche, il voit toutes les
        decisions avant leur application et peut changer un PROMOTE en
        HOLD. Rien d'autre : toute autre modification qu'il rendrait est
        ignoree ici, pour que la regle « le modele ne peut que freiner »
        ne repose pas sur la bonne foi du garde-fou.
        """
        decisions: List[Decision] = []
        for record in self.population:
            verdict, reason = self.judge(record)
            decisions.append((record, verdict, reason))

        if self.promotion_gate is not None:
            decisions = self._through_gate(decisions, report)

        for record, verdict, reason in decisions:
            before = record.stage

            if verdict in (Verdict.DEMOTE, Verdict.RETIRE):
                record.consecutive_failures += 1
            elif verdict is Verdict.PROMOTE:
                record.consecutive_failures = 0

            # Le temoin ne quitte jamais la population, meme mauvais --
            # surtout mauvais. Sans lui, « l'evolution bat-elle les
            # reglages actuels ? » n'a plus de reponse. Un simple DEMOTE
            # depuis CANDIDATE suffisait a le faire passer en RETIRED,
            # donc a l'effacer au repeuplement suivant.
            if record.label == self.CONTROL_LABEL:
                record.stage = LifecycleStage.CANDIDATE
                continue

            after = self._next_stage(before, verdict)
            if after is before:
                continue

            record.stage = after
            record.stage_changed_at = record.evaluations[-1].evaluated_at if record.evaluations else 0.0
            if after is LifecycleStage.RETIRED:
                record.allocated_fraction = 0.0
                report.retirements.append((record.strategy_id, reason))
            elif after.rank > before.rank:
                report.promotions.append((record.strategy_id, after.value, reason))
            else:
                report.demotions.append((record.strategy_id, after.value, reason))

        return report

    def _through_gate(self, decisions: List[Decision],
                      report: GenerationReport) -> List[Decision]:
        """
        Passe les decisions au garde-fou et ne retient que ses freinages.

        Un garde-fou qui leve une exception ne bloque pas la boucle : les
        decisions du systeme s'appliquent telles quelles, comme si aucun
        garde-fou n'etait branche.
        """
        try:
            gated, audit = self.promotion_gate(decisions)
        except Exception as exc:                      # noqa: BLE001
            # La boucle continue, mais un garde-fou en panne ne laisse
            # passer personne en LIVE : seules ces promotions-la attendent.
            logger.warning("garde-fou de promotion en echec : %s", exc)
            return [(record, Verdict.HOLD,
                     f"{reason} [garde-fou en echec : promotion LIVE reportee]")
                    if verdict is Verdict.PROMOTE
                    and record.stage is LifecycleStage.PAPER
                    else (record, verdict, reason)
                    for record, verdict, reason in decisions]
        report.live_audit = audit

        proposed = {rec.strategy_id: (verdict, reason)
                    for rec, verdict, reason in gated}
        result: List[Decision] = []
        for record, verdict, reason in decisions:
            new_verdict, new_reason = proposed.get(record.strategy_id,
                                                   (verdict, reason))
            if verdict is Verdict.PROMOTE and new_verdict is Verdict.HOLD:
                result.append((record, Verdict.HOLD, new_reason))
            else:
                result.append((record, verdict, reason))
        return result

    # -- reproduction ------------------------------------------------------

    def _tournament(self, pool: Sequence[StrategyRecord]) -> StrategyRecord:
        size = min(self.settings.tournament_size, len(pool))
        return max(self.rng.sample(list(pool), size), key=lambda r: r.fitness)

    def diversity(self) -> float:
        """Distance genetique moyenne entre paires. Zero = population clonee."""
        living = self.living()
        if len(living) < 2:
            return 0.0
        total, pairs = 0.0, 0
        for i, a in enumerate(living):
            for b in living[i + 1:]:
                total += a.genome.distance(b.genome)
                pairs += 1
        return round(total / pairs, 4) if pairs else 0.0

    def living(self) -> List[StrategyRecord]:
        return [r for r in self.population if r.stage is not LifecycleStage.RETIRED]

    def breed(self) -> int:
        """
        Remplit les places vacantes avec des descendants des survivants.

        Le temoin ne se reproduit pas : il doit rester identique d'une
        generation a l'autre pour que la comparaison garde un sens.
        """
        survivors = self.living()
        parents = [r for r in survivors if r.label != self.CONTROL_LABEL]
        if not parents:
            parents = survivors
        if not parents:
            return 0

        vacancies = self.settings.population_size - len(survivors)
        if vacancies <= 0:
            return 0

        newborns: List[StrategyRecord] = []
        attempts = 0
        max_attempts = vacancies * 20

        while len(newborns) < vacancies and attempts < max_attempts:
            attempts += 1
            mother = self._tournament(parents)
            if self.rng.random() < self.settings.crossover_rate and len(parents) > 1:
                father = self._tournament(parents)
                child = mother.genome.crossover(father.genome, self.rng)
                child = child.mutate(self.rng, rate=self.settings.mutation_rate * 0.5)
            else:
                child = mother.genome.mutate(self.rng, rate=self.settings.mutation_rate)

            if self._is_novel(child, survivors + newborns):
                newborns.append(StrategyRecord(genome=child, symbol=self.symbol))

        if len(newborns) < vacancies:
            # La population a converge : on ne peut plus produire de
            # descendants distincts. On complete au hasard pour rouvrir
            # l'espace de recherche plutot que de tourner en rond.
            while len(newborns) < vacancies and attempts < max_attempts * 2:
                attempts += 1
                stranger = Genome.random(self.rng, generation=self.generation + 1)
                if self._is_novel(stranger, survivors + newborns):
                    newborns.append(StrategyRecord(genome=stranger, symbol=self.symbol))

        self.population = survivors + newborns
        return len(newborns)

    # -- un tour complet ---------------------------------------------------

    def record_evaluations(self, evaluations: Dict[str, Evaluation]) -> None:
        """Attache a chaque strategie l'evaluation rendue par l'arene."""
        for record in self.population:
            ev = evaluations.get(record.genome.genome_id)
            if ev is not None:
                record.evaluations.append(ev)

    def advance(self, evaluations: Dict[str, Evaluation]) -> GenerationReport:
        """
        Un tour d'evolution : enregistrer, juger, appliquer, repeupler.

        `evaluations` est indexe par genome_id -- c'est ce que rend
        l'arene apres avoir juge toute la population dans un seul monde.
        """
        self.record_evaluations(evaluations)

        control = self.control
        report = GenerationReport(
            generation=self.generation,
            evaluated=len(evaluations),
            control_fitness=control.fitness if control else 0.0,
        )

        challengers = [r for r in self.population if r.label != self.CONTROL_LABEL]
        report.best_fitness = max((r.fitness for r in challengers), default=0.0)

        self.apply_verdicts(report)
        report.diversity = self.diversity()
        report.births = self.breed()
        self.generation += 1
        return report

    # -- lecture -----------------------------------------------------------

    def leaderboard(self, limit: int = 10) -> List[StrategyRecord]:
        """Les strategies vivantes, les plus performantes d'abord."""
        return sorted(self.living(), key=lambda r: r.fitness, reverse=True)[:limit]

    def by_stage(self, stage: LifecycleStage) -> List[StrategyRecord]:
        return [r for r in self.population if r.stage is stage]
