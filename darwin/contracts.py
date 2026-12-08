"""
contracts.py - Le vocabulaire commun des quatre couches
========================================================

Tout ce qui circule entre l'arene, l'usine, le cerveau et le journal est
defini ici. Stdlib uniquement : ce module est importe partout, et son
equivalent JSON est lu par le service Spring Boot.

Regle cardinale du systeme : deux evaluations ne sont comparables que si
elles portent le meme world_id. C'est ce qui interdit le backtest
cherry-picke -- on ne peut pas comparer une strategie jugee sur 2019 avec
une autre jugee sur 2024.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Cycle de vie d'une strategie
# ---------------------------------------------------------------------------

class LifecycleStage(str, Enum):
    """
    L'echelle de promotion. Une strategie monte en gagnant sa place et
    redescend en la perdant -- la descente est automatique, c'est ce qui
    manque a la plupart des systemes.
    """
    CANDIDATE = "candidate"   # nee, jugee en simulation uniquement
    PAPER = "paper"           # a convaincu en sim, trade sans argent reel
    LIVE = "live"             # a convaincu en paper, trade du capital reel
    RETIRED = "retired"       # a cesse de convaincre, mise hors circuit

    @property
    def rank(self) -> int:
        return {"retired": 0, "candidate": 1, "paper": 2, "live": 3}[self.value]


class Verdict(str, Enum):
    """Ce que l'usine decide d'une strategie apres evaluation."""
    PROMOTE = "promote"
    HOLD = "hold"
    DEMOTE = "demote"
    RETIRE = "retire"


# ---------------------------------------------------------------------------
# Regimes de marche
# ---------------------------------------------------------------------------

class MarketRegime(str, Enum):
    """
    Le cerveau ne demande pas "quelle strategie est la meilleure" mais
    "laquelle est la meilleure dans ce regime-ci".
    """
    CALM_TREND = "calm_trend"          # volatilite basse, direction nette
    CALM_RANGE = "calm_range"          # volatilite basse, sans direction
    VOLATILE_TREND = "volatile_trend"  # volatilite haute, direction nette
    VOLATILE_RANGE = "volatile_range"  # volatilite haute, hachee
    CRISIS = "crisis"                  # volatilite extreme, correlations a 1

    @property
    def label_fr(self) -> str:
        return {
            "calm_trend": "calme et directionnel",
            "calm_range": "calme et sans direction",
            "volatile_trend": "volatil mais directionnel",
            "volatile_range": "volatil et hache",
            "crisis": "crise",
        }[self.value]


@dataclass
class RegimeReading:
    """Lecture du regime a un instant donne, avec ses mesures brutes."""
    regime: MarketRegime
    confidence: float              # 0..1 -- a quel point la lecture est nette
    realized_vol: float            # volatilite annualisee observee
    vol_percentile: float          # 0..1 -- position dans l'historique
    trend_strength: float          # 0..1 -- |ADX| normalise ou equivalent
    mean_correlation: float        # correlation moyenne entre instruments
    observed_at: float = field(default_factory=time.time)
    notes: str = ""
    #: 0..1 -- reduction d'exposition decidee hors du marche (contexte
    #: macro, derive detectee). Appliquee TELLE QUELLE au budget : 0.40
    #: veut dire 40 % du budget, pas « un peu moins de confiance ».
    #: Distinct de `confidence`, qui reste une mesure de prix.
    exposure_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["regime"] = self.regime.value
        return d


# ---------------------------------------------------------------------------
# Le monde : ce qui rend les scores comparables
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorldSpec:
    """
    Decrit exactement le monde dans lequel une strategie a ete jugee.

    Deux Evaluation ne sont comparables que si leurs world_id sont egaux.
    Le hash couvre les donnees, la periode, le modele de couts et la seed :
    changer n'importe lequel cree un monde different, donc des scores
    qu'on n'a pas le droit de mettre en concurrence.
    """
    symbol: str
    timeframe: str
    start: str                     # ISO date, inclusive
    end: str                       # ISO date, inclusive
    initial_capital: float = 100_000.0
    spread_pips: Optional[float] = None       # None = couts par defaut du symbole
    slippage_pips: Optional[float] = None
    commission_per_lot: Optional[float] = None
    dynamic_slippage: bool = True
    seed: int = 42
    bar_count: int = 0             # renseigne par l'arene une fois les donnees chargees
    data_fingerprint: str = ""     # hash du contenu des barres effectivement jouees

    @property
    def world_id(self) -> str:
        """Identite du monde. Toute difference materielle change ce hash."""
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def describe(self) -> str:
        return (f"{self.symbol} {self.timeframe} {self.start}->{self.end} "
                f"({self.bar_count} barres, monde {self.world_id})")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["world_id"] = self.world_id
        return d


# ---------------------------------------------------------------------------
# Le genome : ce qui est transmis, mute et selectionne
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeneSpec:
    """
    Definit un parametre heritable : son domaine, et comment il mute.

    `maps_to` est le champ de ML.backtesting.backtest_engine.BacktestConfig
    que ce gene pilote. On vise BacktestConfig et non StrategyConfig parce
    que c'est BacktestConfig que l'arene execute reellement -- un gene qui
    ne pilote rien est un gene mort : il mute sans effet et fausse la
    mesure de diversite.
    """
    name: str
    low: float
    high: float
    is_int: bool = False
    is_flag: bool = False          # gene binaire : actif / inactif
    maps_to: str = ""
    sigma: float = 0.15            # amplitude de mutation, en fraction du domaine

    def clamp(self, value: float) -> float:
        v = max(self.low, min(self.high, value))
        if self.is_flag:
            return 1 if round(v) >= 1 else 0
        return int(round(v)) if self.is_int else round(v, 6)

    def sample(self, rng: random.Random) -> float:
        if self.is_flag:
            return rng.randint(0, 1)
        return self.clamp(rng.uniform(self.low, self.high))

    def mutate(self, value: float, rng: random.Random) -> float:
        if self.is_flag:
            return 0 if value else 1          # un interrupteur bascule
        span = self.high - self.low
        return self.clamp(value + rng.gauss(0.0, self.sigma * span))


#: L'espace de recherche. Chaque gene pilote un champ que le moteur lit
#: vraiment -- verifie contre backtest_engine.py, pas contre la dataclass.
#: `max_positions` en est volontairement absent : il est declare dans
#: BacktestConfig mais jamais lu (le moteur est mono-position).
GENE_SPECS: Tuple[GeneSpec, ...] = (
    # Risque
    GeneSpec("risk_per_trade", 0.002, 0.030, maps_to="risk_per_trade", sigma=0.20),
    GeneSpec("max_daily_loss", 0.02, 0.12, maps_to="max_daily_loss"),
    # Filtre d'entree
    GeneSpec("min_quality_score", 20, 85, is_int=True, maps_to="min_quality_score"),
    # Sorties : les leviers les plus determinants
    GeneSpec("default_sl_atr", 0.8, 4.0, maps_to="default_sl_atr"),
    GeneSpec("default_tp_atr", 1.0, 6.0, maps_to="default_tp_atr"),
    GeneSpec("max_holding_bars", 20, 300, is_int=True, maps_to="max_holding_bars"),
    # Trailing stop
    GeneSpec("trailing_stop_enabled", 0, 1, is_flag=True, maps_to="trailing_stop_enabled"),
    GeneSpec("trailing_activation_atr", 0.5, 3.0, maps_to="trailing_activation_atr"),
    GeneSpec("trailing_distance_atr", 0.5, 3.0, maps_to="trailing_distance_atr"),
    # Prise de profit partielle
    GeneSpec("partial_tp_enabled", 0, 1, is_flag=True, maps_to="partial_tp_enabled"),
    GeneSpec("partial_tp_atr", 0.5, 3.0, maps_to="partial_tp_atr"),
    GeneSpec("partial_tp_fraction", 0.2, 0.8, maps_to="partial_tp_fraction"),
    # Dimensionnement par la confiance
    GeneSpec("confidence_sizing_enabled", 0, 1, is_flag=True, maps_to="confidence_sizing_enabled"),
    GeneSpec("kelly_fraction", 0.1, 1.0, maps_to="kelly_fraction"),
)

GENE_BY_NAME: Dict[str, GeneSpec] = {g.name: g for g in GENE_SPECS}


@dataclass
class Genome:
    """Le patrimoine heritable d'une strategie, plus sa lignee."""
    genes: Dict[str, float]
    generation: int = 0
    parents: List[str] = field(default_factory=list)
    origin: str = "seed"           # seed | mutation | crossover
    genome_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    born_at: float = field(default_factory=time.time)
    label_hint: str = ""           # ex. "temoin" -- purement descriptif

    # -- naissance ---------------------------------------------------------

    @classmethod
    def random(cls, rng: random.Random, generation: int = 0) -> "Genome":
        return cls(
            genes={g.name: g.sample(rng) for g in GENE_SPECS},
            generation=generation,
            origin="seed",
        )

    @classmethod
    def from_config_defaults(cls) -> "Genome":
        """
        Le genome qui reproduit les reglages actuels de BacktestConfig :
        le temoin. Toute strategie issue de l'evolution doit le battre
        pour meriter son capital, sinon l'evolution n'a rien apporte.
        """
        return cls(
            genes={
                "risk_per_trade": 0.02,
                "max_daily_loss": 0.05,
                "min_quality_score": 50,
                "default_sl_atr": 2.0,
                "default_tp_atr": 3.0,
                "max_holding_bars": 100,
                "trailing_stop_enabled": 0,
                "trailing_activation_atr": 1.0,
                "trailing_distance_atr": 1.0,
                "partial_tp_enabled": 0,
                "partial_tp_atr": 1.0,
                "partial_tp_fraction": 0.5,
                "confidence_sizing_enabled": 0,
                "kelly_fraction": 0.5,
            },
            generation=0,
            origin="seed",
            label_hint="temoin",
        )

    # -- reproduction ------------------------------------------------------

    def mutate(self, rng: random.Random, rate: float = 0.4) -> "Genome":
        """Mutation gaussienne : chaque gene a `rate` chance de bouger."""
        child = dict(self.genes)
        for name, spec in GENE_BY_NAME.items():
            if rng.random() < rate:
                child[name] = spec.mutate(child.get(name, spec.sample(rng)), rng)
        return Genome(
            genes=child,
            generation=self.generation + 1,
            parents=[self.genome_id],
            origin="mutation",
        )

    def crossover(self, other: "Genome", rng: random.Random) -> "Genome":
        """Croisement uniforme : chaque gene vient d'un parent ou de l'autre."""
        child = {
            name: (self.genes if rng.random() < 0.5 else other.genes).get(
                name, GENE_BY_NAME[name].sample(rng)
            )
            for name in GENE_BY_NAME
        }
        return Genome(
            genes=child,
            generation=max(self.generation, other.generation) + 1,
            parents=[self.genome_id, other.genome_id],
            origin="crossover",
        )

    # -- expression --------------------------------------------------------

    def to_backtest_kwargs(self) -> Dict[str, Any]:
        """
        Traduit le genome en kwargs pour BacktestConfig -- c'est la seule
        facon dont un genome agit sur le monde. Les genes binaires
        redeviennent des booleens.
        """
        out: Dict[str, Any] = {}
        for name, value in self.genes.items():
            spec = GENE_BY_NAME.get(name)
            if not (spec and spec.maps_to):
                continue
            if spec.is_flag:
                out[spec.maps_to] = bool(value)
            elif spec.is_int:
                out[spec.maps_to] = int(value)
            else:
                out[spec.maps_to] = float(value)
        return out

    def distance(self, other: "Genome") -> float:
        """
        Distance genetique normalisee (0 = identiques, 1 = aux antipodes).
        Sert a maintenir la diversite : une population clonee ne survit pas
        a un changement de regime.
        """
        diffs = []
        for name, spec in GENE_BY_NAME.items():
            span = spec.high - spec.low
            if span <= 0:
                continue
            a = self.genes.get(name, spec.low)
            b = other.genes.get(name, spec.low)
            diffs.append(abs(a - b) / span)
        return sum(diffs) / len(diffs) if diffs else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# L'evaluation : le verdict du monde sur un genome
# ---------------------------------------------------------------------------

@dataclass
class Evaluation:
    """
    Resultat d'un genome dans un monde donne.

    `fitness` n'est pas le rendement : c'est un score qui penalise
    explicitement le drawdown et le manque de preuves (peu de trades =
    score degonfle). Un backtest a 12 trades ne doit jamais battre un
    backtest a 300 trades sur la seule chance.
    """
    genome_id: str
    world_id: str

    # Mesures brutes
    total_return: float = 0.0      # fraction, ex. 0.17 = +17%
    cagr: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0      # fraction positive, ex. 0.12 = -12%
    profit_factor: float = 0.0
    win_rate: float = 0.0          # 0..1
    trade_count: int = 0
    exposure: float = 0.0          # fraction du temps en position
    total_costs: float = 0.0       # spread + slippage + commissions, en devise

    # Attribution par regime : le coeur de l'allocation conditionnelle
    return_by_regime: Dict[str, float] = field(default_factory=dict)
    trades_by_regime: Dict[str, int] = field(default_factory=dict)

    evaluated_at: float = field(default_factory=time.time)
    error: str = ""                # non vide si l'evaluation a echoue

    # -- fitness -----------------------------------------------------------

    #: En dessous, l'echantillon est trop maigre pour qu'on y croie.
    MIN_TRADES_FOR_FULL_CREDIT: int = 100

    @property
    def evidence_factor(self) -> float:
        """
        0..1 : a quel point on a le droit de croire ce resultat.
        Croissance en racine carree -- 25 trades valent la moitie de 100.
        """
        if self.trade_count <= 0:
            return 0.0
        return min(1.0, math.sqrt(self.trade_count / self.MIN_TRADES_FOR_FULL_CREDIT))

    @property
    def fitness(self) -> float:
        """
        Score comparable, uniquement entre evaluations du meme monde.

        Construit sur le ratio de Calmar (rendement / pire perte), borne,
        puis degonfle par le manque de preuves. Une strategie qui ne trade
        pas obtient 0, pas un score neutre.
        """
        if self.error or self.trade_count == 0:
            return 0.0
        dd = max(self.max_drawdown, 0.01)          # evite la division par zero
        calmar = self.cagr / dd
        bounded = math.tanh(calmar / 3.0)          # ecrase les valeurs aberrantes
        return round(bounded * self.evidence_factor, 6)

    #: Drawdown au-dela duquel le resultat ne merite plus d'etre discute.
    RUINOUS_DRAWDOWN: float = 0.35

    #: En dessous, l'echantillon est trop maigre pour conclure quoi que ce soit.
    MIN_TRADES_TO_CONCLUDE: int = 30

    @property
    def is_credible(self) -> bool:
        """Assez de preuves et pas de perte catastrophique."""
        return (not self.error
                and self.trade_count >= self.MIN_TRADES_TO_CONCLUDE
                and self.max_drawdown < self.RUINOUS_DRAWDOWN)

    @property
    def credibility_note(self) -> str:
        """
        Pourquoi ce resultat est, ou n'est pas, exploitable -- en clair.

        Sans cela le journal affichait « preuves insuffisantes » devant
        une strategie a 3 635 trades : elle n'avait pas trop peu de
        preuves, elle avait ruine le compte. Deux causes opposees sous
        un seul libelle, et on diagnostique a cote.
        """
        if self.error:
            return f"evaluation en echec : {self.error}"
        if self.trade_count < self.MIN_TRADES_TO_CONCLUDE:
            return (f"{self.trade_count} trades seulement, il en faut "
                    f"{self.MIN_TRADES_TO_CONCLUDE} pour conclure")
        if self.max_drawdown >= self.RUINOUS_DRAWDOWN:
            return f"drawdown de {self.max_drawdown:.1%}, le compte ne survit pas"
        return "resultat exploitable"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["fitness"] = self.fitness
        d["evidence_factor"] = round(self.evidence_factor, 4)
        d["is_credible"] = self.is_credible
        return d


# ---------------------------------------------------------------------------
# La strategie vivante : genome + etat + historique
# ---------------------------------------------------------------------------

@dataclass
class StrategyRecord:
    """Une strategie dans la population, avec son stade et son passe."""
    genome: Genome
    symbol: str
    stage: LifecycleStage = LifecycleStage.CANDIDATE
    evaluations: List[Evaluation] = field(default_factory=list)
    allocated_fraction: float = 0.0   # part du capital, 0..1
    consecutive_failures: int = 0
    stage_changed_at: float = field(default_factory=time.time)
    label: str = ""

    @property
    def strategy_id(self) -> str:
        return f"{self.symbol}:{self.genome.genome_id}"

    @property
    def latest(self) -> Optional[Evaluation]:
        return self.evaluations[-1] if self.evaluations else None

    @property
    def fitness(self) -> float:
        ev = self.latest
        return ev.fitness if ev else 0.0

    def fitness_in(self, regime: MarketRegime) -> Optional[float]:
        """
        Rendement de cette strategie dans un regime donne, si on dispose
        d'assez de trades dans ce regime pour que ce soit autre chose
        qu'une anecdote.
        """
        ev = self.latest
        if ev is None:
            return None
        trades = ev.trades_by_regime.get(regime.value, 0)
        if trades < 10:
            return None
        return ev.return_by_regime.get(regime.value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "symbol": self.symbol,
            "stage": self.stage.value,
            "label": self.label,
            "allocated_fraction": self.allocated_fraction,
            "consecutive_failures": self.consecutive_failures,
            "genome": self.genome.to_dict(),
            "fitness": self.fitness,
            "latest_evaluation": self.latest.to_dict() if self.latest else None,
            "evaluation_count": len(self.evaluations),
        }


# ---------------------------------------------------------------------------
# L'allocation : la decision du cerveau
# ---------------------------------------------------------------------------

@dataclass
class AllocationSlice:
    """Ce que le cerveau accorde a une strategie, et pourquoi."""
    strategy_id: str
    symbol: str
    fraction: float                # part du capital total, 0..1
    previous_fraction: float = 0.0
    reason: str = ""               # explication lisible, en francais

    @property
    def delta(self) -> float:
        return self.fraction - self.previous_fraction

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["delta"] = self.delta
        return d


@dataclass
class Allocation:
    """Le plan de capital complet a un instant, et sa justification."""
    regime: RegimeReading
    slices: List[AllocationSlice] = field(default_factory=list)
    cash_fraction: float = 0.0     # part volontairement non investie
    total_capital: float = 0.0
    decided_at: float = field(default_factory=time.time)
    rationale: str = ""

    @property
    def invested_fraction(self) -> float:
        return sum(s.fraction for s in self.slices)

    def check(self) -> List[str]:
        """Invariants du plan. Une liste vide signifie un plan sain."""
        problems = []
        total = self.invested_fraction + self.cash_fraction
        if abs(total - 1.0) > 1e-6:
            problems.append(f"les parts totalisent {total:.6f} au lieu de 1.0")
        for s in self.slices:
            if s.fraction < 0:
                problems.append(f"{s.strategy_id} a une part negative ({s.fraction})")
        if self.cash_fraction < 0:
            problems.append(f"le cash est negatif ({self.cash_fraction})")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime.to_dict(),
            "slices": [s.to_dict() for s in self.slices],
            "cash_fraction": self.cash_fraction,
            "invested_fraction": self.invested_fraction,
            "total_capital": self.total_capital,
            "decided_at": self.decided_at,
            "rationale": self.rationale,
        }


# ---------------------------------------------------------------------------
# Le journal : la memoire du systeme
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    CYCLE_STARTED = "cycle_started"
    WORLD_BUILT = "world_built"
    GENOME_BORN = "genome_born"
    EVALUATED = "evaluated"
    STAGE_CHANGED = "stage_changed"
    REGIME_DETECTED = "regime_detected"
    ALLOCATED = "allocated"
    CYCLE_FINISHED = "cycle_finished"
    ANOMALY = "anomaly"
    #: Un regard de modele (audit de promotion LIVE, detection de drift).
    #: Consigne meme quand il ne change rien : « Claude a regarde et n'a
    #: rien vu » est une information, l'absence d'entree n'en est pas une.
    AUDITED = "audited"


@dataclass
class JournalEntry:
    """
    Une ligne du journal. Append-only, horodatee, auto-suffisante :
    le narrateur doit pouvoir expliquer la decision sans rien d'autre.
    """
    event: EventType
    payload: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""              # une phrase en francais, lisible telle quelle
    cycle_id: str = ""
    at: float = field(default_factory=time.time)
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["event"] = self.event.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JournalEntry":
        return cls(
            event=EventType(d["event"]),
            payload=d.get("payload", {}),
            summary=d.get("summary", ""),
            cycle_id=d.get("cycle_id", ""),
            at=d.get("at", 0.0),
            entry_id=d.get("entry_id", ""),
        )
