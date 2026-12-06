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

    `maps_to` est le champ de ML.backtesting.strategy.StrategyConfig que ce
    gene pilote -- le genome ne double pas ta config existante, il la decrit.
    """
    name: str
    low: float
    high: float
    is_int: bool = False
    maps_to: str = ""
    sigma: float = 0.15            # amplitude de mutation, en fraction du domaine

    def clamp(self, value: float) -> float:
        v = max(self.low, min(self.high, value))
        return int(round(v)) if self.is_int else round(v, 6)

    def sample(self, rng: random.Random) -> float:
        return self.clamp(rng.uniform(self.low, self.high))

    def mutate(self, value: float, rng: random.Random) -> float:
        span = self.high - self.low
        return self.clamp(value + rng.gauss(0.0, self.sigma * span))


#: L'espace de recherche. Chaque gene pilote un champ reel de StrategyConfig.
GENE_SPECS: Tuple[GeneSpec, ...] = (
    GeneSpec("min_confidence", 0.50, 0.85, maps_to="min_confidence"),
    GeneSpec("min_quality_score", 30, 80, is_int=True, maps_to="min_quality_score"),
    GeneSpec("max_regime_volatility", 0.3, 1.0, maps_to="max_regime_volatility"),
    GeneSpec("risk_per_trade", 0.002, 0.030, maps_to="risk_per_trade", sigma=0.20),
    GeneSpec("max_positions", 1, 4, is_int=True, maps_to="max_positions"),
    GeneSpec("max_daily_loss", 0.02, 0.10, maps_to="max_daily_loss"),
    GeneSpec("max_drawdown_pause", 0.05, 0.25, maps_to="max_drawdown_pause"),
    GeneSpec("trailing_stop_activation", 0.5, 3.0, maps_to="trailing_stop_activation"),
    GeneSpec("breakeven_activation", 0.3, 2.0, maps_to="breakeven_activation"),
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
        """Le genome correspondant aux reglages actuels du depot : le temoin."""
        return cls(
            genes={
                "min_confidence": 0.55,
                "min_quality_score": 50,
                "max_regime_volatility": 0.8,
                "risk_per_trade": 0.02,
                "max_positions": 2,
                "max_daily_loss": 0.05,
                "max_drawdown_pause": 0.10,
                "trailing_stop_activation": 1.5,
                "breakeven_activation": 1.0,
            },
            generation=0,
            origin="seed",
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

    def to_strategy_kwargs(self) -> Dict[str, Any]:
        """Traduit le genome en kwargs pour StrategyConfig."""
        out: Dict[str, Any] = {}
        for name, value in self.genes.items():
            spec = GENE_BY_NAME.get(name)
            if spec and spec.maps_to:
                out[spec.maps_to] = int(value) if spec.is_int else float(value)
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

    @property
    def is_credible(self) -> bool:
        """Assez de preuves et pas de perte catastrophique."""
        return (not self.error
                and self.trade_count >= 30
                and self.max_drawdown < 0.35)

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
