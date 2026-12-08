"""
arena.py - Le monde unique dans lequel toutes les strategies sont jugees
=========================================================================

Un backtest isole ne prouve rien : on peut toujours trouver la periode qui
flatte une strategie. L'arene supprime ce degre de liberte.

Elle charge les donnees une fois, construit les signaux une fois, scelle le
tout dans un WorldSpec hashe, puis fait courir chaque genome sur ces
memes barres, avec ces memes signaux et ces memes couts. La seule chose
qui differe d'un genome a l'autre, c'est le genome. Les ecarts de fitness
lui sont donc imputables, et a rien d'autre.

Deux garde-fous :
  - les signaux sont produits en walk-forward, sans jamais voir le futur ;
  - la source de signaux declare si elle triche (`uses_future_information`),
    et l'arene refuse de produire des resultats presentables si elle triche.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "ML") not in sys.path:
    sys.path.insert(0, str(_ROOT / "ML"))

from backtesting.backtest_engine import (  # noqa: E402
    SYMBOL_COSTS,
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
)

from darwin.contracts import Evaluation, Genome, MarketRegime, WorldSpec  # noqa: E402
from darwin.regime import classify_bars  # noqa: E402

logger = logging.getLogger(__name__)

DATA_ROOT = _ROOT / "ML" / "data" / "training"

#: Paires au comptant : on n'y vend pas a decouvert. Une strategie qui y
#: gagne en vendant gagnerait en simulation ce qu'elle ne pourra jamais
#: faire en reel -- l'arene et le direct doivent donc jouer la meme regle.
LONG_ONLY_QUOTES = ("USDT", "USDC", "FDUSD", "BUSD")


def is_long_only(symbol: str) -> bool:
    return symbol.upper().endswith(LONG_ONLY_QUOTES)


def long_only_signals(signals: pd.DataFrame) -> pd.DataFrame:
    """Les signaux de vente deviennent des attentes (0 -> 1)."""
    out = signals.copy()
    out["direction"] = out["direction"].where(out["direction"] != 0, 1)
    return out


def rolling_worlds(base: WorldSpec, count: int,
                   overlap: float = 0.0) -> List[WorldSpec]:
    """
    Decoupe la periode d'un WorldSpec en `count` mondes successifs.

    Pourquoi c'est indispensable : l'arene est deterministe. Rejuger le
    meme genome dans le meme monde rend exactement le meme resultat, si
    bien qu'exiger « trois evaluations credibles consecutives » avant de
    promouvoir ne protege de rien -- c'est trois fois la meme evaluation.

    En donnant une periode differente a chaque generation, la serie
    devient une vraie preuve : la strategie a tenu sur plusieurs marches
    distincts. Le temoin court dans chacun de ces mondes, donc la
    comparaison « l'evolution bat-elle les reglages actuels » reste
    toujours interne a un monde.

    `overlap` (0..0.9) fait se chevaucher les fenetres quand la periode
    est trop courte pour etre decoupee nettement.
    """
    if count < 1:
        raise ValueError("il faut au moins un monde")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap doit etre dans [0, 1)")

    start = pd.Timestamp(base.start)
    end = pd.Timestamp(base.end)
    if end <= start:
        raise ValueError(f"periode vide : {base.start} -> {base.end}")

    span = (end - start) / (count - overlap * (count - 1)) if count > 1 else (end - start)
    step = span * (1.0 - overlap)

    worlds: List[WorldSpec] = []
    for i in range(count):
        window_start = start + step * i
        window_end = min(window_start + span, end)
        worlds.append(replace(
            base,
            start=window_start.strftime("%Y-%m-%d"),
            end=window_end.strftime("%Y-%m-%d"),
        ))
    return worlds


def _finite(value: float, cap: float = 1e9, default: float = 0.0) -> float:
    """
    Ramene une mesure du moteur a un nombre exploitable.

    `profit_factor` vaut float('inf') quand une strategie n'a aucune
    perte, et un NaN apparait des que l'echantillon est trop maigre pour
    calculer un ecart-type. Les deux traversent les comparaisons sans
    broncher mais cassent la serialisation JSON et faussent les tris.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(v):
        return default
    if np.isinf(v):
        return cap if v > 0 else -cap
    return round(max(-cap, min(cap, v)), 6)


def _fraction(percent_value: float) -> float:
    """Convertit un pourcentage du moteur (7.75) en fraction (0.0775)."""
    return round(_finite(percent_value) / 100.0, 6)

#: Colonnes utilisables comme features.
#:
#: Volontairement restreint aux grandeurs stationnaires. Les prix bruts
#: (open/high/low/close, ema, bandes de Bollinger en niveau) derivent
#: avec les annees : un modele entraine sur l'EURUSD a 1.05 ne sait rien
#: faire de l'EURUSD a 1.20. Un ecart relatif, lui, reste comparable.
#: Plancher absolu d'entrainement. En dessous, un modele n'apprend
#: rien d'exploitable et vaut mieux ne pas exister qu'exister faux.
ABSOLUTE_MIN_TRAIN_BARS = 250

#: En dessous, les scores d'un monde sont trop bruites pour departager
#: des genomes, meme si techniquement calculables.
MIN_TRADEABLE_SIGNALS = 100

STATIONARY_FEATURES: Tuple[str, ...] = (
    "returns", "log_returns", "range", "body", "upper_wick", "lower_wick",
    "atr_pct", "adx", "bb_width", "vol_ratio", "momentum", "swing_range",
    "spread",
)

#: Colonnes interdites comme features : ce sont les cibles, ou elles
#: regardent le futur. Les laisser entrer serait de la triche pure.
FORBIDDEN_FEATURES: Tuple[str, ...] = (
    "direction_label", "quality_label", "regime_label",
    "future_return", "max_favorable", "max_adverse",
)


# ---------------------------------------------------------------------------
# Sources de signaux
# ---------------------------------------------------------------------------

class SignalSource(ABC):
    """
    Produit les signaux que le moteur consomme : direction (0=vente,
    1=attente, 2=achat), quality (0..100) et regime (entier du jeu de
    donnees, pour le filtre `allowed_regimes` du moteur).

    La source est identique pour tous les genomes d'un meme monde : c'est
    ce qui fait que l'arene compare des genomes et non des modeles.
    """

    name: str = "abstract"

    #: True si la source regarde le futur. Une source honnete dit False.
    #: L'arene s'appuie sur cette declaration pour marquer les resultats.
    uses_future_information: bool = False

    @abstractmethod
    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Retourne un DataFrame indexe comme df, colonnes direction/quality/regime."""

    def fingerprint(self) -> str:
        """Identifie la source dans le hash du monde."""
        return self.name


class OracleSignals(SignalSource):
    """
    Les etiquettes de verite terrain, utilisees telles quelles.

    CETTE SOURCE TRICHE : `direction_label` est derive de `future_return`,
    donc elle connait le resultat avant de decider. Les performances
    obtenues sont irrealisables.

    Elle n'est pas la pour faire joli : elle donne le plafond theorique.
    Si une strategie ne gagne pas d'argent meme avec des signaux parfaits,
    le probleme est dans l'execution (couts, sorties, dimensionnement) et
    non dans le modele -- c'est une information de diagnostic precieuse.
    """

    name = "oracle"
    uses_future_information = True

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "direction": df["direction_label"].astype(int),
            "quality": df["quality_label"].astype(float),
            "regime": df["regime_label"].astype(int),
        }, index=df.index)


class WalkForwardSignals(SignalSource):
    """
    Signaux honnetes : un modele reentraine par tranches, qui ne predit
    jamais que des barres posterieures a son entrainement.

    Decoupage en `n_folds` tranches a fenetre croissante. La tranche 0 ne
    recoit aucune prediction (rien pour s'entrainer) : ces barres restent
    en attente plutot que de recevoir un signal invente.

    Le scaler est ajuste sur la seule fenetre d'entrainement de chaque
    tranche -- l'ajuster sur l'ensemble ferait fuiter la distribution
    future dans le passe, une fuite discrete et tres courante.
    """

    name = "walkforward"
    uses_future_information = False

    def __init__(self, n_folds: int = 5, seed: int = 42,
                 n_estimators: int = 120, max_depth: int = 8,
                 min_train_bars: int = 1500):
        self.n_folds = n_folds
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_train_bars = min_train_bars
        self._feature_names: List[str] = []

    def fingerprint(self) -> str:
        return (f"{self.name}:folds={self.n_folds}:seed={self.seed}"
                f":trees={self.n_estimators}:depth={self.max_depth}")

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        usable = [c for c in STATIONARY_FEATURES if c in df.columns]
        leaked = [c for c in usable if c in FORBIDDEN_FEATURES]
        if leaked:
            raise ValueError(f"features interdites dans la source : {leaked}")
        if not usable:
            raise ValueError("aucune feature stationnaire disponible dans ce jeu de donnees")
        self._feature_names = usable
        # ffill borne : comble un trou ponctuel sans inventer de longues
        # plages, puis 0 pour le debut de serie ou rien ne precede.
        return df[usable].ffill(limit=5).fillna(0.0)

    def _effective_min_train(self, bars: int) -> int:
        """
        Adapte l'exigence d'entrainement a ce que la fenetre contient.

        Un minimum fixe de 1500 barres n'a pas le meme sens sur 31 000
        barres H1 et sur 2 400 barres H4 : dans le second cas, AUCUNE
        tranche ne s'entrainait, la source ne produisait aucun signal,
        et toute la population obtenait une fitness nulle. Le systeme
        annoncait alors « l'evolution n'a rien apporte » au lieu de
        « je n'ai produit aucun signal » -- un echec silencieux
        deguise en resultat.
        """
        affordable = bars // (self.n_folds + 1)
        return max(ABSOLUTE_MIN_TRAIN_BARS, min(self.min_train_bars, affordable))

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        X = self._features(df)
        y = df["direction_label"].astype(int)
        min_train = self._effective_min_train(len(df))
        if min_train < self.min_train_bars:
            logger.info("fenetre de %d barres : exigence d'entrainement ramenee "
                        "de %d a %d barres", len(df), self.min_train_bars, min_train)

        direction = pd.Series(1, index=df.index, dtype=int)      # 1 = attente
        quality = pd.Series(0.0, index=df.index, dtype=float)

        n = len(df)
        edges = [int(n * i / self.n_folds) for i in range(self.n_folds + 1)]

        for fold in range(1, self.n_folds):
            train_end = edges[fold]
            test_start, test_end = edges[fold], edges[fold + 1]
            if train_end < min_train or test_start >= test_end:
                continue

            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[test_start:test_end]

            if y_train.nunique() < 2:
                continue

            scaler = StandardScaler().fit(X_train)       # ajuste sur le passe seul
            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=20,
                random_state=self.seed,
                n_jobs=-1,
            )
            model.fit(scaler.transform(X_train), y_train)

            proba = model.predict_proba(scaler.transform(X_test))
            classes = list(model.classes_)
            best_idx = proba.argmax(axis=1)

            predicted = np.array([classes[i] for i in best_idx], dtype=int)
            confidence = proba.max(axis=1)

            direction.iloc[test_start:test_end] = predicted
            # La qualite est la confiance du modele ramenee sur 0..100,
            # l'echelle que `min_quality_score` attend.
            quality.iloc[test_start:test_end] = confidence * 100.0

        return pd.DataFrame({
            "direction": direction,
            "quality": quality,
            "regime": df["regime_label"].astype(int) if "regime_label" in df else 1,
        }, index=df.index)


# ---------------------------------------------------------------------------
# L'arene
# ---------------------------------------------------------------------------

class Arena:
    """
    Un monde scelle, et le jugement de genomes dedans.

    Usage :
        arena = Arena(WorldSpec("EURUSD", "H1", "2021-01-01", "2026-01-01"))
        arena.build()
        evaluations = arena.evaluate_population([g1, g2, g3])
    """

    def __init__(self,
                 world: WorldSpec,
                 signal_source: Optional[SignalSource] = None,
                 data_root: Optional[Path] = None):
        self.world = world
        self.signals_source = signal_source or WalkForwardSignals(seed=world.seed)
        self.data_root = Path(data_root) if data_root else DATA_ROOT

        self._df: Optional[pd.DataFrame] = None
        self._signals: Optional[pd.DataFrame] = None
        self._bar_regimes: Optional[pd.Series] = None
        self._sealed = False

    # -- construction du monde --------------------------------------------

    def _load_bars(self) -> pd.DataFrame:
        path = self.data_root / f"labeled_{self.world.symbol}_{self.world.timeframe}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"donnees absentes : {path}\n"
                f"Si le depot utilise Git LFS, lancer : git lfs pull --include='ML/data/**'"
            )
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"{path.name} doit etre indexe par des dates")

        return df.loc[self.world.start:self.world.end].sort_index()

    def _resolve_costs(self) -> Dict[str, float]:
        """
        Les couts reellement appliques.

        Le moteur ecrase les couts de la config par ceux de SYMBOL_COSTS
        quand le symbole y figure. Si on inscrivait dans le WorldSpec des
        couts que le moteur ignore, le world_id mentirait -- deux mondes
        se diraient differents en jouant exactement la meme partie.
        """
        table = SYMBOL_COSTS.get(self.world.symbol, {})
        defaults = BacktestConfig()
        return {
            "spread_pips": table.get(
                "spread_pips", self.world.spread_pips if self.world.spread_pips
                is not None else defaults.spread_pips),
            "slippage_pips": table.get(
                "slippage_pips", self.world.slippage_pips if self.world.slippage_pips
                is not None else defaults.slippage_pips),
            "commission_per_lot": table.get(
                "commission_per_lot", self.world.commission_per_lot
                if self.world.commission_per_lot is not None
                else defaults.commission_per_lot),
        }

    @staticmethod
    def _fingerprint(df: pd.DataFrame, signals: pd.DataFrame, source: str) -> str:
        """Empreinte des barres ET des signaux effectivement joues."""
        h = hashlib.sha256()
        h.update(source.encode())
        for frame, cols in ((df, ("open", "high", "low", "close")),
                            (signals, ("direction", "quality", "regime"))):
            for col in cols:
                if col in frame.columns:
                    h.update(pd.util.hash_pandas_object(frame[col], index=True).values.tobytes())
        return h.hexdigest()[:16]

    def build(self) -> WorldSpec:
        """
        Charge les barres, produit les signaux, scelle le monde.

        Retourne le WorldSpec complete (bar_count, empreinte, couts
        resolus) : c'est lui qui porte le world_id definitif, et c'est
        celui-la qu'il faut citer, pas celui passe au constructeur.
        """
        df = self._load_bars()
        # Garde-fou place ici et non dans _load_bars : il doit tenir quelle
        # que soit la provenance des barres (disque, test, source future).
        if df.empty:
            raise ValueError(
                f"aucune barre entre {self.world.start} et {self.world.end} pour "
                f"{self.world.symbol} {self.world.timeframe}")

        signals = self.signals_source.build(df)
        if is_long_only(self.world.symbol):
            signals = long_only_signals(signals)

        missing = {"direction", "quality", "regime"} - set(signals.columns)
        if missing:
            raise ValueError(f"la source de signaux n'a pas produit : {sorted(missing)}")
        if not signals.index.equals(df.index):
            raise ValueError("les signaux ne sont pas alignes sur les barres")

        costs = self._resolve_costs()
        self.world = replace(
            self.world,
            bar_count=len(df),
            spread_pips=costs["spread_pips"],
            slippage_pips=costs["slippage_pips"],
            commission_per_lot=costs["commission_per_lot"],
            data_fingerprint=self._fingerprint(df, signals, self.signals_source.fingerprint()),
        )

        self._df = df
        self._signals = signals
        self._bar_regimes = classify_bars(df, self.world.timeframe)["regime"]
        self._sealed = True

        traded = int((signals["direction"] != 1).sum())

        # Un monde ou personne ne peut trader n'est pas un monde difficile,
        # c'est un monde casse. Sans ce garde-fou, les 40 genomes y
        # obtenaient 0.0000 et le rapport concluait « l'evolution n'a rien
        # apporte » -- alors qu'aucun signal n'avait ete produit.
        if traded == 0:
            raise ValueError(
                f"aucun signal exploitable dans {self.world.describe()} : "
                f"la source « {self.signals_source.name} » n'a produit que des "
                f"attentes sur {len(df)} barres. Fenetre trop courte pour "
                f"entrainer le modele, ou donnees inexploitables. "
                f"Juger des genomes ici ne mesurerait rien.")

        if traded < MIN_TRADEABLE_SIGNALS:
            logger.warning("%s : seulement %d signaux exploitables sur %d barres — "
                           "les scores seront tres bruites",
                           self.world.describe(), traded, len(df))

        logger.info("Monde scelle : %s | %d barres exploitables sur %d",
                    self.world.describe(), traded, len(df))
        return self.world

    # -- jugement -----------------------------------------------------------

    def _attribute_by_regime(self, result: BacktestResult
                             ) -> Tuple[Dict[str, float], Dict[str, int]]:
        """
        Repartit le resultat des trades sur le regime qui regnait a
        l'entree. C'est ce qui permettra au cerveau de dire « cette
        strategie gagne en marche calme et perd en crise » plutot que de
        se contenter d'une moyenne qui noie les deux.
        """
        returns: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        if self._bar_regimes is None:
            return returns, counts

        capital = max(self.world.initial_capital, 1.0)
        for trade in result.trades:
            label = self._bar_regimes.get(trade.entry_time)
            if label is None or (isinstance(label, float) and np.isnan(label)):
                continue
            key = str(label)
            returns[key] = returns.get(key, 0.0) + trade.pnl / capital
            counts[key] = counts.get(key, 0) + 1

        return ({k: round(v, 6) for k, v in returns.items()}, counts)

    def evaluate(self, genome: Genome) -> Evaluation:
        """
        Fait courir un genome dans le monde scelle.

        Une exception du moteur n'interrompt pas le cycle : elle devient
        une Evaluation en erreur, de fitness nulle. Un genome qui fait
        tomber le moteur est un mauvais genome, pas une panne du systeme.
        """
        if not self._sealed:
            raise RuntimeError("appeler build() avant d'evaluer : le monde n'est pas scelle")

        # Un gene non fini traverse le moteur sans le faire tomber, et c'est
        # bien pire qu'un plantage : un stop-loss a NaN ne se declenche
        # jamais (toute comparaison avec NaN est fausse), si bien que la
        # strategie trade sans protection tout en rapportant une fitness
        # d'apparence normale. On refuse en amont.
        unusable = {name: value for name, value in genome.genes.items()
                    if not np.isfinite(value)}
        if unusable:
            return Evaluation(
                genome_id=genome.genome_id,
                world_id=self.world.world_id,
                error=f"genes non finis : {sorted(unusable)}",
            )

        try:
            config = BacktestConfig(
                initial_capital=self.world.initial_capital,
                dynamic_slippage_enabled=self.world.dynamic_slippage,
                **genome.to_backtest_kwargs(),
            )
            engine = BacktestEngine(config)
            result = engine.run(self._df, self._signals, symbol=self.world.symbol)
        except Exception as exc:                      # noqa: BLE001 - voulu
            logger.warning("genome %s a fait echouer le moteur : %s", genome.genome_id, exc)
            return Evaluation(genome_id=genome.genome_id,
                              world_id=self.world.world_id,
                              error=f"{type(exc).__name__}: {exc}")

        by_regime, counts = self._attribute_by_regime(result)

        return Evaluation(
            genome_id=genome.genome_id,
            world_id=self.world.world_id,
            # BacktestResult exprime total_return_pct, annualized_return,
            # max_drawdown et win_rate en POURCENTAGE ; Evaluation les veut
            # en fraction. Sans cette division, un drawdown de 7,75 %
            # remonterait a 775 % et ecraserait toute la fitness.
            total_return=_fraction(result.total_return_pct),
            cagr=_fraction(result.annualized_return),
            max_drawdown=abs(_fraction(result.max_drawdown)),
            win_rate=_fraction(result.win_rate),
            # sharpe et sortino sont deja des ratios : pas de conversion.
            sharpe=_finite(result.sharpe_ratio),
            sortino=_finite(result.sortino_ratio),
            # profit_factor vaut float('inf') quand il n'y a aucune perte.
            profit_factor=_finite(result.profit_factor, cap=1000.0),
            trade_count=result.total_trades,
            exposure=self._exposure(result),
            total_costs=round(result.total_commission + result.total_slippage, 2),
            return_by_regime=by_regime,
            trades_by_regime=counts,
        )

    def _exposure(self, result: BacktestResult) -> float:
        """Part du temps passee en position."""
        if not result.trades or self.world.bar_count == 0:
            return 0.0
        bars_in_market = sum(t.duration_bars for t in result.trades)
        return round(min(1.0, bars_in_market / self.world.bar_count), 4)

    def evaluate_population(self, genomes: Sequence[Genome],
                            progress: bool = False) -> List[Evaluation]:
        """Juge une population entiere dans le meme monde."""
        results: List[Evaluation] = []
        for i, genome in enumerate(genomes, 1):
            if progress:
                print(f"  arene {i}/{len(genomes)} : {genome.genome_id}", flush=True)
            results.append(self.evaluate(genome))
        return results

    # -- honnetete -----------------------------------------------------------

    @property
    def is_honest(self) -> bool:
        """False si la source de signaux regarde le futur."""
        return not self.signals_source.uses_future_information

    def warn_if_dishonest(self) -> Optional[str]:
        """Message d'avertissement a afficher, ou None si tout va bien."""
        if self.is_honest:
            return None
        return (f"ATTENTION : la source « {self.signals_source.name} » connait le futur. "
                f"Ces resultats sont un plafond theorique, pas une performance atteignable.")
