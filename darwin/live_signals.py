"""
live_signals.py - Ce que la strategie ferait, maintenant
=========================================================

Jusqu'ici, financer une strategie revenait a tenir une position
ACHETEUSE de la taille allouee. Ce que la strategie fait vraiment en
simulation -- acheter OU vendre, sortir sur stop, objectif, trailing ou
duree -- n'etait pas reproduit. Le resultat en direct n'avait rien a voir
avec celui qui l'avait fait selectionner.

LE PRINCIPE : REJOUER LE MEME MOTEUR
-------------------------------------
Plutot que de reecrire la logique d'entree et de sortie (et de diverger
du backtest au premier detail), on rejoue le moteur de backtest lui-meme
sur les barres recentes, avec le genome de la strategie, et on lit ce
qu'il tient a la derniere barre close : sens, stop, objectif, part
restante apres une prise de profit partielle. Le direct suit donc la
simulation a la ligne pres.

DES SIGNAUX STABLES ET HONNETES
--------------------------------
Les signaux viennent du meme modele que l'arene (foret aleatoire, memes
features stationnaires), en walk-forward MENSUEL : les barres du mois M
sont predites par un modele entraine uniquement sur les donnees
anterieures a M, en retirant les 10 dernieres barres dont l'etiquette
regarde dans M. Consequences :
  - aucune barre n'est predite par un modele qui l'a vue ;
  - le signal d'une barre passee ne change plus jamais d'un lancement a
    l'autre (le modele du mois M est fige des que M commence). Sans
    cela, chaque lancement horaire reentrainerait le modele, reecrirait
    le passe, et la position basculerait sans raison.

Le rejeu couvre les `REPLAY_MONTHS` derniers mois : bien plus que la
duree de detention maximale d'un genome (300 barres), donc l'etat a la
derniere barre ne depend pas du point de depart.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
for extra in (_ROOT / "ML", _ROOT / "ML" / "data_collection"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from backtesting.backtest_engine import BacktestConfig, BacktestEngine, TradeType  # noqa: E402

from darwin.arena import (DATA_ROOT, STATIONARY_FEATURES, is_long_only,  # noqa: E402
                          long_only_signals)
from darwin.contracts import Genome, WorldSpec  # noqa: E402

logger = logging.getLogger(__name__)

HISTORICAL_ROOT = _ROOT / "ML" / "data" / "historical"

#: Mois rejoues. Le premier sert d'echauffement ; seul l'etat final compte.
REPLAY_MONTHS = 3

#: Barres de futur que regarde une etiquette de direction (generate_labels).
LABEL_HORIZON = 10

#: Memes reglages que WalkForwardSignals dans l'arene.
MODEL_PARAMS = dict(n_estimators=120, max_depth=8, min_samples_leaf=20)


@dataclass
class LiveStance:
    """Ce que la strategie tient a la derniere barre close."""
    strategy_id: str
    direction: int                     # +1 achat, -1 vente, 0 a plat
    size_ratio: float = 1.0            # part restante (prise de profit partielle)
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: Optional[pd.Timestamp] = None
    entry_price: float = 0.0
    as_of: Optional[pd.Timestamp] = None   # derniere barre jouee
    last_close: float = 0.0            # cloture de cette barre, dans les donnees
    last_exit: str = ""                # raison de la derniere sortie, si a plat

    def describe(self) -> str:
        if self.direction == 0:
            tail = f" (derniere sortie : {self.last_exit})" if self.last_exit else ""
            return f"a plat{tail}"
        side = "ACHAT" if self.direction > 0 else "VENTE"
        part = f", {self.size_ratio:.0%} restant" if self.size_ratio < 1 else ""
        return (f"{side} depuis {self.entry_time:%Y-%m-%d %H:%M} @ {self.entry_price:.5f}, "
                f"stop {self.stop_loss:.5f}, objectif {self.take_profit:.5f}{part}")


class _ReplayEngine(BacktestEngine):
    """Le moteur de l'arene, qui laisse voir sa position avant la cloture de fin."""

    def reset(self):
        super().reset()
        self.final_position = None

    def _close_position(self, bar, bar_idx, pip_value, reason, date_str, exit_price=None):
        if reason == "end_of_data":
            # Ce n'est pas une vraie sortie : juste la fin des donnees.
            # C'est exactement l'etat que le direct doit reproduire.
            from copy import copy
            self.final_position = copy(self.position)
        if exit_price is None:
            return super()._close_position(bar, bar_idx, pip_value, reason, date_str)
        return super()._close_position(bar, bar_idx, pip_value, reason, date_str,
                                       exit_price=exit_price)


def _bars_with_features(symbol: str, timeframe: str) -> pd.DataFrame:
    """Barres brutes jusqu'a la derniere close, avec indicateurs et regime.

    Les indicateurs et le regime ne regardent que le passe : on peut les
    calculer jusqu'a la toute derniere barre (contrairement aux etiquettes).
    """
    from generate_labels import LabelGenerator

    path = HISTORICAL_ROOT / f"{symbol}_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"donnees absentes : {path} (python -m darwin.update_data)")
    raw = pd.read_parquet(path).sort_index()
    generator = LabelGenerator()
    frame = generator._add_indicators(raw.copy())
    frame["regime_label"] = generator._generate_regime_labels(frame)
    return frame


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    usable = [c for c in STATIONARY_FEATURES if c in frame.columns]
    return frame[usable].ffill(limit=5).fillna(0.0)


def build_live_signals(symbol: str, timeframe: str,
                       months: int = REPLAY_MONTHS, seed: int = 42,
                       frame: Optional[pd.DataFrame] = None):
    """
    Signaux walk-forward mensuels sur les `months` derniers mois.

    Retourne (barres rejouees, signaux), alignes. Les signaux d'une barre
    passee sont stables d'un appel a l'autre.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    frame = frame if frame is not None else _bars_with_features(symbol, timeframe)
    labels_path = DATA_ROOT / f"labeled_{symbol}_{timeframe}.parquet"
    labels = pd.read_parquet(labels_path, columns=["direction_label"])["direction_label"]

    X_all = _features(frame)
    last = frame.index[-1]
    month_starts = pd.date_range(end=last, periods=months, freq="MS")
    month_starts = [m for m in month_starts if m > frame.index[0]]
    if not month_starts:
        raise ValueError("historique trop court pour rejouer la strategie")

    direction = pd.Series(1, index=frame.index, dtype=int)
    quality = pd.Series(0.0, index=frame.index, dtype=float)

    for k, start in enumerate(month_starts):
        end = month_starts[k + 1] if k + 1 < len(month_starts) else last + pd.Timedelta(seconds=1)
        start_pos = frame.index.searchsorted(start)
        cutoff_pos = start_pos - LABEL_HORIZON - 1
        if cutoff_pos <= 0:
            continue
        cutoff = frame.index[cutoff_pos]
        train_labels = labels.loc[:cutoff].dropna().astype(int)
        X_train = X_all.loc[train_labels.index]
        if len(train_labels) < 1000 or train_labels.nunique() < 2:
            continue
        scaler = StandardScaler().fit(X_train)
        model = RandomForestClassifier(random_state=seed, n_jobs=-1, **MODEL_PARAMS)
        model.fit(scaler.transform(X_train), train_labels)

        test_index = frame.index[(frame.index >= start) & (frame.index < end)]
        if len(test_index) == 0:
            continue
        proba = model.predict_proba(scaler.transform(X_all.loc[test_index]))
        classes = np.array(model.classes_)
        direction.loc[test_index] = classes[proba.argmax(axis=1)].astype(int)
        quality.loc[test_index] = proba.max(axis=1) * 100.0

    replay = frame.loc[month_starts[0]:]
    signals = pd.DataFrame({
        "direction": direction.loc[replay.index],
        "quality": quality.loc[replay.index],
        "regime": replay["regime_label"].astype(int),
    }, index=replay.index)
    if is_long_only(symbol):
        signals = long_only_signals(signals)        # meme regle que l'arene
    return replay, signals


def stance_of(genome: Genome, strategy_id: str, symbol: str,
              bars: pd.DataFrame, signals: pd.DataFrame) -> LiveStance:
    """Rejoue le genome sur les barres et rend sa position a la derniere barre."""
    world = WorldSpec(symbol, "", "", "")
    config = BacktestConfig(initial_capital=world.initial_capital,
                            dynamic_slippage_enabled=world.dynamic_slippage,
                            **genome.to_backtest_kwargs())
    engine = _ReplayEngine(config)
    result = engine.run(bars, signals, symbol=symbol)
    pos = engine.final_position
    as_of = bars.index[-1]
    last_close = float(bars["close"].iloc[-1])

    if pos is None:
        real_exits = [t for t in result.trades if t.exit_reason != "end_of_data"]
        return LiveStance(strategy_id, 0, as_of=as_of, last_close=last_close,
                          last_exit=real_exits[-1].exit_reason if real_exits else "")

    return LiveStance(
        strategy_id=strategy_id,
        direction=1 if pos.trade_type == TradeType.BUY else -1,
        size_ratio=(pos.size / pos.original_size) if pos.original_size else 1.0,
        stop_loss=float(pos.stop_loss), take_profit=float(pos.take_profit),
        entry_time=pos.entry_time, entry_price=float(pos.entry_price), as_of=as_of,
        last_close=last_close)


def stances_for(records, symbol: str, timeframe: str) -> Dict[str, LiveStance]:
    """Une position par strategie financee, signaux construits une seule fois."""
    records = list(records)
    if not records:
        return {}
    bars, signals = build_live_signals(symbol, timeframe)
    return {r.strategy_id: stance_of(r.genome, r.strategy_id, symbol, bars, signals)
            for r in records}


BAR = {"M15": pd.Timedelta(minutes=15), "M30": pd.Timedelta(minutes=30),
       "H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}


def without_late_entries(stances: Dict[str, LiveStance], account, broker_symbol: str,
                         timeframe: str, join_bars: int = 1) -> Dict[str, LiveStance]:
    """
    Ne rejoint pas en cours de route une position que la strategie a
    ouverte il y a longtemps.

    Le backtest entre a la cloture de la barre du signal. Entrer trois
    jours plus tard, a un autre prix mais avec les memes stop et objectif,
    serait un autre trade, au rapport gain/risque inconnu. Une position
    deja tenue dans le meme sens, elle, se garde : c'est la suite du trade.
    """
    from dataclasses import replace

    position = account.position_in(broker_symbol)
    held = 0
    if position is not None:
        held = 1 if position.side.value == "buy" else -1
    window = BAR.get(timeframe, pd.Timedelta(hours=1)) * join_bars

    out: Dict[str, LiveStance] = {}
    for sid, stance in stances.items():
        late = (stance.direction != 0 and stance.direction != held
                and stance.entry_time is not None and stance.as_of is not None
                and stance.as_of - stance.entry_time > window)
        out[sid] = (replace(stance, direction=0,
                            last_exit=f"entree du {stance.entry_time:%Y-%m-%d %H:%M} "
                                      f"manquee, non rejointe en cours de route")
                    if late else stance)
    return out


def signed_targets(allocation, stances: Dict[str, LiveStance],
                   can_short: bool = True) -> Dict[str, float]:
    """
    Part du capital visee par symbole, SIGNEE : +0.01 = acheteur de 1 %,
    -0.01 = vendeur, 0 = a plat.

    Le cerveau decide COMBIEN confier a la strategie ; la strategie decide
    du SENS, et de rester a plat. Une strategie sans position lisible est
    traitee comme a plat : dans le doute, on n'engage rien.
    """
    targets: Dict[str, float] = {}
    for part in allocation.slices:
        stance = stances.get(part.strategy_id)
        direction = stance.direction if stance else 0
        if direction < 0 and not can_short:
            direction = 0                  # un compte au comptant ne vend pas a decouvert
        ratio = stance.size_ratio if stance else 0.0
        targets[part.symbol] = targets.get(part.symbol, 0.0) + part.fraction * direction * ratio
    return targets


def rescale_protection(protection: Dict[str, tuple], stances: Dict[str, LiveStance],
                       price_of, tolerance: float = 0.02) -> Dict[str, tuple]:
    """
    Ramene stop et objectif a l'echelle de prix du courtier quand elle
    differe franchement de celle des donnees (testnet Binance : prix
    fictifs). Les niveaux gardent leur distance RELATIVE au prix.

    Sous la tolerance, on ne touche a rien : sur un vrai marche, un ecart
    de quelques dixiemes est juste le mouvement depuis la cloture, et les
    niveaux de la strategie sont absolus.
    """
    closes = [s.last_close for s in stances.values() if s.last_close > 0]
    if not closes:
        return protection
    out = {}
    for symbol, (sl, tp) in protection.items():
        price = price_of(symbol)
        ratio = price / closes[-1] if price > 0 else 1.0
        out[symbol] = (sl * ratio, tp * ratio) if abs(ratio - 1) > tolerance else (sl, tp)
    return out


def protection_for(allocation, stances: Dict[str, LiveStance],
                   targets: Dict[str, float]) -> Dict[str, tuple]:
    """
    Stop et objectif a poser chez le courtier, par symbole : ceux de la
    strategie qui pese le plus dans le sens de la position nette.
    """
    out: Dict[str, tuple] = {}
    for symbol, target in targets.items():
        if target == 0:
            continue
        best, weight = None, 0.0
        for part in allocation.slices:
            stance = stances.get(part.strategy_id)
            if part.symbol != symbol or stance is None or stance.direction == 0:
                continue
            if np.sign(stance.direction) != np.sign(target):
                continue
            if part.fraction > weight:
                best, weight = stance, part.fraction
        if best is not None and best.stop_loss > 0 and best.take_profit > 0:
            out[symbol] = (best.stop_loss, best.take_profit)
    return out
