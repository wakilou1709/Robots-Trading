"""
update_data.py - Remettre les donnees de l'arene a jour
=========================================================

darwin.trade refuse d'armer sur des donnees vieilles de plus de 7 jours.
Cette commande les rafraichit depuis le terminal MT5, en deux temps :

  1. ML/data/historical/  : les barres brutes. On FUSIONNE avec l'existant
     au lieu de l'ecraser -- le courtier ne garde que quelques annees, et
     ecraser ferait perdre le debut de l'historique a chaque mise a jour.
     Sur le recouvrement, la barre fraiche l'emporte.
  2. ML/data/training/    : les memes barres, etiquetees par
     ML/data_collection/generate_labels.py (ce que lit l'arene).

Avant toute ecriture, les fichiers remplaces sont copies dans
darwin_state/data_backup/<date>/. Et si une barre commune differe de
l'ancienne (autre courtier, autre fuseau), on s'arrete sans rien ecrire :
melanger deux sources dans une meme serie fabriquerait de faux mouvements.

Lecture seule cote MT5 : aucun ordre, aucune modification du compte.

Usage :
    python -m darwin.update_data                       # 10 paires, H1 H4 D1
    python -m darwin.update_data --symbols EURUSD --timeframes H1
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML" / "data_collection"))

HISTORICAL = _ROOT / "ML" / "data" / "historical"
TRAINING = _ROOT / "ML" / "data" / "training"
BACKUP_ROOT = _ROOT / "darwin_state" / "data_backup"

SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD",
           "USDCAD", "NZDUSD", "EURJPY", "GBPJPY", "EURGBP"]
TIMEFRAMES = ["H1", "H4", "D1"]
RAW_COLUMNS = ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]

#: Ecart tolere sur une cloture commune. Au-dela, ce n'est pas la meme source.
MAX_CLOSE_GAP = 1e-6


class SourceMismatch(RuntimeError):
    """Les barres fraiches ne recouvrent pas les anciennes : autre source."""


def with_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Les colonnes derivees, recalculees sur la serie fusionnee entiere."""
    df = df[RAW_COLUMNS].copy()
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
    df["range"] = df["high"] - df["low"]
    df["body"] = (df["close"] - df["open"]).abs()
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    return df


def merge_bars(old: Optional[pd.DataFrame], fresh: pd.DataFrame) -> pd.DataFrame:
    """
    Fusionne sans trou ni doublon. Refuse si les deux series divergent
    sur leur partie commune : ce ne serait pas la meme source.
    """
    if old is None or old.empty:
        return with_derived_columns(fresh)

    # La derniere barre de l'ancien fichier a pu etre relevee encore
    # ouverte (collecte du 12/02 a 04:40 : la H4 de 04:00 et la D1 du jour
    # etaient inachevees). Elle n'atteste rien ; la barre fraiche, close,
    # la remplace sans comparaison.
    common = old.index[:-1].intersection(fresh.index)
    if len(common):
        gap = (old.loc[common, "close"] - fresh.loc[common, "close"]).abs().max()
        if gap > MAX_CLOSE_GAP:
            raise SourceMismatch(
                f"cloture commune differente de {gap:.6f} sur {len(common)} barres : "
                f"les nouvelles donnees ne viennent pas de la meme source")
    elif fresh.index[0] > old.index[-1] + (old.index[-1] - old.index[-2]) * 200:
        raise SourceMismatch("aucun recouvrement et un trou important entre les series")

    merged = pd.concat([old[RAW_COLUMNS], fresh[RAW_COLUMNS]])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return with_derived_columns(merged)


def fetch(mt5, symbol: str, timeframe: str, years: float) -> Optional[pd.DataFrame]:
    constant = getattr(mt5, f"TIMEFRAME_{timeframe}")
    # MT5 lit les bornes comme des heures SERVEUR (souvent UTC+2) : borner
    # a « maintenant UTC » coupait les deux dernieres heures. On borne un
    # jour plus loin ; MT5 ne rend de toute facon que les barres existantes.
    now = datetime.now(timezone.utc)
    rates = mt5.copy_rates_range(symbol, constant,
                                 now - timedelta(days=365 * years), now + timedelta(days=1))
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time")
    df = df[[c for c in RAW_COLUMNS if c in df.columns]]
    # La barre en cours n'est pas close : l'etiqueter serait juger un
    # mouvement inacheve.
    return df.iloc[:-1]


BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
BINANCE_INTERVALS = {"M15": "15m", "M30": "30m", "H1": "1h", "H4": "4h", "D1": "1d"}
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def fetch_binance(symbol: str, timeframe: str, years: float, session=None) -> pd.DataFrame:
    """
    Historique PUBLIC de Binance (le vrai marche, sans cle). Le testnet a
    des prix fictifs : on ne fait pas evoluer des strategies dessus.

    Horodatage : ouverture de la barre, en UTC. La barre en cours, non
    close, est retiree.
    """
    import requests
    if session is None:
        try:
            import truststore                    # Avast intercepte le HTTPS
            truststore.inject_into_ssl()
        except ImportError:
            pass
        session = requests.Session()
    interval = BINANCE_INTERVALS[timeframe]
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = int((datetime.now(timezone.utc) - timedelta(days=365 * years)).timestamp() * 1000)
    rows = []
    while start < now_ms:
        r = session.get(BINANCE_KLINES, params={"symbol": symbol, "interval": interval,
                                               "startTime": start, "limit": 1000}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume",
                                     "close_time", "quote_volume", "trades", "tb_base",
                                     "tb_quote", "ignore"])
    df = df[df["close_time"] < now_ms]          # seulement les barres closes
    out = pd.DataFrame({
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "tick_volume": df["trades"].astype("int64"),
        "spread": 0,
        "real_volume": df["volume"].astype(float),
    })
    out.index = pd.to_datetime(df["open_time"], unit="ms")
    out.index.name = "time"
    return out[~out.index.duplicated(keep="last")].sort_index()


def _source_for(symbol: str) -> str:
    from darwin.arena import is_long_only
    return "binance" if is_long_only(symbol) else "mt5"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Rafraichit les donnees de l'arene : MT5 (forex) ou Binance (crypto).")
    p.add_argument("--symbols", default=",".join(SYMBOLS),
                   help="paires ; celles en USDT viennent de Binance (ex. BTCUSDT,ETHUSDT)")
    p.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    p.add_argument("--years", type=float, default=5.0,
                   help="profondeur demandee (l'existant plus ancien est garde)")
    args = p.parse_args(argv)

    from generate_labels import LabelGenerator

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    timeframes = [t.strip().upper() for t in args.timeframes.split(",") if t.strip()]

    mt5 = None
    if any(_source_for(s) == "mt5" for s in symbols):
        try:
            import MetaTrader5 as mt5
        except ImportError:
            print("paquet MetaTrader5 absent : pip install MetaTrader5", file=sys.stderr)
            return 1
        if not mt5.initialize():
            print(f"terminal MT5 injoignable : {mt5.last_error()} "
                  f"(ouvrir MT5 et se connecter au compte)", file=sys.stderr)
            return 1
        print(f"source forex : MT5 {mt5.account_info().server}")
    if any(_source_for(s) == "binance" for s in symbols):
        print("source crypto : Binance (marche reel, donnees publiques)")
    print()

    backup = BACKUP_ROOT / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    labeler = LabelGenerator()
    failures = 0
    try:
        for symbol in symbols:
            source = _source_for(symbol)
            if source == "mt5":
                mt5.symbol_select(symbol, True)
            for tf in timeframes:
                name = f"{symbol}_{tf}.parquet"
                raw_path, labeled_path = HISTORICAL / name, TRAINING / f"labeled_{name}"
                try:
                    if source == "mt5":
                        fresh = fetch(mt5, symbol, tf, args.years)
                        problem = f"aucune barre recue ({mt5.last_error()})"
                    else:
                        fresh = fetch_binance(symbol, tf, args.years)
                        problem = "aucune barre recue de Binance"
                    if fresh is None or fresh.empty:
                        raise RuntimeError(problem)
                    old = pd.read_parquet(raw_path) if raw_path.exists() else None
                    merged = merge_bars(old, fresh)
                    labeled = labeler.generate_all_labels(merged, forward_periods=10)
                except Exception as exc:                  # noqa: BLE001
                    failures += 1
                    print(f"  ✕ {symbol} {tf} : {exc} -- fichiers inchanges")
                    continue

                backup.mkdir(parents=True, exist_ok=True)
                for path in (raw_path, labeled_path):
                    if path.exists():
                        shutil.copy2(path, backup / path.name)
                merged.to_parquet(raw_path, compression="snappy")
                labeled.to_parquet(labeled_path)

                before = old.index[-1] if old is not None else None
                added = len(merged) - (len(old) if old is not None else 0)
                print(f"  ✓ {symbol} {tf} : {merged.index[0]:%Y-%m-%d} -> "
                      f"{merged.index[-1]:%Y-%m-%d %H:%M} | +{added} barres"
                      f"{f' (fin precedente {before:%Y-%m-%d})' if before is not None else ''}"
                      f" | {len(labeled)} etiquetees")
    finally:
        if mt5 is not None:
            mt5.shutdown()

    if backup.exists():
        print(f"\nanciens fichiers sauvegardes dans {backup}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
