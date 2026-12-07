"""
platforms.py - Les adaptateurs vers les plateformes reelles
============================================================

Chaque plateforme est reduite au contrat de `broker.Broker` : lire le
compte, lire un prix, envoyer un ordre. Tout le reste -- reconciliation,
garde-fous, journalisation -- vit dans broker.py et ne se reecrit pas
par plateforme.

CE QUI EST EPROUVE ET CE QUI NE L'EST PAS
------------------------------------------
La logique de reconciliation et les garde-fous sont testes contre
`PaperBroker`. Les adaptateurs ci-dessous n'ont PAS ete executes contre
les plateformes reelles : ni compte, ni terminal, ni cle n'etaient
disponibles. Ils sont ecrits pour echouer bruyamment plutot que
silencieusement, et `verified_live = False` le dit dans le code.

Avant d'armer l'un d'eux avec de l'argent reel :
  1. `python3 -m darwin.platforms --check <plateforme>` -- lecture seule,
     verifie la connexion, le compte et les prix ;
  2. un cycle complet en `dry_run=True`, et relire le journal ;
  3. un compte de demonstration, taille minimale, quelques jours ;
  4. seulement ensuite, du capital reel.

Sauter une etape n'accelere rien : cela deplace la decouverte du bug
vers le moment ou il coute de l'argent.

LES OPTIONS BINAIRES NE SE RECONCILIENT PAS
--------------------------------------------
IQ Option ne tient pas de positions ajustables : ce sont des paris a
echeance fixe, qu'on ne peut ni alleger ni renforcer. Le modele « etat
cible » de darwin ne s'y applique pas, et pretendre le contraire
produirait des ordres absurdes. Voir `BinaryOptionsNotSupported`.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from darwin.credentials import CredentialsError, PlatformCredentials, load
from darwin.broker import (
    AccountSnapshot,
    Broker,
    ExecutionResult,
    OrderIntent,
    OrderSide,
    Position,
    RejectionReason,
)

logger = logging.getLogger(__name__)


class PlatformUnavailable(RuntimeError):
    """La plateforme n'est pas joignable. Jamais ignore en silence."""


class BinaryOptionsNotSupported(NotImplementedError):
    """
    Les options binaires n'ont pas de position a reconcilier.

    Un pari a echeance fixe ne s'allege pas. Brancher IQ Option sur le
    moteur de reconciliation enverrait des ordres qui n'ont pas de sens :
    « reduire de 3 % » n'existe pas quand la seule action possible est
    « miser X sur 5 minutes ». Cette couche demande un modele different,
    pilote par signal et non par etat cible -- c'est d'ailleurs ce que
    fait deja ML/iqoption_bridge.py.
    """


# ---------------------------------------------------------------------------
# MetaTrader 5
# ---------------------------------------------------------------------------

class MT5Broker(Broker):
    """
    MetaTrader 5, via le paquet officiel `MetaTrader5`.

    Le paquet n'existe qu'en roue Windows : sur Linux, la construction
    echoue avec un message qui le dit, plutot que de laisser croire a une
    panne de configuration.
    """

    name = "mt5"
    verified_live = False

    def __init__(self, magic: int = 20261207, deviation: int = 20,
                 filling_mode: Optional[int] = None,
                 login: Optional[int] = None, password: Optional[str] = None,
                 server: Optional[str] = None, path: Optional[str] = None):
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise PlatformUnavailable(
                "le paquet MetaTrader5 est indisponible. Il n'existe qu'en "
                "version Windows : installer sur Windows, ou faire tourner MT5 "
                "sur une machine Windows qui expose un pont reseau."
            ) from exc

        self._mt5 = mt5
        self.magic = magic
        self.deviation = deviation
        self.filling_mode = filling_mode

        # Sans login, on se raccroche a la session deja ouverte dans le
        # terminal. C'est le cas le plus sur : aucun mot de passe ne
        # transite par le programme.
        options = {}
        if path:
            options["path"] = path
        if login:
            options.update(login=int(login), password=password or "",
                           server=server or "")

        if not mt5.initialize(**options):
            raise PlatformUnavailable(
                f"initialisation MT5 refusee : {mt5.last_error()}. "
                f"Le terminal doit tourner, le trading algorithmique y etre "
                f"autorise, et le compte connecte.")

        account = mt5.account_info()
        if account is None:
            mt5.shutdown()
            raise PlatformUnavailable(
                f"terminal joignable mais aucun compte connecte : "
                f"{mt5.last_error()}")

        # MT5 expose le type de compte : on ne devine pas s'il est reel.
        self.is_demo = bool(getattr(account, "trade_mode", 0) == 0)
        self.account_label = f"{account.login} @ {account.server}"
        self.can_trade = True

        if not self.is_demo:
            logger.warning("MT5 connecte a un compte REEL (%s)", self.account_label)

    def close(self) -> None:
        try:
            self._mt5.shutdown()
        except Exception:                             # noqa: BLE001
            pass

    def read_account(self) -> AccountSnapshot:
        info = self._mt5.account_info()
        if info is None:
            raise PlatformUnavailable(
                f"compte MT5 illisible : {self._mt5.last_error()}")

        positions: List[Position] = []
        for row in (self._mt5.positions_get() or []):
            positions.append(Position(
                symbol=row.symbol,
                # MT5 : 0 = achat, 1 = vente.
                side=OrderSide.BUY if row.type == 0 else OrderSide.SELL,
                quantity=float(row.volume),
                entry_price=float(row.price_open),
                current_price=float(row.price_current),
            ))

        return AccountSnapshot(equity=float(info.equity),
                               currency=str(info.currency),
                               positions=positions, broker=self.name)

    def price_of(self, symbol: str) -> float:
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            # Le symbole peut exister sans etre visible dans l'Observateur
            # de marche ; sans cela, aucun prix ne remonte.
            if not self._mt5.symbol_select(symbol, True):
                logger.warning("symbole %s introuvable chez le courtier", symbol)
                return 0.0
            tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            return 0.0
        return float((tick.bid + tick.ask) / 2.0)

    def _normalise_volume(self, symbol: str, volume: float) -> float:
        """
        Ajuste au pas de volume du courtier.

        Un volume non conforme est rejete par MT5 avec un code d'erreur
        peu parlant ; mieux vaut l'arrondir ici et savoir pourquoi.
        """
        info = self._mt5.symbol_info(symbol)
        if info is None:
            return round(volume, 2)
        step = float(info.volume_step) or 0.01
        steps = round(volume / step)
        adjusted = steps * step
        adjusted = max(float(info.volume_min), min(float(info.volume_max), adjusted))
        return round(adjusted, 8)

    def submit(self, intent: OrderIntent) -> ExecutionResult:
        mt5 = self._mt5
        volume = self._normalise_volume(intent.symbol, intent.quantity)
        if volume <= 0:
            return ExecutionResult(intent, rejected_by=RejectionReason.BELOW_MINIMUM,
                                   detail="volume nul apres normalisation")

        tick = mt5.symbol_info_tick(intent.symbol)
        if tick is None:
            return ExecutionResult(intent, rejected_by=RejectionReason.NO_PRICE,
                                   detail=f"aucun tick pour {intent.symbol}")

        buying = intent.side is OrderSide.BUY
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": intent.symbol,
            "volume": volume,
            "type": mt5.ORDER_TYPE_BUY if buying else mt5.ORDER_TYPE_SELL,
            "price": float(tick.ask if buying else tick.bid),
            "deviation": self.deviation,
            "magic": self.magic,
            "comment": "darwin",
            "type_time": mt5.ORDER_TIME_GTC,
        }
        if self.filling_mode is not None:
            request["type_filling"] = self.filling_mode

        result = mt5.order_send(request)
        if result is None:
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=f"order_send muet : {mt5.last_error()}")

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=f"retcode {result.retcode} : {result.comment}")

        return ExecutionResult(intent, executed=True,
                               broker_order_id=str(result.order),
                               filled_quantity=float(result.volume),
                               filled_price=float(result.price))


# ---------------------------------------------------------------------------
# Binance (spot)
# ---------------------------------------------------------------------------

class BinanceBroker(Broker):
    """
    Binance au comptant, via `python-binance`.

    Au comptant il n'y a pas de vente a decouvert : une position « vente »
    n'existe pas, on ne peut que detenir ou ne pas detenir. Le
    reconciliateur produira donc uniquement des achats et des ventes de
    ce qu'on detient deja.
    """

    name = "binance"
    verified_live = False

    def __init__(self, api_key: str, api_secret: str,
                 quote_asset: str = "USDT", testnet: bool = True):
        try:
            from binance.client import Client
        except ImportError as exc:
            raise PlatformUnavailable(
                "le paquet python-binance est absent : pip install python-binance"
            ) from exc

        self.quote_asset = quote_asset
        self.testnet = testnet
        try:
            self._client = Client(api_key, api_secret, testnet=testnet)
            self._client.ping()
        except Exception as exc:                      # noqa: BLE001
            raise PlatformUnavailable(f"connexion Binance refusee : {exc}") from exc

        self._filters: Dict[str, Dict[str, float]] = {}
        self.can_trade = True
        if not testnet:
            logger.warning("BinanceBroker pointe sur le reseau REEL, pas le testnet")

    def _symbol_filters(self, symbol: str) -> Dict[str, float]:
        """Pas de quantite et minimum notionnel imposes par la paire."""
        if symbol in self._filters:
            return self._filters[symbol]
        info = self._client.get_symbol_info(symbol) or {}
        found = {"step": 0.0, "min_qty": 0.0, "min_notional": 0.0}
        for rule in info.get("filters", []):
            if rule.get("filterType") == "LOT_SIZE":
                found["step"] = float(rule.get("stepSize", 0) or 0)
                found["min_qty"] = float(rule.get("minQty", 0) or 0)
            elif rule.get("filterType") in ("MIN_NOTIONAL", "NOTIONAL"):
                found["min_notional"] = float(rule.get("minNotional", 0) or 0)
        self._filters[symbol] = found
        return found

    def read_account(self) -> AccountSnapshot:
        try:
            account = self._client.get_account()
        except Exception as exc:                      # noqa: BLE001
            raise PlatformUnavailable(f"compte Binance illisible : {exc}") from exc

        equity = 0.0
        positions: List[Position] = []
        for balance in account.get("balances", []):
            asset = balance.get("asset", "")
            amount = float(balance.get("free", 0) or 0) + float(balance.get("locked", 0) or 0)
            if amount <= 0:
                continue
            if asset == self.quote_asset:
                equity += amount
                continue
            symbol = f"{asset}{self.quote_asset}"
            price = self.price_of(symbol)
            if price <= 0:
                continue
            equity += amount * price
            positions.append(Position(symbol=symbol, side=OrderSide.BUY,
                                      quantity=amount, entry_price=price,
                                      current_price=price))

        return AccountSnapshot(equity=equity, currency=self.quote_asset,
                               positions=positions, broker=self.name)

    def price_of(self, symbol: str) -> float:
        try:
            return float(self._client.get_symbol_ticker(symbol=symbol)["price"])
        except Exception as exc:                      # noqa: BLE001
            logger.warning("prix indisponible pour %s : %s", symbol, exc)
            return 0.0

    def submit(self, intent: OrderIntent) -> ExecutionResult:
        rules = self._symbol_filters(intent.symbol)
        quantity = intent.quantity
        step = rules["step"]
        if step > 0:
            quantity = int(quantity / step) * step      # on tronque, jamais on n'arrondit au-dessus

        if rules["min_qty"] and quantity < rules["min_qty"]:
            return ExecutionResult(intent, rejected_by=RejectionReason.BELOW_MINIMUM,
                                   detail=f"{quantity} < minimum {rules['min_qty']}")

        notional = quantity * (intent.reference_price or self.price_of(intent.symbol))
        if rules["min_notional"] and notional < rules["min_notional"]:
            return ExecutionResult(intent, rejected_by=RejectionReason.BELOW_MINIMUM,
                                   detail=f"notionnel {notional:.2f} < minimum "
                                          f"{rules['min_notional']}")

        try:
            order = self._client.create_order(
                symbol=intent.symbol,
                side="BUY" if intent.side is OrderSide.BUY else "SELL",
                type="MARKET",
                quantity=self._format_quantity(quantity, step),
            )
        except Exception as exc:                      # noqa: BLE001
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=str(exc))

        filled = float(order.get("executedQty", quantity) or quantity)
        fills = order.get("fills") or []
        price = float(fills[0]["price"]) if fills else intent.reference_price

        return ExecutionResult(intent, executed=True,
                               broker_order_id=str(order.get("orderId", "")),
                               filled_quantity=filled, filled_price=price)

    @staticmethod
    def _format_quantity(quantity: float, step: float) -> str:
        """
        Binance refuse la notation scientifique et les decimales en trop.
        `1e-05` est rejete la ou `0.00001` passe.
        """
        decimals = 8
        if step > 0:
            text = f"{step:.8f}".rstrip("0")
            decimals = len(text.split(".")[1]) if "." in text else 0
        return f"{quantity:.{decimals}f}"


# ---------------------------------------------------------------------------
# Registre
# ---------------------------------------------------------------------------

PLATFORMS = {
    "paper": "darwin.broker.PaperBroker",
    "mt5": "darwin.platforms.MT5Broker",
    "binance": "darwin.platforms.BinanceBroker",
}


def from_credentials(platform: str,
                     credentials: Optional[PlatformCredentials] = None) -> Broker:
    """
    Construit un adaptateur a partir des identifiants configures.

    Les valeurs ne transitent que d'ici vers le client de la plateforme :
    elles ne sont ni journalisees, ni renvoyees, ni publiees vers le
    service Spring Boot.
    """
    if platform == "paper":
        from darwin.broker import PaperBroker
        return PaperBroker(prices={"EURUSD": 1.08, "XAUUSD": 2400.0})

    creds = credentials if credentials is not None else load(platform)

    if platform == "binance":
        creds.require("api_key", "api_secret")
        return BinanceBroker(api_key=creds.get("api_key"),
                             api_secret=creds.get("api_secret"),
                             quote_asset=creds.get("quote_asset") or "USDT",
                             testnet=creds.sandbox)

    if platform == "mt5":
        login = creds.get("login")
        return MT5Broker(login=int(login) if login and str(login) != "0" else None,
                         password=creds.get("password"),
                         server=creds.get("server"),
                         path=creds.get("path"))

    raise PlatformUnavailable(f"plateforme inconnue : {platform}")


def check(platform: str, **kwargs) -> int:
    """
    Verification en LECTURE SEULE d'une plateforme.

    N'envoie aucun ordre et n'en prepare aucun. C'est la premiere des
    quatre etapes avant d'armer quoi que ce soit.
    """
    print(f"\n=== verification « {platform} » (lecture seule) ===\n")

    if platform == "iqoption":
        print("  Les options binaires ne se reconcilient pas : un pari a")
        print("  echeance fixe ne s'allege pas. Utiliser ML/iqoption_bridge.py,")
        print("  qui est pilote par signal et non par etat cible.")
        return 1

    if platform not in PLATFORMS:
        print(f"  plateforme inconnue : {platform}")
        print(f"  connues : {', '.join(PLATFORMS)}, iqoption")
        return 1

    try:
        broker = from_credentials(platform, **kwargs)
    except CredentialsError as exc:
        print(f"  IDENTIFIANTS : {exc}")
        print(f"\n  Inspecter la configuration : python3 -m darwin.credentials")
        return 1
    except PlatformUnavailable as exc:
        print(f"  INDISPONIBLE : {exc}")
        return 1

    verified = getattr(broker, "verified_live", True)
    print(f"  connexion      : OK ({broker.name})")
    if hasattr(broker, "account_label"):
        print(f"  compte         : {broker.account_label}")
    if hasattr(broker, "is_demo"):
        print(f"  type de compte : "
              f"{'DEMONSTRATION' if broker.is_demo else 'REEL — argent engage'}")
    if getattr(broker, "testnet", None) is False:
        print(f"  reseau         : REEL — argent engage")
    print(f"  eprouve en reel: {'oui' if verified else 'NON — ne pas armer sans les 4 etapes'}")

    try:
        account = broker.read_account()
    except Exception as exc:                          # noqa: BLE001
        print(f"  compte         : ILLISIBLE — {exc}")
        return 1

    print(f"  capital        : {account.equity:,.2f} {account.currency}")
    print(f"  positions      : {len(account.positions)}")
    for position in account.positions:
        print(f"      {position.symbol:<12} {position.side.value:<5} "
              f"{position.quantity:>12.4f}  ({position.notional:,.2f})")
    print(f"  exposition     : {account.total_exposure:.1%}\n")
    return 0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Verifie une plateforme en lecture seule. N'envoie jamais d'ordre.")
    parser.add_argument("--check", default="paper",
                        help=f"plateforme a verifier : {', '.join(PLATFORMS)}, iqoption")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    return check(args.check)


if __name__ == "__main__":
    raise SystemExit(main())
