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
import math
from typing import Dict, List, Optional, Sequence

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
        # Compte netting : une vente sans position ouvre une position
        # vendeuse, et une vente plus grosse que l'achat la retourne.
        self.can_short = True
        self.trade_block_reason = ""

        # darwin pense en UNE position nette par symbole. Sur un compte
        # « hedging », un ordre de vente pour alleger un achat n'allege
        # rien : MT5 ouvre une seconde position, vendeuse, a cote. Les
        # expositions se melangent et chaque cycle empile de nouveaux
        # ordres. On refuse donc d'envoyer quoi que ce soit, en le disant.
        # (MT5 : margin_mode 0 = netting, 1 = exchange, 2 = hedging.)
        if getattr(account, "margin_mode", 0) == 2:
            self.can_trade = False
            self.trade_block_reason = (
                "compte en mode HEDGING : darwin exige un compte NETTING "
                "(une position par symbole). Ouvrir un compte en decochant "
                "« Utiliser la couverture (hedge) »")
            logger.warning("MT5 : %s", self.trade_block_reason)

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

        # Seules les positions de darwin (son numero magique) sont vues.
        # Sans ce filtre, le reconciliateur soldait comme « absentes du
        # plan » les positions des autres EA et celles ouvertes a la main.
        positions: List[Position] = []
        for row in (self._mt5.positions_get() or []):
            if int(getattr(row, "magic", 0)) != self.magic:
                continue
            rate = self._quote_to_account(row.symbol)
            if rate <= 0:
                # Une position qu'on ne sait pas valoriser fausserait toute
                # l'exposition : mieux vaut ne rien lire que lire faux.
                raise PlatformUnavailable(
                    f"position {row.symbol} impossible a valoriser en "
                    f"{info.currency} : aucun taux de conversion fiable")
            positions.append(Position(
                symbol=row.symbol,
                # MT5 : 0 = achat, 1 = vente.
                side=OrderSide.BUY if row.type == 0 else OrderSide.SELL,
                # MT5 compte en LOTS, darwin en unites : 0.18 lot EURUSD
                # = 18 000 EUR. Lu tel quel, 0.18 « unite » faisait croire
                # a une position nulle, et darwin rachetait a chaque cycle.
                quantity=float(row.volume) * self._contract_size(row.symbol),
                # En devise du compte : l'exposition se compare au capital.
                # Le taux du moment sert aussi pour l'entree -- l'entree ne
                # sert qu'a valoriser une position sans prix courant.
                entry_price=float(row.price_open) * rate,
                current_price=float(row.price_current) * rate,
            ))

        return AccountSnapshot(equity=float(info.equity),
                               currency=str(info.currency),
                               positions=positions, broker=self.name)

    def _contract_size(self, symbol: str) -> float:
        """Unites par lot (100 000 sur EURUSD, 100 onces sur XAUUSD)."""
        info = self._mt5.symbol_info(symbol)
        size = float(getattr(info, "trade_contract_size", 0) or 0) if info else 0.0
        if size <= 0:
            raise PlatformUnavailable(
                f"taille de contrat inconnue pour {symbol} : impossible de "
                f"convertir lots et unites sans risquer un ordre aberrant")
        return size

    #: Ecart toleree entre les deux mesures du taux de conversion.
    CONVERSION_TOLERANCE = 0.05

    def _mid(self, symbol: str) -> float:
        """Milieu bid/ask dans la devise de cotation. 0.0 si indisponible."""
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            # Le symbole peut exister sans etre visible dans l'Observateur
            # de marche ; sans cela, aucun prix ne remonte.
            if not self._mt5.symbol_select(symbol, True):
                return 0.0
            tick = self._mt5.symbol_info_tick(symbol)
        if tick is None or tick.bid <= 0 or tick.ask <= 0:
            return 0.0
        return float((tick.bid + tick.ask) / 2.0)

    def _quote_to_account(self, symbol: str) -> float:
        """
        Valeur, en devise du compte, d'une unite de la devise de cotation.

        darwin mesure une position en quantite x prix et la compare au
        capital. Sur GBPJPY (cote en yens) pour un compte en dollars, le
        prix brut surestimerait l'exposition d'un facteur ~160 : on le
        convertit.

        Deux mesures independantes doivent concorder :
          - la paire de conversion (USDJPY -> 1/160.6 ; GBPUSD -> 1.30)
          - la valeur du tick que MT5 calcule lui-meme
        Sans paire, ou si elles divergent de plus de 5 %, rend 0.0 : le
        symbole n'est pas trade plutot que mal dimensionne.
        """
        info = self._mt5.symbol_info(symbol)
        account = self._mt5.account_info()
        if info is None or account is None:
            return 0.0
        quote = str(getattr(info, "currency_profit", ""))
        home = str(account.currency)
        if not quote:
            return 0.0
        if quote == home:
            return 1.0

        # Meme suffixe que le symbole trade (GBPJPY.m -> USDJPY.m).
        base = str(getattr(info, "currency_base", ""))
        suffix = symbol[len(base + quote):] if symbol.startswith(base + quote) else ""

        by_pair = 0.0
        for pair, invert in ((quote + home + suffix, False),
                             (home + quote + suffix, True)):
            mid = self._mid(pair)
            if mid > 0:
                by_pair = 1.0 / mid if invert else mid
                break

        tick_value = float(getattr(info, "trade_tick_value", 0) or 0)
        tick_size = float(getattr(info, "trade_tick_size", 0) or 0)
        contract = float(getattr(info, "trade_contract_size", 0) or 0)
        by_tick = (tick_value / (tick_size * contract)
                   if tick_value > 0 and tick_size > 0 and contract > 0 else 0.0)

        if by_pair <= 0:
            logger.warning("%s : aucune paire pour convertir %s en %s",
                           symbol, quote, home)
            return 0.0
        if by_tick > 0 and abs(by_pair / by_tick - 1) > self.CONVERSION_TOLERANCE:
            logger.warning("%s : taux %s->%s incoherent (paire %.6g, tick %.6g)",
                           symbol, quote, home, by_pair, by_tick)
            return 0.0
        return by_pair

    def market_price(self, symbol: str) -> float:
        """Prix dans la devise de cotation, a l'echelle des barres et des stops."""
        mid = self._mid(symbol)
        if mid <= 0:
            logger.warning("symbole %s introuvable chez le courtier", symbol)
        return mid

    def price_of(self, symbol: str) -> float:
        """Prix d'une unite, en devise du compte : sert a dimensionner."""
        rate = self._quote_to_account(symbol)
        if rate <= 0:
            logger.warning("%s : impossible a convertir dans la devise du "
                           "compte, ignore par darwin", symbol)
            return 0.0
        return self.market_price(symbol) * rate

    def server_clock(self, symbol: str) -> Optional[float]:
        """
        L'heure du SERVEUR, sur la meme horloge que les barres (MT5 les
        horodate a l'heure du serveur, souvent UTC+2). Comparer une barre a
        l'heure UTC sous-estimerait son age de deux heures.
        """
        tick = self._mt5.symbol_info_tick(symbol)
        return float(tick.time) if tick is not None and tick.time else None

    def set_protection(self, symbol: str, stop_loss: float,
                       take_profit: float) -> str:
        """
        Pose stop et objectif sur la position darwin du symbole.

        Ils vivent chez le courtier : si le programme s'arrete, si le PC
        s'eteint, la position reste protegee. C'est la difference entre
        une strategie qui sort sur stop et un compte qui encaisse tout.
        """
        mt5 = self._mt5
        row = next((r for r in (mt5.positions_get(symbol=symbol) or [])
                    if int(getattr(r, "magic", 0)) == self.magic), None)
        if row is None:
            return "aucune position"
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if info is None or tick is None:
            return f"erreur : symbole illisible ({mt5.last_error()})"

        digits = int(getattr(info, "digits", 5))
        sl, tp = round(float(stop_loss), digits), round(float(take_profit), digits)
        buy = row.type == 0
        # Le prix de sortie d'un achat est le bid ; d'une vente, l'ask.
        exit_price = float(tick.bid if buy else tick.ask)
        if (buy and (exit_price <= sl or exit_price >= tp)) or \
           (not buy and (exit_price >= sl or exit_price <= tp)):
            return "franchi"

        point = float(getattr(info, "point", 10 ** -digits)) or 10 ** -digits
        if abs(float(row.sl) - sl) < point / 2 and abs(float(row.tp) - tp) < point / 2:
            return "inchange"

        result = mt5.order_send({
            "action": mt5.TRADE_ACTION_SLTP, "symbol": symbol,
            "position": int(row.ticket), "sl": sl, "tp": tp, "magic": self.magic,
        })
        if result is None:
            return f"erreur : order_send muet ({mt5.last_error()})"
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return f"erreur : retcode {result.retcode} ({result.comment})"
        return "ok"

    def _normalise_volume(self, symbol: str, lots: float) -> float:
        """
        Ajuste un volume EN LOTS au pas du courtier.

        Arrondi vers le BAS, et 0 sous le lot minimum : darwin n'engage
        jamais plus que ce que le plan demande. L'ancien arrondi remontait
        au lot minimum, donc gonflait les petits ordres.
        """
        info = self._mt5.symbol_info(symbol)
        if info is None:
            return 0.0
        step = float(info.volume_step) or 0.01
        adjusted = math.floor(lots / step + 1e-9) * step
        if adjusted < float(info.volume_min):
            return 0.0
        adjusted = min(float(info.volume_max), adjusted)
        return round(adjusted, 8)

    def _filling_mode(self, symbol: str) -> Optional[int]:
        """
        Mode de remplissage accepte par le symbole.

        Chaque courtier n'en accepte qu'une partie ; un mode refuse fait
        rejeter l'ordre (« Unsupported filling mode »). symbol_info
        expose un masque : 1 = FOK, 2 = IOC.
        """
        if self.filling_mode is not None:
            return self.filling_mode
        info = self._mt5.symbol_info(symbol)
        allowed = int(getattr(info, "filling_mode", 0) or 0) if info else 0
        if allowed & 1:
            return self._mt5.ORDER_FILLING_FOK
        if allowed & 2:
            return self._mt5.ORDER_FILLING_IOC
        return self._mt5.ORDER_FILLING_RETURN

    def submit(self, intent: OrderIntent) -> ExecutionResult:
        mt5 = self._mt5
        if self._quote_to_account(intent.symbol) <= 0:
            return ExecutionResult(intent, rejected_by=RejectionReason.UNMANAGED_SYMBOL,
                                   detail=f"{intent.symbol} : aucun taux fiable vers "
                                          f"la devise du compte")
        try:
            contract = self._contract_size(intent.symbol)
        except PlatformUnavailable as exc:
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=str(exc))

        # darwin raisonne en unites (18 000 EUR), MT5 en lots (0.18).
        # Envoyees telles quelles, les unites devenaient des lots :
        # 18 000 lots au lieu de 0.18, plafonnes au maximum du courtier.
        volume = self._normalise_volume(intent.symbol, intent.quantity / contract)
        if volume <= 0:
            return ExecutionResult(intent, rejected_by=RejectionReason.BELOW_MINIMUM,
                                   detail=f"{intent.quantity / contract:.4f} lot(s) : "
                                          f"sous le lot minimum du courtier")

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
            "type_filling": self._filling_mode(intent.symbol),
        }

        result = mt5.order_send(request)
        if result is None:
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=f"order_send muet : {mt5.last_error()}")

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return ExecutionResult(intent, rejected_by=RejectionReason.BROKER_ERROR,
                                   detail=f"retcode {result.retcode} : {result.comment}")

        return ExecutionResult(intent, executed=True,
                               broker_order_id=str(result.order),
                               # rendu en unites, comme tout le reste de darwin
                               filled_quantity=float(result.volume) * contract,
                               filled_price=float(result.price))


# ---------------------------------------------------------------------------
# Binance (spot)
# ---------------------------------------------------------------------------

def _use_system_certificates() -> None:
    """
    Fait verifier les certificats TLS par le magasin du systeme.

    Pourquoi : `requests` (sous python-binance) n'utilise que sa propre
    liste d'autorites (certifi). Un antivirus qui inspecte le HTTPS --
    Avast, Kaspersky, ESET... -- re-signe chaque connexion avec sa propre
    racine, installee dans le magasin Windows mais absente de certifi :
    toute connexion echoue alors en CERTIFICATE_VERIFY_FAILED.

    La verification reste ENTIERE : on change la liste de confiance, pas
    l'exigence. Desactiver la verification (verify=False) ouvrirait la
    porte a n'importe quel intermediaire entre toi et ta plateforme.
    Sans le paquet `truststore`, rien ne change.
    """
    try:
        import truststore
    except ImportError:
        return
    truststore.inject_into_ssl()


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
                 quote_asset: str = "USDT", testnet: bool = True,
                 managed_symbols: Optional[Sequence[str]] = None):
        try:
            from binance.client import Client
        except ImportError as exc:
            raise PlatformUnavailable(
                "le paquet python-binance est absent : pip install python-binance"
            ) from exc

        _use_system_certificates()

        self.quote_asset = quote_asset
        self.testnet = testnet
        # Au comptant, un solde ne dit pas qui l'a achete. darwin ne voit
        # donc QUE les paires qu'on lui confie ; tout le reste du compte
        # lui est invisible et ne peut etre ni vendu ni compte dans son
        # capital. Sans liste, il ne gere rien et refuse tout ordre.
        self.managed_symbols = frozenset(
            s.strip().upper() for s in (managed_symbols or ()) if s.strip())
        if not self.managed_symbols:
            logger.warning("aucune paire confiee a darwin (DARWIN_BINANCE_SYMBOLS) : "
                           "lecture seule, tout ordre sera refuse")
        try:
            self._client = Client(api_key, api_secret, testnet=testnet)
            self._client.ping()
            self.clock_offset_ms = self._sync_clock()
        except Exception as exc:                      # noqa: BLE001
            raise PlatformUnavailable(f"connexion Binance refusee : {exc}") from exc

        self._filters: Dict[str, Dict[str, float]] = {}
        self.can_trade = True
        if not testnet:
            logger.warning("BinanceBroker pointe sur le reseau REEL, pas le testnet")

    #: Marge volontaire de retard sur l'horloge du serveur. Binance refuse
    #: une requete signee qui arrive plus d'1 s EN AVANCE, mais en tolere
    #: une en retard jusqu'a recvWindow (10 s). Mieux vaut donc se caler
    #: un peu derriere que pile dessus.
    CLOCK_SAFETY_MS = 500

    def _sync_clock(self) -> int:
        """
        Cale les horodatages signes sur l'horloge du serveur.

        Une horloge locale qui derive (service de temps Windows arrete,
        VM, veille prolongee) fait refuser chaque requete signee en
        -1021. On mesure l'ecart une fois, au milieu de l'aller-retour.
        """
        import time as _time
        before = _time.time() * 1000
        server = float(self._client.get_server_time()["serverTime"])
        after = _time.time() * 1000
        offset = int(server - (before + after) / 2) - self.CLOCK_SAFETY_MS
        self._client.timestamp_offset = offset
        if abs(offset + self.CLOCK_SAFETY_MS) > 1000:
            logger.warning("horloge locale decalee de %+d ms par rapport a Binance ; "
                           "compense, mais synchroniser l'heure de la machine",
                           -(offset + self.CLOCK_SAFETY_MS))
        return offset

    def _symbol_filters(self, symbol: str) -> Dict[str, float]:
        """Pas de quantite et minimum notionnel imposes par la paire."""
        if symbol in self._filters:
            return self._filters[symbol]
        info = self._client.get_symbol_info(symbol) or {}
        found = {"step": 0.0, "min_qty": 0.0, "min_notional": 0.0, "tick": 0.0,
                 "order_types": tuple(info.get("orderTypes", ()))}
        for rule in info.get("filters", []):
            if rule.get("filterType") == "PRICE_FILTER":
                found["tick"] = float(rule.get("tickSize", 0) or 0)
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

        # Un seul appel pour tous les prix : un compte (le testnet surtout)
        # detient souvent des centaines d'actifs, et un appel par actif
        # prenait plusieurs minutes.
        prices = self._all_prices()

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
            if symbol not in self.managed_symbols:
                continue                      # pas a darwin : ni vu, ni vendu
            price = prices.get(symbol, 0.0)
            if price <= 0:
                logger.warning("prix indisponible pour %s", symbol)
                continue
            equity += amount * price
            positions.append(Position(symbol=symbol, side=OrderSide.BUY,
                                      quantity=amount, entry_price=price,
                                      current_price=price))

        return AccountSnapshot(equity=equity, currency=self.quote_asset,
                               positions=positions, broker=self.name)

    def _all_prices(self) -> Dict[str, float]:
        try:
            return {row["symbol"]: float(row["price"])
                    for row in self._client.get_all_tickers()}
        except Exception as exc:                      # noqa: BLE001
            logger.warning("prix Binance indisponibles : %s", exc)
            return {}

    def price_of(self, symbol: str) -> float:
        try:
            return float(self._client.get_symbol_ticker(symbol=symbol)["price"])
        except Exception as exc:                      # noqa: BLE001
            logger.warning("prix indisponible pour %s : %s", symbol, exc)
            return 0.0

    def submit(self, intent: OrderIntent) -> ExecutionResult:
        if intent.symbol.upper() not in self.managed_symbols:
            # Un ordre sur une paire non confiee serait invisible au cycle
            # suivant (read_account l'ignore) : darwin la racheterait sans
            # fin. On refuse a la source.
            return ExecutionResult(intent, rejected_by=RejectionReason.UNMANAGED_SYMBOL,
                                   detail=f"{intent.symbol} n'est pas dans les paires "
                                          f"confiees (DARWIN_BINANCE_SYMBOLS)")
        # Un OCO de protection bloque le solde : sans l'annuler, une vente
        # echouerait faute de solde libre. La protection est reposee apres.
        self._cancel_darwin_orders(intent.symbol)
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

    # -- protection : un OCO de vente chez Binance -------------------------

    ORDER_PREFIX = "darwin-"

    def _darwin_orders(self, symbol: str) -> List[dict]:
        return [o for o in (self._client.get_open_orders(symbol=symbol) or [])
                if str(o.get("clientOrderId", "")).startswith(self.ORDER_PREFIX)]

    def _cancel_darwin_orders(self, symbol: str) -> None:
        """Annule les ordres de darwin sur la paire (jamais ceux d'un humain)."""
        try:
            for order in self._darwin_orders(symbol):
                try:
                    self._client.cancel_order(symbol=symbol, orderId=order["orderId"])
                except Exception as exc:              # noqa: BLE001
                    # Annuler une jambe d'OCO annule l'autre : la seconde
                    # annulation echoue normalement.
                    logger.debug("annulation %s : %s", order.get("orderId"), exc)
        except Exception as exc:                      # noqa: BLE001
            logger.warning("ordres ouverts illisibles sur %s : %s", symbol, exc)

    @staticmethod
    def _round_price(price: float, tick: float) -> float:
        if tick <= 0:
            return round(price, 8)
        return round(round(price / tick) * tick, 8)

    def set_protection(self, symbol: str, stop_loss: float,
                       take_profit: float) -> str:
        """
        Pose un OCO de VENTE : objectif (LIMIT_MAKER) au-dessus, stop
        au-dessous. Le premier touche annule l'autre, chez Binance --
        la position reste protegee si ce programme s'arrete.
        Au comptant, darwin ne tient que des achats : pas d'autre cas.
        """
        import time as _time
        if symbol.upper() not in self.managed_symbols:
            return "paire non confiee"
        base = symbol[: -len(self.quote_asset)]
        held = 0.0
        for balance in self._client.get_account().get("balances", []):
            if balance.get("asset") == base:
                held = float(balance.get("free", 0) or 0) + float(balance.get("locked", 0) or 0)
        rules = self._symbol_filters(symbol)
        step, tick = rules["step"], rules["tick"]
        quantity = int(held / step) * step if step > 0 else held
        price = self.price_of(symbol)
        if quantity <= 0 or (rules["min_qty"] and quantity < rules["min_qty"]):
            return "aucune position"
        if price <= 0:
            return "erreur : prix indisponible"
        if price <= stop_loss or price >= take_profit:
            return "franchi"
        if rules["min_notional"] and quantity * stop_loss < rules["min_notional"]:
            return "erreur : position trop petite pour un OCO (minimum notionnel)"

        sl = self._round_price(stop_loss, tick)
        tp = self._round_price(take_profit, tick)
        existing = self._darwin_orders(symbol)
        if existing:
            stops = {round(float(o.get("stopPrice", 0) or 0), 8) for o in existing}
            limits = {round(float(o.get("price", 0) or 0), 8) for o in existing}
            qty_ok = all(abs(float(o.get("origQty", 0)) - quantity) <= max(step, 1e-12)
                         for o in existing)
            if sl in stops and tp in limits and qty_ok:
                return "inchange"
        self._cancel_darwin_orders(symbol)

        stamp = int(_time.time() * 1000)
        params = dict(symbol=symbol, side="SELL",
                      quantity=self._format_quantity(quantity, step),
                      listClientOrderId=f"{self.ORDER_PREFIX}oco-{stamp}",
                      aboveType="LIMIT_MAKER", abovePrice=f"{tp:.8f}",
                      aboveClientOrderId=f"{self.ORDER_PREFIX}tp-{stamp}",
                      belowClientOrderId=f"{self.ORDER_PREFIX}sl-{stamp}")
        if "STOP_LOSS" in rules["order_types"]:
            params.update(belowType="STOP_LOSS", belowStopPrice=f"{sl:.8f}")
        else:
            # Stop-limite : vend jusqu'a 0,5 % sous le stop. Au-dela, en
            # cas de chute brutale, l'ordre peut ne pas etre servi.
            limit = self._round_price(sl * 0.995, tick)
            params.update(belowType="STOP_LOSS_LIMIT", belowStopPrice=f"{sl:.8f}",
                          belowPrice=f"{limit:.8f}", belowTimeInForce="GTC")
        try:
            self._client.create_oco_order(**params)
        except Exception as exc:                      # noqa: BLE001
            return f"erreur : {exc}"
        return "ok"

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
                             testnet=creds.sandbox,
                             managed_symbols=(creds.get("symbols") or "").split(","))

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
    if hasattr(broker, "managed_symbols"):
        managed = ", ".join(sorted(broker.managed_symbols)) or "AUCUNE — lecture seule"
        print(f"  paires gerees  : {managed}")
    if hasattr(broker, "magic"):
        print(f"  positions vues : uniquement celles de darwin (magic {broker.magic})")
    if getattr(broker, "trade_block_reason", ""):
        print(f"  ENVOI BLOQUE   : {broker.trade_block_reason}")
    if hasattr(broker, "clock_offset_ms"):
        print(f"  horloge        : corrigee de {broker.clock_offset_ms:+d} ms")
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
