"""
broker.py - La ou l'argent reel bouge
======================================

Tout le reste de darwin simule. Ici, non. Ce module est donc ecrit
autour de ce qui peut mal tourner, pas de ce qui doit marcher.

QUATRE REGLES, dans l'ordre d'importance.

1. RIEN NE PART SANS ARMEMENT EXPLICITE. `dry_run=True` par defaut.
   Un bug qui n'envoie pas d'ordre est un bug ; un bug qui en envoie est
   une perte.

2. LE PLAN EST UNE CIBLE, PAS UN FLUX D'ORDRES. Le cerveau dit « 20 % du
   capital sur EURUSD ». Il ne dit pas « achete 2 lots ». On lit la
   position reelle, on calcule l'ecart, on n'envoie que la difference.
   Rejouer deux fois le meme plan ne doit rien faire la seconde fois.

3. LES GARDE-FOUS SONT INDEPENDANTS DU PLAN. Taille maximale par ordre,
   nombre maximal d'ordres par cycle, exposition totale, fraicheur du
   plan. Ils ne lisent pas le plan : ils le bornent. Un cerveau qui
   deraille reste enferme.

4. L'INTENTION EST JOURNALISEE AVANT L'EXECUTION. On doit pouvoir
   repondre a « qu'as-tu essaye de faire a 14h32 », y compris quand le
   courtier n'a jamais repondu.

Ce module ne choisit jamais de trader. Il execute un plan deja decide,
ou refuse de l'executer en disant pourquoi.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

from darwin.contracts import Allocation

logger = logging.getLogger(__name__)


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "OrderSide":
        return OrderSide.SELL if self is OrderSide.BUY else OrderSide.BUY


class RejectionReason(str, Enum):
    """Pourquoi un ordre n'est pas parti. Chaque cas est journalise."""
    DRY_RUN = "dry_run"
    STALE_PLAN = "plan_perime"
    ORDER_TOO_LARGE = "ordre_trop_gros"
    TOO_MANY_ORDERS = "trop_d_ordres"
    EXPOSURE_CAP = "exposition_maximale"
    BELOW_MINIMUM = "sous_le_minimum"
    KILL_SWITCH = "arret_d_urgence"
    BROKER_ERROR = "erreur_courtier"
    NO_PRICE = "prix_indisponible"
    PILOT_REJECTED = "rejete_par_le_pilote"
    UNMANAGED_SYMBOL = "symbole_non_gere"


@dataclass
class Position:
    """Une position ouverte chez le courtier."""
    symbol: str
    side: OrderSide
    quantity: float
    entry_price: float = 0.0
    current_price: float = 0.0

    @property
    def notional(self) -> float:
        """Valeur de marche, toujours positive."""
        price = self.current_price or self.entry_price
        return abs(self.quantity) * price

    @property
    def signed_quantity(self) -> float:
        return self.quantity if self.side is OrderSide.BUY else -self.quantity


@dataclass
class AccountSnapshot:
    """L'etat du compte a un instant. Lu, jamais devine."""
    equity: float
    currency: str = "USD"
    positions: List[Position] = field(default_factory=list)
    read_at: float = field(default_factory=time.time)
    broker: str = ""

    def position_in(self, symbol: str) -> Optional[Position]:
        return next((p for p in self.positions if p.symbol == symbol), None)

    def exposure_in(self, symbol: str) -> float:
        """Part du capital engagee sur ce symbole, 0..n."""
        if self.equity <= 0:
            return 0.0
        position = self.position_in(symbol)
        return position.notional / self.equity if position else 0.0

    def signed_exposure_in(self, symbol: str) -> float:
        """Comme exposure_in, mais negative pour une position vendeuse."""
        position = self.position_in(symbol)
        if position is None:
            return 0.0
        sign = 1.0 if position.side is OrderSide.BUY else -1.0
        return sign * self.exposure_in(symbol)

    @property
    def total_exposure(self) -> float:
        if self.equity <= 0:
            return 0.0
        return sum(p.notional for p in self.positions) / self.equity


@dataclass
class OrderIntent:
    """
    Ce qu'on veut faire, avant de savoir si on a le droit.

    Separe de l'execution a dessein : une intention se journalise, se
    refuse et s'audite. Un appel direct au courtier ne laisse rien.
    """
    symbol: str
    side: OrderSide
    quantity: float
    reason: str = ""
    target_fraction: float = 0.0
    current_fraction: float = 0.0
    reference_price: float = 0.0

    @property
    def notional(self) -> float:
        return abs(self.quantity) * self.reference_price

    def describe(self) -> str:
        return (f"{self.side.value.upper()} {abs(self.quantity):.4f} {self.symbol} "
                f"({self.current_fraction:.1%} -> {self.target_fraction:.1%})")


@dataclass
class ExecutionResult:
    """Ce qui est reellement arrive a une intention."""
    intent: OrderIntent
    executed: bool = False
    rejected_by: Optional[RejectionReason] = None
    detail: str = ""
    broker_order_id: str = ""
    filled_quantity: float = 0.0
    filled_price: float = 0.0

    def describe(self) -> str:
        if self.executed:
            return (f"EXECUTE  {self.intent.describe()} "
                    f"@ {self.filled_price} [{self.broker_order_id}]")
        return (f"REFUSE   {self.intent.describe()} "
                f"— {self.rejected_by.value if self.rejected_by else '?'}"
                f"{': ' + self.detail if self.detail else ''}")


@dataclass
class ExecutionGuards:
    """
    Les bornes que rien ne franchit, pas meme un plan parfaitement valide.

    Elles ne lisent pas le plan et ne cherchent pas a le comprendre :
    elles l'enferment. C'est ce qui fait qu'un cerveau qui deraille coute
    une occasion manquee et non un compte.
    """

    #: Rien ne part tant que ce drapeau n'est pas explicitement baisse.
    dry_run: bool = True

    #: Arret d'urgence : refuse tout, meme arme.
    kill_switch: bool = False

    #: Part maximale du capital qu'un seul ordre peut engager.
    max_order_fraction: float = 0.10

    #: Nombre maximal d'ordres par cycle. Une boucle emballee se voit ici.
    max_orders_per_cycle: int = 10

    #: Exposition totale au-dela de laquelle on n'ouvre plus rien.
    #: Les fermetures restent toujours permises.
    max_total_exposure: float = 0.80

    #: Un plan plus vieux que cela ne s'execute pas. Le marche a bouge,
    #: la decision ne vaut plus.
    max_plan_age_seconds: float = 300.0

    #: En dessous, l'ordre coute plus cher en frais qu'il ne rapporte.
    min_order_fraction: float = 0.005


# ---------------------------------------------------------------------------
# Le contrat courtier
# ---------------------------------------------------------------------------

class Broker(ABC):
    """
    Le minimum qu'une plateforme doit savoir faire.

    Volontairement etroit. Chaque methode supplementaire est une surface
    que trois adaptateurs devront implementer et qu'il faudra tester
    contre trois API differentes.
    """

    name: str = "abstrait"

    #: Vrai si cet adaptateur peut reellement envoyer des ordres.
    #: Faux pour les adaptateurs non eprouves contre la vraie plateforme.
    can_trade: bool = False

    #: Vrai si le compte peut tenir une position vendeuse. Faux au
    #: comptant (Binance spot) : une cible vendeuse y devient « a plat ».
    can_short: bool = False

    def set_protection(self, symbol: str, stop_loss: float,
                       take_profit: float) -> str:
        """
        Pose stop et objectif sur la position du symbole, chez le courtier.

        Rend « ok », « inchange », « franchi » (le prix a deja depasse le
        stop ou l'objectif : la position doit etre soldee), ou un message
        d'erreur. Par defaut : non supporte.
        """
        return f"non supporte par {self.name}"

    @abstractmethod
    def read_account(self) -> AccountSnapshot:
        """Lit l'etat du compte. Doit lever si la lecture echoue."""

    @abstractmethod
    def price_of(self, symbol: str) -> float:
        """Dernier prix d'une unite, EN DEVISE DU COMPTE. 0.0 si indisponible."""

    def market_price(self, symbol: str) -> float:
        """
        Dernier prix dans la devise de cotation : l'echelle des barres et
        des stops. Identique a price_of quand la paire est cotee dans la
        devise du compte ; MT5 le distingue pour les croisees (GBPJPY).
        """
        return self.price_of(symbol)

    @abstractmethod
    def submit(self, intent: OrderIntent) -> ExecutionResult:
        """Envoie l'ordre. N'est appele qu'apres tous les garde-fous."""


class PaperBroker(Broker):
    """
    Courtier simule : accepte tout, ne risque rien.

    C'est le courtier par defaut, et celui contre lequel la logique de
    reconciliation est testee. Un adaptateur reel qui se comporte
    differemment de celui-ci a un bug.
    """

    name = "papier"
    can_trade = True
    can_short = True

    def __init__(self, equity: float = 100_000.0,
                 prices: Optional[Dict[str, float]] = None):
        self.equity = equity
        self.prices = dict(prices or {})
        self.positions: Dict[str, Position] = {}
        self._order_count = 0

    def read_account(self) -> AccountSnapshot:
        for symbol, position in self.positions.items():
            position.current_price = self.prices.get(symbol, position.entry_price)
        return AccountSnapshot(equity=self.equity, positions=list(self.positions.values()),
                               broker=self.name)

    def price_of(self, symbol: str) -> float:
        return float(self.prices.get(symbol, 0.0))

    def submit(self, intent: OrderIntent) -> ExecutionResult:
        price = self.price_of(intent.symbol)
        if price <= 0:
            return ExecutionResult(intent, rejected_by=RejectionReason.NO_PRICE,
                                   detail=f"aucun prix pour {intent.symbol}")

        self._order_count += 1
        signed = intent.quantity if intent.side is OrderSide.BUY else -intent.quantity
        existing = self.positions.get(intent.symbol)
        net = (existing.signed_quantity if existing else 0.0) + signed

        if abs(net) < 1e-9:
            self.positions.pop(intent.symbol, None)
        else:
            self.positions[intent.symbol] = Position(
                symbol=intent.symbol,
                side=OrderSide.BUY if net > 0 else OrderSide.SELL,
                quantity=abs(net), entry_price=price, current_price=price)

        return ExecutionResult(intent, executed=True,
                               broker_order_id=f"papier-{self._order_count}",
                               filled_quantity=intent.quantity, filled_price=price)


# ---------------------------------------------------------------------------
# De la cible aux ordres
# ---------------------------------------------------------------------------

class Reconciler:
    """
    Transforme un plan de capital en la plus petite liste d'ordres qui
    amene le compte a la cible.

    Pourquoi « la plus petite » : rejouer un plan inchange doit produire
    zero ordre. Un systeme qui re-emet ses positions a chaque cycle paie
    le spread en boucle et finit par perdre sur des trades gagnants.
    """

    def __init__(self, guards: Optional[ExecutionGuards] = None):
        self.guards = guards or ExecutionGuards()

    @staticmethod
    def targets_from(allocation: Allocation) -> Dict[str, float]:
        """
        Agrege le plan par symbole.

        Plusieurs strategies peuvent viser le meme instrument ; le
        courtier, lui, ne connait qu'une position par symbole. Les
        additionner ici evite d'envoyer deux ordres qui se marchent
        dessus.
        """
        targets: Dict[str, float] = {}
        for slice_ in allocation.slices:
            targets[slice_.symbol] = targets.get(slice_.symbol, 0.0) + slice_.fraction
        return targets

    def plan_orders(self, allocation: Allocation,
                    account: AccountSnapshot,
                    broker: Broker,
                    targets: Optional[Dict[str, float]] = None) -> List[OrderIntent]:
        """
        Les ordres qui manquent pour atteindre la cible.

        `targets` : parts SIGNEES par symbole (+ achat, - vente, 0 a plat),
        telles que les fixe la strategie en direct. Sans elles, le plan
        est lu comme une exposition acheteuse (l'ancien comportement).
        """
        if targets is None:
            targets = self.targets_from(allocation)
        intents: List[OrderIntent] = []

        # Fermer ce qui n'est plus dans le plan : une strategie retiree
        # ne doit pas laisser sa position derriere elle.
        for position in account.positions:
            if position.symbol not in targets:
                intents.append(OrderIntent(
                    symbol=position.symbol,
                    side=position.side.opposite,
                    quantity=position.quantity,
                    reason="symbole absent du plan : on solde",
                    target_fraction=0.0,
                    current_fraction=account.exposure_in(position.symbol),
                    reference_price=position.current_price or position.entry_price,
                ))

        for symbol, target in sorted(targets.items()):
            price = broker.price_of(symbol)
            if price <= 0:
                logger.warning("aucun prix pour %s : ordre non planifie", symbol)
                continue

            # Tout se raisonne en exposition SIGNEE : +2 % acheteur,
            # -2 % vendeur. Le sens de l'ordre est alors celui de l'ecart,
            # quelle que soit la position : reduire une vente est un achat,
            # et passer de +1 % a -1 % est une vente de 2 %. L'ancien calcul
            # en valeur absolue renforcait une position vendeuse quand il
            # fallait la reduire.
            position = account.position_in(symbol)
            current = account.signed_exposure_in(symbol)
            delta = target - current

            if target == 0 and position is not None:
                # Solder exactement, meme sous le seuil minimal : une
                # strategie sortie ne doit pas laisser de reliquat.
                quantity = position.quantity
            elif abs(delta) < self.guards.min_order_fraction:
                continue                      # deja a la cible, a l'epaisseur du trait pres
            else:
                quantity = abs(delta) * account.equity / price

            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            if target == 0:
                reason = "cloture : la strategie est a plat"
            elif current == 0:
                reason = "ouverture"
            elif target * current < 0:
                reason = "retournement"
            elif abs(target) > abs(current):
                reason = "renforcement"
            else:
                reason = "allegement"

            intents.append(OrderIntent(
                symbol=symbol, side=side, quantity=quantity, reason=reason,
                target_fraction=target, current_fraction=current,
                reference_price=price,
            ))

        return intents


# ---------------------------------------------------------------------------
# L'execution, sous surveillance
# ---------------------------------------------------------------------------

class ExecutionEngine:
    """
    Applique un plan, sous garde-fous, en journalisant chaque intention.

    N'echoue jamais en silence : chaque intention ressort avec un
    verdict, execute ou refuse, et la raison du refus.
    """

    def __init__(self, broker: Broker,
                 guards: Optional[ExecutionGuards] = None,
                 journal=None, pilot=None):
        self.broker = broker
        self.guards = guards or ExecutionGuards()
        self.journal = journal
        # Le pilote est le dernier regard avant execution. Optionnel :
        # son absence ne doit pas bloquer un systeme dont les garde-fous
        # arithmetiques tiennent deja.
        self.pilot = pilot
        self.reconciler = Reconciler(self.guards)
        self.last_review = None

    def _reject(self, intent: OrderIntent, reason: RejectionReason,
                detail: str = "") -> ExecutionResult:
        return ExecutionResult(intent, rejected_by=reason, detail=detail)

    def apply(self, allocation: Allocation,
              targets: Optional[Dict[str, float]] = None) -> List[ExecutionResult]:
        """
        Amene le compte a la cible decrite par le plan.

        L'ordre des verifications compte : on refuse le plan entier avant
        de regarder le moindre ordre, et on lit le compte avant de
        calculer quoi que ce soit.
        """
        age = time.time() - allocation.decided_at
        if age > self.guards.max_plan_age_seconds:
            logger.error("plan vieux de %.0fs, non applique", age)
            self._record("Plan non applique : decide il y a "
                         f"{age:.0f}s, au-dela de la limite de "
                         f"{self.guards.max_plan_age_seconds:.0f}s.")
            return []

        problems = allocation.check()
        if problems:
            logger.error("plan incoherent, non applique : %s", problems)
            self._record(f"Plan incoherent, non applique : {'; '.join(problems)}.")
            return []

        try:
            account = self.broker.read_account()
        except Exception as exc:                      # noqa: BLE001
            logger.error("lecture du compte impossible : %s", exc)
            self._record(f"Compte illisible chez {self.broker.name} : {exc}. "
                         f"Aucun ordre envoye.")
            return []

        intents = self.reconciler.plan_orders(allocation, account, self.broker, targets)
        if not intents:
            self._record("Le compte est deja a la cible : aucun ordre necessaire.")
            return []

        results: List[ExecutionResult] = []

        # Revision par le pilote : il peut reduire ou rejeter, jamais
        # agrandir ni ajouter. La contrainte est appliquee en Python
        # dans apply_review, pas demandee dans l'invite.
        if self.pilot is not None:
            from darwin.pilot import apply_review
            story = self.journal.story(limit=15) if self.journal else ""
            review = self.pilot.review(intents, account, allocation,
                                       allocation.regime, story)
            self.last_review = review
            self._record(review.summary_fr(len(intents)),
                         review=review.to_dict())

            kept, dropped = apply_review(intents, review)
            for intent, why in dropped:
                results.append(self._reject(
                    intent, RejectionReason.PILOT_REJECTED, why))
            intents = kept
            if not intents:
                self._record("Le pilote a ecarte tous les ordres du lot.")
                return results

        sent = 0
        exposure = account.total_exposure

        for intent in intents:
            # Une REDUCTION pure (meme sens, moins grand, ou a plat) : un
            # retournement de +1 % a -1 % n'en est pas une, il ouvre.
            target, current = intent.target_fraction, intent.current_fraction
            closing = abs(target) <= abs(current) and target * current >= 0

            if self.guards.kill_switch:
                results.append(self._reject(intent, RejectionReason.KILL_SWITCH))
                continue

            if sent >= self.guards.max_orders_per_cycle:
                results.append(self._reject(
                    intent, RejectionReason.TOO_MANY_ORDERS,
                    f"{self.guards.max_orders_per_cycle} ordres deja envoyes"))
                continue

            order_fraction = (intent.notional / account.equity
                              if account.equity > 0 else 0.0)

            # Le plafond par ordre borne ce qu'on ENGAGE. Une pure reduction
            # n'engage rien : la bloquer laisserait un compte coince dans une
            # position trop grosse, le garde-fou devenant le piege.
            if not closing and order_fraction > self.guards.max_order_fraction:
                results.append(self._reject(
                    intent, RejectionReason.ORDER_TOO_LARGE,
                    f"{order_fraction:.1%} du capital, plafond "
                    f"{self.guards.max_order_fraction:.1%}"))
                continue

            # Le plafond porte sur l'exposition QUE L'ORDRE CREERAIT, pas
            # sur celle d'avant. Tester l'exposition courante laissait un
            # compte a 8 % sous un plafond de 10 % absorber un ordre de
            # 30 % : le plafond ne bloquait que le suivant, une fois le
            # mal fait.
            #
            # Il ne s'applique jamais aux fermetures : sinon un compte
            # deja trop expose ne pourrait plus se degager, et le
            # garde-fou deviendrait un piege.
            projected = exposure + order_fraction
            if not closing and projected > self.guards.max_total_exposure:
                results.append(self._reject(
                    intent, RejectionReason.EXPOSURE_CAP,
                    f"porterait l'exposition a {projected:.1%}, plafond "
                    f"{self.guards.max_total_exposure:.1%}"))
                continue

            self._record(f"Intention : {intent.describe()} — {intent.reason}.",
                         intent=intent.__dict__)

            if self.guards.dry_run:
                results.append(self._reject(
                    intent, RejectionReason.DRY_RUN,
                    "simulation : armer avec dry_run=False"))
                continue

            if not self.broker.can_trade:
                results.append(self._reject(
                    intent, RejectionReason.BROKER_ERROR,
                    f"l'adaptateur {self.broker.name} ne peut pas envoyer d'ordres"))
                continue

            try:
                result = self.broker.submit(intent)
            except Exception as exc:                  # noqa: BLE001
                result = self._reject(intent, RejectionReason.BROKER_ERROR, str(exc))

            if result.executed:
                sent += 1
                exposure += order_fraction if not closing else -order_fraction
            results.append(result)

        self._record(self._summary(results))
        return results

    def protect(self, protection: Dict[str, tuple]) -> Dict[str, str]:
        """
        Pose chez le courtier les stops et objectifs de la strategie.

        Separe d'apply : un compte deja a la cible n'emet aucun ordre, mais
        son stop suiveur, lui, a pu monter -- il faut le deplacer quand
        meme. Si le prix a deja franchi stop ou objectif, la strategie est
        sortie : on solde, par un ordre qui passe par les garde-fous.
        """
        outcome: Dict[str, str] = {}
        for symbol, (stop_loss, take_profit) in protection.items():
            if self.guards.dry_run:
                outcome[symbol] = "a blanc"
                continue
            if self.guards.kill_switch or not self.broker.can_trade:
                outcome[symbol] = "bloque"
                continue
            try:
                status = self.broker.set_protection(symbol, stop_loss, take_profit)
            except Exception as exc:                  # noqa: BLE001
                status = f"erreur : {exc}"
            outcome[symbol] = status
            self._record(f"Protection {symbol} : stop {stop_loss:.5f}, objectif "
                         f"{take_profit:.5f} -> {status}.",
                         symbol=symbol, stop_loss=stop_loss,
                         take_profit=take_profit, status=status)

            if status == "franchi":
                try:
                    account = self.broker.read_account()
                    position = account.position_in(symbol)
                    if position is not None:
                        intent = OrderIntent(
                            symbol=symbol, side=position.side.opposite,
                            quantity=position.quantity,
                            reason="stop ou objectif deja franchi : sortie",
                            target_fraction=0.0,
                            current_fraction=account.signed_exposure_in(symbol),
                            reference_price=self.broker.price_of(symbol))
                        result = self.broker.submit(intent)
                        outcome[symbol] = ("franchi, solde" if result.executed
                                           else f"franchi, solde refuse : {result.detail}")
                        self._record(f"Sortie {symbol} : {result.describe()}.")
                except Exception as exc:              # noqa: BLE001
                    outcome[symbol] = f"franchi, solde impossible : {exc}"
        return outcome

    def _summary(self, results: Sequence[ExecutionResult]) -> str:
        executed = sum(1 for r in results if r.executed)
        refused = len(results) - executed
        if self.guards.dry_run:
            return (f"Simulation : {len(results)} ordre(s) auraient ete envoyes. "
                    f"Aucun n'est parti (dry_run actif).")
        return f"{executed} ordre(s) envoye(s), {refused} refuse(s)."

    def _record(self, summary: str, **payload) -> None:
        if self.journal is None:
            logger.info(summary)
            return
        from darwin.contracts import EventType
        self.journal.record(EventType.ALLOCATED, summary, **payload)
