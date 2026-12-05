"""Stateful relabeling workflow: recognition, fenced confirmations, peel
chain gating, immutable receipts and per-piece read-back.

The engine is intentionally process-local and thread-safe (a re-entrant lock
guards every transition) so it can be exercised by pytest/TestClient without
PostgreSQL or Redis.  The HTTP layer in :mod:`src.routes.relabel` is a thin
adapter over :class:`RelabelService`.

Workflow encoded here (each sentence of the hand-over brief maps to a rule):

* squared-distance one-to-one recovery with the same approved model
  (:mod:`src.domain.relabel.matching`);
* only edges unanimous across every optimal matching are released;
* late original-label records lock ``(piece, number)`` and the remainder is
  re-solved;
* recognition bumps a monotonic revision; a label-application confirmation that
  cites an older recognition is a *stale* confirmation and is rejected without
  touching the ledger (concurrent recognition wins);
* every application keeps its original receipt in an append-only ledger;
* pieces of a crossed wrong-label chain cannot be re-labelled (补贴) until all
  wrong labels of that chain have been peeled; all other released labels are
  applied normally;
* read-back reports every number ever applied and ever peeled per piece.
"""
from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from src.domain.relabel.chains import WrongChain, build_chain, chain_key, detect_cycles
from src.domain.relabel.matching import Id, recover
from src.domain.relabel.vectors import ApprovedModel


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class RelabelError(Exception):
    status_code = 400
    code = "relabel_error"

    def __init__(self, detail: str, *, code: str | None = None,
                 status_code: int | None = None, extra: dict[str, Any] | None = None):
        super().__init__(detail)
        self.detail = detail
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.extra = extra or {}


class TrayNotFound(RelabelError):
    status_code = 404
    code = "tray_not_found"


class TrayExists(RelabelError):
    status_code = 409
    code = "tray_already_exists"


class ItemNotFound(RelabelError):
    status_code = 404
    code = "item_not_found"


class NumberNotFound(RelabelError):
    status_code = 404
    code = "number_not_found"


class InvalidTray(RelabelError):
    status_code = 422
    code = "invalid_tray"


class StaleConfirmation(RelabelError):
    """A confirmation based on a recognition revision that is no longer current."""

    status_code = 409
    code = "stale_label_confirmation"


class RecognitionRequired(RelabelError):
    status_code = 409
    code = "recognition_required"


class PairNotReleased(RelabelError):
    """The pair is not unanimous across optimal matchings and is not locked."""

    status_code = 409
    code = "pair_not_released"


class ChainNotCleared(RelabelError):
    status_code = 409
    code = "wrong_label_chain_open"


class PeelConflict(RelabelError):
    status_code = 409
    code = "peel_conflict"


class LockConflict(RelabelError):
    status_code = 409
    code = "lock_conflict"


class ReceiptConflict(RelabelError):
    status_code = 409
    code = "receipt_conflict"


# ---------------------------------------------------------------------------
# Input specification
# ---------------------------------------------------------------------------

@dataclass
class TrayInput:
    item_vectors: Mapping[Id, Sequence[float]]
    number_vectors: Mapping[Id, Sequence[float]]
    tray_id: str | None = None
    locked_records: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    initial_applications: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    chains: Sequence[Sequence[Id]] = field(default_factory=tuple)
    model: ApprovedModel | None = None
    model_info: Mapping[str, Any] | None = None
    tie_tol: float | None = None
    clock: Callable[[], str] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Tray aggregate
# ---------------------------------------------------------------------------

class RelabelTray:
    """One tray of N physical pieces and N original numbers."""

    def __init__(self, data: TrayInput):
        self._lock = threading.RLock()
        self._clock = data.clock or _now_iso

        self.item_vectors: dict[Id, list[float]] = {
            k: [float(v) for v in vec] for k, vec in data.item_vectors.items()
        }
        self.number_vectors: dict[Id, list[float]] = {
            k: [float(v) for v in vec] for k, vec in data.number_vectors.items()
        }
        self.item_ids: list[Id] = list(self.item_vectors)
        self.number_ids: list[Id] = list(self.number_vectors)

        self.tray_id = data.tray_id or f"tray-{uuid4().hex[:12]}"
        self.tie_tol = data.tie_tol
        self.model_info = data.model_info or (data.model.info() if data.model else None)

        if not self.item_ids or not self.number_ids:
            raise InvalidTray("A tray needs at least one piece and one original number.")
        if len(self.item_ids) != len(self.number_ids):
            raise InvalidTray(
                f"Each number has exactly one piece: {len(self.item_ids)} pieces vs "
                f"{len(self.number_ids)} numbers."
            )
        dims = {len(v) for v in (*self.item_vectors.values(), *self.number_vectors.values())}
        if len(dims) != 1:
            raise InvalidTray("All similarity vectors must have the same dimension.")

        self.created_at = self._clock()
        self.seq = 0
        self.events: list[dict[str, Any]] = []
        self._item_event_seqs: dict[Id, list[int]] = {item: [] for item in self.item_ids}

        #: item -> number currently attached (derived from the append-only ledger)
        self.attached: dict[Id, Id | None] = {item: None for item in self.item_ids}
        #: receipt id -> ledger sequence (idempotent receipt replay)
        self.receipts: dict[str, int] = {}

        #: Late original-label records that lock item -> original number.
        self.locks: dict[Id, Id] = {}
        self.lock_records: list[dict[str, Any]] = []

        #: Recognition fencing state. revision 0 means no recognition committed.
        self.revision = 0
        self.recognition_id: str | None = None
        self.plan: dict[str, Any] | None = None

        #: Registered crossed chains keyed by stable member-set key.
        self.chains: dict[str, WrongChain] = {}

        # Initial authoritative records (arriving with the hand-over bundle).
        for record in data.locked_records:
            self._add_lock(record.get("item_id"), record.get("number"),
                           record_id=record.get("record_id"), source=record.get("source"),
                           actor=record.get("actor"), _initial=True)

        # Historical applications keep their original receipts ("留原回执").
        for application in data.initial_applications:
            self._record_apply(
                application.get("item_id"), application.get("number"),
                receipt_id=application.get("receipt_id"),
                actor=application.get("actor"), note=application.get("note"),
                action=application.get("action", "historical_receipt"),
                at=application.get("at"),
            )

        # Explicit chain declarations from the floor scenario.
        declared_members: set[Id] = set()
        for members in data.chains:
            members = list(members)
            for member in members:
                if member not in self.item_vectors:
                    raise InvalidTray(f"Chain references unknown piece {member!r}.")
                if member in declared_members:
                    raise InvalidTray(f"Piece {member!r} is declared in more than one chain.")
            declared_members.update(members)
            chain = build_chain(members, self.attached, origin="declared", revision=0)
            self.chains[chain.chain_id] = chain

    # -- construction helper -------------------------------------------------

    @classmethod
    def create(cls, data: TrayInput) -> "RelabelTray":
        return cls(data)

    # -- ledger primitives ----------------------------------------------------

    def _now(self) -> str:
        return self._clock()

    def _append(self, event_type: str, **fields: Any) -> dict[str, Any]:
        self.seq += 1
        event: dict[str, Any] = {
            "seq": self.seq,
            "type": event_type,
            "at": self._now(),
            "revision": self.revision,
        }
        for key, value in fields.items():
            if value is not None:
                event[key] = value
        self.events.append(event)
        return event

    def _require_item(self, item_id: Id) -> None:
        if item_id not in self.item_vectors:
            raise ItemNotFound(f"Unknown physical piece {item_id!r}.")

    def _require_number(self, number: Id) -> None:
        if number not in self.number_vectors:
            raise NumberNotFound(f"Unknown original number {number!r}.")

    def _check_fencing(
        self, expected_revision: int | None, expected_recognition_id: str | None
    ) -> None:
        if expected_revision is not None and int(expected_revision) != self.revision:
            raise StaleConfirmation(
                "Stale label-application confirmation: it references recognition "
                f"revision {expected_revision}, but revision {self.revision} is current.",
                extra={
                    "expected_revision": expected_revision,
                    "current_revision": self.revision,
                    "current_recognition_id": self.recognition_id,
                },
            )
        if expected_recognition_id is not None and expected_recognition_id != self.recognition_id:
            raise StaleConfirmation(
                "Stale label-application confirmation: its recognition id is no longer current.",
                extra={
                    "expected_recognition_id": expected_recognition_id,
                    "current_recognition_id": self.recognition_id,
                    "current_revision": self.revision,
                },
            )

    def _peel_pairs(self) -> list[tuple[Id, Id]]:
        return [(e["item_id"], e["number"]) for e in self.events if e["type"] == "peeled"]

    def _latest_receipt(self, item_id: Id, number: Id) -> str | None:
        for seq in reversed(self._item_event_seqs.get(item_id, [])):
            event = self.events[seq - 1]
            if event["type"] == "applied" and event.get("number") == number:
                return event.get("receipt_id")
        return None

    def _record_apply(
        self,
        item_id: Id,
        number: Id,
        *,
        receipt_id: str | None = None,
        actor: str | None = None,
        note: str | None = None,
        action: str = "floor_confirmation",
        at: str | None = None,
    ) -> dict[str, Any]:
        self._require_item(item_id)
        self._require_number(number)
        if receipt_id is None:
            receipt_id = f"RCPT-{self.tray_id}-{self.seq + 1:06d}-{secrets.token_hex(3)}"
        prior_seq = self.receipts.get(receipt_id)
        if prior_seq is not None:
            prior = self.events[prior_seq - 1]
            if prior.get("item_id") != item_id or prior.get("number") != number:
                raise ReceiptConflict(
                    f"Receipt {receipt_id!r} is already used for a different application."
                )
            return dict(prior)  # idempotent replay of the same receipt
        event = self._append(
            "applied",
            item_id=item_id,
            number=number,
            receipt_id=receipt_id,
            actor=actor,
            note=note,
            action=action,
        )
        if at is not None:
            event["at"] = at
        self.receipts[receipt_id] = event["seq"]
        self.attached[item_id] = number
        self._item_event_seqs[item_id].append(event["seq"])
        return dict(event)

    def _add_lock(
        self,
        item_id: Id,
        number: Id,
        *,
        record_id: str | None = None,
        source: str | None = None,
        actor: str | None = None,
        _initial: bool = False,
    ) -> dict[str, Any]:
        self._require_item(item_id)
        self._require_number(number)
        if item_id in self.locks:
            if self.locks[item_id] == number:
                return {"item_id": item_id, "number": number, "duplicate": True}
            raise LockConflict(
                f"Piece {item_id!r} is already locked to number {self.locks[item_id]!r}; "
                f"new record says {number!r}."
            )
        for locked_item, locked_number in self.locks.items():
            if locked_number == number:
                raise LockConflict(
                    f"Number {number!r} is already locked to piece {locked_item!r}."
                )
        self.locks[item_id] = number
        record = {"item_id": item_id, "number": number,
                  "record_id": record_id, "source": source, "actor": actor}
        self.lock_records.append(record)
        if not _initial:
            self._append("locked", **{k: v for k, v in record.items() if v is not None})
        return {"item_id": item_id, "number": number, "duplicate": False}

    # -- recognition (认签) ----------------------------------------------------

    def recognize(self, *, actor: str | None = None) -> dict[str, Any]:
        """Run the optimal one-to-one recovery and commit a new recognition."""
        with self._lock:
            result = recover(
                self.item_ids,
                self.number_ids,
                self.item_vectors,
                self.number_vectors,
                locked=self.locks,
                tol=self.tie_tol,
            )

            self.revision += 1
            self.recognition_id = uuid4().hex

            released: list[dict[str, Any]] = []
            for item in self.item_ids:
                if item in self.locks:
                    released.append({"item_id": item, "number": self.locks[item],
                                     "basis": "original_record"})
                elif item in result.consensus:
                    released.append({"item_id": item, "number": result.consensus[item],
                                     "basis": "optimal_consensus"})

            item_plans = []
            for item in self.item_ids:
                target = result.assignment[item]
                if item in self.locks:
                    status, unanimous = "locked", True
                elif item in result.consensus:
                    status, unanimous = "consensus", True
                else:
                    status, unanimous = "ambiguous", False
                item_plans.append({
                    "item_id": item,
                    "target_number": target,
                    "status": status,
                    "unanimous": unanimous,
                    "current_label": self.attached.get(item),
                })

            plan: dict[str, Any] = {
                "tray_id": self.tray_id,
                "recognition_id": self.recognition_id,
                "revision": self.revision,
                "model": self.model_info,
                "objective": "minimize_sum_of_squared_distances",
                "optimal_cost": result.cost,
                "locked_cost": result.locked_cost,
                "remainder_cost": result.analysis.cost if result.analysis.n else 0.0,
                "tie_tolerance": result.analysis.tol,
                "assignment": dict(result.assignment),
                "consensus": dict(result.consensus),
                "locked": dict(self.locks),
                "released": released,
                "ambiguous": result.ambiguous,
                "items": item_plans,
                "chains": [],
            }

            self._append(
                "recognized",
                recognition_id=self.recognition_id,
                actor=actor,
                detail={
                    "optimal_cost": result.cost,
                    "consensus_count": len(result.consensus),
                    "locked_count": len(self.locks),
                    "ambiguous": result.ambiguous,
                },
            )

            # Detect crossed chains from the current physical labels vs the
            # newly committed target; keep stable snapshots for known chains.
            for members in detect_cycles(self.item_ids, result.assignment, self.attached):
                key = chain_key(members)
                if key not in self.chains:
                    self.chains[key] = build_chain(
                        members, self.attached, origin="detected", revision=self.revision
                    )

            plan["chains"] = self._chain_statuses(result.assignment)
            self.plan = plan
            return self._public_plan(plan)

    def _chain_statuses(self, target: Mapping[Id, Id]) -> list[dict[str, Any]]:
        peeled = self._peel_pairs()
        return [
            chain.status(peeled, self.attached, target)
            for chain in self.chains.values()
        ]

    @staticmethod
    def _public_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: (dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value)
            for key, value in plan.items()
        }

    # -- late original-label records -----------------------------------------

    def submit_records(
        self, records: Sequence[Mapping[str, Any]], *, actor: str | None = None
    ) -> dict[str, Any]:
        """Lock late-arriving original records, then re-match the remainder."""
        with self._lock:
            if not records:
                raise InvalidTray("At least one original-label record is required.")
            for record in records:
                self._add_lock(
                    record.get("item_id"), record.get("number"),
                    record_id=record.get("record_id"),
                    source=record.get("source"), actor=actor,
                )
            return self.recognize(actor=actor)

    # -- label application confirmation (贴签确认, fenced) --------------------

    def confirm_application(
        self,
        item_id: Id,
        number: Id,
        *,
        expected_revision: int | None = None,
        expected_recognition_id: str | None = None,
        receipt_id: str | None = None,
        actor: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Record a physical label application with its receipt.

        The confirmation is concurrent with recognition.  If it cites a
        revision/recognition that is no longer current, it is rejected as stale
        and no ledger entry is written.
        """
        with self._lock:
            self._require_item(item_id)
            self._require_number(number)
            self._check_fencing(expected_revision, expected_recognition_id)
            return self._record_apply(
                item_id, number, receipt_id=receipt_id, actor=actor, note=note,
                action="application_confirmation",
            )

    def import_application(
        self,
        item_id: Id,
        number: Id,
        *,
        receipt_id: str | None = None,
        actor: str | None = None,
        note: str | None = None,
        at: str | None = None,
    ) -> dict[str, Any]:
        """Ingest an existing floor receipt (e.g. a wrong label from the hand-over)."""
        with self._lock:
            return self._record_apply(
                item_id, number, receipt_id=receipt_id, actor=actor, note=note,
                action="historical_receipt", at=at,
            )

    # -- peeling (揭下) -------------------------------------------------------

    def peel_label(
        self,
        item_id: Id,
        number: Id | None = None,
        *,
        actor: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Peel the label currently attached to a piece.

        When ``number`` is supplied it must match the attached label (this is
        how the workflow peels a specific wrong chain label).
        """
        with self._lock:
            self._require_item(item_id)
            current = self.attached.get(item_id)
            if current is None:
                raise PeelConflict(
                    f"Piece {item_id!r} has no label currently attached.",
                    code="no_attached_label",
                )
            if number is not None and number != current:
                raise PeelConflict(
                    f"Piece {item_id!r} currently carries {current!r}, not {number!r}.",
                    code="peel_number_mismatch",
                    extra={"attached_number": current, "requested_number": number},
                )
            event = self._append(
                "peeled", item_id=item_id, number=current, actor=actor, note=note
            )
            self.attached[item_id] = None
            self._item_event_seqs[item_id].append(event["seq"])
            return dict(event)

    # -- correct re-application (补贴) with chain gating ----------------------

    def _chain_blocker(self, item_id: Id) -> tuple[WrongChain | None, list[dict[str, Any]]]:
        peeled = self._peel_pairs()
        for chain in self.chains.values():
            if item_id in chain.members:
                pending = chain.pending_peels(peeled)
                if pending:
                    return chain, pending
        return None, []

    def subsidize(
        self,
        item_id: Id,
        *,
        expected_revision: int | None = None,
        expected_recognition_id: str | None = None,
        receipt_id: str | None = None,
        actor: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Apply the current plan's correct number to one piece ("补贴").

        Enforces, in order: fencing, a committed recognition, release by
        consensus/locked evidence, and the whole-chain peel gate.
        """
        with self._lock:
            self._require_item(item_id)
            self._check_fencing(expected_revision, expected_recognition_id)
            if self.plan is None:
                raise RecognitionRequired(
                    "No recognition has been committed; run recognize first."
                )
            target = self.plan["assignment"].get(item_id)
            released = next(
                (r for r in self.plan["released"] if r["item_id"] == item_id), None
            )
            if released is None or released["number"] != target:
                raise PairNotReleased(
                    f"Piece {item_id!r} -> number {target!r} is not unanimously "
                    "agreed by all optimal matchings; wait for late records or a "
                    "further recognition."
                )
            chain, pending = self._chain_blocker(item_id)
            if chain is not None:
                raise ChainNotCleared(
                    f"Wrong-label chain {chain.chain_id} is not fully peeled; "
                    "re-label its members only after every wrong label in the "
                    "chain is removed.",
                    extra={"chain_id": chain.chain_id, "pending_peels": pending},
                )
            return self._record_apply(
                item_id, target, receipt_id=receipt_id, actor=actor,
                note=note or "correct label re-applied (补贴)",
                action="subsidize",
            )

    def label_released(
        self,
        *,
        expected_revision: int | None = None,
        expected_recognition_id: str | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        """Apply every currently released pair; chain-blocked items wait.

        Non-chain released labels are applied immediately ("其余照贴"); members
        of an uncleared chain are reported as blocked instead of raising so the
        batch can continue.
        """
        with self._lock:
            self._check_fencing(expected_revision, expected_recognition_id)
            if self.plan is None:
                raise RecognitionRequired(
                    "No recognition has been committed; run recognize first."
                )
            outcomes: list[dict[str, Any]] = []
            applied = already = blocked = 0
            for release in self.plan["released"]:
                item, number = release["item_id"], release["number"]
                basis = release.get("basis")
                if self.attached.get(item) == number:
                    outcomes.append({
                        "item_id": item, "number": number, "basis": basis,
                        "status": "already_labeled",
                        "receipt_id": self._latest_receipt(item, number),
                    })
                    already += 1
                    continue
                try:
                    event = self.subsidize(
                        item, expected_revision=self.revision, actor=actor
                    )
                except ChainNotCleared as exc:
                    outcomes.append({
                        "item_id": item, "number": number, "basis": basis,
                        "status": "blocked", "reason": exc.code,
                        "chain_id": exc.extra.get("chain_id"),
                        "pending_peels": exc.extra.get("pending_peels", []),
                    })
                    blocked += 1
                else:
                    outcomes.append({
                        "item_id": item, "number": number, "basis": basis,
                        "status": "applied", "receipt_id": event["receipt_id"],
                        "seq": event["seq"],
                    })
                    applied += 1
            return {
                "tray_id": self.tray_id,
                "revision": self.revision,
                "recognition_id": self.recognition_id,
                "outcomes": outcomes,
                "counts": {"applied": applied, "already_labeled": already, "blocked": blocked},
            }

    # -- read-back (回读) -----------------------------------------------------

    def item_history(self, item_id: Id) -> dict[str, Any]:
        with self._lock:
            self._require_item(item_id)
            seq_list = self._item_event_seqs.get(item_id, [])
            applied: list[dict[str, Any]] = []
            peeled: list[dict[str, Any]] = []
            for seq in seq_list:
                event = self.events[seq - 1]
                if event["type"] == "applied":
                    applied.append({
                        "seq": event["seq"], "number": event.get("number"),
                        "receipt_id": event.get("receipt_id"), "at": event.get("at"),
                        "revision": event.get("revision"), "action": event.get("action"),
                        "actor": event.get("actor"), "note": event.get("note"),
                    })
                elif event["type"] == "peeled":
                    peeled.append({
                        "seq": event["seq"], "number": event.get("number"),
                        "at": event.get("at"), "revision": event.get("revision"),
                        "actor": event.get("actor"), "note": event.get("note"),
                    })
            chain_id = None
            for chain in self.chains.values():
                if item_id in chain.members:
                    chain_id = chain.chain_id
                    break
            return {
                "tray_id": self.tray_id,
                "item_id": item_id,
                "current_label": self.attached.get(item_id),
                "chain_id": chain_id,
                "applied": applied,
                "peeled": peeled,
                "applied_numbers": [e["number"] for e in applied],
                "peeled_numbers": [e["number"] for e in peeled],
                "receipts": [e.get("receipt_id") for e in applied if e.get("receipt_id")],
            }

    def readback(self, include_ledger: bool = False) -> dict[str, Any]:
        with self._lock:
            target = self.plan["assignment"] if self.plan else {}
            items = {item: self.item_history(item) for item in self.item_ids}
            return {
                "tray_id": self.tray_id,
                "revision": self.revision,
                "recognition_id": self.recognition_id,
                "items": items,
                "chains": self._chain_statuses(target),
                **({"ledger": list(self.events)} if include_ledger else {}),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            target = self.plan["assignment"] if self.plan else {}
            return {
                "tray_id": self.tray_id,
                "created_at": self.created_at,
                "revision": self.revision,
                "recognition_id": self.recognition_id,
                "item_ids": list(self.item_ids),
                "number_ids": list(self.number_ids),
                "model": self.model_info,
                "locks": dict(self.locks),
                "lock_records": list(self.lock_records),
                "attached": dict(self.attached),
                "chains": self._chain_statuses(target),
                "plan": self._public_plan(self.plan) if self.plan else None,
                "event_count": len(self.events),
            }


# ---------------------------------------------------------------------------
# Registry / service
# ---------------------------------------------------------------------------

class RelabelService:
    """Process-wide registry of trays and the application-facing operations."""

    def __init__(self) -> None:
        self._trays: dict[str, RelabelTray] = {}
        self._registry_lock = threading.RLock()

    def create_tray(self, data: TrayInput) -> dict[str, Any]:
        tray = RelabelTray.create(data)
        with self._registry_lock:
            if tray.tray_id in self._trays:
                raise TrayExists(f"Tray {tray.tray_id!r} already exists.")
            self._trays[tray.tray_id] = tray
        return tray.snapshot()

    def get_tray(self, tray_id: str) -> RelabelTray:
        with self._registry_lock:
            tray = self._trays.get(tray_id)
        if tray is None:
            raise TrayNotFound(f"Unknown relabel tray {tray_id!r}.")
        return tray

    def list_trays(self) -> list[dict[str, Any]]:
        with self._registry_lock:
            trays = list(self._trays.values())
        return [
            {"tray_id": t.tray_id, "revision": t.revision,
             "item_count": len(t.item_ids), "event_count": len(t.events),
             "created_at": t.created_at}
            for t in trays
        ]

    # Convenience delegates ---------------------------------------------------

    def recognize(self, tray_id: str, *, actor: str | None = None) -> dict[str, Any]:
        return self.get_tray(tray_id).recognize(actor=actor)

    def submit_records(self, tray_id: str, records: Sequence[Mapping[str, Any]],
                       *, actor: str | None = None) -> dict[str, Any]:
        return self.get_tray(tray_id).submit_records(records, actor=actor)

    def confirm_application(self, tray_id: str, item_id: Id, number: Id, **kwargs: Any) -> dict[str, Any]:
        return self.get_tray(tray_id).confirm_application(item_id, number, **kwargs)

    def import_application(self, tray_id: str, item_id: Id, number: Id, **kwargs: Any) -> dict[str, Any]:
        return self.get_tray(tray_id).import_application(item_id, number, **kwargs)

    def peel_label(self, tray_id: str, item_id: Id, number: Id | None = None, **kwargs: Any) -> dict[str, Any]:
        return self.get_tray(tray_id).peel_label(item_id, number, **kwargs)

    def subsidize(self, tray_id: str, item_id: Id, **kwargs: Any) -> dict[str, Any]:
        return self.get_tray(tray_id).subsidize(item_id, **kwargs)

    def label_released(self, tray_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.get_tray(tray_id).label_released(**kwargs)

    def item_history(self, tray_id: str, item_id: Id) -> dict[str, Any]:
        return self.get_tray(tray_id).item_history(item_id)

    def readback(self, tray_id: str, include_ledger: bool = False) -> dict[str, Any]:
        return self.get_tray(tray_id).readback(include_ledger=include_ledger)

    def snapshot(self, tray_id: str) -> dict[str, Any]:
        return self.get_tray(tray_id).snapshot()


#: Shared process-wide service used by the HTTP router.
default_service = RelabelService()
