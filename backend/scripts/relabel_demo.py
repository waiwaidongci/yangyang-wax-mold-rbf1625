#!/usr/bin/env python3
"""End-to-end walkthrough of the whole-tray lost-label workflow.

The scenario mirrors the hand-over brief (``整盘蜡模掉签了``):

1. six wax pieces, six original numbers, one-to-one; the approved Gaussian-RBF
   model supplies pre-loss (per number) and post-loss (per piece) similarity
   vectors;
2. the min-sum squared-distance assignment is solved (Hungarian); the P4/P5
   vectors are identical, so two optimal matchings exist for that subgroup and
   only the four unanimous edges are released;
3. an outdated (revision 0) application confirmation arriving after the first
   recognition is rejected as stale;
4. a seeded crossed wrong-label chain P2->03->P3->06->P6->02 keeps its original
   receipts; correct re-application is blocked until all three wrong labels are
   peeled;
5. late original-label records lock P4=04 and P5=05; the remainder is re-matched
   at revision 2; a revision-1 confirmation is now stale;
6. the chain labels are peeled and the correct labels are subsidized; the
   locked pair P4/P5 is applied as usual ("其余照贴");
7. read-back shows every applied and peeled number per piece, and all original
   receipts survive.

Run from the backend directory (or directly):

    /opt/solo2611/python/bin/python scripts/relabel_demo.py

The script exits non-zero if any invariant fails.
"""
from __future__ import annotations

import json
import pathlib
import sys

BACKEND_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.domain.relabel import (  # noqa: E402
    ChainNotCleared,
    RelabelService,
    StaleConfirmation,
    TrayInput,
)

TRAY_ID = "hexiu-t07-relabel"

#: Post-loss similarity vectors measured on the six physical pieces.
ITEM_VECTORS = {
    "P1": [0.94, 0.11, 0.06],
    "P2": [0.09, 0.91, 0.07],
    "P3": [0.09, 0.11, 0.91],
    "P4": [0.50, 0.50, 0.10],
    "P5": [0.50, 0.50, 0.10],
    "P6": [0.21, 0.19, 0.79],
}

#: Pre-loss similarity vectors recorded against the six original numbers.
NUMBER_VECTORS = {
    "01": [0.95, 0.10, 0.05],
    "02": [0.10, 0.90, 0.08],
    "03": [0.08, 0.12, 0.92],
    "04": [0.50, 0.50, 0.10],
    "05": [0.50, 0.50, 0.10],
    "06": [0.20, 0.20, 0.80],
}

#: Interim mis-labelling with original floor receipts (kept forever).
SEED_APPLICATIONS = [
    {"item_id": "P1", "number": "01", "receipt_id": "RCPT-OLD-P1",
     "note": "initial correct label, receipt retained"},
    {"item_id": "P2", "number": "03", "receipt_id": "RCPT-OLD-P2",
     "note": "crossed chain: P2 carries P3's number"},
    {"item_id": "P3", "number": "06", "receipt_id": "RCPT-OLD-P3",
     "note": "crossed chain: P3 carries P6's number"},
    {"item_id": "P6", "number": "02", "receipt_id": "RCPT-OLD-P6",
     "note": "crossed chain: P6 carries P2's number"},
]


def line(title: str) -> None:
    print(f"\n=== {title} ===")


def show(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def run() -> RelabelService:
    svc = RelabelService()
    svc.create_tray(TrayInput(
        tray_id=TRAY_ID,
        item_vectors=ITEM_VECTORS,
        number_vectors=NUMBER_VECTORS,
        initial_applications=SEED_APPLICATIONS,
    ))
    print(f"Opened tray {TRAY_ID}: {len(ITEM_VECTORS)} pieces / "
          f"{len(NUMBER_VECTORS)} original numbers.")

    # 1. Recognition with the approved model vectors. -----------------------
    line("1) 认签： min sum squared distance + consensus across all optima")
    plan = svc.recognize(TRAY_ID)
    print(f"revision={plan['revision']}  optimal_cost={plan['optimal_cost']:.9f}")
    print("chosen optimum assignment:", plan["assignment"])
    print("unanimous (released now):", plan["consensus"])
    print("ambiguous (held):",
          [(a["item_id"], a["number"]) for a in plan["ambiguous"]])
    assert set(plan["consensus"]) == {"P1", "P2", "P3", "P6"}
    assert {a["item_id"] for a in plan["ambiguous"]} == {"P4", "P5"}
    assert len(plan["chains"]) == 1
    chain = plan["chains"][0]
    print("detected wrong-label chain:", chain["members"],
          "required peels:", chain["required_peels"])
    assert chain["members"] == ["P2", "P3", "P6"]

    # 2. Concurrent stale confirmation loses to the committed recognition. ---
    line("2) 并发： recognition committed first -> stale confirmation rejected")
    try:
        svc.confirm_application(TRAY_ID, "P4", "04", expected_revision=0,
                                actor="floor-desk")
        raise AssertionError("stale confirmation should have been rejected")
    except StaleConfirmation as exc:
        print(f"REJECTED {exc.status_code} {exc.code}: {exc.detail}")
        assert exc.extra["current_revision"] == 1
    assert svc.get_tray(TRAY_ID).attached["P4"] is None

    # 3. Batch release: chain members wait; P1 already correctly labelled. ---
    line("3) 按共识贴签： chain members blocked, the rest proceed")
    batch = svc.label_released(TRAY_ID, expected_revision=1, actor="label-desk")
    for outcome in batch["outcomes"]:
        print(" ", outcome["item_id"], outcome["number"], outcome["status"],
              outcome.get("chain_id", ""),
              "" if outcome["status"] != "blocked" else outcome["pending_peels"])
    assert batch["counts"]["blocked"] == 3
    assert next(o for o in batch["outcomes"] if o["item_id"] == "P1")["status"] == "already_labeled"

    # Direct 补贴 on a chain member is refused with the pending peel list.
    try:
        svc.subsidize(TRAY_ID, "P2", expected_revision=1)
        raise AssertionError("chain gate should block subsidize")
    except ChainNotCleared as exc:
        print(f"GATE {exc.status_code} {exc.code}: pending={exc.extra['pending_peels']}")

    # 4. Late original-label records lock the ambiguous pair. ----------------
    line("4) 晚到原签记录锁定 P4=04 / P5=05， 再配余件 (revision 2)")
    plan2 = svc.submit_records(TRAY_ID, [
        {"item_id": "P4", "number": "04", "record_id": "orig-record-04",
         "source": "surviving-original-label-sheet"},
        {"item_id": "P5", "number": "05", "record_id": "orig-record-05",
         "source": "surviving-original-label-sheet"},
    ])
    print("locked:", plan2["locked"])
    print("remainder consensus:", plan2["consensus"])
    assert plan2["revision"] == 2
    assert plan2["locked"] == {"P4": "04", "P5": "05"}

    # The revision-1 confirmation is now stale as well.
    try:
        svc.confirm_application(TRAY_ID, "P4", "04", expected_revision=1)
        raise AssertionError("revision-1 confirmation should be stale at rev 2")
    except StaleConfirmation as exc:
        print(f"REJECTED old-revision confirmation: {exc.code}")

    # 5. Peel every wrong label of the chain. -------------------------------
    line("5) 这串错签全揭下 (peel P2/03, P3/06, P6/02)")
    for item, number in [("P2", "03"), ("P3", "06"), ("P6", "02")]:
        event = svc.peel_label(TRAY_ID, item, number, actor="inspector-10:30")
        print(f"  peeled seq={event['seq']} {item} <- {number}")
    assert all(c["cleared"] for c in svc.snapshot(TRAY_ID)["chains"])

    # 6. 补贴 the chain members and apply the locked pair ("其余照贴"). ------
    line("6) 补贴正确号； locked pieces apply normally")
    for item in ("P2", "P3", "P6", "P4", "P5"):
        event = svc.subsidize(TRAY_ID, item, expected_revision=2,
                              actor="label-desk")
        print(f"  applied {item} -> {event['number']} receipt={event['receipt_id']} "
              f"action={event['action']}")

    # 7. Read-back ----------------------------------------------------------
    line("7) 回读： each piece's applied and peeled numbers")
    readback = svc.readback(TRAY_ID)
    for item, history in readback["items"].items():
        print(f"  {item}: applied={history['applied_numbers']} "
              f"peeled={history['peeled_numbers']} current={history['current_label']}")

    expected = {
        "P1": (["01"], []),
        "P2": (["03", "02"], ["03"]),
        "P3": (["06", "03"], ["06"]),
        "P4": (["04"], []),
        "P5": (["05"], []),
        "P6": (["02", "06"], ["02"]),
    }
    for item, (applied, peeled) in expected.items():
        history = readback["items"][item]
        assert history["applied_numbers"] == applied, (item, history["applied_numbers"])
        assert history["peeled_numbers"] == peeled, (item, history["peeled_numbers"])

    ledger_receipts = {
        e.get("receipt_id") for e in svc.readback(TRAY_ID, include_ledger=True)["ledger"]
        if e["type"] == "applied"
    }
    assert {"RCPT-OLD-P1", "RCPT-OLD-P2", "RCPT-OLD-P3", "RCPT-OLD-P6"} <= ledger_receipts
    assert svc.get_tray(TRAY_ID).attached == {
        "P1": "01", "P2": "02", "P3": "03", "P4": "04", "P5": "05", "P6": "06",
    }

    line("ALL INVARIANTS HELD")
    print("Final mapping:", svc.get_tray(TRAY_ID).attached)
    print("Old wrong-label receipts retained and full read-back available via "
          "GET /api/relabel/trays/%s/readback" % TRAY_ID)
    return svc


if __name__ == "__main__":
    run()
