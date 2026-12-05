"""Tests for the whole-tray lost-label recovery workflow.

Run with the task virtualenv from the backend directory::

    /opt/solo2611/python/bin/pytest -q

The file also makes ``src`` importable when pytest is launched from elsewhere.
"""
import itertools
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

BACKEND_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.relabel import (
    ChainNotCleared,
    RelabelService,
    StaleConfirmation,
    TrayInput,
    analyze_match,
    approved_model,
    cost_matrix,
    enumerate_optimal_permutations,
    hungarian,
    recover,
    squared_distance,
)
from src.routes import relabel as relabel_routes


# ---------------------------------------------------------------------------
# Scenario fixtures
# ---------------------------------------------------------------------------

ITEM_VECTORS = {
    "P1": [0.94, 0.11, 0.06],
    "P2": [0.09, 0.91, 0.07],
    "P3": [0.09, 0.11, 0.91],
    "P4": [0.50, 0.50, 0.10],  # identical to N4/N5 -> exact optimal tie
    "P5": [0.50, 0.50, 0.10],
    "P6": [0.21, 0.19, 0.79],
}
NUMBER_VECTORS = {
    "01": [0.95, 0.10, 0.05],
    "02": [0.10, 0.90, 0.08],
    "03": [0.08, 0.12, 0.92],
    "04": [0.50, 0.50, 0.10],
    "05": [0.50, 0.50, 0.10],
    "06": [0.20, 0.20, 0.80],
}
CHAIN_SEED = [
    {"item_id": "P1", "number": "01", "receipt_id": "RCPT-OLD-P1"},
    {"item_id": "P2", "number": "03", "receipt_id": "RCPT-OLD-P2"},
    {"item_id": "P3", "number": "06", "receipt_id": "RCPT-OLD-P3"},
    {"item_id": "P6", "number": "02", "receipt_id": "RCPT-OLD-P6"},
]


def make_service() -> RelabelService:
    return RelabelService()


def make_tray(service: RelabelService, tray_id: str = "T07", seed_chain: bool = True,
              **extra) -> dict:
    kwargs: dict = {
        "tray_id": tray_id,
        "item_vectors": dict(ITEM_VECTORS),
        "number_vectors": dict(NUMBER_VECTORS),
        "initial_applications": list(CHAIN_SEED) if seed_chain else [],
    }
    kwargs.update(extra)
    return service.create_tray(TrayInput(**kwargs))


# ---------------------------------------------------------------------------
# Matching math
# ---------------------------------------------------------------------------

def test_squared_distance_and_matrix_shape():
    assert squared_distance([1.0, 2.0], [1.0, 3.0]) == 1.0
    c = cost_matrix({"a": [0.0, 0.0], "b": [1.0, 1.0]},
                    {"x": [0.0, 0.0], "y": [1.0, 1.0]})
    assert c == [[0.0, 2.0], [2.0, 0.0]]
    with pytest.raises(ValueError):
        squared_distance([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        cost_matrix({"a": [0.0]}, {"x": [0.0], "y": [0.0]})


@pytest.mark.parametrize("n", range(1, 8))
def test_hungarian_matches_brute_force(n):
    import random
    rng = random.Random(1000 + n)
    for _ in range(60):
        cost = [[rng.random() * 10 for _ in range(n)] for _ in range(n)]
        perm, total = hungarian(cost)
        brute = min(
            sum(cost[i][q[i]] for i in range(n))
            for q in itertools.permutations(range(n))
        )
        assert abs(total - brute) < 1e-9
        assert sorted(perm) == list(range(n))


def test_consensus_intersection_matches_brute_force_on_ties():
    import random
    rng = random.Random(42)
    for n in range(1, 7):
        for _ in range(40):
            cost = [[rng.randrange(0, 4) for _ in range(n)] for _ in range(n)]
            # Force symmetric ambiguity sometimes by duplicating a row/column.
            if n >= 2 and rng.random() < 0.5:
                cost[1] = list(cost[0])
            analysis = analyze_match(cost)
            optimal = enumerate_optimal_permutations(cost)
            shared = None
            for perm, _total in optimal:
                edges = {(i, perm[i]) for i in range(n)}
                shared = edges if shared is None else shared & edges
            assert set(analysis.consensus_edges) == shared


def test_design_scenario_has_one_ambiguous_pair_and_four_consensus_edges():
    matrix = cost_matrix(ITEM_VECTORS, NUMBER_VECTORS,
                         list(ITEM_VECTORS), list(NUMBER_VECTORS))
    analysis = analyze_match(matrix)
    # The global optimum recovers the true tray (P4/P5 may swap freely).
    chosen = {list(ITEM_VECTORS)[i]: list(NUMBER_VECTORS)[j]
              for i, j in enumerate(analysis.perm)}
    assert chosen["P1"] == "01"
    assert chosen["P2"] == "02"
    assert chosen["P3"] == "03"
    assert chosen["P6"] == "06"
    consensus_items = {list(ITEM_VECTORS)[i] for i, _ in analysis.consensus_edges}
    assert consensus_items == {"P1", "P2", "P3", "P6"}
    assert set(analysis.alternative_edges) == {(3, 3), (4, 4)}  # P4/P5 vs 04/05
    # Both resolutions of the tie have the same optimal cost.
    assert analysis.excluded_cost[(3, 3)] == pytest.approx(analysis.cost, abs=1e-9)
    assert analysis.excluded_cost[(4, 4)] == pytest.approx(analysis.cost, abs=1e-9)


def test_well_separated_tray_is_fully_unanimous():
    items = {"A": [1.0, 0.0, 0.0], "B": [0.0, 1.0, 0.0], "C": [0.0, 0.0, 1.0]}
    numbers = {"n1": [1.0, 0.0, 0.0], "n2": [0.0, 1.0, 0.0], "n3": [0.0, 0.0, 1.0]}
    result = recover(list(items), list(numbers), items, numbers)
    assert result.assignment == {"A": "n1", "B": "n2", "C": "n3"}
    assert result.consensus == result.assignment
    assert result.cost == 0.0


def test_single_piece_tray_is_consensus():
    result = recover(["only"], ["1"], {"only": [0.2, 0.8]}, {"1": [0.2, 0.8]})
    assert result.consensus == {"only": "1"}
    assert result.cost == 0.0


# ---------------------------------------------------------------------------
# Late records locking the remainder
# ---------------------------------------------------------------------------

def test_late_records_lock_pairs_and_re_match_remainder():
    svc = make_service()
    make_tray(svc)
    plan = svc.recognize("T07")
    assert plan["revision"] == 1
    # Late original-label records resolve the exact-tie subgroup.
    plan2 = svc.submit_records("T07", [
        {"item_id": "P4", "number": "04", "record_id": "orig-4"},
        {"item_id": "P5", "number": "05", "record_id": "orig-5"},
    ])
    assert plan2["revision"] == 2
    assert plan2["locked"] == {"P4": "04", "P5": "05"}
    assert plan2["consensus"] == {"P1": "01", "P2": "02", "P3": "03", "P6": "06"}
    released = {(r["item_id"], r["number"], r["basis"]) for r in plan2["released"]}
    assert ("P4", "04", "original_record") in released
    assert ("P5", "05", "original_record") in released
    # Re-submitting the same record is idempotent.
    again = svc.submit_records("T07", [{"item_id": "P4", "number": "04"}])
    assert again["revision"] == 3
    # Conflicting locks are rejected.
    with pytest.raises(Exception) as exc:
        svc.submit_records("T07", [{"item_id": "P4", "number": "05"}])
    assert exc.value.code == "lock_conflict"
    with pytest.raises(Exception) as exc:
        svc.submit_records("T07", [{"item_id": "P1", "number": "04"}])
    assert exc.value.code == "lock_conflict"


# ---------------------------------------------------------------------------
# Concurrency / fencing
# ---------------------------------------------------------------------------

def test_stale_confirmation_after_recognition_is_rejected_and_not_recorded():
    svc = make_service()
    make_tray(svc, seed_chain=False)
    svc.recognize("T07")  # revision 1 committed first

    before = len(svc.get_tray("T07").events)
    with pytest.raises(StaleConfirmation) as exc:
        svc.confirm_application("T07", "P4", "04", expected_revision=0)
    assert exc.value.status_code == 409
    assert exc.value.code == "stale_label_confirmation"
    assert exc.value.extra["current_revision"] == 1
    tray = svc.get_tray("T07")
    assert len(tray.events) == before  # stale confirmation writes nothing
    assert tray.attached["P4"] is None

    # A confirmation citing the current revision is accepted with a receipt.
    event = svc.confirm_application(
        "T07", "P4", "04", expected_revision=1, receipt_id="RCPT-CUR-1"
    )
    assert event["receipt_id"] == "RCPT-CUR-1"
    assert tray.attached["P4"] == "04"

    # Recognition advances the revision; the same old receipt token still
    # cannot confirm against the new revision.
    svc.recognize("T07")
    with pytest.raises(StaleConfirmation):
        svc.confirm_application("T07", "P5", "05", expected_revision=1)


def test_recognition_id_fencing():
    svc = make_service()
    make_tray(svc, seed_chain=False)
    plan = svc.recognize("T07")
    with pytest.raises(StaleConfirmation):
        svc.confirm_application("T07", "P1", "01",
                                 expected_recognition_id="deadbeefdeadbeef")
    ok = svc.confirm_application("T07", "P1", "01",
                                 expected_recognition_id=plan["recognition_id"])
    assert ok["type"] == "applied"


def test_concurrent_recognize_and_confirm_never_corrupts_ledger():
    svc = make_service()

    def one_round(round_id: int):
        tray_id = f"race-{round_id}"
        svc.create_tray(TrayInput(
            tray_id=tray_id, item_vectors=dict(ITEM_VECTORS),
            number_vectors=dict(NUMBER_VECTORS),
        ))
        barrier = threading.Barrier(2)

        def recognize():
            barrier.wait()
            return svc.recognize(tray_id)

        def confirm_old():
            barrier.wait()
            try:
                return svc.confirm_application(tray_id, "P1", "01", expected_revision=0)
            except StaleConfirmation:
                return "stale"

        with ThreadPoolExecutor(max_workers=2) as pool:
            r1 = pool.submit(recognize)
            r2 = pool.submit(confirm_old)
            r1.result()
            outcome = r2.result()
        # Either the pre-recognition confirmation won (recorded at rev 0) or
        # recognition won and the stale confirmation was refused.
        tray = svc.get_tray(tray_id)
        seqs = [e["seq"] for e in tray.events]
        assert seqs == list(range(1, len(seqs) + 1))
        assert outcome in ("stale",) or outcome["type"] == "applied"

    for round_id in range(20):
        one_round(round_id)


def test_receipt_replay_is_idempotent():
    svc = make_service()
    make_tray(svc, seed_chain=False)
    svc.recognize("T07")
    e1 = svc.confirm_application("T07", "P1", "01", expected_revision=1,
                                 receipt_id="RCPT-DUP")
    e2 = svc.confirm_application("T07", "P1", "01", expected_revision=1,
                                 receipt_id="RCPT-DUP")
    assert e1["seq"] == e2["seq"]
    applied = [e for e in svc.get_tray("T07").events if e["type"] == "applied"]
    assert len(applied) == 1
    with pytest.raises(Exception) as exc:
        svc.confirm_application("T07", "P2", "02", receipt_id="RCPT-DUP")
    assert exc.value.code == "receipt_conflict"


# ---------------------------------------------------------------------------
# Wrong-label chain gating and peeling
# ---------------------------------------------------------------------------

def test_chain_blocks_subsidize_until_all_wrong_labels_peeled():
    svc = make_service()
    make_tray(svc)
    plan = svc.recognize("T07")
    chain = plan["chains"][0]
    assert chain["members"] == ["P2", "P3", "P6"]
    assert chain["required_peels"] == {"P2": "03", "P3": "06", "P6": "02"}
    assert chain["cleared"] is False

    # Before any peel, every chain member's correct re-application is blocked.
    for item in ("P2", "P3", "P6"):
        with pytest.raises(ChainNotCleared) as exc:
            svc.subsidize("T07", item, expected_revision=1)
        assert exc.value.code == "wrong_label_chain_open"
        assert {p["item_id"] for p in exc.value.extra["pending_peels"]} == {"P2", "P3", "P6"}

    # Batch labeling reports blocked outcomes and applies the rest as usual.
    batch = svc.label_released("T07", expected_revision=1)
    by_item = {o["item_id"]: o for o in batch["outcomes"]}
    assert by_item["P1"]["status"] == "already_labeled"  # old correct receipt kept
    assert by_item["P2"]["status"] == "blocked"
    assert by_item["P3"]["status"] == "blocked"
    assert by_item["P6"]["status"] == "blocked"
    assert batch["counts"]["blocked"] == 3

    # Peel validation: wrong number rejected; correct number accepted.
    with pytest.raises(Exception) as exc:
        svc.peel_label("T07", "P2", "02")  # P2 actually carries 03
    assert exc.value.code == "peel_number_mismatch"
    svc.peel_label("T07", "P2", "03")
    # One peel is not enough: P3's subsidize still waits for the whole chain.
    with pytest.raises(ChainNotCleared):
        svc.subsidize("T07", "P3", expected_revision=1)

    svc.peel_label("T07", "P3", "06")
    svc.peel_label("T07", "P6", "02")
    statuses = svc.snapshot("T07")["chains"]
    assert all(c["cleared"] for c in statuses)

    # Now the correct labels can be 补贴.
    for item, number in [("P2", "02"), ("P3", "03"), ("P6", "06")]:
        event = svc.subsidize("T07", item, expected_revision=1)
        assert event["number"] == number and event["action"] == "subsidize"
    tray = svc.get_tray("T07")
    assert tray.attached == {"P1": "01", "P2": "02", "P3": "03",
                             "P4": None, "P5": None, "P6": "06"}
    # Peeling a piece with no attached label is a conflict (P4/P5 were held
    # back as ambiguous and never labelled in this test).
    with pytest.raises(Exception) as exc:
        svc.peel_label("T07", "P4")
    assert exc.value.code == "no_attached_label"


def test_ambiguous_pair_is_not_released_even_after_recognize():
    svc = make_service()
    make_tray(svc, seed_chain=False)
    svc.recognize("T07")
    with pytest.raises(Exception) as exc:
        svc.subsidize("T07", "P4", expected_revision=1)
    assert exc.value.code == "pair_not_released"
    batch = svc.label_released("T07", expected_revision=1)
    assert {o["item_id"] for o in batch["outcomes"]} == {"P1", "P2", "P3", "P6"}


def test_declared_chain_is_respected():
    svc = make_service()
    make_tray(
        svc, tray_id="decl", seed_chain=False,
        initial_applications=[
            {"item_id": "A", "number": "2", "receipt_id": "R-A"},
            {"item_id": "B", "number": "1", "receipt_id": "R-B"},
        ],
        chains=[["A", "B"]],
        item_vectors={"A": [1.0, 0.0], "B": [0.0, 1.0]},
        number_vectors={"1": [1.0, 0.0], "2": [0.0, 1.0]},
    )
    plan = svc.recognize("decl")
    chain = next(c for c in plan["chains"] if c["origin"] == "declared")
    assert chain["members"] == ["A", "B"]
    with pytest.raises(ChainNotCleared):
        svc.subsidize("decl", "A", expected_revision=1)
    svc.peel_label("decl", "A", "2")
    svc.peel_label("decl", "B", "1")
    svc.subsidize("decl", "A", expected_revision=1)
    svc.subsidize("decl", "B", expected_revision=1)
    assert svc.get_tray("decl").attached == {"A": "1", "B": "2"}


# ---------------------------------------------------------------------------
# Read-back and receipts
# ---------------------------------------------------------------------------

def test_readback_reports_every_applied_and_peeled_number():
    svc = make_service()
    make_tray(svc)
    svc.recognize("T07")
    svc.submit_records("T07", [{"item_id": "P4", "number": "04"},
                              {"item_id": "P5", "number": "05"}])
    for item, num in [("P2", "03"), ("P3", "06"), ("P6", "02")]:
        svc.peel_label("T07", item, num)
    for item in ("P2", "P3", "P6", "P4", "P5"):
        svc.subsidize("T07", item, expected_revision=2)

    history_p2 = svc.item_history("T07", "P2")
    assert history_p2["applied_numbers"] == ["03", "02"]
    assert history_p2["peeled_numbers"] == ["03"]
    assert "RCPT-OLD-P2" in history_p2["receipts"]  # wrong apply keeps original receipt
    assert history_p2["current_label"] == "02"

    history_p3 = svc.item_history("T07", "P3")
    assert history_p3["applied_numbers"] == ["06", "03"]
    assert history_p3["peeled_numbers"] == ["06"]

    rb = svc.readback("T07", include_ledger=True)
    assert set(rb["items"]) == set(ITEM_VECTORS)
    assert len(rb["ledger"]) == svc.get_tray("T07").seq
    # The original wrong receipts are still in the immutable ledger.
    receipts = {e.get("receipt_id") for e in rb["ledger"] if e["type"] == "applied"}
    assert {"RCPT-OLD-P1", "RCPT-OLD-P2", "RCPT-OLD-P3", "RCPT-OLD-P6"} <= receipts


# ---------------------------------------------------------------------------
# Approved model
# ---------------------------------------------------------------------------

def test_approved_model_matches_signature_transform():
    from src.domain.signatures import NOMINAL, TOLERANCE, transform
    import numpy as np

    model = approved_model()
    row = {"id": "x", "lip_c": 18.0, "base_c": 10.0, "pocket_c": 17.0, "reference_c": 12.0}
    vec = model.similarity_vector(row)
    contrasts = model.contrast_vector(row)
    expected = transform(
        np.array([contrasts]),
        np.array(tuple(NOMINAL.values())),
        model.sigma,
    )[0]
    assert vec == pytest.approx(expected.tolist(), abs=1e-12)
    info = model.info()
    assert info["feature_order"] == ["balanced", "pocket_warm", "lip_bias"]
    # Same model instance builds both sides -> identical contrasts give identical vectors.
    assert model.similarity_vector_from_contrasts((0.0, 0.0, 0.0)) == \
        model.similarity_vector_from_contrasts((0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    app = FastAPI()
    relabel_routes.register_handlers(app)
    app.include_router(relabel_routes.router, prefix="/api")
    return TestClient(app)


def test_http_end_to_end_workflow(client):
    payload = {
        "tray_id": "http-t07",
        "item_vectors": ITEM_VECTORS,
        "number_vectors": NUMBER_VECTORS,
        "initial_applications": CHAIN_SEED,
    }
    r = client.post("/api/relabel/trays", json=payload)
    assert r.status_code == 201, r.text
    assert r.json()["tray_id"] == "http-t07"

    r = client.post("/api/relabel/trays/http-t07/recognize")
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["revision"] == 1
    assert set(plan["consensus"]) == {"P1", "P2", "P3", "P6"}

    # Stale confirmation (revision 0 < current 1) -> 409 with stable code.
    r = client.post("/api/relabel/trays/http-t07/apply-confirmations",
                    json={"item_id": "P4", "number": "04", "expected_revision": 0})
    assert r.status_code == 409
    body = r.json()
    assert body["code"] == "stale_label_confirmation"
    assert body["details"]["current_revision"] == 1

    # Chain gate over HTTP.
    r = client.post("/api/relabel/trays/http-t07/subsidize",
                    json={"item_id": "P2", "expected_revision": 1})
    assert r.status_code == 409
    assert r.json()["code"] == "wrong_label_chain_open"
    assert len(r.json()["details"]["pending_peels"]) == 3

    # Peel all chain labels.
    for item, number in [("P2", "03"), ("P3", "06"), ("P6", "02")]:
        r = client.post("/api/relabel/trays/http-t07/peels",
                        json={"item_id": item, "number": number})
        assert r.status_code == 201, r.text

    # Late records resolve P4/P5, revision 2.
    r = client.post("/api/relabel/trays/http-t07/records",
                    json={"records": [{"item_id": "P4", "number": "04"},
                                      {"item_id": "P5", "number": "05"}]})
    assert r.status_code == 200, r.text
    assert r.json()["revision"] == 2

    for item in ("P2", "P3", "P6", "P4", "P5"):
        r = client.post("/api/relabel/trays/http-t07/subsidize",
                        json={"item_id": item, "expected_revision": 2})
        assert r.status_code == 201, r.text

    r = client.get("/api/relabel/trays/http-t07/readback")
    assert r.status_code == 200
    rb = r.json()
    assert rb["items"]["P2"]["applied_numbers"] == ["03", "02"]
    assert rb["items"]["P2"]["peeled_numbers"] == ["03"]

    r = client.get("/api/relabel/trays/http-t07/items/P3/history")
    assert r.status_code == 200
    assert r.json()["applied_numbers"] == ["06", "03"]

    r = client.get("/api/relabel/trays/http-t07")
    assert r.status_code == 200
    assert r.json()["plan"]["revision"] == 2

    r = client.get("/api/relabel/trays/missing")
    assert r.status_code == 404
    assert r.json()["code"] == "tray_not_found"

    # Validation errors are 422.
    r = client.post("/api/relabel/trays", json={
        "item_vectors": {"A": [1.0]}, "number_vectors": {"x": [1.0, 2.0]}})
    assert r.status_code == 422


def test_http_similarity_vectors_endpoint(client):
    r = client.post("/api/relabel/similarity-vectors", json={
        "rows": [{"id": "w1", "lip_c": 18.0, "base_c": 10.0,
                  "pocket_c": 17.0, "reference_c": 12.0}],
        "sigma": 1.35,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["vectors"]["w1"]) == 3
    assert body["model"]["model_id"] == "hexiu-wax-rbf-approved-v1"
    # Range validation inherited from the approved contract.
    r = client.post("/api/relabel/similarity-vectors", json={
        "rows": [{"id": "w1", "lip_c": 200, "base_c": 10, "pocket_c": 10, "reference_c": 10}]})
    assert r.status_code == 422


def test_standalone_relabel_app_health_and_routes():
    from src.domain.relabel.app import create_app

    app = create_app()
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["service"] == "wax-relabel"
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "/api/relabel/trays" in r.json()["paths"]


def test_src_app_wires_relabel_router():
    # Importing the real application must succeed without live PG/Redis; the
    # relabel router and its error handler are registered at import time.
    # The generic task venv pins psycopg[binary] without the pool extra; stub
    # that one import-time-only symbol when it is absent.
    import importlib.util
    import types

    if importlib.util.find_spec("psycopg_pool") is None and "psycopg_pool" not in sys.modules:
        stub = types.ModuleType("psycopg_pool")

        class ConnectionPool:  # pragma: no cover - import shim
            def __init__(self, *args, **kwargs):
                pass

        class PoolTimeout(Exception):  # pragma: no cover - import shim
            pass

        stub.ConnectionPool = ConnectionPool
        stub.PoolTimeout = PoolTimeout
        sys.modules["psycopg_pool"] = stub
    from src.app import app

    paths = {route.path for route in app.routes}
    assert "/api/relabel/trays" in paths
    assert "/api/relabel/trays/{tray_id}/recognize" in paths
    assert "/api/relabel/trays/{tray_id}/readback" in paths
