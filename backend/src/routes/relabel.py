"""HTTP adapter for the whole-tray lost-label recovery workflow.

All routes are mounted under ``/api/relabel`` and use the process-local
:data:`src.domain.relabel.session.default_service`, so the workflow is fully
testable without PostgreSQL/Redis.  The router is intentionally independent of
the JWT/PG stack: the relabel desk is a self-contained shift workflow.
"""
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from src.domain.relabel import approved_model
from src.domain.relabel.session import RelabelError, default_service
from src.schemas.relabel import (
    ConfirmationIn,
    LabelingIn,
    PeelIn,
    RecordsIn,
    SubsidizeIn,
    TrayCreate,
    VectorModelIn,
)

router = APIRouter(prefix="/relabel", tags=["Lost-label recovery"])


def register_handlers(app) -> None:
    """Map :class:`RelabelError` to the project's ``{code, detail, request_id}`` shape."""

    @app.exception_handler(RelabelError)
    async def _handle_relabel_error(request: Request, exc: RelabelError) -> JSONResponse:
        payload = {
            "code": exc.code,
            "detail": exc.detail,
            "request_id": getattr(request.state, "request_id", None),
        }
        if exc.extra:
            payload["details"] = exc.extra
        return JSONResponse(status_code=exc.status_code, content=payload)


@router.post("/similarity-vectors", summary="Build approved-model similarity vectors from readings")
def build_similarity_vectors(data: VectorModelIn) -> dict:
    model = approved_model(sigma=data.sigma, centers=data.centers)
    rows = [row.model_dump() for row in data.rows]
    return {"model": model.info(), "vectors": model.vectors_for_rows(rows)}


@router.post("/trays", status_code=201, summary="Open a relabel tray with pre/post vectors")
def create_tray(data: TrayCreate) -> dict:
    return default_service.create_tray(data.to_input())


@router.get("/trays", summary="List relabel trays")
def list_trays() -> list[dict]:
    return default_service.list_trays()


@router.get("/trays/{tray_id}", summary="Read the full tray state and current plan")
def get_tray(tray_id: str) -> dict:
    return default_service.snapshot(tray_id)


@router.post("/trays/{tray_id}/recognize", summary="认签： solve and commit the optimal recovery")
def recognize_tray(tray_id: str) -> dict:
    return default_service.recognize(tray_id)


@router.post("/trays/{tray_id}/records", summary="晚到原签记录： lock pairs and re-match the remainder")
def submit_records(tray_id: str, data: RecordsIn) -> dict:
    return default_service.submit_records(
        tray_id, [r.model_dump(exclude_none=True) for r in data.records], actor=data.actor
    )


@router.post(
    "/trays/{tray_id}/apply-confirmations",
    status_code=201,
    summary="贴签确认： record a physical application receipt (revision-fenced)",
)
def confirm_application(tray_id: str, data: ConfirmationIn) -> dict:
    return default_service.confirm_application(
        tray_id,
        data.item_id,
        data.number,
        expected_revision=data.expected_revision,
        expected_recognition_id=data.expected_recognition_id,
        receipt_id=data.receipt_id,
        actor=data.actor,
        note=data.note,
    )


@router.post(
    "/trays/{tray_id}/import-applications",
    status_code=201,
    summary="Import an existing original receipt (e.g. a wrongly applied label)",
)
def import_application(tray_id: str, data: ConfirmationIn) -> dict:
    return default_service.import_application(
        tray_id,
        data.item_id,
        data.number,
        receipt_id=data.receipt_id,
        actor=data.actor,
        note=data.note,
    )


@router.post("/trays/{tray_id}/peels", status_code=201, summary="揭下 a label and record the peel")
def peel_label(tray_id: str, data: PeelIn) -> dict:
    return default_service.peel_label(
        tray_id, data.item_id, data.number, actor=data.actor, note=data.note
    )


@router.post(
    "/trays/{tray_id}/subsidize",
    status_code=201,
    summary="补贴： apply the released correct number for one piece (chain-gated)",
)
def subsidize(tray_id: str, data: SubsidizeIn) -> dict:
    return default_service.subsidize(
        tray_id,
        data.item_id,
        expected_revision=data.expected_revision,
        expected_recognition_id=data.expected_recognition_id,
        receipt_id=data.receipt_id,
        actor=data.actor,
        note=data.note,
    )


@router.post("/trays/{tray_id}/labeling", summary="Apply every released label; chain members wait")
def label_released(tray_id: str, data: LabelingIn) -> dict:
    return default_service.label_released(
        tray_id,
        expected_revision=data.expected_revision,
        expected_recognition_id=data.expected_recognition_id,
        actor=data.actor,
    )


@router.get("/trays/{tray_id}/readback", summary="回读： every applied and peeled number per piece")
def readback(
    tray_id: str,
    include_ledger: Annotated[bool, Query(alias="include_ledger")] = False,
) -> dict:
    return default_service.readback(tray_id, include_ledger=include_ledger)


@router.get(
    "/trays/{tray_id}/items/{item_id}/history",
    summary="回读 one piece: numbers it has had applied and peeled",
)
def item_history(tray_id: str, item_id: str) -> dict:
    return default_service.item_history(tray_id, item_id)
