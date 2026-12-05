"""Standalone ASGI application for the lost-label recovery workflow.

The full :mod:`src.app` wires PostgreSQL/Redis/JWT into the existing inspection
pipeline.  The relabel desk is a self-contained workflow engine, so this app
mounts only the relabel router and its error handlers; it can be launched with::

    uvicorn src.domain.relabel.app:app --host 127.0.0.1 --port 19322

from the ``backend/`` directory (no database, Redis or JWT secret required).
"""
from fastapi import FastAPI

from src.middleware import request_context
from src.routes.relabel import register_handlers, router

APP_TITLE = "整盘蜡模掉签找回与重贴工作台"
APP_VERSION = "1.0.0"


def create_app() -> FastAPI:
    app = FastAPI(
        title=APP_TITLE,
        version=APP_VERSION,
        description=(
            "Same approved RBF similarity model; squared-distance one-to-one "
            "recovery with all-optimum consensus; late records lock pairs; "
            "revision-fenced confirmations; crossed-chain peel gate; read-back."
        ),
    )
    register_handlers(app)
    app.middleware("http")(request_context)
    app.include_router(router, prefix="/api")

    @app.get("/healthz", tags=["Operations"])
    def health() -> dict:
        return {"status": "healthy", "service": "wax-relabel", "project": "yangyang-wax-mold-rbf"}

    return app


app = create_app()
