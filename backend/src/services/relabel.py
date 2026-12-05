"""Service-layer facade for the lost-label recovery workflow.

The canonical engine lives in :mod:`src.domain.relabel.session`; this module
mirrors the repository's ``services/`` layout used by the HTTP routes.
"""
from src.domain.relabel.session import (
    RelabelService,
    RelabelTray,
    TrayInput,
    default_service,
)

__all__ = ["RelabelService", "RelabelTray", "TrayInput", "default_service"]
