"""Whole-tray lost-label recovery and re-labeling workflow.

Public entry points::

    from src.domain.relabel import (
        ApprovedModel, approved_model, recover, analyze_match, hungarian,
        RelabelService, RelabelTray, TrayInput, default_service,
        StaleConfirmation, ChainNotCleared, PairNotReleased,
    )

The package implements the hand-over brief end to end:

1. same approved Gaussian-RBF similarity model for pre/post-loss vectors;
2. one-to-one recovery minimising the total squared distance (Hungarian);
3. release only edges agreed by every optimal matching;
4. late original-label records lock pairs and the remainder is re-matched;
5. recognition revision fencing rejects stale application confirmations;
6. original receipts are retained; crossed wrong-label chains gate
   re-application until every chain label is peeled;
7. per-piece read-back lists every applied and peeled number.
"""
from src.domain.relabel.chains import WrongChain, build_chain, chain_key, detect_cycles
from src.domain.relabel.matching import (
    MatchAnalysis,
    RecoveryResult,
    analyze_match,
    cost_matrix,
    enumerate_optimal_permutations,
    hungarian,
    recover,
    squared_distance,
)
from src.domain.relabel.session import (
    ChainNotCleared,
    InvalidTray,
    ItemNotFound,
    LockConflict,
    NumberNotFound,
    PairNotReleased,
    PeelConflict,
    ReceiptConflict,
    RecognitionRequired,
    RelabelError,
    RelabelService,
    RelabelTray,
    StaleConfirmation,
    TrayExists,
    TrayInput,
    TrayNotFound,
    default_service,
)
from src.domain.relabel.vectors import (
    DEFAULT_SIGMA,
    MODEL_ID,
    ApprovedModel,
    approved_model,
    model_from_run_report,
)

__all__ = [
    # matching
    "MatchAnalysis", "RecoveryResult", "analyze_match", "cost_matrix",
    "enumerate_optimal_permutations", "hungarian", "recover", "squared_distance",
    # model
    "ApprovedModel", "approved_model", "model_from_run_report",
    "DEFAULT_SIGMA", "MODEL_ID",
    # chains
    "WrongChain", "build_chain", "chain_key", "detect_cycles",
    # session
    "RelabelError", "RelabelService", "RelabelTray", "TrayInput",
    "default_service",
    "TrayNotFound", "TrayExists", "ItemNotFound", "NumberNotFound",
    "InvalidTray", "StaleConfirmation", "RecognitionRequired",
    "PairNotReleased", "ChainNotCleared", "PeelConflict", "LockConflict",
    "ReceiptConflict",
]
