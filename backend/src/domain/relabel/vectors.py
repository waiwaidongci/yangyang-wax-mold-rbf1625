"""The single approved condition-similarity model used on both sides.

The relabel workflow must compare pre-loss (original-number records) and
post-loss (physical piece) vectors produced by *the same approved model*.  The
approved model is the explicit Gaussian RBF mapping already used by the
inspection pipeline (:mod:`src.domain.signatures`):

* four infrared readings -> three fixture contrasts
  ``(lip - base, pocket - base, surface_mean - reference)``;
* contrasts are divided by the jig tolerance scale ``(3, 3, 2)``;
* each reference condition centre yields
  ``v_k = exp(-d_k^2 / (2 sigma^2))``.

The canonical centres are the documented nominal reference conditions
``balanced / pocket_warm / lip_bias``; a fitted run's
``diagnostics.fitted_centers`` with its ``sigma`` may be supplied instead --
but one :class:`ApprovedModel` instance must build every vector of a tray.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from src.domain.signatures import FIELDS, NOMINAL, TOLERANCE, contrasts

#: Contract ``Parameters.sigma`` default and the accepted tuning range.
DEFAULT_SIGMA = 1.35
SIGMA_MIN = 0.55
SIGMA_MAX = 2.5

MODEL_ID = "hexiu-wax-rbf-approved-v1"
FEATURE_ORDER: tuple[str, ...] = tuple(NOMINAL)


@dataclass(frozen=True)
class ApprovedModel:
    """Immutable RBF similarity model.

    ``centers`` are the reference-condition centres in contrast space, ordered
    like :data:`FEATURE_ORDER` (three vectors of length three).
    """

    sigma: float = DEFAULT_SIGMA
    centers: tuple[tuple[float, float, float], ...] = tuple(NOMINAL.values())
    tolerance: tuple[float, float, float] = tuple(TOLERANCE)
    feature_order: tuple[str, ...] = FEATURE_ORDER
    model_id: str = MODEL_ID

    def __post_init__(self) -> None:
        if not (SIGMA_MIN <= float(self.sigma) <= SIGMA_MAX):
            raise ValueError(f"sigma must be within [{SIGMA_MIN}, {SIGMA_MAX}]")
        if len(self.centers) != len(self.feature_order):
            raise ValueError("centers and feature_order must have the same length")
        for center in self.centers:
            if len(center) != 3:
                raise ValueError("Each centre must have three contrast components.")
        if len(self.tolerance) != 3 or any(t <= 0 for t in self.tolerance):
            raise ValueError("Tolerance scale must have three positive values.")

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": "gaussian_rbf_similarity_vector",
            "sigma": float(self.sigma),
            "centers": [list(map(float, c)) for c in self.centers],
            "tolerance": list(map(float, self.tolerance)),
            "feature_order": list(self.feature_order),
            "contrast_fields": list(FIELDS),
        }

    def contrast_vector(self, reading: Mapping[str, float]) -> tuple[float, float, float]:
        """Convert one four-point reading row to the three contrasts."""
        return tuple(float(v) for v in contrasts(reading))  # type: ignore[return-value]

    def similarity_vector_from_contrasts(
        self, contrast: Sequence[float]
    ) -> list[float]:
        """Map one contrast triple to the RBF similarity vector."""
        import numpy as np

        x = np.asarray(contrast, dtype=float)
        centers = np.asarray(self.centers, dtype=float)
        tolerance = np.asarray(self.tolerance, dtype=float)
        distance_squared = np.sum(((x[None, :] - centers) / tolerance) ** 2, axis=1)
        response = np.exp(-distance_squared / (2.0 * float(self.sigma) ** 2))
        return [float(v) for v in response]

    def similarity_vector(self, reading: Mapping[str, float]) -> list[float]:
        """Map one four-point infrared reading row to its similarity vector."""
        return self.similarity_vector_from_contrasts(self.contrast_vector(reading))

    def vectors_for_rows(
        self, rows: Sequence[Mapping[str, float]], id_key: str = "id"
    ) -> dict[str, list[float]]:
        """Build ``{row_id: vector}`` for a batch of reading rows."""
        return {str(row[id_key]): self.similarity_vector(row) for row in rows}


def approved_model(
    sigma: float = DEFAULT_SIGMA,
    centers: Sequence[Sequence[float]] | None = None,
    *,
    model_id: str = MODEL_ID,
) -> ApprovedModel:
    """Return the canonical approved model, optionally with fitted centres."""
    if centers is None:
        return ApprovedModel(sigma=float(sigma), model_id=model_id)
    packed = tuple(tuple(float(v) for v in center) for center in centers)  # type: ignore[arg-type]
    return ApprovedModel(sigma=float(sigma), centers=packed, model_id=model_id)


def model_from_run_report(report: Mapping[str, Any]) -> ApprovedModel:
    """Recreate the approved model from a succeeded run's diagnostics.

    The run report stores ``diagnostics.fitted_centers`` (feature order
    ``balanced/pocket_warm/lip_bias``) and ``diagnostics.sigma``.
    """
    diagnostics = report.get("diagnostics", report)
    centers = diagnostics.get("fitted_centers")
    sigma = float(diagnostics.get("sigma", DEFAULT_SIGMA))
    if not centers:
        return approved_model(sigma=sigma)
    return approved_model(sigma=sigma, centers=centers, model_id=f"{MODEL_ID}-fitted")
