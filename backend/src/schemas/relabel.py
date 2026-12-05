"""Request schemas for the lost-label recovery workflow API."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.domain.relabel.vectors import SIGMA_MAX, SIGMA_MIN

LabelId = Annotated[
    str,
    Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$"),
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class LockRecordIn(_Strict):
    item_id: LabelId
    number: LabelId
    record_id: str | None = Field(default=None, max_length=96)
    source: str | None = Field(default=None, max_length=64)
    actor: str | None = Field(default=None, max_length=64)


class ApplicationIn(_Strict):
    item_id: LabelId
    number: LabelId
    receipt_id: str | None = Field(default=None, max_length=96)
    actor: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=300)
    at: str | None = Field(default=None, max_length=40)


class TrayCreate(_Strict):
    tray_id: LabelId | None = None
    #: Post-loss similarity vectors keyed by physical piece id.
    item_vectors: dict[LabelId, list[float]]
    #: Pre-loss similarity vectors keyed by the original label number.
    number_vectors: dict[LabelId, list[float]]
    #: Approved model tuning/provenance (vectors are supplied directly; the
    #: same model is used whenever vectors are derived from readings).
    sigma: float | None = Field(default=None, ge=SIGMA_MIN, le=SIGMA_MAX)
    centers: list[list[float]] | None = None
    tie_tol: float | None = Field(default=None, gt=0.0, le=1.0)
    locked_records: list[LockRecordIn] = Field(default_factory=list)
    initial_applications: list[ApplicationIn] = Field(default_factory=list)
    chains: list[list[LabelId]] = Field(default_factory=list)

    @field_validator("item_vectors", "number_vectors")
    @classmethod
    def _non_empty_vectors(cls, value: dict[str, list[float]]) -> dict[str, list[float]]:
        if not value:
            raise ValueError("At least one vector is required.")
        for key, vector in value.items():
            if not vector:
                raise ValueError(f"Vector for {key!r} must not be empty.")
        return value

    @model_validator(mode="after")
    def _check_shape(self) -> "TrayCreate":
        if len(self.item_vectors) != len(self.number_vectors):
            raise ValueError("Each original number has exactly one piece: vector maps must be equal-sized.")
        dims = {len(v) for v in (*self.item_vectors.values(), *self.number_vectors.values())}
        if len(dims) != 1:
            raise ValueError("All similarity vectors must share one dimension.")
        if self.centers is not None:
            # The approved model maps three contrasts against the three nominal
            # reference conditions, so its centres are a 3x3 contrast matrix.
            if len(self.centers) != 3 or any(len(c) != 3 for c in self.centers):
                raise ValueError(
                    "The approved RBF model has three reference-condition "
                    "centres, each with three contrast components (3x3)."
                )
        for chain in self.chains:
            if len(set(chain)) != len(chain):
                raise ValueError("Chain members must be unique.")
        return self

    def to_input(self):
        from src.domain.relabel import ApprovedModel, TrayInput, approved_model

        model = None
        model_info = None
        if self.centers is not None or self.sigma is not None:
            model = approved_model(
                sigma=self.sigma or 1.35,
                centers=self.centers,
            )
            model_info = model.info()
        elif self.sigma is not None:
            model = ApprovedModel(sigma=self.sigma)
            model_info = model.info()
        return TrayInput(
            tray_id=self.tray_id,
            item_vectors=self.item_vectors,
            number_vectors=self.number_vectors,
            locked_records=[r.model_dump() for r in self.locked_records],
            initial_applications=[a.model_dump(exclude_none=True) for a in self.initial_applications],
            chains=self.chains,
            model=model,
            model_info=model_info,
            tie_tol=self.tie_tol,
        )


class RecordsIn(_Strict):
    records: list[LockRecordIn] = Field(min_length=1)
    actor: str | None = Field(default=None, max_length=64)


class ConfirmationIn(_Strict):
    item_id: LabelId
    number: LabelId
    expected_revision: int | None = Field(default=None, ge=0)
    expected_recognition_id: str | None = Field(default=None, min_length=8, max_length=64)
    receipt_id: str | None = Field(default=None, max_length=96)
    actor: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=300)


class ImportApplicationIn(ApplicationIn):
    pass


class PeelIn(_Strict):
    item_id: LabelId
    number: LabelId | None = None
    actor: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=300)


class SubsidizeIn(_Strict):
    item_id: LabelId
    expected_revision: int | None = Field(default=None, ge=0)
    expected_recognition_id: str | None = Field(default=None, min_length=8, max_length=64)
    receipt_id: str | None = Field(default=None, max_length=96)
    actor: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=300)


class LabelingIn(_Strict):
    expected_revision: int | None = Field(default=None, ge=0)
    expected_recognition_id: str | None = Field(default=None, min_length=8, max_length=64)
    actor: str | None = Field(default=None, max_length=64)


class ReadingRowIn(_Strict):
    id: LabelId
    lip_c: float = Field(ge=10, le=85)
    base_c: float = Field(ge=10, le=85)
    pocket_c: float = Field(ge=10, le=85)
    reference_c: float = Field(ge=10, le=85)


class VectorModelIn(_Strict):
    rows: list[ReadingRowIn] = Field(min_length=1)
    sigma: float = Field(default=1.35, ge=SIGMA_MIN, le=SIGMA_MAX)
    centers: list[list[float]] | None = None
