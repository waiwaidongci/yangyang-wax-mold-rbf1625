"""One-to-one recovery of the original number of every wax pattern piece.

After a whole tray loses its labels each original number belongs to exactly one
physical piece.  The approved Gaussian-RBF model (see
:mod:`src.domain.relabel.vectors`) turns the four-point infrared readings into
condition-similarity vectors.  Comparing the pre-loss vector recorded for an
original number ``j`` with the post-loss vector measured on a physical piece
``i`` gives the cost

    C[i, j] = ||a_i - b_j||^2

and the tray is recovered by the one-to-one assignment minimising
``sum_i C[i, pi(i)]`` -- the sum of squared distances over the whole tray.

The minimum perfect matching is solved with the O(n^3) Hungarian algorithm so
the engine has no hard dependency on scipy.  A label is only released when the
edge is agreed by *every* minimum-cost matching (the intersection of all optimal
assignments); see :func:`analyze_match`.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

Id = Any
Vector = Sequence[float]


# ---------------------------------------------------------------------------
# Cost geometry
# ---------------------------------------------------------------------------

def squared_distance(x: Vector, y: Vector) -> float:
    """Squared Euclidean distance between two similarity vectors."""
    if len(x) != len(y):
        raise ValueError(f"Vector dimension mismatch: {len(x)} != {len(y)}")
    total = 0.0
    for a, b in zip(x, y):
        d = float(a) - float(b)
        total += d * d
    return total


def cost_matrix(
    item_vectors: Sequence[Vector] | Mapping[Id, Vector],
    number_vectors: Sequence[Vector] | Mapping[Id, Vector],
    item_ids: Sequence[Id] | None = None,
    number_ids: Sequence[Id] | None = None,
) -> list[list[float]]:
    """Build the ``n_items x n_numbers`` squared-distance cost matrix.

    Sequence inputs are aligned with ``item_ids``/``number_ids`` when given or
    with their own order.  Mapping inputs are indexed by ``item_ids``/
    ``number_ids`` when supplied, otherwise by insertion order.
    """
    if isinstance(item_vectors, Mapping):
        if item_ids is None:
            item_ids = list(item_vectors)
        rows = [item_vectors[i] for i in item_ids]
    else:
        rows = list(item_vectors)
        if item_ids is None:
            item_ids = list(range(len(rows)))
    if isinstance(number_vectors, Mapping):
        if number_ids is None:
            number_ids = list(number_vectors)
        cols = [number_vectors[j] for j in number_ids]
    else:
        cols = list(number_vectors)
        if number_ids is None:
            number_ids = list(range(len(cols)))
    if len(rows) != len(cols):
        raise ValueError(
            f"Each number has exactly one piece: got {len(rows)} pieces and "
            f"{len(cols)} numbers."
        )
    dim = len(rows[0]) if rows else 0
    for row in rows + cols:
        if len(row) != dim:
            raise ValueError("All similarity vectors must share one dimension.")
    return [[squared_distance(row, col) for col in cols] for row in rows]


# ---------------------------------------------------------------------------
# Hungarian algorithm (minimum-weight perfect matching, square matrices)
# ---------------------------------------------------------------------------

def hungarian(cost: Sequence[Sequence[float]]) -> tuple[tuple[int, ...], float]:
    """Return ``(permutation, total_cost)`` with ``permutation[i] = column``.

    Classic O(n^3) potential-based Kuhn-Munkres implementation (cp-algorithms).
    Works with arbitrary finite real costs.  Empty matrix returns ``((), 0.0)``.
    """
    n = len(cost)
    if n == 0:
        return (), 0.0
    if any(len(row) != n for row in cost):
        raise ValueError("Hungarian solver expects a square cost matrix.")

    inf = math.inf
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)      # p[j] = row assigned to column j (1-based)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    perm = [0] * n
    for j in range(1, n + 1):
        perm[p[j] - 1] = j - 1
    total = sum(float(cost[i][perm[i]]) for i in range(n))
    return tuple(perm), total


def _exclusion_penalty(cost: Sequence[Sequence[float]], forbidden) -> float:
    finite = [float(c) for row in cost for c in row if math.isfinite(float(c))]
    worst = max(finite, default=1.0)
    worst = max(1.0, worst)
    n = len(cost)
    # Any all-allowed perfect matching costs at most n * worst; the penalty for
    # touching a forbidden cell must dominate that.
    return worst * (n + 1) + 1.0


def assignment_excluding(
    cost: Sequence[Sequence[float]], forbidden: frozenset[tuple[int, int]] | set[tuple[int, int]]
) -> tuple[tuple[int, ...], float] | None:
    """Best perfect matching that avoids every ``(row, col)`` in ``forbidden``.

    Returns ``None`` when no such matching exists.  For the square complete
    matrix with at most one forbidden cell and ``n >= 2`` one always exists;
    the sentinel penalty keeps the solver finite and the returned cost is
    recomputed from the original matrix.
    """
    n = len(cost)
    if n == 0:
        return (), 0.0
    forbidden = set(forbidden)
    penalty = _exclusion_penalty(cost, forbidden)
    work = [
        [penalty if (i, j) in forbidden else float(cost[i][j]) for j in range(n)]
        for i in range(n)
    ]
    perm, _ = hungarian(work)
    if any((i, perm[i]) in forbidden for i in range(n)):
        return None
    total = sum(float(cost[i][perm[i]]) for i in range(n))
    return perm, total


def enumerate_optimal_permutations(
    cost: Sequence[Sequence[float]], tol: float | None = None, limit: int = 100_000
) -> list[tuple[tuple[int, ...], float]]:
    """Brute-force all optimal permutations (small trays / cross-checks only)."""
    n = len(cost)
    if n == 0:
        return [((), 0.0)]
    if tol is None:
        tol = 1e-9 * max(1.0, max(abs(float(c)) for row in cost for c in row))
    best = min(
        sum(float(cost[i][q[i]]) for i in range(n))
        for q in itertools.permutations(range(n))
    )
    out: list[tuple[tuple[int, ...], float]] = []
    for q in itertools.permutations(range(n)):
        total = sum(float(cost[i][q[i]]) for i in range(n))
        if abs(total - best) <= tol:
            out.append((tuple(q), total))
            if len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------------------
# Consensus across all optimal matchings
# ---------------------------------------------------------------------------

def tie_tolerance(cost: Sequence[Sequence[float]], tol: float | None = None) -> float:
    if tol is not None:
        return tol
    scale = max((abs(float(c)) for row in cost for c in row), default=1.0)
    return 1e-9 * max(1.0, scale)


@dataclass
class MatchAnalysis:
    """Result of solving one square assignment problem and its consensus."""

    n: int
    perm: tuple[int, ...]
    cost: float
    tol: float
    #: Edges ``(row, col)`` present in *every* minimum-cost matching.
    consensus_edges: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    #: Consensus mapping row -> col.
    consensus: dict[int, int] = field(default_factory=dict)
    #: For each edge of the chosen optimum, the best cost when that edge is
    #: forbidden (``None`` = no avoiding matching).
    excluded_cost: dict[tuple[int, int], float | None] = field(default_factory=dict)
    #: Edges of the chosen optimum that have an equal-cost alternative.
    alternative_edges: tuple[tuple[int, int], ...] = field(default_factory=tuple)

    def is_unanimous(self, row: int, col: int) -> bool:
        return (row, col) in self.consensus_edges


def analyze_match(cost: Sequence[Sequence[float]], tol: float | None = None) -> MatchAnalysis:
    """Solve the assignment and find the edges shared by all optimal matchings.

    A chosen optimal edge ``e`` is unanimous exactly when the best matching that
    forbids ``e`` costs strictly more than the optimum (within ``tol``).
    """
    n = len(cost)
    tolerance = tie_tolerance(cost, tol)
    perm, total = hungarian(cost)
    analysis = MatchAnalysis(n=n, perm=perm, cost=total, tol=tolerance)
    if n <= 1:
        if n == 1:
            analysis.consensus_edges = ((0, perm[0]),)
            analysis.consensus = {0: perm[0]}
            analysis.excluded_cost[(0, perm[0])] = None
        return analysis

    consensus: list[tuple[int, int]] = []
    alternatives: list[tuple[int, int]] = []
    for i, j in enumerate(perm):
        edge = (i, j)
        excluding = assignment_excluding(cost, {edge})
        z_excl = None if excluding is None else excluding[1]
        analysis.excluded_cost[edge] = z_excl
        if z_excl is not None and z_excl <= total + tolerance:
            # An optimal matching avoiding this edge exists -> not unanimous.
            alternatives.append(edge)
        else:
            consensus.append(edge)
    analysis.consensus_edges = tuple(consensus)
    analysis.consensus = {i: j for i, j in consensus}
    analysis.alternative_edges = tuple(alternatives)
    return analysis


# ---------------------------------------------------------------------------
# Id-aware recovery
# ---------------------------------------------------------------------------

@dataclass
class RecoveryResult:
    item_ids: list[Id]
    number_ids: list[Id]
    #: One chosen minimum-cost bijection (one of the optimal matchings).
    assignment: dict[Id, Id]
    #: Edges agreed by every optimal matching (algorithmically unanimous).
    consensus: dict[Id, Id]
    #: Chosen-optimum edges that are NOT unanimous, with diagnostic detail.
    ambiguous: list[dict[str, Any]]
    cost: float
    matrix: list[list[float]]
    analysis: MatchAnalysis
    #: Pairs fixed by late original-label records (removed from the solve).
    locked: dict[Id, Id] = field(default_factory=dict)
    #: Objective contribution of the locked pairs.
    locked_cost: float = 0.0

    @property
    def agreed(self) -> dict[Id, Id]:
        """Authoritative pairs: record-locked plus unanimous algorithm edges."""
        merged = dict(self.locked)
        merged.update(self.consensus)
        return merged


def _normalize_pairs(
    locked: Mapping[Id, Id] | Sequence[tuple[Id, Id]] | None,
    item_ids: Sequence[Id],
    number_ids: Sequence[Id],
) -> dict[Id, Id]:
    if locked is None:
        return {}
    if isinstance(locked, Mapping):
        pairs = list(locked.items())
    else:
        pairs = [(p[0], p[1]) for p in locked]
    items = set(item_ids)
    numbers = set(number_ids)
    out: dict[Id, Id] = {}
    seen_numbers: dict[Id, Id] = {}
    for item, number in pairs:
        if item not in items:
            raise ValueError(f"Locked record references unknown piece {item!r}.")
        if number not in numbers:
            raise ValueError(f"Locked record references unknown original number {number!r}.")
        if item in out and out[item] != number:
            raise ValueError(f"Piece {item!r} has conflicting original-label records.")
        if number in seen_numbers and seen_numbers[number] != item:
            raise ValueError(f"Original number {number!r} is locked to two pieces.")
        out[item] = number
        seen_numbers[number] = item
    return out


def recover(
    item_ids: Sequence[Id],
    number_ids: Sequence[Id],
    item_vectors: Mapping[Id, Vector] | Sequence[Vector],
    number_vectors: Mapping[Id, Vector] | Sequence[Vector],
    locked: Mapping[Id, Id] | Sequence[tuple[Id, Id]] | None = None,
    tol: float | None = None,
) -> RecoveryResult:
    """Recover the original number of each piece for one tray stage.

    ``locked`` pairs come from late-arriving original-label records: they fix
    the physical piece and its original number and are removed before solving
    the remaining one-to-one problem ("再配余件").
    """
    item_ids = list(item_ids)
    number_ids = list(number_ids)
    if len(item_ids) != len(number_ids):
        raise ValueError("A tray must contain exactly one piece per original number.")
    locked_map = _normalize_pairs(locked, item_ids, number_ids)

    remaining_items = [i for i in item_ids if i not in locked_map]
    remaining_numbers = [n for n in number_ids if n not in set(locked_map.values())]

    if remaining_items:
        sub_matrix = cost_matrix(
            item_vectors, number_vectors, remaining_items, remaining_numbers
        )
        analysis = analyze_match(sub_matrix, tol=tol)
        rem_assignment = {
            remaining_items[i]: remaining_numbers[analysis.perm[i]] for i in range(len(remaining_items))
        }
        consensus = {
            remaining_items[i]: remaining_numbers[j] for i, j in analysis.consensus_edges
        }
        ambiguous = []
        for i, j in analysis.alternative_edges:
            item = remaining_items[i]
            number = remaining_numbers[j]
            z_excl = analysis.excluded_cost[(i, j)]
            ambiguous.append(
                {
                    "item_id": item,
                    "number": number,
                    "cost": sub_matrix[i][j],
                    "cost_without_edge": z_excl,
                    "reason": "multiple_optimal_matchings",
                }
            )
        remainder_cost = analysis.cost
        full_matrix = cost_matrix(item_vectors, number_vectors, item_ids, number_ids)
    else:
        empty = []
        analysis = MatchAnalysis(n=0, perm=(), cost=0.0, tol=tie_tolerance([], tol))
        rem_assignment = {}
        consensus = {}
        ambiguous = []
        remainder_cost = 0.0
        full_matrix = cost_matrix(item_vectors, number_vectors, item_ids, number_ids)

    assignment = dict(locked_map)
    assignment.update(rem_assignment)
    locked_cost = sum(
        full_matrix[item_ids.index(item)][number_ids.index(number)]
        for item, number in locked_map.items()
    )
    return RecoveryResult(
        item_ids=item_ids,
        number_ids=number_ids,
        assignment=assignment,
        consensus=consensus,
        ambiguous=ambiguous,
        cost=locked_cost + remainder_cost,
        matrix=full_matrix,
        analysis=analysis,
        locked=locked_map,
        locked_cost=locked_cost,
    )
