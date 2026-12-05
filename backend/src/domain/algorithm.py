"""Fit reference centers on training shifts and report explicit infrared affinities."""
from collections import Counter

import numpy as np

from src.domain.signatures import FIELDS, NOMINAL, contrasts, transform


def evaluate(rows, params):
    shifts = sorted({row["shift_name"] for row in rows})
    if len(shifts) < 4 or any(row["phase"] not in {*NOMINAL, "unlabeled"} for row in rows):
        raise ValueError("Provide the specified coupon labels or unlabeled production rows from at least four shifts.")
    reference_shifts = {row["shift_name"] for row in rows if row["phase"] != "unlabeled"}
    if len(reference_shifts) < 4:
        raise ValueError("Reference coupons must span at least four shifts.")
    holdout = set(sorted(reference_shifts)[::4])
    phases = tuple(NOMINAL)
    vectors = np.array([contrasts(row) for row in rows])
    centers, supporting = [], {}
    for phase in phases:
        training = [i for i, row in enumerate(rows) if row["phase"] == phase and row["shift_name"] not in holdout]
        if len(training) < 4:
            raise ValueError(f"Reference phase {phase} needs four fit observations.")
        supporting[phase] = len(training)
        centers.append(np.mean(vectors[training], axis=0))
    centers = np.array(centers)
    if min(np.linalg.norm(centers[i] - centers[j]) for i in range(len(centers)) for j in range(i)) < 1.0:
        raise ValueError("Reference coupons do not have distinguishable reading contrasts.")
    affinities = transform(vectors, centers, params.sigma)
    observed, correct = Counter(), Counter()
    records = []
    for row, vector, mapped in zip(rows, vectors, affinities):
        rank = np.argsort(-mapped, kind="stable")
        nearest = phases[int(rank[0])]
        peak = float(mapped[rank[0]])
        runner_up = float(mapped[rank[1]])
        gap = peak - runner_up
        phase = row["phase"]
        if row["shift_name"] in holdout and phase != "unlabeled":
            observed[phase] += 1
            correct[phase] += peak >= 0.15 and nearest == phase
        biggest = FIELDS[int(np.argmax(np.abs(vector)))]
        records.append({
            "id": row["id"], "mold": row["mold"], "lens": row["lens"], "shift_name": row["shift_name"],
            "coupon_label": phase, "rbf_phase": nearest, "rbf_peak": round(peak, 8),
            "margin": round(gap, 8), "rbf_vector": ",".join(f"{value:.6f}" for value in mapped),
            "point_check": "reference_plate" if peak < 0.15 else biggest,
            "review": bool(phase == "unlabeled" and (nearest != "balanced" or peak < 0.15 or gap < 0.1)),
        })
    if set(observed) != set(phases):
        raise ValueError("The held-out shifts must include a reference coupon for each phase.")
    return {"metrics": {"holdout_reference_accuracy": round(sum(correct.values()) / sum(observed.values()), 8)},
            "diagnostics": {"holdout_shifts": sorted(holdout), "reference_counts": supporting,
                            "holdout_reference_counts": dict(observed), "contrast_fields": list(FIELDS),
                            "feature_order": list(phases), "fitted_centers": centers.round(6).tolist(),
                            "sigma": params.sigma},
            "records": records}
