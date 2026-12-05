"""Inspect decorative wax mold replicas and documented calibration coupons."""
from random import Random


def sample_rows():
    rng = Random(51762)
    values = ((0, 0, 0), (0, 7, 3.5), (8, 0, 2.5))
    labels = ("balanced", "pocket_warm", "lip_bias")
    rows = []
    for index in range(180):
        shift, position = divmod(index, 15)
        coupon = position < 9
        phase = position % 3
        lip_delta, pocket_delta, global_delta = values[phase]
        if not coupon and position == 12:
            lip_delta, pocket_delta, global_delta = -6, -9, 7
        reference = rng.uniform(31, 41)
        base = reference + global_delta - (lip_delta + pocket_delta) / 3 + rng.gauss(0, 0.3)
        lip = base + lip_delta + rng.gauss(0, 0.65)
        pocket = base + pocket_delta + rng.gauss(0, 0.65)
        rows.append({
            "id": f"infrared-{index + 1:03d}", "shift_name": f"shift-{shift + 1:02d}",
            "mold": f"ref-{shift}-{position}" if coupon else f"ornament-{shift * 3 + (position - 9) // 2 + 1:02d}",
            "lens": ("spot_35mm", "close_18mm", "spot_50mm")[position % 3],
            "phase": labels[phase] if coupon else "unlabeled",
            "lip_c": round(lip, 4), "base_c": round(base, 4), "pocket_c": round(pocket, 4),
            "reference_c": round(reference, 4),
        })
    return rows
