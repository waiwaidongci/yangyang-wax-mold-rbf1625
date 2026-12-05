"""Bundle repeat checks by lens family so adjustment blocks pay for several molds."""
from collections import defaultdict


def _rank(row):
    unfamiliar = row["rbf_peak"] < 0.15
    ambiguous = row["margin"] < 0.1
    return (not unfamiliar, not ambiguous, row["rbf_peak"], row["id"])


def plan(records, capacity):
    ranked = sorted((row for row in records if row["review"]), key=_rank)
    by_lens = defaultdict(list)
    seen = set()
    for row in ranked:
        if row["mold"] in seen:
            continue
        by_lens[row["lens"]].append(row)
        seen.add(row["mold"])
    lenses = sorted(by_lens, key=lambda lens: (_rank(by_lens[lens][0]), lens))
    items = []
    for lens in lenses[:capacity]:
        checks = by_lens[lens][:3]
        items.append({"id": f"calibrate:{lens}", "lens": lens, "reference_setup": "verify_against_reference_coupon",
                      "checks": [{"id": row["id"], "mold": row["mold"], "spot_check": row["point_check"],
                                  "reference_similarity": row["rbf_peak"]} for row in checks]})
    allocated = {row["mold"] for item in items for row in item["checks"]}
    return {"items": items, "capacity_unit": "one_lens_setup_block",
            "placed_molds": len(allocated), "unused_blocks": capacity - len(items),
            "waiting_molds": sorted(seen - allocated)}
