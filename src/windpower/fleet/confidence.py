"""Historical pass frequency grouped by disagreement between two MW curves."""
import math
from statistics import median


def difference(a, b):
    if not a or len(a) != len(b) or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError("Expected two aligned finite power curves")
    return sum(abs(x-y) for x, y in zip(a, b)) / len(a)


def calibrate(records):
    """Each record contains the precomputed MW disagreement and per-model pass flags."""
    if not records:
        raise ValueError("No complete calibration days")
    split = median(d for d, _ in records)
    keys = set(records[0][1])
    if not keys or any(not math.isfinite(d) or d < 0 or set(flags) != keys
                       or any(type(x) is not bool for x in flags.values()) for d, flags in records):
        raise ValueError("Invalid calibration history")

    def counts(group):
        return {"days": len(group), "hits": {k: sum(flags[k] for _, flags in group) for k in sorted(keys)}}

    return {"split_mw": split, "all": counts(records),
            "groups": [counts([(d, f) for d, f in records if (d >= split) == high])
                       for high in (False, True)]}


def reliability(table, disagreement_mw):
    if not math.isfinite(disagreement_mw) or disagreement_mw < 0:
        raise ValueError("Invalid curve disagreement")
    high = disagreement_mw >= table["split_mw"]
    group = table["groups"][int(high)]
    label = "较大" if high else "较小"
    if group["days"] < 30:
        group, label = table["all"], "全样本"
    n = group["days"]
    return {k: dict(days=n, hits=hits, group=label, probability=round(hits/n, 4) if n >= 30 else None)
            for k, hits in group["hits"].items()}
