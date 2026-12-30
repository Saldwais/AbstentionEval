"""Evaluate labeled subgroups without changing the global abstention policy."""
import csv
import math
from pathlib import Path

from .metrics import policy_point, reliability_bins


def load_groups(path: str | Path) -> dict[str, str]:
    groups = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        if (reader.fieldnames is None or len(reader.fieldnames) != 2
                or set(reader.fieldnames) != {"id", "group"}):
            raise ValueError("groups CSV header must contain exactly id,group")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"groups CSV line {reader.line_num}: expected exactly two columns")
            identifier, group = row["id"].strip(), row["group"].strip()
            if not identifier or not group:
                raise ValueError(f"groups CSV line {reader.line_num}: id and group must be nonempty")
            if identifier in groups:
                raise ValueError(f"groups CSV line {reader.line_num}: duplicate id {identifier!r}")
            groups[identifier] = group
    return groups


def subgroup_report(data, groups, policy=None, *, bins=10):
    expected = {p.id.strip() for p in data}
    missing = sorted(expected - set(groups))
    extra = sorted(set(groups) - expected)
    if missing or extra:
        raise ValueError(
            f"groups must match evaluated predictions exactly: {len(missing)} missing, "
            f"{len(extra)} unexpected"
            + (f"; first missing {missing[0]!r}" if missing else "")
            + (f"; first unexpected {extra[0]!r}" if extra else ""))
    buckets = {}
    for p in data:
        buckets.setdefault(groups[p.id.strip()], []).append(p)
    result = []
    for name in sorted(buckets):
        rows = buckets[name]
        n = len(rows)
        _, ece = reliability_bins(rows, bins)
        item = {
            "group": name,
            "sample_size": n,
            "accuracy": sum(p.correct for p in rows) / n,
            "mean_confidence": math.fsum(p.confidence for p in rows) / n,
            "brier": math.fsum((p.confidence - p.correct) ** 2 for p in rows) / n,
            "ece": ece,
            "policy": None,
        }
        if policy is not None:
            threshold = policy["point"]["threshold"]
            selected = [] if threshold is None else [p for p in rows if p.confidence >= threshold]
            item["policy"] = policy_point(threshold, len(selected),
                                          sum(not p.correct for p in selected), n)
        result.append(item)
    return {"evaluated_on": "predictions", "group_count": len(result), "groups": result,
            "limitations": "Descriptive subgroup results under one global policy. Small groups are noisy; no group-specific threshold is tuned."}
