"""Selective prediction metrics; no model service or external data required."""
from __future__ import annotations

from bisect import bisect_right
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Prediction:
    id: str
    confidence: float
    correct: bool

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("prediction id must be a nonempty string")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (float, int))
            or not 0 <= self.confidence <= 1
            or not math.isfinite(self.confidence)
        ):
            raise ValueError("confidence must be a finite probability in [0, 1]")
        if type(self.correct) is not bool:
            raise ValueError("correct must be a boolean")


def load_predictions(path: str | Path) -> list[Prediction]:
    """Load a CSV with precisely the required id, confidence and correct fields."""
    out: list[Prediction] = []
    seen: set[str] = set()
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != 3
            or set(reader.fieldnames) != {"id", "confidence", "correct"}
        ):
            raise ValueError("CSV header must contain exactly id,confidence,correct")
        for row in reader:
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("expected exactly three columns")
                identifier = row["id"].strip()
                raw = row["correct"].strip().lower()
                if raw not in {"1", "0", "true", "false"}:
                    raise ValueError("correct must be 1/0 or true/false")
                prediction = Prediction(identifier, float(row["confidence"]), raw in {"1", "true"})
                if identifier in seen:
                    raise ValueError(f"duplicate id: {identifier!r}")
                seen.add(identifier)
                out.append(prediction)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    if not out:
        raise ValueError("dataset contains no predictions")
    return out


def probability(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return float(value)


def wilson_interval(errors: int, answered: int) -> list[float] | None:
    """Two-sided nominal 95% Wilson interval for a binomial error proportion."""
    if answered == 0:
        return None
    z = 1.959963984540054
    p = errors / answered
    denominator = 1 + z * z / answered
    center = (p + z * z / (2 * answered)) / denominator
    half = z * math.sqrt(p * (1 - p) / answered + z * z / (4 * answered**2)) / denominator
    lo, hi = max(0.0, center - half), min(1.0, center + half)
    return [lo, hi]


def policy_point(threshold: float | None, count: int, errors: int, total: int) -> dict:
    return {
        "threshold": threshold,
        "answered": count,
        "abstained": total - count,
        "errors": errors,
        "coverage": count / total,
        "risk": errors / count if count else None,
        "selective_accuracy": (count - errors) / count if count else None,
        "risk_wilson95": wilson_interval(errors, count),
    }


def risk_curve(data: list[Prediction]) -> tuple[list[dict], float]:
    """Only attainable coverage points: equal-confidence ties are never split."""
    ordered = sorted(data, key=lambda p: p.confidence, reverse=True)
    n = len(ordered)
    points = [policy_point(None, 0, 0, n)]
    count = errors = 0
    aurc = 0.0
    while count < n:
        start = count
        score = ordered[count].confidence
        while count < n and ordered[count].confidence == score:
            errors += int(not ordered[count].correct)
            count += 1
        points.append(policy_point(score, count, errors, n))
        aurc += (count - start) / n * (errors / count)
    return points, aurc


def reliability_bins(data: list[Prediction], bins: int) -> tuple[list[dict], float]:
    n = len(data)
    counts = [0] * bins
    confs = [0.0] * bins
    hits = [0] * bins
    edges = [i / bins for i in range(bins + 1)]
    for pred in data:
        # Compare to the exact same floating-point edges emitted in the report.
        # Multiplication can round a boundary (e.g. 0.58 * 50) down.
        idx = min(bins - 1, bisect_right(edges, pred.confidence) - 1)
        counts[idx] += 1
        confs[idx] += pred.confidence
        hits[idx] += int(pred.correct)
    result: list[dict] = []
    ece = 0.0
    for idx, count in enumerate(counts):
        confidence = confs[idx] / count if count else None
        accuracy = hits[idx] / count if count else None
        if count:
            ece += count / n * abs(confidence - accuracy)
        result.append({
            "lower": edges[idx],
            "upper": edges[idx + 1],
            "count": count,
            "mean_confidence": confidence,
            "accuracy": accuracy,
        })
    return result, ece


def choose_policy(points: list[dict], target_risk: float, min_coverage: float, conservative: bool) -> dict:
    """Return highest attained coverage meeting the exploratory risk constraint."""
    eligible = [
        point
        for point in points
        if point["answered"]
        and point["coverage"] >= min_coverage
        and (point["risk_wilson95"][1] if conservative else point["risk"]) <= target_risk
    ]
    return max(eligible, key=lambda p: p["coverage"]) if eligible else points[0]


def evaluate(
    predictions: Iterable[Prediction],
    *,
    bins: int = 10,
    threshold: float | None = None,
    target_risk: float | None = None,
    min_coverage: float = 0.0,
    conservative: bool = False,
) -> dict:
    """Return JSON-serializable calibration and selective-risk measurements."""
    data = list(predictions)
    if not data:
        raise ValueError("dataset contains no predictions")
    if not all(isinstance(p, Prediction) for p in data):
        raise ValueError("expected Prediction records")
    if len({p.id for p in data}) != len(data):
        raise ValueError("duplicate prediction ids")
    if type(bins) is not int or not 1 <= bins <= 1000:
        raise ValueError("bins must be an integer in [1, 1000]")
    if threshold is not None:
        threshold = probability(threshold, "threshold")
    if target_risk is not None:
        target_risk = probability(target_risk, "target_risk")
    min_coverage = probability(min_coverage, "min_coverage")
    if threshold is not None and target_risk is not None:
        raise ValueError("threshold and target_risk are mutually exclusive")
    if target_risk is None and (min_coverage != 0 or conservative):
        raise ValueError("min_coverage and conservative require target_risk")
    if type(conservative) is not bool:
        raise ValueError("conservative must be a boolean")
    total = len(data)
    errors = sum(not p.correct for p in data)
    reliability, ece = reliability_bins(data, bins)
    points, aurc = risk_curve(data)
    policy = None
    if threshold is not None:
        selected = [p for p in data if p.confidence >= threshold]
        policy = {
            "mode": "fixed",
            "point": policy_point(threshold, len(selected), sum(not p.correct for p in selected), total),
        }
    elif target_risk is not None:
        point = choose_policy(points, target_risk, min_coverage, conservative)
        policy = {
            "mode": "exploratory_selection",
            "target_risk": target_risk,
            "min_coverage": min_coverage,
            "conservative": conservative,
            "constraint_met": point["answered"] > 0,
            "point": point,
        }
    return {
        "schema_version": 1,
        "sample_size": total,
        "accuracy": (total - errors) / total,
        "mean_confidence": math.fsum(p.confidence for p in data) / total,
        "brier": math.fsum((p.confidence - p.correct) ** 2 for p in data) / total,
        "ece": ece,
        "calibration_bins": reliability,
        "aurc_tie_grouped": aurc,
        "risk_coverage_curve": points,
        "policy": policy,
        "limitations": [
            "Requires trusted binary correctness labels; does not verify claims or facts.",
            "Confidence must mean estimated probability of that label being correct.",
            "Results describe this labeled sample; distribution shift can invalidate them.",
            "Wilson intervals are nominal 95% per-point binomial intervals for independent samples, not simultaneous guarantees.",
            "Threshold selection on the same data is exploratory; use a held-out dataset with the fixed selected threshold.",
        ],
    }


def evaluate_split(
    tuning: Iterable[Prediction],
    holdout: Iterable[Prediction],
    *,
    target_risk: float,
    bins: int = 10,
    min_coverage: float = 0.0,
    conservative: bool = False,
) -> dict:
    """Tune on one labeled split, evaluate the frozen decision on another.

    Canonical IDs must be unique and disjoint. This prevents accidental
    reuse of identifiable rows, not semantic duplicates or contaminated data.
    A failed tuning constraint freezes abstain-all on the holdout, even if
    the holdout contains confidence=1.
    """
    tune = list(tuning)
    test = list(holdout)
    for name, data in (("tuning", tune), ("holdout", test)):
        if not data or not all(isinstance(p, Prediction) for p in data):
            raise ValueError(f"{name} must contain nonempty Prediction records")
        if len({p.id.strip() for p in data}) != len(data):
            raise ValueError(f"{name} contains duplicate canonical prediction ids")
    if {p.id.strip() for p in tune} & {p.id.strip() for p in test}:
        raise ValueError("tuning and holdout prediction ids overlap")
    target_risk = probability(target_risk, "target_risk")
    # Only the tuning labels enter threshold selection.
    selection = evaluate(tune, bins=bins, target_risk=target_risk,
                         min_coverage=min_coverage, conservative=conservative)
    chosen = selection["policy"]["point"]["threshold"]
    # None is the explicit abstain-all outcome, not a threshold of 1.0.
    heldout_report = evaluate(test, bins=bins, threshold=chosen)
    if chosen is None:
        heldout_report["policy"] = {
            "mode": "fixed_abstain_all",
            "point": policy_point(None, 0, 0, len(test)),
        }
    point = heldout_report["policy"]["point"]
    constraint_met = bool(
        point["answered"]
        and point["coverage"] >= min_coverage
        and (point["risk_wilson95"][1] if conservative else point["risk"]) <= target_risk
    )
    return {
        "schema_version": 1,
        "mode": "tune_then_holdout",
        "threshold_source": "tuning_only",
        "selected_threshold": chosen,
        "target_risk": target_risk,
        "min_coverage": min_coverage,
        "conservative": conservative,
        "ids_disjoint": True,
        "tuning_constraint_met": selection["policy"]["constraint_met"],
        "holdout_constraint_met": constraint_met,
        "tuning": selection,
        "holdout": heldout_report,
        "limitations": [
            "IDs are checked for overlap after trimming whitespace; content independence and dataset contamination are not verified.",
            "Holdout results are descriptive, not prospective guarantees. Do not re-tune using the holdout.",
            "A failed tuning constraint freezes abstain-all; undefined selective risk remains null.",
        ],
    }
