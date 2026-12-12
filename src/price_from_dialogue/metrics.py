from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

VERTICALS: tuple[str, ...] = ("Goods", "Transport", "Realty", "Services")
NONE_LABEL = "NONE"


@dataclass(frozen=True)
class VerticalStats:
    vertical: str
    f1: float
    precision: float
    recall: float
    correct: int
    predicted: int
    true: int
    total: int
    fp_on_none: int
    wrong_span_on_pos: int
    missed_pos: int


def compute_metrics(
    verticals: list[str] | pd.Series,
    targets: list[str] | pd.Series,
    predictions: list[str] | pd.Series,
) -> tuple[dict[str, float], dict[str, VerticalStats]]:
    """Compute Stepik Macro-F1 across verticals and detailed per-vertical breakdown."""
    v_list = list(verticals)
    t_list = list(targets)
    p_list = list(predictions)
    if not (len(v_list) == len(t_list) == len(p_list)):
        raise ValueError("verticals, targets, and predictions must have the same length.")

    counts: dict[str, dict[str, int]] = {
        v: {
            "C": 0,
            "P": 0,
            "T": 0,
            "total": 0,
            "fp_on_none": 0,
            "wrong_span_on_pos": 0,
            "missed_pos": 0,
        }
        for v in VERTICALS
    }

    for v, t, p in zip(v_list, t_list, p_list, strict=True):
        if v not in counts:
            raise ValueError(f"Unknown vertical: {v!r}")
        c = counts[v]
        c["total"] += 1
        t_has = t != NONE_LABEL
        p_has = p != NONE_LABEL
        if t_has:
            c["T"] += 1
        if p_has:
            c["P"] += 1
        if t_has and p_has:
            if t == p:
                c["C"] += 1
            else:
                c["wrong_span_on_pos"] += 1
        elif p_has and not t_has:
            c["fp_on_none"] += 1
        elif t_has and not p_has:
            c["missed_pos"] += 1

    metrics: dict[str, float] = {}
    stats: dict[str, VerticalStats] = {}
    f1_values: list[float] = []

    for v in VERTICALS:
        c = counts[v]
        denom = c["P"] + c["T"]
        f1 = (2.0 * c["C"] / denom) if denom > 0 else 1.0
        precision = (c["C"] / c["P"]) if c["P"] > 0 else 0.0
        recall = (c["C"] / c["T"]) if c["T"] > 0 else 0.0
        f1_values.append(f1)
        metrics[f"f1_{v}"] = f1
        stats[v] = VerticalStats(
            vertical=v,
            f1=f1,
            precision=precision,
            recall=recall,
            correct=c["C"],
            predicted=c["P"],
            true=c["T"],
            total=c["total"],
            fp_on_none=c["fp_on_none"],
            wrong_span_on_pos=c["wrong_span_on_pos"],
            missed_pos=c["missed_pos"],
        )

    metrics["macro_f1"] = sum(f1_values) / len(VERTICALS)
    return metrics, stats


def validate_submission(submission: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Verify answer.csv matches Stepik submission requirements."""
    expected_cols = ["chat_id", "target_price"]
    if list(submission.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(submission.columns)}")

    if len(submission) != len(test_df):
        raise ValueError(f"Row count mismatch: submission={len(submission)}, test={len(test_df)}")

    if submission["chat_id"].duplicated().any():
        raise ValueError("Duplicate chat_id found in submission.")

    sub_ids = set(submission["chat_id"].astype(str))
    test_ids = set(test_df["chat_id"].astype(str))
    if sub_ids != test_ids:
        missing = len(test_ids - sub_ids)
        extra = len(sub_ids - test_ids)
        raise ValueError(f"chat_id mismatch: missing={missing}, extra={extra}")

    if submission["target_price"].isna().any():
        raise ValueError("NaN values found in target_price.")

    empty_mask = submission["target_price"].astype(str).str.strip() == ""
    if empty_mask.any():
        raise ValueError(f"Empty target_price values found: {int(empty_mask.sum())}")
