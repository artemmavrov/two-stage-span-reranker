import pandas as pd
import pytest

from price_from_dialogue.metrics import compute_metrics, validate_submission


def test_compute_metrics_stepik_example() -> None:
    # Matches the exact Goods example from AGENTS.md: C=1, P=3, T=3 => F1=1/3.
    verticals = [
        "Goods",
        "Goods",
        "Goods",
        "Goods",
        "Goods",
        "Transport",
        "Realty",
        "Services",
    ]
    targets = ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE", "500", "2 млн", "3000"]
    preds = ["13 тысяч", "1 лям", "8к", "NONE", "NONE", "500", "2 млн", "NONE"]

    metrics, stats = compute_metrics(verticals, targets, preds)
    assert metrics["f1_Goods"] == pytest.approx(1.0 / 3.0)
    assert metrics["f1_Transport"] == pytest.approx(1.0)
    assert metrics["f1_Realty"] == pytest.approx(1.0)
    assert metrics["f1_Services"] == pytest.approx(0.0)
    assert metrics["macro_f1"] == pytest.approx((1.0 / 3.0 + 1.0 + 1.0 + 0.0) / 4.0)

    assert stats["Goods"].correct == 1
    assert stats["Goods"].predicted == 3
    assert stats["Goods"].true == 3
    assert stats["Goods"].fp_on_none == 1
    assert stats["Goods"].wrong_span_on_pos == 1
    assert stats["Goods"].missed_pos == 1


def test_validate_submission_ok_and_errors() -> None:
    test_df = pd.DataFrame({"chat_id": ["007", "008", "012"]})
    good = pd.DataFrame(
        {"chat_id": ["007", "008", "012"], "target_price": ["13 тысяч", "NONE", "12,5к"]}
    )
    validate_submission(good, test_df)

    bad_empty = pd.DataFrame(
        {"chat_id": ["007", "008", "012"], "target_price": ["13 тысяч", "", "12,5к"]}
    )
    with pytest.raises(ValueError, match="Empty"):
        validate_submission(bad_empty, test_df)

    bad_dup = pd.DataFrame(
        {"chat_id": ["007", "007", "012"], "target_price": ["13 тысяч", "NONE", "12,5к"]}
    )
    with pytest.raises(ValueError, match="Duplicate"):
        validate_submission(bad_dup, test_df)
