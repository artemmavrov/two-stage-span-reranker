from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from price_from_dialogue import download as dl_mod
from price_from_dialogue import inference as infer_mod
from price_from_dialogue.registry import format_registry_table, load_registry, resolve_profile


def _make_sample_csv(path: Path, with_target: bool = False) -> Path:
    rows = [
        {
            "chat_id": "101",
            "vertical": "Goods",
            "payload": json.dumps(
                [
                    {"side": False, "text": "За 12 тысяч заберу."},
                    {"side": True, "text": "Отдам за 14."},
                    {"side": False, "text": "Ну максимум 13 тысяч."},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "chat_id": "102",
            "vertical": "Transport",
            "payload": json.dumps(
                [
                    {"side": False, "text": "Торг есть?"},
                    {"side": True, "text": "Нет, цена финальная."},
                ],
                ensure_ascii=False,
            ),
        },
        {
            "chat_id": "103",
            "vertical": "Realty",
            "payload": json.dumps(
                [{"side": False, "text": "Бюджет 35 000 в месяц"}],
                ensure_ascii=False,
            ),
        },
        {
            "chat_id": "104",
            "vertical": "Services",
            "payload": json.dumps(
                [{"side": False, "text": "Готов заплатить 5к за работу"}],
                ensure_ascii=False,
            ),
        },
    ]
    if with_target:
        targets = ["13 тысяч", "NONE", "35 000", "5к"]
        for row, target in zip(rows, targets, strict=True):
            row["target"] = target
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def _populate_dummy_artifacts(models_dir: Path, artifact_ids: list[str]) -> None:
    registry = load_registry()
    for aid in artifact_ids:
        spec = registry.artifacts[aid]
        art_dir = models_dir / aid
        art_dir.mkdir(parents=True, exist_ok=True)
        for rel in spec.required_files:
            (art_dir / rel).write_text("stub", encoding="utf-8")


def test_registry_loads_three_profiles_and_artifacts() -> None:
    registry = load_registry()
    assert set(registry.profiles.keys()) == {
        "qwen-reranker",
        "ensemble-champion",
        "encoder-fast",
    }
    assert registry.default_profile == "qwen-reranker"
    assert registry.profiles["qwen-reranker"].required_artifacts() == [
        "enc-biaffine-top5",
        "lora-qwen35-4b",
    ]
    assert registry.profiles["ensemble-champion"].required_artifacts() == [
        "enc-biaffine-top5",
        "lora-qwen35-4b",
        "enc-span-weighted",
        "lora-tlite21-8b",
    ]
    assert registry.profiles["encoder-fast"].required_artifacts() == ["enc-span-weighted"]
    table = format_registry_table(registry)
    assert "qwen-reranker" in table
    assert "ensemble-champion" in table
    assert "encoder-fast" in table


def test_resolve_profile_env_override_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = load_registry()
    monkeypatch.setenv("PRICE_MODEL_PROFILE", "encoder-fast")
    assert resolve_profile(None, registry=registry).name == "encoder-fast"
    assert resolve_profile("ensemble-champion", registry=registry).name == "ensemble-champion"
    with pytest.raises(ValueError, match="Unknown model profile"):
        resolve_profile("nonexistent-model", registry=registry)


def test_download_skips_present_artifacts_and_fetches_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = load_registry()
    _populate_dummy_artifacts(tmp_path, ["enc-biaffine-top5"])
    called: list[list[str]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        patterns = list(kwargs["allow_patterns"])  # type: ignore[arg-type]
        called.append(patterns)
        for pat in patterns:
            aid = pat.split("/")[0]
            _populate_dummy_artifacts(tmp_path, [aid])
        return str(tmp_path)

    monkeypatch.setattr(dl_mod, "snapshot_download", fake_snapshot_download)
    resolved = dl_mod.download_artifacts(
        model_selection="qwen-reranker",
        models_dir=tmp_path,
        registry=registry,
    )
    assert called == [["lora-qwen35-4b/*"]]
    assert set(resolved.keys()) == {"enc-biaffine-top5", "lora-qwen35-4b"}


def test_blend_branch_predictions_equal_weights_and_none_tiebreak() -> None:
    b1 = pd.DataFrame(
        [
            {"chat_id": "1", "p_none": 0.2, "candidate_probs": json.dumps({"100": 0.8})},
            {"chat_id": "2", "p_none": 0.5, "candidate_probs": json.dumps({"50": 0.5})},
            {"chat_id": "3", "p_none": 0.1, "candidate_probs": json.dumps({"200": 0.9})},
        ]
    )
    b2 = pd.DataFrame(
        [
            {"chat_id": "1", "p_none": 0.1, "candidate_probs": json.dumps({"100": 0.9})},
            {"chat_id": "2", "p_none": 0.5, "candidate_probs": json.dumps({"50": 0.5})},
            {"chat_id": "3", "p_none": 0.7, "candidate_probs": json.dumps({"300": 0.3})},
        ]
    )
    b3 = pd.DataFrame(
        [
            {"chat_id": "1", "p_none": 0.3, "candidate_probs": json.dumps({"100": 0.7})},
            {"chat_id": "2", "p_none": 0.5, "candidate_probs": json.dumps({"50": 0.5})},
            {"chat_id": "3", "p_none": 0.8, "candidate_probs": json.dumps({"200": 0.2})},
        ]
    )
    preds = infer_mod.blend_branch_predictions(
        branch_dfs={"b1": b1, "b2": b2, "b3": b3},
        weights={"b1": 1.0, "b2": 1.0, "b3": 1.0},
        chat_ids=["1", "2", "3"],
    )
    assert preds == ["100", "NONE", "NONE"]


def test_run_profile_inference_smoke_encoder_and_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_csv = _make_sample_csv(tmp_path / "val.csv", with_target=True)
    models_dir = tmp_path / "models"
    registry = load_registry()
    _populate_dummy_artifacts(models_dir, list(registry.artifacts.keys()))

    # Mock Stage-1 standalone encoder
    monkeypatch.setattr(
        infer_mod,
        "_run_encoder_standalone",
        lambda **kwargs: ["13 тысяч", "NONE", "35 000", "5к"],
    )
    out_fast = tmp_path / "fast_answer.csv"
    sub_fast, metrics_fast = infer_mod.run_profile_inference(
        input_path=val_csv,
        output_path=out_fast,
        model_profile="encoder-fast",
        models_dir=models_dir,
        evaluate=True,
        log_mlflow=False,
    )
    assert out_fast.exists()
    assert list(sub_fast.columns) == ["chat_id", "target_price"]
    assert metrics_fast is not None
    assert metrics_fast["macro_f1"] == pytest.approx(1.0)

    # Mock multi-branch LLM ensemble
    def fake_run_llm_branches(**kwargs: object) -> dict[str, pd.DataFrame]:
        branches = kwargs["branches"]  # type: ignore[assignment]
        out: dict[str, pd.DataFrame] = {}
        for br in branches:  # type: ignore[union-attr]
            out[br.name] = pd.DataFrame(
                [
                    {
                        "chat_id": "101",
                        "p_none": 0.05,
                        "pred": "13 тысяч",
                        "candidate_probs": json.dumps({"13 тысяч": 0.95}, ensure_ascii=False),
                    },
                    {
                        "chat_id": "102",
                        "p_none": 0.95,
                        "pred": "NONE",
                        "candidate_probs": json.dumps({}, ensure_ascii=False),
                    },
                    {
                        "chat_id": "103",
                        "p_none": 0.10,
                        "pred": "35 000",
                        "candidate_probs": json.dumps({"35 000": 0.90}, ensure_ascii=False),
                    },
                    {
                        "chat_id": "104",
                        "p_none": 0.05,
                        "pred": "5к",
                        "candidate_probs": json.dumps({"5к": 0.95}, ensure_ascii=False),
                    },
                ]
            )
        return out

    monkeypatch.setattr(infer_mod, "_run_llm_branches", fake_run_llm_branches)
    out_ens = tmp_path / "ens_answer.csv"
    sub_ens, metrics_ens = infer_mod.run_profile_inference(
        input_path=val_csv,
        output_path=out_ens,
        model_profile="ensemble-champion",
        models_dir=models_dir,
        evaluate=True,
        log_mlflow=False,
    )
    assert out_ens.exists()
    assert sub_ens["target_price"].tolist() == ["13 тысяч", "NONE", "35 000", "5к"]
    assert metrics_ens is not None
    assert metrics_ens["macro_f1"] == pytest.approx(1.0)
