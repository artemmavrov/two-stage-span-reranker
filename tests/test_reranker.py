from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from price_from_dialogue.candidates import load_candidate_pools, save_candidate_pools
from price_from_dialogue.data import QAFeature
from price_from_dialogue.decoding import (
    DialogueCandidatePool,
    SpanCandidate,
    decode_window_topk,
)
from price_from_dialogue.metrics import NONE_LABEL
from price_from_dialogue.oof import make_grouped_stratified_folds, merge_fold_candidate_pools
from price_from_dialogue.reranker import (
    RerankerConfig,
    build_candidate_feature_frame,
    run_reranker_cv,
)
from price_from_dialogue.text_features import (
    build_dialogue_context,
    extract_candidate_text_features,
    parse_russian_price,
)


def test_decode_window_topk_returns_distinct_ranked_spans() -> None:
    text = "Покупатель: 230 или 200\n"
    feat = QAFeature(
        sample_idx=0,
        chat_id="c1",
        input_ids=[1, 10, 11, 12],
        attention_mask=[1, 1, 1, 1],
        offset_mapping=[(0, 0), (12, 15), (16, 19), (20, 23)],
        token_msg_ids=[-1, 0, 0, 0],
        valid_span_mask=[True, True, True, True],
    )
    start_logits = np.array([0.0, 5.0, -2.0, 4.0], dtype=np.float32)
    end_logits = np.array([0.0, 5.0, -2.0, 4.0], dtype=np.float32)

    null_score, cands = decode_window_topk(feat, start_logits, end_logits, text, top_k=3)
    assert null_score == 0.0
    assert cands[0].text == "230"
    assert cands[0].margin == 10.0
    assert cands[0].msg_idx == 0
    assert any(c.text == "200" for c in cands)


def test_candidate_pools_jsonl_roundtrip(tmp_path: Path) -> None:
    pools = [
        DialogueCandidatePool(
            chat_id="42",
            null_score=-1.5,
            cls_logit=2.3,
            candidates=[
                SpanCandidate(
                    chat_id="42",
                    text="12,5к",
                    span_score=4.5,
                    null_score=-1.5,
                    margin=6.0,
                    cls_logit=2.3,
                    char_start=10,
                    char_end=15,
                    msg_idx=0,
                )
            ],
        )
    ]
    path = save_candidate_pools(pools, tmp_path / "pools.jsonl")
    loaded = load_candidate_pools(path)
    assert loaded == pools


def test_parse_russian_price_formats() -> None:
    assert parse_russian_price("12,5к") == 12_500.0
    assert parse_russian_price("3.5млн.") == 3_500_000.0
    assert parse_russian_price("850т") == 850_000.0
    assert parse_russian_price("32тр") == 32_000.0
    assert parse_russian_price("1 500 000") == 1_500_000.0
    assert parse_russian_price("25.000") == 25_000.0
    assert parse_russian_price("шесть сотен") == 600.0
    assert parse_russian_price("полторы тысячи") == 1_500.0
    assert parse_russian_price(NONE_LABEL) is None


def test_text_features_detects_correction_and_buyback() -> None:
    payload = json.dumps(
        [
            {"side": False, "text": "950т могу дать"},
            {"side": False, "text": "Я ошибся хотел 850т"},
        ],
        ensure_ascii=False,
    )
    ctx = build_dialogue_context("1", "Transport", payload)
    f_950 = extract_candidate_text_features(ctx, "950т", other_cand_texts=["950т", "850т"])
    f_850 = extract_candidate_text_features(ctx, "850т", other_cand_texts=["950т", "850т"])
    assert f_950["ctx_correction_after"] == 1.0
    assert f_850["ctx_correction_after"] == 0.0
    assert f_950["is_max_buyer_num"] == 1.0
    assert f_850["is_last_buyer_msg"] == 1.0

    buyback_payload = json.dumps(
        [{"side": False, "text": "Здравствуйте, у вас выкуп авто? Отдам за 90"}],
        ensure_ascii=False,
    )
    ctx_bb = build_dialogue_context("2", "Services", buyback_payload)
    f_bb = extract_candidate_text_features(ctx_bb, "90")
    assert f_bb["dialogue_has_buyback"] == 1.0
    assert f_bb["ctx_buyback_cue"] == 1.0


def test_grouped_folds_keep_duplicate_payloads_together() -> None:
    rows = []
    for i in range(40):
        v = ["Goods", "Transport", "Realty", "Services"][i % 4]
        tgt = "100" if i % 2 == 0 else NONE_LABEL
        payload = json.dumps([{"side": False, "text": f"msg {i // 2}"}])
        rows.append({"chat_id": str(i), "vertical": v, "payload": payload, "target": tgt})
    df = pd.DataFrame(rows)
    folds = make_grouped_stratified_folds(df, n_splits=4, seed=42)
    df["fold"] = folds
    assert (df.groupby("payload")["fold"].nunique() == 1).all()


def test_merge_fold_candidate_pools() -> None:
    p1 = [
        DialogueCandidatePool(
            chat_id="1",
            null_score=-1.0,
            cls_logit=2.0,
            candidates=[SpanCandidate("1", "100", 5.0, -1.0, 6.0, 2.0, 0, 3, 0)],
        )
    ]
    p2 = [
        DialogueCandidatePool(
            chat_id="1",
            null_score=-2.0,
            cls_logit=4.0,
            candidates=[SpanCandidate("1", "100", 6.0, -2.0, 8.0, 4.0, 0, 3, 0)],
        )
    ]
    merged = merge_fold_candidate_pools([p1, p2], top_k=3)
    assert len(merged) == 1
    assert merged[0].top1.text == "100"
    assert merged[0].top1.margin == 7.0


def test_reranker_cv_end_to_end_both_modes(tmp_path: Path) -> None:
    rows = []
    pools_m1: list[DialogueCandidatePool] = []
    pools_m2: list[DialogueCandidatePool] = []
    verticals = ["Goods", "Transport", "Realty", "Services"]

    for i in range(48):
        cid = f"c{i}"
        v = verticals[i % 4]
        is_pos = (i % 3) != 0
        if is_pos:
            text = f"За {100 + i} заберу, а ремонт 30"
            target = str(100 + i)
            cands1 = [
                SpanCandidate(cid, target, 4.0, -2.0, 6.0, 3.0, 3, 6, 0),
                SpanCandidate(cid, "30", -1.0, -2.0, 1.0, 3.0, 20, 22, 0),
            ]
            cands2 = [
                SpanCandidate(cid, target, 3.5, -1.5, 5.0, 2.5, 3, 6, 0),
                SpanCandidate(cid, "30", -0.5, -1.5, 1.0, 2.5, 20, 22, 0),
            ]
        else:
            text = "Дорого, не готов за 500"
            target = NONE_LABEL
            cands1 = [SpanCandidate(cid, "500", -4.0, 2.0, -6.0, -3.0, 19, 22, 0)]
            cands2 = [SpanCandidate(cid, "500", -3.0, 2.0, -5.0, -2.5, 19, 22, 0)]

        rows.append(
            {
                "chat_id": cid,
                "vertical": v,
                "payload": json.dumps([{"side": False, "text": text}], ensure_ascii=False),
                "target": target,
            }
        )
        pools_m1.append(
            DialogueCandidatePool(cid, -2.0 if is_pos else 2.0, 3.0 if is_pos else -3.0, cands1)
        )
        pools_m2.append(
            DialogueCandidatePool(cid, -1.5 if is_pos else 2.0, 2.5 if is_pos else -2.5, cands2)
        )

    df = pd.DataFrame(rows)
    model_pools = {"m1": pools_m1, "m2": pools_m2}

    for mode in ("query_softmax", "factored"):
        cfg = RerankerConfig(
            run_name=f"test_{mode}",
            mode=mode,
            iterations=30,
            n_folds=3,
            early_stopping_rounds=10,
        )
        feat_df = build_candidate_feature_frame(df, model_pools, cfg)
        assert "weighted_prob" in feat_df.columns
        assert (feat_df["candidate_text"] == NONE_LABEL).sum() == len(df)

        summary = run_reranker_cv(
            dialogue_df=df,
            model_pools=model_pools,
            cfg=cfg,
            output_dir=tmp_path / mode,
            log_mlflow=False,
        )
        assert summary["reranker_oof_metrics"]["macro_f1"] > 0.85
