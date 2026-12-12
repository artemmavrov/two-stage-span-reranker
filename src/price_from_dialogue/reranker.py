from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from price_from_dialogue.candidates import load_candidate_pools
from price_from_dialogue.data import load_csv
from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate
from price_from_dialogue.metrics import (
    NONE_LABEL,
    VERTICALS,
    compute_metrics,
    validate_submission,
)
from price_from_dialogue.text_features import (
    DialogueContext,
    build_dialogue_context,
    extract_candidate_text_features,
    parse_russian_price,
)
from price_from_dialogue.tracking import start_run

CAT_FEATURE_NAMES = ("vertical",)
META_COLUMNS = ("chat_id", "vertical", "candidate_text", "is_target", "target")


@dataclass
class RerankerConfig:
    run_name: str = "reranker_catboost"
    experiment_name: str = "price_from_dialogue"
    mode: str = "query_softmax"  # "query_softmax", "factored", "linear_l2", or "prob_ensemble"
    use_residual_baseline: bool = False
    feature_set: str = "full"  # "full" or "compact"
    linear_alpha: float = 500.0
    softmax_temperature: float = 3.0
    model_weights: dict[str, float] = field(default_factory=dict)
    vertical_weights: dict[str, float] = field(
        default_factory=lambda: {
            "Goods": 1.0,
            "Transport": 1.0,
            "Realty": 1.5,
            "Services": 2.5,
        }
    )
    iterations: int = 800
    learning_rate: float = 0.03
    depth: int = 4
    l2_leaf_reg: float = 10.0
    random_strength: float = 1.5
    subsample: float = 0.8
    rsm: float = 0.8
    early_stopping_rounds: int = 80
    n_folds: int = 5
    seed: int = 42
    tune_none_bias: bool = False
    max_candidates_per_dialogue: int = 12

    @classmethod
    def from_yaml(cls, path: Path | str) -> RerankerConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(**raw)


def _softmax_with_none(margins: list[float], temperature: float) -> tuple[list[float], float]:
    """Compute softmax probabilities over [span_1, ..., span_k, NONE] where NONE has margin 0."""
    inv_t = 1.0 / max(temperature, 1e-6)
    logits = np.array([m * inv_t for m in margins] + [0.0], dtype=np.float64)
    logits = np.clip(logits, -60.0, 60.0)
    shifted = logits - np.max(logits)
    exp_v = np.exp(shifted)
    probs = exp_v / np.sum(exp_v)
    return [float(x) for x in probs[:-1]], float(probs[-1])


def _shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for cnt in counts.values():
        if cnt > 0:
            p = cnt / total
            ent -= p * math.log(p)
    return ent


def build_candidate_feature_frame(
    df: pd.DataFrame,
    model_pools: dict[str, list[DialogueCandidatePool]],
    cfg: RerankerConfig,
) -> pd.DataFrame:
    """Build candidate-level tabular dataset (one row per candidate + NONE per dialogue)."""
    model_names = list(model_pools.keys())
    if not model_names:
        raise ValueError("model_pools must contain at least one model.")

    pools_by_model: dict[str, dict[str, DialogueCandidatePool]] = {
        m: {p.chat_id: p for p in pools} for m, pools in model_pools.items()
    }
    raw_weights = {m: float(cfg.model_weights.get(m, 1.0)) for m in model_names}
    w_sum = sum(raw_weights.values()) or 1.0
    norm_weights = {m: w / w_sum for m, w in raw_weights.items()}

    has_target = "target" in df.columns
    rows: list[dict[str, Any]] = []

    for row in df.itertuples(index=False):
        chat_id = str(row.chat_id)
        vertical = str(row.vertical)
        target = str(row.target) if has_target else ""
        ctx: DialogueContext = build_dialogue_context(
            chat_id=chat_id,
            vertical=vertical,
            payload=str(row.payload),
            collapse_media_spam=True,
        )

        # Precompute per-model lookup tables and softmax probabilities.
        per_model_span_map: dict[str, dict[str, tuple[int, SpanCandidate, float]]] = {}
        per_model_none_prob: dict[str, float] = {}
        per_model_top1_margin: dict[str, float] = {}
        per_model_top2_margin: dict[str, float] = {}
        per_model_null_score: dict[str, float] = {}
        per_model_cls_logit: dict[str, float] = {}
        per_model_top1_pred: dict[str, str] = {}
        per_model_top1_raw: dict[str, str] = {}

        cand_score_acc: dict[str, float] = {}
        cand_pref_msg: dict[str, int] = {}

        for m in model_names:
            pool = pools_by_model[m].get(chat_id)
            if pool is None or not pool.candidates:
                per_model_span_map[m] = {}
                per_model_none_prob[m] = 1.0
                per_model_top1_margin[m] = -20.0
                per_model_top2_margin[m] = -25.0
                per_model_null_score[m] = 0.0 if pool is None else float(pool.null_score)
                per_model_cls_logit[m] = (
                    -10.0 if (pool is None or pool.cls_logit is None) else float(pool.cls_logit)
                )
                per_model_top1_pred[m] = NONE_LABEL
                per_model_top1_raw[m] = NONE_LABEL
                continue

            margins = [float(c.margin) for c in pool.candidates]
            span_probs, none_prob = _softmax_with_none(margins, cfg.softmax_temperature)
            per_model_none_prob[m] = none_prob
            per_model_top1_margin[m] = margins[0]
            per_model_top2_margin[m] = margins[1] if len(margins) > 1 else -25.0
            per_model_null_score[m] = float(pool.null_score)
            per_model_cls_logit[m] = 0.0 if pool.cls_logit is None else float(pool.cls_logit)
            per_model_top1_raw[m] = pool.candidates[0].text
            per_model_top1_pred[m] = pool.candidates[0].text if margins[0] > 0.0 else NONE_LABEL

            smap: dict[str, tuple[int, SpanCandidate, float]] = {}
            for rank_idx, (cand, prob) in enumerate(
                zip(pool.candidates, span_probs, strict=True), start=1
            ):
                smap[cand.text] = (rank_idx, cand, prob)
                cand_score_acc[cand.text] = (
                    cand_score_acc.get(cand.text, 0.0) + norm_weights[m] * prob
                )
                if cand.text not in cand_pref_msg and cand.msg_idx is not None:
                    cand_pref_msg[cand.text] = int(cand.msg_idx)
            per_model_span_map[m] = smap

        # Keep top unique span candidates by weighted probability plus explicit NONE.
        sorted_spans = sorted(cand_score_acc.items(), key=lambda kv: kv[1], reverse=True)
        span_texts = [t for t, _ in sorted_spans[: cfg.max_candidates_per_dialogue]]
        all_candidates = span_texts + [NONE_LABEL]

        # Dialogue-level disagreement & confidence statistics.
        pred_votes = Counter(per_model_top1_pred.values())
        raw_votes = Counter(per_model_top1_raw.values())
        top1_margins_list = [per_model_top1_margin[m] for m in model_names]
        none_probs_list = [per_model_none_prob[m] for m in model_names]
        cls_logits_list = [per_model_cls_logit[m] for m in model_names]

        dlg_shared = {
            "dlg_n_span_cands": float(len(span_texts)),
            "dlg_n_unique_top1_preds": float(len(pred_votes)),
            "dlg_n_unique_top1_raw": float(len(raw_votes)),
            "dlg_models_disagree": float(len(pred_votes) > 1),
            "dlg_raw_models_disagree": float(len(raw_votes) > 1),
            "dlg_top1_pred_entropy": _shannon_entropy(pred_votes),
            "dlg_top1_raw_entropy": _shannon_entropy(raw_votes),
            "dlg_none_mean_prob": float(np.mean(none_probs_list)),
            "dlg_none_weighted_prob": float(
                sum(norm_weights[m] * per_model_none_prob[m] for m in model_names)
            ),
            "dlg_none_max_prob": float(np.max(none_probs_list)),
            "dlg_none_min_prob": float(np.min(none_probs_list)),
            "dlg_none_std_prob": float(np.std(none_probs_list)),
            "dlg_top1_margin_mean": float(np.mean(top1_margins_list)),
            "dlg_top1_margin_max": float(np.max(top1_margins_list)),
            "dlg_top1_margin_min": float(np.min(top1_margins_list)),
            "dlg_top1_margin_std": float(np.std(top1_margins_list)),
            "dlg_cls_logit_mean": float(np.mean(cls_logits_list)),
            "dlg_cls_logit_max": float(np.max(cls_logits_list)),
            "dlg_cls_logit_min": float(np.min(cls_logits_list)),
            "dlg_n_models_pred_none": float(pred_votes.get(NONE_LABEL, 0)),
        }

        # Precompute parsed numeric value for each candidate to aggregate same-value votes.
        cand_num_vals: dict[str, float | None] = {
            c: (None if c == NONE_LABEL else parse_russian_price(c)) for c in all_candidates
        }

        # Build candidate rows for this dialogue first to add pool-relative rank/gap features.
        dlg_rows: list[dict[str, Any]] = []
        for cand_text in all_candidates:
            is_none = cand_text == NONE_LABEL
            rec: dict[str, Any] = {
                "chat_id": chat_id,
                "vertical": vertical,
                "candidate_text": cand_text,
                "is_target": int(cand_text == target) if has_target else 0,
                "target": target,
            }
            rec.update(dlg_shared)

            text_feats = extract_candidate_text_features(
                ctx=ctx,
                cand_text=cand_text,
                preferred_msg_idx=cand_pref_msg.get(cand_text),
                other_cand_texts=span_texts,
            )
            rec.update(text_feats)

            probs_m: list[float] = []
            margins_m: list[float] = []
            ranks_m: list[float] = []
            cls_m: list[float] = []
            weighted_prob = 0.0
            n_top1_pred = 0
            n_top1_raw = 0
            n_topk = 0

            for m_idx, m in enumerate(model_names):
                prefix = f"m{m_idx}"
                w = norm_weights[m]
                if is_none:
                    prob = per_model_none_prob[m]
                    margin = -per_model_top1_margin[m]
                    span_score = per_model_null_score[m]
                    cls_l = -per_model_cls_logit[m]
                    is_t1_pred = int(per_model_top1_pred[m] == NONE_LABEL)
                    is_t1_raw = int(per_model_top1_raw[m] == NONE_LABEL)
                    rank = 1.0 if is_t1_pred else 2.0
                    in_tk = 1.0
                    gap_to_top1 = -per_model_top1_margin[m]
                    gap_to_2nd = -per_model_top1_margin[m]
                else:
                    entry = per_model_span_map[m].get(cand_text)
                    if entry is not None:
                        rank_int, sc, prob = entry
                        margin = float(sc.margin)
                        span_score = float(sc.span_score)
                        cls_l = per_model_cls_logit[m]
                        rank = float(rank_int)
                        in_tk = 1.0
                        is_t1_pred = int(per_model_top1_pred[m] == cand_text)
                        is_t1_raw = int(rank_int == 1)
                        gap_to_top1 = margin - per_model_top1_margin[m]
                        gap_to_2nd = (
                            margin - per_model_top2_margin[m] if rank_int == 1 else gap_to_top1
                        )
                    else:
                        prob = 0.0
                        margin = -25.0
                        span_score = -25.0
                        cls_l = per_model_cls_logit[m]
                        rank = 8.0
                        in_tk = 0.0
                        is_t1_pred = 0
                        is_t1_raw = 0
                        gap_to_top1 = -25.0 - per_model_top1_margin[m]
                        gap_to_2nd = -25.0

                rec[f"{prefix}_prob"] = float(prob)
                rec[f"{prefix}_margin"] = float(margin)
                rec[f"{prefix}_span_score"] = float(span_score)
                rec[f"{prefix}_cls_logit"] = float(cls_l)
                rec[f"{prefix}_rank"] = float(rank)
                rec[f"{prefix}_in_topk"] = float(in_tk)
                rec[f"{prefix}_is_top1_pred"] = float(is_t1_pred)
                rec[f"{prefix}_is_top1_raw"] = float(is_t1_raw)
                rec[f"{prefix}_gap_to_top1"] = float(gap_to_top1)
                rec[f"{prefix}_gap_to_2nd"] = float(gap_to_2nd)

                probs_m.append(float(prob))
                margins_m.append(float(margin))
                ranks_m.append(float(rank))
                cls_m.append(float(cls_l))
                weighted_prob += w * float(prob)
                n_top1_pred += is_t1_pred
                n_top1_raw += is_t1_raw
                n_topk += int(in_tk > 0.5)

            n_m = float(len(model_names))
            rec["weighted_prob"] = float(weighted_prob)
            rec["mean_prob"] = float(np.mean(probs_m))
            rec["max_prob"] = float(np.max(probs_m))
            rec["min_prob"] = float(np.min(probs_m))
            rec["std_prob"] = float(np.std(probs_m))
            rec["sum_prob"] = float(np.sum(probs_m))
            rec["mean_margin"] = float(np.mean(margins_m))
            rec["median_margin"] = float(np.median(margins_m))
            rec["max_margin"] = float(np.max(margins_m))
            rec["min_margin"] = float(np.min(margins_m))
            rec["std_margin"] = float(np.std(margins_m))
            rec["mean_rank"] = float(np.mean(ranks_m))
            rec["best_rank"] = float(np.min(ranks_m))
            rec["worst_rank"] = float(np.max(ranks_m))
            rec["mean_cls_logit"] = float(np.mean(cls_m))
            rec["n_models_top1_pred"] = float(n_top1_pred)
            rec["frac_models_top1_pred"] = float(n_top1_pred / n_m)
            rec["n_models_top1_raw"] = float(n_top1_raw)
            rec["frac_models_top1_raw"] = float(n_top1_raw / n_m)
            rec["n_models_topk"] = float(n_topk)
            rec["frac_models_topk"] = float(n_topk / n_m)
            rec["prob_minus_none_prob"] = float(
                weighted_prob - dlg_shared["dlg_none_weighted_prob"]
            )
            dlg_rows.append(rec)

        # Add pool-relative ranking & same-numeric-value aggregation features.
        w_probs = [r["weighted_prob"] for r in dlg_rows]
        sorted_w = sorted(w_probs, reverse=True)
        best_wp = sorted_w[0]
        second_wp = sorted_w[1] if len(sorted_w) > 1 else 0.0
        span_wps = [r["weighted_prob"] for r in dlg_rows if r["candidate_text"] != NONE_LABEL]
        best_span_wp = max(span_wps) if span_wps else 0.0
        second_span_wp = sorted(span_wps, reverse=True)[1] if len(span_wps) > 1 else 0.0

        order_idx = np.argsort([-r["weighted_prob"] for r in dlg_rows])
        rank_map = {int(idx): rank + 1 for rank, idx in enumerate(order_idx)}

        for idx, r in enumerate(dlg_rows):
            wp = r["weighted_prob"]
            r["pool_prob_rank"] = float(rank_map[idx])
            r["pool_prob_gap_to_best"] = float(wp - best_wp)
            r["pool_prob_gap_to_2nd"] = float(wp - second_wp)
            r["pool_span_prob_gap_to_best"] = float(wp - best_span_wp)
            r["pool_span_prob_gap_to_2nd"] = float(wp - second_span_wp)
            r["dlg_best_span_weighted_prob"] = float(best_span_wp)

            c_val = cand_num_vals[r["candidate_text"]]
            if c_val is not None and c_val > 0:
                same_val_rows = [
                    other
                    for other in dlg_rows
                    if other["candidate_text"] != NONE_LABEL
                    and cand_num_vals[other["candidate_text"]] is not None
                    and abs(cand_num_vals[other["candidate_text"]] - c_val)
                    <= 1e-6 * max(c_val, 1.0)
                ]
                r["same_val_prob_sum"] = float(sum(x["weighted_prob"] for x in same_val_rows))
                r["same_val_top1_votes"] = float(
                    sum(x["n_models_top1_pred"] for x in same_val_rows)
                )
                r["is_best_prob_for_same_val"] = float(
                    wp >= max(x["weighted_prob"] for x in same_val_rows) - 1e-9
                )
            else:
                r["same_val_prob_sum"] = float(wp)
                r["same_val_top1_votes"] = float(r["n_models_top1_pred"])
                r["is_best_prob_for_same_val"] = 1.0

        rows.extend(dlg_rows)

    return pd.DataFrame(rows)


def get_feature_columns(feat_df: pd.DataFrame, feature_set: str = "full") -> list[str]:
    all_cols = [c for c in feat_df.columns if c not in META_COLUMNS]
    if feature_set != "compact":
        return all_cols
    drop_suffixes = (
        "_span_score",
        "_cls_logit",
        "_in_topk",
        "_is_top1_raw",
        "_gap_to_top1",
        "_gap_to_2nd",
    )
    compact: list[str] = []
    for c in all_cols:
        if c.startswith("m") and c[1:2].isdigit() and c.endswith(drop_suffixes):
            continue
        compact.append(c)
    return compact


def _residual_baseline(feat_df: pd.DataFrame) -> np.ndarray:
    probs = np.clip(feat_df["weighted_prob"].to_numpy(dtype=np.float64), 1e-6, 1.0)
    return np.log(probs)


def _make_group_weights(feat_df: pd.DataFrame, vertical_weights: dict[str, float]) -> np.ndarray:
    return np.array(
        [float(vertical_weights.get(str(v), 1.0)) for v in feat_df["vertical"]],
        dtype=np.float64,
    )


def _filter_trainable_groups(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Drop dialogues where none of the candidates matches the ground-truth label."""
    grp_sums = feat_df.groupby("chat_id", sort=False)["is_target"].transform("sum")
    return feat_df[grp_sums == 1].reset_index(drop=True)


def _select_predictions_from_scores(
    feat_df: pd.DataFrame,
    scores: np.ndarray,
    chat_ids: list[str],
    none_bias: float = 0.0,
) -> list[str]:
    work = pd.DataFrame(
        {
            "chat_id": feat_df["chat_id"].values,
            "candidate_text": feat_df["candidate_text"].values,
            "score": scores
            + np.where(feat_df["candidate_text"].values == NONE_LABEL, none_bias, 0.0),
        }
    )
    idx_max = work.groupby("chat_id", sort=False)["score"].idxmax()
    best_map = dict(
        zip(work.loc[idx_max, "chat_id"], work.loc[idx_max, "candidate_text"], strict=True)
    )
    return [best_map.get(cid, NONE_LABEL) for cid in chat_ids]


def _tune_none_bias(
    feat_df: pd.DataFrame,
    scores: np.ndarray,
    dialogue_df: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    chat_ids = list(dialogue_df["chat_id"].astype(str))
    verticals = list(dialogue_df["vertical"])
    targets = list(dialogue_df["target"])

    grid = np.unique(np.concatenate([np.linspace(-2.5, 2.5, 51), np.array([0.0])]))
    best_bias = 0.0
    best_preds = _select_predictions_from_scores(feat_df, scores, chat_ids, none_bias=0.0)
    best_metrics, _ = compute_metrics(verticals, targets, best_preds)

    for bias in grid:
        preds = _select_predictions_from_scores(feat_df, scores, chat_ids, none_bias=float(bias))
        metrics, _ = compute_metrics(verticals, targets, preds)
        if metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_metrics = metrics
            best_bias = float(bias)
    return best_bias, best_metrics


def _fit_query_softmax_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: RerankerConfig,
    seed: int,
) -> tuple[CatBoostRanker, np.ndarray]:
    tr_clean = _filter_trainable_groups(train_df)
    va_clean = _filter_trainable_groups(val_df)

    cat_indices = [feature_cols.index(c) for c in CAT_FEATURE_NAMES if c in feature_cols]
    tr_base = _residual_baseline(tr_clean) if cfg.use_residual_baseline else None
    va_eval_base = _residual_baseline(va_clean) if cfg.use_residual_baseline else None
    va_pred_base = _residual_baseline(val_df) if cfg.use_residual_baseline else None

    tr_pool = Pool(
        data=tr_clean[feature_cols],
        label=tr_clean["is_target"].astype(np.float32),
        group_id=tr_clean["chat_id"].astype(str),
        weight=_make_group_weights(tr_clean, cfg.vertical_weights),
        cat_features=cat_indices,
        baseline=tr_base,
    )
    va_pool_eval = Pool(
        data=va_clean[feature_cols],
        label=va_clean["is_target"].astype(np.float32),
        group_id=va_clean["chat_id"].astype(str),
        weight=_make_group_weights(va_clean, cfg.vertical_weights),
        cat_features=cat_indices,
        baseline=va_eval_base,
    )
    va_pool_pred = Pool(
        data=val_df[feature_cols],
        group_id=val_df["chat_id"].astype(str),
        cat_features=cat_indices,
        baseline=va_pred_base,
    )

    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=cfg.iterations,
        learning_rate=cfg.learning_rate,
        depth=cfg.depth,
        l2_leaf_reg=cfg.l2_leaf_reg,
        random_strength=cfg.random_strength,
        subsample=cfg.subsample,
        rsm=cfg.rsm,
        random_seed=seed,
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(tr_pool, eval_set=va_pool_eval, use_best_model=True)
    val_scores = np.asarray(model.predict(va_pool_pred), dtype=np.float64)
    return model, val_scores


def _fit_factored_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: RerankerConfig,
    seed: int,
) -> tuple[tuple[CatBoostRanker, CatBoostClassifier], np.ndarray]:
    cat_indices = [feature_cols.index(c) for c in CAT_FEATURE_NAMES if c in feature_cols]

    # Stage 2A: Span ranker trained on positive dialogues with recoverable span candidates.
    tr_spans = train_df[train_df["candidate_text"] != NONE_LABEL].copy()
    tr_spans = _filter_trainable_groups(tr_spans)
    tr_span_counts = tr_spans.groupby("chat_id")["candidate_text"].transform("count")
    tr_spans_multi = tr_spans[tr_span_counts >= 2].reset_index(drop=True)
    if len(tr_spans_multi) < 20:
        tr_spans_multi = tr_spans

    va_spans = val_df[val_df["candidate_text"] != NONE_LABEL].copy()
    va_spans_clean = _filter_trainable_groups(va_spans)

    span_tr_pool = Pool(
        data=tr_spans_multi[feature_cols],
        label=tr_spans_multi["is_target"].astype(np.float32),
        group_id=tr_spans_multi["chat_id"].astype(str),
        weight=_make_group_weights(tr_spans_multi, cfg.vertical_weights),
        cat_features=cat_indices,
    )
    span_va_pool = Pool(
        data=va_spans_clean[feature_cols],
        label=va_spans_clean["is_target"].astype(np.float32),
        group_id=va_spans_clean["chat_id"].astype(str),
        weight=_make_group_weights(va_spans_clean, cfg.vertical_weights),
        cat_features=cat_indices,
    )
    span_ranker = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=cfg.iterations,
        learning_rate=cfg.learning_rate,
        depth=cfg.depth,
        l2_leaf_reg=cfg.l2_leaf_reg,
        random_strength=cfg.random_strength,
        subsample=cfg.subsample,
        rsm=cfg.rsm,
        random_seed=seed,
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose=False,
        allow_writing_files=False,
    )
    span_ranker.fit(span_tr_pool, eval_set=span_va_pool, use_best_model=True)

    # Pick top span candidate per dialogue for both train and val using span_ranker.
    def _pick_top_spans(part_df: pd.DataFrame) -> pd.DataFrame:
        spans_only = part_df[part_df["candidate_text"] != NONE_LABEL].copy()
        if len(spans_only) == 0:
            return spans_only
        s_pool = Pool(
            data=spans_only[feature_cols],
            group_id=spans_only["chat_id"].astype(str),
            cat_features=cat_indices,
        )
        raw_s = np.asarray(span_ranker.predict(s_pool), dtype=np.float64)
        spans_only["span_ranker_score"] = raw_s
        idx_best = spans_only.groupby("chat_id", sort=False)["span_ranker_score"].idxmax()
        return spans_only.loc[idx_best].reset_index(drop=True)

    tr_top = _pick_top_spans(train_df)
    va_top = _pick_top_spans(val_df)
    gate_cols = feature_cols + ["span_ranker_score"]
    gate_cat_idx = [gate_cols.index(c) for c in CAT_FEATURE_NAMES if c in gate_cols]

    # Stage 2B: Binary Accept/Reject Gate on winning span candidate.
    gate_tr_pool = Pool(
        data=tr_top[gate_cols],
        label=tr_top["is_target"].astype(int),
        weight=_make_group_weights(tr_top, cfg.vertical_weights),
        cat_features=gate_cat_idx,
    )
    gate_va_pool = Pool(
        data=va_top[gate_cols],
        label=va_top["is_target"].astype(int),
        weight=_make_group_weights(va_top, cfg.vertical_weights),
        cat_features=gate_cat_idx,
    )
    accept_gate = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=cfg.iterations,
        learning_rate=cfg.learning_rate,
        depth=cfg.depth,
        l2_leaf_reg=cfg.l2_leaf_reg,
        random_strength=cfg.random_strength,
        subsample=cfg.subsample,
        rsm=cfg.rsm,
        random_seed=seed + 100,
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose=False,
        allow_writing_files=False,
    )
    accept_gate.fit(gate_tr_pool, eval_set=gate_va_pool, use_best_model=True)

    # Convert factored predictions into unified candidate scores over val_df rows.
    va_probs = accept_gate.predict_proba(gate_va_pool)[:, 1]
    va_logits = np.log(np.clip(va_probs, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - va_probs, 1e-6, 1.0))
    top_cand_by_chat = dict(zip(va_top["chat_id"], va_top["candidate_text"], strict=True))
    top_logit_by_chat = dict(zip(va_top["chat_id"], va_logits, strict=True))

    val_scores = np.full(len(val_df), -100.0, dtype=np.float64)
    for row_i, (cid, ctext) in enumerate(
        zip(val_df["chat_id"].values, val_df["candidate_text"].values, strict=True)
    ):
        if ctext == NONE_LABEL:
            val_scores[row_i] = 0.0
        elif top_cand_by_chat.get(cid) == ctext:
            val_scores[row_i] = float(top_logit_by_chat[cid])
    return (span_ranker, accept_gate), val_scores


def _build_linear_matrix(feat_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    num_cols = [c for c in feature_cols if c not in CAT_FEATURE_NAMES]
    x_df = feat_df[num_cols].copy()
    for v in VERTICALS:
        is_v = (feat_df["vertical"] == v).astype(np.float64)
        x_df[f"v_{v}_none"] = is_v * feat_df["is_none"].astype(np.float64)
        if "m0_prob" in feat_df.columns:
            x_df[f"v_{v}_m0"] = is_v * feat_df["m0_prob"].astype(np.float64)
    return x_df.to_numpy(dtype=np.float64)


def _fit_linear_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    cfg: RerankerConfig,
) -> tuple[Pipeline, np.ndarray]:
    x_tr = _build_linear_matrix(train_df, feature_cols)
    y_tr = train_df["is_target"].to_numpy(dtype=int)
    w_tr = _make_group_weights(train_df, cfg.vertical_weights)
    x_va = _build_linear_matrix(val_df, feature_cols)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0 / max(cfg.linear_alpha, 1e-6), max_iter=1000),
    )
    clf.fit(x_tr, y_tr, logisticregression__sample_weight=w_tr)
    va_scores = np.asarray(clf.decision_function(x_va), dtype=np.float64)
    return clf, va_scores


def predict_with_models(
    feat_df: pd.DataFrame,
    models: list[Any],
    feature_cols: list[str],
    mode: str,
    use_residual_baseline: bool = False,
) -> np.ndarray:
    """Average candidate scores across a list of fold models."""
    cat_indices = [feature_cols.index(c) for c in CAT_FEATURE_NAMES if c in feature_cols]
    accum = np.zeros(len(feat_df), dtype=np.float64)

    if mode == "prob_ensemble":
        return feat_df["weighted_prob"].to_numpy(dtype=np.float64)

    if mode == "linear_l2":
        x = _build_linear_matrix(feat_df, feature_cols)
        for m in models:
            accum += np.asarray(m.decision_function(x), dtype=np.float64)
        return accum / max(len(models), 1)

    if mode == "query_softmax":
        base = _residual_baseline(feat_df) if use_residual_baseline else None
        pool = Pool(
            data=feat_df[feature_cols],
            group_id=feat_df["chat_id"].astype(str),
            cat_features=cat_indices,
            baseline=base,
        )
        for m in models:
            accum += np.asarray(m.predict(pool), dtype=np.float64)
        return accum / max(len(models), 1)

    # Factored mode: average span ranker scores first, pick top span, then average gate logits.
    spans_only = feat_df[feat_df["candidate_text"] != NONE_LABEL].copy()
    if len(spans_only) == 0:
        return np.where(feat_df["candidate_text"].values == NONE_LABEL, 0.0, -100.0)

    s_pool = Pool(
        data=spans_only[feature_cols],
        group_id=spans_only["chat_id"].astype(str),
        cat_features=cat_indices,
    )
    span_scores = np.zeros(len(spans_only), dtype=np.float64)
    for span_ranker, _ in models:
        span_scores += np.asarray(span_ranker.predict(s_pool), dtype=np.float64)
    span_scores /= max(len(models), 1)
    spans_only["span_ranker_score"] = span_scores

    idx_best = spans_only.groupby("chat_id", sort=False)["span_ranker_score"].idxmax()
    top_df = spans_only.loc[idx_best].reset_index(drop=True)
    gate_cols = feature_cols + ["span_ranker_score"]
    gate_cat_idx = [gate_cols.index(c) for c in CAT_FEATURE_NAMES if c in gate_cols]
    g_pool = Pool(data=top_df[gate_cols], cat_features=gate_cat_idx)

    gate_logits = np.zeros(len(top_df), dtype=np.float64)
    for _, accept_gate in models:
        probs = accept_gate.predict_proba(g_pool)[:, 1]
        gate_logits += np.log(np.clip(probs, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - probs, 1e-6, 1.0))
    gate_logits /= max(len(models), 1)

    top_cand_by_chat = dict(zip(top_df["chat_id"], top_df["candidate_text"], strict=True))
    top_logit_by_chat = dict(zip(top_df["chat_id"], gate_logits, strict=True))

    scores = np.full(len(feat_df), -100.0, dtype=np.float64)
    for row_i, (cid, ctext) in enumerate(
        zip(feat_df["chat_id"].values, feat_df["candidate_text"].values, strict=True)
    ):
        if ctext == NONE_LABEL:
            scores[row_i] = 0.0
        elif top_cand_by_chat.get(cid) == ctext:
            scores[row_i] = float(top_logit_by_chat[cid])
    return scores


def paired_bootstrap_delta(
    verticals: list[str],
    targets: list[str],
    preds_a: list[str],
    preds_b: list[str],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Stratified paired bootstrap for delta macro_f1 (preds_a - preds_b)."""
    rng = np.random.default_rng(seed)
    v_arr = np.asarray(verticals)
    t_arr = np.asarray(targets)
    a_arr = np.asarray(preds_a)
    b_arr = np.asarray(preds_b)

    t_pos = t_arr != NONE_LABEL
    a_pos = a_arr != NONE_LABEL
    b_pos = b_arr != NONE_LABEL
    a_cor = t_pos & a_pos & (a_arr == t_arr)
    b_cor = t_pos & b_pos & (b_arr == t_arr)

    deltas = np.zeros(n_resamples, dtype=np.float64)
    for v in VERTICALS:
        idx = np.flatnonzero(v_arr == v)
        n = len(idx)
        tp = t_pos[idx].astype(np.int32)
        ap = a_pos[idx].astype(np.int32)
        bp = b_pos[idx].astype(np.int32)
        ac = a_cor[idx].astype(np.int32)
        bc = b_cor[idx].astype(np.int32)

        # Draw resamples in chunks to keep memory compact.
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            end = min(start + chunk, n_resamples)
            samples = rng.integers(0, n, size=(end - start, n))
            t_sum = tp[samples].sum(axis=1)
            a_p = ap[samples].sum(axis=1)
            b_p = bp[samples].sum(axis=1)
            a_c = ac[samples].sum(axis=1)
            b_c = bc[samples].sum(axis=1)
            f1_a = np.where((a_p + t_sum) > 0, 2.0 * a_c / (a_p + t_sum), 1.0)
            f1_b = np.where((b_p + t_sum) > 0, 2.0 * b_c / (b_p + t_sum), 1.0)
            deltas[start:end] += (f1_a - f1_b) / len(VERTICALS)

    return {
        "delta_mean": float(np.mean(deltas)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float(np.mean(deltas > 0.0)),
    }


def compute_baselines_from_frame(
    dialogue_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    model_names: list[str],
) -> dict[str, tuple[list[str], dict[str, float]]]:
    """Compute single-model, probability ensemble, majority vote, and oracle baselines."""
    chat_ids = list(dialogue_df["chat_id"].astype(str))
    verticals = list(dialogue_df["vertical"])
    targets = list(dialogue_df["target"])

    results: dict[str, tuple[list[str], dict[str, float]]] = {}

    # 1. Each individual Stage-1 model (threshold 0).
    for m_idx, m_name in enumerate(model_names):
        col = f"m{m_idx}_is_top1_pred"
        preds = _select_predictions_from_scores(
            feat_df, feat_df[col].to_numpy(dtype=np.float64), chat_ids
        )
        metrics, _ = compute_metrics(verticals, targets, preds)
        results[f"single:{m_name}"] = (preds, metrics)

    # 2. Unsupervised Top-K weighted probability ensemble.
    prob_preds = _select_predictions_from_scores(
        feat_df, feat_df["weighted_prob"].to_numpy(dtype=np.float64), chat_ids
    )
    prob_metrics, _ = compute_metrics(verticals, targets, prob_preds)
    results["prob_ensemble_topk"] = (prob_preds, prob_metrics)

    # 3. Majority vote (ties broken by weighted_prob).
    maj_scores = feat_df["n_models_top1_pred"].to_numpy(dtype=np.float64) * 10.0 + feat_df[
        "weighted_prob"
    ].to_numpy(dtype=np.float64)
    maj_preds = _select_predictions_from_scores(feat_df, maj_scores, chat_ids)
    maj_metrics, _ = compute_metrics(verticals, targets, maj_preds)
    results["majority_vote"] = (maj_preds, maj_metrics)

    # 4. Oracle Top-K diagnostic ceiling (uses target to pick if present, else NONE).
    oracle_scores = feat_df["is_target"].to_numpy(dtype=np.float64) * 10.0 + np.where(
        feat_df["candidate_text"].values == NONE_LABEL, 1.0, 0.0
    )
    oracle_preds = _select_predictions_from_scores(feat_df, oracle_scores, chat_ids)
    oracle_metrics, _ = compute_metrics(verticals, targets, oracle_preds)
    results["oracle_topk"] = (oracle_preds, oracle_metrics)

    return results


def compute_multi_number_slice_accuracy(
    dialogue_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    preds: list[str],
) -> dict[str, float]:
    """Measure exact-match accuracy on positive dialogues with 1 vs >=2 distinct buyer numbers."""
    dlg_num_flag = (
        feat_df.groupby("chat_id", sort=False)["has_multiple_buyer_nums"].first().to_dict()
    )
    multi_tot = multi_ok = single_tot = single_ok = 0
    for cid, tgt, pred in zip(
        dialogue_df["chat_id"].astype(str), dialogue_df["target"], preds, strict=True
    ):
        if tgt == NONE_LABEL:
            continue
        is_multi = dlg_num_flag.get(cid, 0.0) >= 0.5
        if is_multi:
            multi_tot += 1
            multi_ok += int(pred == tgt)
        else:
            single_tot += 1
            single_ok += int(pred == tgt)
    return {
        "pos_multi_num_total": float(multi_tot),
        "pos_multi_num_acc": float(multi_ok / max(multi_tot, 1)),
        "pos_single_num_total": float(single_tot),
        "pos_single_num_acc": float(single_ok / max(single_tot, 1)),
    }


def run_reranker_cv(
    dialogue_df: pd.DataFrame,
    model_pools: dict[str, list[DialogueCandidatePool]],
    cfg: RerankerConfig,
    output_dir: Path,
    test_df: pd.DataFrame | None = None,
    test_model_pools: dict[str, list[DialogueCandidatePool]] | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train & evaluate CatBoost candidate reranker via strict stratified K-fold CV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(model_pools.keys())
    feat_df = build_candidate_feature_frame(dialogue_df, model_pools, cfg)
    feature_cols = get_feature_columns(feat_df, feature_set=cfg.feature_set)

    chat_ids = list(dialogue_df["chat_id"].astype(str))
    verticals = list(dialogue_df["vertical"])
    targets = list(dialogue_df["target"])

    baselines = compute_baselines_from_frame(dialogue_df, feat_df, model_names)

    strat_key = (
        dialogue_df["vertical"].astype(str)
        + "_"
        + (dialogue_df["target"] != NONE_LABEL).astype(int).astype(str)
    )
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    oof_scores = np.zeros(len(feat_df), dtype=np.float64)
    fold_models: list[Any] = []
    fold_biases: list[float] = []
    feat_imp_accum = np.zeros(len(feature_cols), dtype=np.float64)
    oof_preds_tuned_map: dict[str, str] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(dialogue_df, strat_key)):
        tr_ids = set(dialogue_df.iloc[tr_idx]["chat_id"].astype(str))
        va_ids = set(dialogue_df.iloc[va_idx]["chat_id"].astype(str))
        tr_mask = feat_df["chat_id"].isin(tr_ids).to_numpy()
        va_mask = feat_df["chat_id"].isin(va_ids).to_numpy()

        tr_feat = feat_df[tr_mask].reset_index(drop=True)
        va_feat = feat_df[va_mask].reset_index(drop=True)

        if cfg.mode == "query_softmax":
            model, va_scores = _fit_query_softmax_fold(
                tr_feat, va_feat, feature_cols, cfg, seed=cfg.seed + fold_idx
            )
            feat_imp_accum += np.asarray(
                model.get_feature_importance(type="PredictionValuesChange"),
                dtype=np.float64,
            )
        elif cfg.mode == "factored":
            model, va_scores = _fit_factored_fold(
                tr_feat, va_feat, feature_cols, cfg, seed=cfg.seed + fold_idx
            )
            span_ranker, _ = model
            feat_imp_accum += np.asarray(
                span_ranker.get_feature_importance(type="PredictionValuesChange"),
                dtype=np.float64,
            )
        elif cfg.mode == "linear_l2":
            model, va_scores = _fit_linear_fold(tr_feat, va_feat, feature_cols, cfg)
            coef = np.abs(model.named_steps["logisticregression"].coef_[0])
            num_count = len([c for c in feature_cols if c not in CAT_FEATURE_NAMES])
            for fi, col in enumerate(feature_cols):
                if col not in CAT_FEATURE_NAMES:
                    idx_num = [c for c in feature_cols if c not in CAT_FEATURE_NAMES].index(col)
                    if idx_num < num_count:
                        feat_imp_accum[fi] += float(coef[idx_num])
        elif cfg.mode == "prob_ensemble":
            model = None
            va_scores = va_feat["weighted_prob"].to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"Unknown reranker mode: {cfg.mode!r}")

        print(f"[{cfg.run_name}] finished fold {fold_idx + 1}/{cfg.n_folds}", flush=True)

        oof_scores[va_mask] = va_scores
        fold_models.append(model)

        if cfg.tune_none_bias:
            tr_scores = predict_with_models(
                tr_feat,
                [model],
                feature_cols,
                cfg.mode,
                use_residual_baseline=cfg.use_residual_baseline,
            )
            tr_dlg_df = dialogue_df.iloc[tr_idx].reset_index(drop=True)
            bias, _ = _tune_none_bias(tr_feat, tr_scores, tr_dlg_df)
            fold_biases.append(bias)
            va_cids = list(dialogue_df.iloc[va_idx]["chat_id"].astype(str))
            va_preds_f = _select_predictions_from_scores(
                va_feat, va_scores, va_cids, none_bias=bias
            )
            for cid, p in zip(va_cids, va_preds_f, strict=True):
                oof_preds_tuned_map[cid] = p
        else:
            fold_biases.append(0.0)

    oof_preds_raw = _select_predictions_from_scores(feat_df, oof_scores, chat_ids, none_bias=0.0)
    oof_metrics, oof_stats = compute_metrics(verticals, targets, oof_preds_raw)

    if cfg.tune_none_bias:
        oof_preds_tuned = [oof_preds_tuned_map[cid] for cid in chat_ids]
        oof_tuned_metrics, _ = compute_metrics(verticals, targets, oof_preds_tuned)
    else:
        oof_preds_tuned = oof_preds_raw
        oof_tuned_metrics = oof_metrics

    # Compare against strongest single model and unsupervised prob ensemble.
    best_single_key = max(
        (k for k in baselines if k.startswith("single:")),
        key=lambda k: baselines[k][1]["macro_f1"],
    )
    boot_vs_single = paired_bootstrap_delta(
        verticals, targets, oof_preds_raw, baselines[best_single_key][0], seed=cfg.seed
    )
    boot_vs_prob = paired_bootstrap_delta(
        verticals, targets, oof_preds_raw, baselines["prob_ensemble_topk"][0], seed=cfg.seed
    )

    slice_reranker = compute_multi_number_slice_accuracy(dialogue_df, feat_df, oof_preds_raw)
    slice_single = compute_multi_number_slice_accuracy(
        dialogue_df, feat_df, baselines[best_single_key][0]
    )
    slice_prob = compute_multi_number_slice_accuracy(
        dialogue_df, feat_df, baselines["prob_ensemble_topk"][0]
    )

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": feat_imp_accum / max(len(fold_models), 1),
        }
    ).sort_values("importance", ascending=False)
    imp_path = output_dir / "feature_importance.csv"
    imp_df.to_csv(imp_path, index=False, encoding="utf-8")

    val_pred_df = pd.DataFrame(
        {
            "chat_id": chat_ids,
            "vertical": verticals,
            "target": targets,
            "pred": oof_preds_raw,
            "pred_prob_ensemble": baselines["prob_ensemble_topk"][0],
            "pred_best_single": baselines[best_single_key][0],
        }
    )
    val_pred_path = output_dir / "val_predictions.csv"
    val_pred_df.to_csv(val_pred_path, index=False, encoding="utf-8")

    val_err_path = output_dir / "val_errors.csv"
    val_pred_df[val_pred_df["target"] != val_pred_df["pred"]].to_csv(
        val_err_path, index=False, encoding="utf-8"
    )

    answer_path: Path | None = None
    test_pos_rate: float | None = None
    if test_df is not None and test_model_pools is not None:
        test_feat_df = build_candidate_feature_frame(test_df, test_model_pools, cfg)
        test_scores = predict_with_models(
            test_feat_df,
            fold_models,
            feature_cols,
            cfg.mode,
            use_residual_baseline=cfg.use_residual_baseline,
        )
        mean_bias = float(np.mean(fold_biases)) if cfg.tune_none_bias else 0.0
        test_cids = list(test_df["chat_id"].astype(str))
        test_preds = _select_predictions_from_scores(
            test_feat_df, test_scores, test_cids, none_bias=mean_bias
        )
        sub_df = pd.DataFrame({"chat_id": test_cids, "target_price": test_preds})
        validate_submission(sub_df, test_df)
        answer_path = output_dir / "answer.csv"
        sub_df.to_csv(answer_path, index=False, encoding="utf-8")
        test_pos_rate = float((sub_df["target_price"] != NONE_LABEL).mean())

    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "mode": cfg.mode,
        "models": model_names,
        "n_features": len(feature_cols),
        "reranker_oof_metrics": oof_metrics,
        "reranker_oof_tuned_metrics": oof_tuned_metrics,
        "mean_fold_none_bias": float(np.mean(fold_biases)),
        "per_vertical_stats": {v: asdict(st) for v, st in oof_stats.items()},
        "baselines": {k: m for k, (_, m) in baselines.items()},
        "best_single_model": best_single_key,
        "bootstrap_vs_best_single": boot_vs_single,
        "bootstrap_vs_prob_ensemble": boot_vs_prob,
        "multi_number_slice": {
            "reranker": slice_reranker,
            "best_single": slice_single,
            "prob_ensemble": slice_prob,
        },
        "top_15_features": imp_df.head(15).to_dict(orient="records"),
        "test_positive_rate": test_pos_rate,
    }
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cfg_path = output_dir / "resolved_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    if log_mlflow:
        params: dict[str, Any] = {
            "mode": cfg.mode,
            "use_residual_baseline": cfg.use_residual_baseline,
            "feature_set": cfg.feature_set,
            "models": ",".join(model_names),
            "n_models": len(model_names),
            "n_features": len(feature_cols),
            "softmax_temperature": cfg.softmax_temperature,
            "iterations": cfg.iterations,
            "learning_rate": cfg.learning_rate,
            "depth": cfg.depth,
            "l2_leaf_reg": cfg.l2_leaf_reg,
            "random_strength": cfg.random_strength,
            "subsample": cfg.subsample,
            "rsm": cfg.rsm,
            "n_folds": cfg.n_folds,
            "seed": cfg.seed,
            "tune_none_bias": cfg.tune_none_bias,
            **{f"weight_{k}": v for k, v in cfg.vertical_weights.items()},
        }
        with start_run(
            run_name=cfg.run_name,
            experiment_name=cfg.experiment_name,
            params=params,
            tags={"task": "candidate_reranker", "reranker_mode": cfg.mode},
        ):
            mlflow.log_metrics(oof_metrics)
            mlflow.log_metrics(
                {
                    "delta_vs_best_single": boot_vs_single["delta_mean"],
                    "ci_low_vs_best_single": boot_vs_single["ci_low"],
                    "ci_high_vs_best_single": boot_vs_single["ci_high"],
                    "delta_vs_prob_ensemble": boot_vs_prob["delta_mean"],
                    "ci_low_vs_prob_ensemble": boot_vs_prob["ci_low"],
                    "ci_high_vs_prob_ensemble": boot_vs_prob["ci_high"],
                    "prob_ensemble_macro_f1": baselines["prob_ensemble_topk"][1]["macro_f1"],
                    "oracle_topk_macro_f1": baselines["oracle_topk"][1]["macro_f1"],
                    "pos_multi_num_acc": slice_reranker["pos_multi_num_acc"],
                    "pos_single_num_acc": slice_reranker["pos_single_num_acc"],
                }
            )
            if test_pos_rate is not None:
                mlflow.log_metric("test_positive_rate", test_pos_rate)
            for v, st in oof_stats.items():
                mlflow.log_metrics(
                    {
                        f"fp_on_none_{v}": float(st.fp_on_none),
                        f"wrong_span_{v}": float(st.wrong_span_on_pos),
                        f"missed_pos_{v}": float(st.missed_pos),
                    }
                )
            for artifact in (cfg_path, summary_path, imp_path, val_pred_path, val_err_path):
                mlflow.log_artifact(str(artifact))
            if answer_path is not None:
                mlflow.log_artifact(str(answer_path))

    return summary


def train_reranker_oof_to_val(
    train_df: pd.DataFrame,
    train_oof_pools: dict[str, list[DialogueCandidatePool]],
    val_df: pd.DataFrame,
    val_model_pools: dict[str, list[DialogueCandidatePool]],
    cfg: RerankerConfig,
    output_dir: Path,
    test_df: pd.DataFrame | None = None,
    test_model_pools: dict[str, list[DialogueCandidatePool]] | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train K-fold CatBoost reranker on train OOF candidates and evaluate on holdout val."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(train_oof_pools.keys())
    tr_feat_all = build_candidate_feature_frame(train_df, train_oof_pools, cfg)
    va_feat_all = build_candidate_feature_frame(val_df, val_model_pools, cfg)
    feature_cols = get_feature_columns(tr_feat_all, feature_set=cfg.feature_set)

    strat_key = (
        train_df["vertical"].astype(str)
        + "_"
        + (train_df["target"] != NONE_LABEL).astype(int).astype(str)
    )
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    oof_scores = np.zeros(len(tr_feat_all), dtype=np.float64)
    fold_models: list[Any] = []
    feat_imp_accum = np.zeros(len(feature_cols), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(train_df, strat_key)):
        tr_ids = set(train_df.iloc[tr_idx]["chat_id"].astype(str))
        va_ids = set(train_df.iloc[va_idx]["chat_id"].astype(str))
        tr_feat = tr_feat_all[tr_feat_all["chat_id"].isin(tr_ids)].reset_index(drop=True)
        va_mask = tr_feat_all["chat_id"].isin(va_ids).to_numpy()
        va_feat = tr_feat_all[va_mask].reset_index(drop=True)

        if cfg.mode == "query_softmax":
            model, va_scores = _fit_query_softmax_fold(
                tr_feat, va_feat, feature_cols, cfg, seed=cfg.seed + fold_idx
            )
            feat_imp_accum += np.asarray(
                model.get_feature_importance(type="PredictionValuesChange"),
                dtype=np.float64,
            )
        elif cfg.mode == "factored":
            model, va_scores = _fit_factored_fold(
                tr_feat, va_feat, feature_cols, cfg, seed=cfg.seed + fold_idx
            )
            span_ranker, _ = model
            feat_imp_accum += np.asarray(
                span_ranker.get_feature_importance(type="PredictionValuesChange"),
                dtype=np.float64,
            )
        elif cfg.mode == "linear_l2":
            model, va_scores = _fit_linear_fold(tr_feat, va_feat, feature_cols, cfg)
        elif cfg.mode == "prob_ensemble":
            model = None
            va_scores = va_feat["weighted_prob"].to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"Unknown reranker mode: {cfg.mode!r}")
        oof_scores[va_mask] = va_scores
        fold_models.append(model)

    tr_cids = list(train_df["chat_id"].astype(str))
    oof_preds = _select_predictions_from_scores(tr_feat_all, oof_scores, tr_cids, none_bias=0.0)
    train_oof_metrics, _ = compute_metrics(
        list(train_df["vertical"]), list(train_df["target"]), oof_preds
    )
    none_bias = 0.0
    if cfg.tune_none_bias:
        none_bias, _ = _tune_none_bias(tr_feat_all, oof_scores, train_df)

    # Evaluate cleanly on untouched holdout val.
    val_scores = predict_with_models(
        va_feat_all,
        fold_models,
        feature_cols,
        cfg.mode,
        use_residual_baseline=cfg.use_residual_baseline,
    )
    val_cids = list(val_df["chat_id"].astype(str))
    val_verticals = list(val_df["vertical"])
    val_targets = list(val_df["target"])
    val_preds = _select_predictions_from_scores(
        va_feat_all, val_scores, val_cids, none_bias=none_bias
    )
    val_metrics, val_stats = compute_metrics(val_verticals, val_targets, val_preds)

    val_baselines = compute_baselines_from_frame(val_df, va_feat_all, model_names)
    best_single_key = max(
        (k for k in val_baselines if k.startswith("single:")),
        key=lambda k: val_baselines[k][1]["macro_f1"],
    )
    boot_vs_single = paired_bootstrap_delta(
        val_verticals, val_targets, val_preds, val_baselines[best_single_key][0], seed=cfg.seed
    )
    boot_vs_prob = paired_bootstrap_delta(
        val_verticals, val_targets, val_preds, val_baselines["prob_ensemble_topk"][0], seed=cfg.seed
    )

    imp_df = pd.DataFrame(
        {"feature": feature_cols, "importance": feat_imp_accum / max(len(fold_models), 1)}
    ).sort_values("importance", ascending=False)
    imp_path = output_dir / "feature_importance.csv"
    imp_df.to_csv(imp_path, index=False, encoding="utf-8")

    val_pred_df = pd.DataFrame(
        {
            "chat_id": val_cids,
            "vertical": val_verticals,
            "target": val_targets,
            "pred": val_preds,
            "pred_prob_ensemble": val_baselines["prob_ensemble_topk"][0],
            "pred_best_single": val_baselines[best_single_key][0],
        }
    )
    val_pred_path = output_dir / "val_predictions.csv"
    val_pred_df.to_csv(val_pred_path, index=False, encoding="utf-8")

    answer_path: Path | None = None
    if test_df is not None and test_model_pools is not None:
        test_feat_df = build_candidate_feature_frame(test_df, test_model_pools, cfg)
        test_scores = predict_with_models(
            test_feat_df,
            fold_models,
            feature_cols,
            cfg.mode,
            use_residual_baseline=cfg.use_residual_baseline,
        )
        test_cids = list(test_df["chat_id"].astype(str))
        test_preds = _select_predictions_from_scores(
            test_feat_df, test_scores, test_cids, none_bias=none_bias
        )
        sub_df = pd.DataFrame({"chat_id": test_cids, "target_price": test_preds})
        validate_submission(sub_df, test_df)
        answer_path = output_dir / "answer.csv"
        sub_df.to_csv(answer_path, index=False, encoding="utf-8")

    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "mode": cfg.mode,
        "models": model_names,
        "train_oof_metrics": train_oof_metrics,
        "holdout_val_metrics": val_metrics,
        "none_bias": none_bias,
        "per_vertical_stats": {v: asdict(st) for v, st in val_stats.items()},
        "val_baselines": {k: m for k, (_, m) in val_baselines.items()},
        "bootstrap_vs_best_single": boot_vs_single,
        "bootstrap_vs_prob_ensemble": boot_vs_prob,
    }
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if log_mlflow:
        with start_run(
            run_name=cfg.run_name,
            experiment_name=cfg.experiment_name,
            params={
                "mode": cfg.mode,
                "models": ",".join(model_names),
                "train_source": "stage1_oof",
                "none_bias": none_bias,
                "depth": cfg.depth,
                "learning_rate": cfg.learning_rate,
                "l2_leaf_reg": cfg.l2_leaf_reg,
            },
            tags={
                "task": "candidate_reranker",
                "reranker_mode": cfg.mode,
                "eval_mode": "oof_to_val",
            },
        ):
            mlflow.log_metrics(val_metrics)
            mlflow.log_metrics({f"oof_{k}": v for k, v in train_oof_metrics.items()})
            mlflow.log_artifact(str(summary_path))
            mlflow.log_artifact(str(imp_path))
            mlflow.log_artifact(str(val_pred_path))
            if answer_path is not None:
                mlflow.log_artifact(str(answer_path))

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Stage-2 candidate reranker.")
    parser.add_argument("--config", type=Path, required=True, help="Reranker YAML config.")
    parser.add_argument(
        "--model-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Run directories containing val_candidates_topK.jsonl (and optionally oof/test).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--train-path", type=Path, default=Path("../data/train.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("../data/val.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("../data/test.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--use-oof",
        action="store_true",
        help="Train on train_oof_candidates_topK.jsonl and evaluate on holdout val.csv.",
    )
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RerankerConfig.from_yaml(args.config)
    val_df = load_csv(args.val_path, is_test=False)

    val_pools: dict[str, list[DialogueCandidatePool]] = {}
    test_pools: dict[str, list[DialogueCandidatePool]] = {}
    oof_pools: dict[str, list[DialogueCandidatePool]] = {}

    for mdir in args.model_dirs:
        name = mdir.name
        val_file = mdir / f"val_candidates_top{args.top_k}.jsonl"
        if not val_file.exists():
            raise FileNotFoundError(f"Missing {val_file}")
        val_pools[name] = load_candidate_pools(val_file)

        test_file = mdir / f"test_candidates_top{args.top_k}.jsonl"
        if test_file.exists():
            test_pools[name] = load_candidate_pools(test_file)

        if args.use_oof:
            oof_file = mdir / f"oof_candidates_top{args.top_k}.jsonl"
            if not oof_file.exists():
                raise FileNotFoundError(f"Missing {oof_file}")
            oof_pools[name] = load_candidate_pools(oof_file)

    has_all_test = len(test_pools) == len(val_pools) and args.test_path.exists()
    test_df = load_csv(args.test_path, is_test=True) if has_all_test else None

    if args.use_oof:
        from price_from_dialogue.data import deduplicate_train

        train_df, _ = deduplicate_train(load_csv(args.train_path, is_test=False))
        summary = train_reranker_oof_to_val(
            train_df=train_df,
            train_oof_pools=oof_pools,
            val_df=val_df,
            val_model_pools=val_pools,
            cfg=cfg,
            output_dir=args.output_dir,
            test_df=test_df,
            test_model_pools=test_pools if has_all_test else None,
            log_mlflow=not args.no_mlflow,
        )
    else:
        summary = run_reranker_cv(
            dialogue_df=val_df,
            model_pools=val_pools,
            cfg=cfg,
            output_dir=args.output_dir,
            test_df=test_df,
            test_model_pools=test_pools if has_all_test else None,
            log_mlflow=not args.no_mlflow,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
