"""Evaluate individual LLM experiments and blends against Ablation 2 and 5-model hybrid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from price_from_dialogue.data import load_csv
from price_from_dialogue.metrics import NONE_LABEL, VERTICALS, compute_metrics, validate_submission

ROOT = Path("outputs")


def load_pred_series(path: Path, col: str = "pred") -> pd.Series:
    df = pd.read_csv(path, dtype={"chat_id": str}, keep_default_na=False).set_index("chat_id")
    return df[col].astype(str)


def paired_bootstrap_macro(
    val_df: pd.DataFrame,
    base_pred: pd.Series,
    new_pred: pd.Series,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx_by_v = {v: np.where(val_df["vertical"].to_numpy() == v)[0] for v in VERTICALS}
    targets = val_df["target"].to_numpy()
    b_arr = base_pred.reindex(val_df["chat_id"]).to_numpy()
    n_arr = new_pred.reindex(val_df["chat_id"]).to_numpy()

    def _f1_subset(t: np.ndarray, p: np.ndarray) -> float:
        t_pos = t != NONE_LABEL
        p_pos = p != NONE_LABEL
        c = int((t_pos & p_pos & (t == p)).sum())
        denom = int(t_pos.sum() + p_pos.sum())
        return (2.0 * c / denom) if denom > 0 else 1.0

    deltas = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        b_f1 = 0.0
        n_f1 = 0.0
        for v in VERTICALS:
            ids = idx_by_v[v]
            sample = rng.choice(ids, size=len(ids), replace=True)
            b_f1 += _f1_subset(targets[sample], b_arr[sample])
            n_f1 += _f1_subset(targets[sample], n_arr[sample])
        deltas[bi] = (n_f1 - b_f1) / len(VERTICALS)

    return {
        "delta_mean": round(float(deltas.mean()), 5),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 5),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 5),
        "prob_positive": round(float((deltas > 0).mean()), 4),
    }


def evaluate_all() -> dict:
    val_df = load_csv("../data/val.csv")
    val_ids = val_df["chat_id"].astype(str)

    candidates: dict[str, Path] = {
        "ablation2": ROOT / "ablation2_rumodernbert_services_weight/val_predictions.csv",
        "hybrid_5m_ce": ROOT / "hybrid_union_ablation2/val_predictions.csv",
        "exp1a_rerank_zs_abl2": ROOT
        / "llm_exp1a_qwen35_4b_reranker_zeroshot/abl2_val_predictions.csv",
        "exp1a_rerank_zs_union5": ROOT
        / "llm_exp1a_qwen35_4b_reranker_zeroshot/union5_val_predictions.csv",
        "exp1b_rerank_fs_abl2": ROOT
        / "llm_exp1b_qwen35_4b_reranker_fewshot/abl2_val_predictions.csv",
        "exp1b_rerank_fs_union5": ROOT
        / "llm_exp1b_qwen35_4b_reranker_fewshot/union5_val_predictions.csv",
        "exp2_rerank_lora_abl2": ROOT
        / "llm_exp2_qwen35_4b_reranker_lora/abl2_val_predictions.csv",
        "exp2_rerank_lora_union5": ROOT
        / "llm_exp2_qwen35_4b_reranker_lora/union5_val_predictions.csv",
        "exp3a_e2e_zs": ROOT / "llm_exp3a_qwen35_4b_e2e_zeroshot/val_predictions.csv",
        "exp3b_e2e_fs": ROOT / "llm_exp3b_qwen35_4b_e2e_fewshot/val_predictions.csv",
        "exp4_e2e_lora": ROOT / "llm_exp4_qwen35_4b_e2e_lora/val_predictions.csv",
    }

    preds: dict[str, pd.Series] = {}
    table: list[dict] = []
    for name, path in candidates.items():
        if not path.exists():
            continue
        col = "hybrid" if name == "hybrid_5m_ce" else "pred"
        s = load_pred_series(path, col=col).reindex(val_ids)
        preds[name] = s
        m, stats = compute_metrics(val_df["vertical"], val_df["target"], s)
        row = {"model": name, **{k: round(v, 5) for k, v in m.items()}}
        row["svc_fp"] = stats["Services"].fp_on_none
        row["svc_fn"] = stats["Services"].missed_pos
        row["svc_wrong"] = stats["Services"].wrong_span_on_pos
        table.append(row)

    # Check Services-replacement hybrids and 3-way majority vote (hybrid_5m_ce + exp2 + exp4).
    blends: dict[str, pd.Series] = {}
    if "hybrid_5m_ce" in preds:
        base_h = preds["hybrid_5m_ce"]
        for llm_name in ("exp2_rerank_lora_abl2", "exp2_rerank_lora_union5", "exp4_e2e_lora"):
            if llm_name in preds:
                svc_mask = val_df["vertical"].to_numpy() == "Services"
                comb = base_h.copy()
                comb.iloc[svc_mask] = preds[llm_name].iloc[svc_mask]
                blends[f"hybrid_svc_{llm_name}"] = comb

        if "exp2_rerank_lora_union5" in preds and "exp4_e2e_lora" in preds:
            p_h = base_h.to_numpy()
            p_r = preds["exp2_rerank_lora_union5"].to_numpy()
            p_e = preds["exp4_e2e_lora"].to_numpy()
            voted = []
            for a, b, c in zip(p_h, p_r, p_e, strict=True):
                if b == c:
                    voted.append(b)
                elif a == b or a == c:
                    voted.append(a)
                else:
                    voted.append(a)
            blends["vote3_hybrid_exp2u_exp4"] = pd.Series(voted, index=val_ids)

            # Tie-break toward LLM reranker when hybrid & E2E disagree on Services.
            voted_svc = []
            for v, a, b, c in zip(val_df["vertical"].to_numpy(), p_h, p_r, p_e, strict=True):
                if b == c:
                    voted_svc.append(b)
                elif a == b or a == c:
                    voted_svc.append(a)
                else:
                    voted_svc.append(b if v == "Services" else a)
            blends["vote3_svc_llm_tiebreak"] = pd.Series(voted_svc, index=val_ids)

    blend_rows: list[dict] = []
    for name, s in blends.items():
        m, stats = compute_metrics(val_df["vertical"], val_df["target"], s)
        row = {"model": name, **{k: round(v, 5) for k, v in m.items()}}
        if "hybrid_5m_ce" in preds:
            row["vs_hybrid"] = paired_bootstrap_macro(val_df, preds["hybrid_5m_ce"], s)
        blend_rows.append(row)

    out = {"models": table, "blends": blend_rows}
    out_dir = ROOT / "llm_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blend_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


def write_best_vote3_submission() -> Path | None:
    test_df = load_csv("../data/test.csv", is_test=True)
    test_ids = test_df["chat_id"].astype(str)
    p_h_path = ROOT / "hybrid_union_ablation2/test_predictions.csv"
    p_r_path = ROOT / "llm_exp2_qwen35_4b_reranker_lora/union5_test_predictions.csv"
    p_e_path = ROOT / "llm_exp4_qwen35_4b_e2e_lora/test_predictions.csv"
    if not (p_h_path.exists() and p_r_path.exists() and p_e_path.exists()):
        return None
    p_h = load_pred_series(p_h_path, col="hybrid").reindex(test_ids).to_numpy()
    p_r = load_pred_series(p_r_path, col="pred").reindex(test_ids).to_numpy()
    p_e = load_pred_series(p_e_path, col="pred").reindex(test_ids).to_numpy()
    voted = [b if b == c else a for a, b, c in zip(p_h, p_r, p_e, strict=True)]
    sub = pd.DataFrame({"chat_id": test_ids, "target_price": voted})
    validate_submission(sub, test_df)
    out_path = ROOT / "llm_summary/answer_vote3.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    res = evaluate_all()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
