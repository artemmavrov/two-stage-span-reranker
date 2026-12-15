from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from price_from_dialogue.candidates import load_candidate_pools
from price_from_dialogue.data import LengthGroupedBatchSampler, deduplicate_train, load_csv
from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate
from price_from_dialogue.llm.modeling import (
    LLMModelConfig,
    apply_chat_template_safe,
    forward_hidden_states_and_lm_head,
    load_model_for_inference,
    load_model_for_training,
    resolve_torch_dtype,
)
from price_from_dialogue.llm.prompts import (
    build_reranker_messages,
    format_llm_dialogue,
    should_route_pool,
)
from price_from_dialogue.metrics import NONE_LABEL, VERTICALS, compute_metrics, validate_submission
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import log_dataset_version, start_run
from price_from_dialogue.train import seed_everything

logger = logging.getLogger(__name__)


@dataclass
class RerankerConfig:
    run_name: str = "llm_qwen35_4b_reranker"
    experiment_name: str = "price_from_dialogue"
    mode: str = "train"  # "zero_shot" | "few_shot" | "train"
    train_path: str = "../data/train.csv"
    val_path: str = "../data/val.csv"
    test_path: str = "../data/test.csv"
    train_pools_path: str = (
        "outputs/oof_ablation2_rumodernbert_services_weight/oof_candidates_top5.jsonl"
    )
    val_pools_path: str = "outputs/ablation2_rumodernbert_services_weight/val_candidates_top5.jsonl"
    test_pools_path: str = (
        "outputs/ablation2_rumodernbert_services_weight/test_candidates_top5.jsonl"
    )
    extra_val_union_csv: str | None = (
        "outputs/cross_encoder_rumodernbert_oof/eval_5models_union_val/candidate_scores.csv"
    )
    extra_test_union_csv: str | None = (
        "outputs/cross_encoder_rumodernbert_oof/eval_5models_union_test/candidate_scores.csv"
    )
    output_dir: str = "outputs/llm_qwen35_4b_reranker"
    eval_prefix: str = "abl2"
    adapter_path: str | None = None

    model: LLMModelConfig = field(default_factory=LLMModelConfig)

    max_candidates: int = 5
    union_max_candidates: int = 5
    route_only: bool = True
    max_dialogue_chars: int = 4800
    max_seq_len: int = 2048
    use_seq_buckets: bool = True
    collapse_media_spam: bool = True
    few_shot: bool = False
    tta_reverse: bool = False
    inject_missed_services: bool = False
    save_all_eval_adapters: bool = False
    save_trainer_state: bool = False

    epochs: float = 2.0
    eval_every_epochs: float = 0.5
    batch_size: int = 2
    grad_accum_steps: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.02
    use_8bit_adam: bool = True
    vertical_weights: dict[str, float] = field(
        default_factory=lambda: {
            "Goods": 1.0,
            "Transport": 1.0,
            "Realty": 1.0,
            "Services": 2.0,
        }
    )
    seed: int = 42


def load_reranker_config(path: Path | str) -> RerankerConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    model_raw = raw.pop("model", {})
    model_cfg = LLMModelConfig(**model_raw)
    return RerankerConfig(model=model_cfg, **raw)


def load_union_scores_as_pools(
    csv_path: Path | str,
    chat_ids: list[str],
    top_k: int = 6,
) -> dict[str, DialogueCandidatePool]:
    """Convert 5-model union candidate_scores.csv into DialogueCandidatePool map."""
    df = pd.read_csv(
        csv_path,
        dtype={"chat_id": str, "candidate": str},
        keep_default_na=False,
    )
    pools: dict[str, DialogueCandidatePool] = {}
    for cid, grp in df.groupby("chat_id", sort=False):
        grp_sorted = grp.sort_values("stage1_margin", ascending=False)
        seen: set[str] = set()
        cands: list[SpanCandidate] = []
        for row in grp_sorted.itertuples():
            text = str(row.candidate)
            if not text or text in seen:
                continue
            seen.add(text)
            cands.append(
                SpanCandidate(
                    chat_id=str(cid),
                    text=text,
                    span_score=float(row.stage1_margin),
                    null_score=0.0,
                    margin=float(row.stage1_margin),
                    cls_logit=float(row.ce_logit) if hasattr(row, "ce_logit") else None,
                    char_start=-1,
                    char_end=-1,
                    msg_idx=-1,
                )
            )
            if len(cands) >= top_k:
                break
        pools[str(cid)] = DialogueCandidatePool(
            chat_id=str(cid),
            null_score=0.0,
            cls_logit=None,
            candidates=cands,
        )
    for cid in chat_ids:
        pools.setdefault(
            str(cid),
            DialogueCandidatePool(chat_id=str(cid), null_score=0.0, cls_logit=None, candidates=[]),
        )
    return pools


def unique_pool_candidates(pool: DialogueCandidatePool, max_candidates: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for c in pool.candidates:
        if c.text and c.text not in seen:
            seen.add(c.text)
            out.append(c.text)
            if len(out) >= max_candidates:
                break
    return out


def get_digit_choice_token_ids(tokenizer: Any, max_choices: int = 9) -> list[int]:
    ids: list[int] = []
    for i in range(max_choices + 1):
        toks = tokenizer.encode(str(i), add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Choice label '{i}' tokenized to {toks}; expected single token.")
        ids.append(int(toks[0]))
    return ids


@dataclass
class RerankerRecord:
    chat_id: str
    vertical: str
    dialogue_text: str
    candidates: list[str]
    target: str | None
    weight: float = 1.0


class RerankerDataset(Dataset):
    """Dynamic dataset that shuffles candidate order per epoch during training."""

    def __init__(
        self,
        records: list[RerankerRecord],
        tokenizer: Any,
        max_seq_len: int,
        few_shot: bool = False,
        enable_thinking: bool = False,
        shuffle_candidates: bool = False,
        reverse_candidates: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.few_shot = few_shot
        self.enable_thinking = enable_thinking
        self.shuffle_candidates = shuffle_candidates
        self.reverse_candidates = reverse_candidates
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def estimate_lengths(self) -> list[int]:
        base = 520 if self.few_shot else 180
        return [
            min(self.max_seq_len, base + len(r.dialogue_text) // 2 + 12 * len(r.candidates))
            for r in self.records
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        cands = list(rec.candidates)
        if self.shuffle_candidates and len(cands) > 1:
            rng = random.Random(self.seed + self.epoch * 100003 + idx)
            rng.shuffle(cands)
        elif self.reverse_candidates and len(cands) > 1:
            cands.reverse()

        messages = build_reranker_messages(
            vertical=rec.vertical,
            dialogue_text=rec.dialogue_text,
            candidates=cands,
            few_shot=self.few_shot,
        )
        prompt = apply_chat_template_safe(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(input_ids) > self.max_seq_len:
            # Keep the tail so options block and assistant generation prompt are never truncated.
            input_ids = input_ids[-self.max_seq_len :]

        label_idx = -1
        if rec.target is not None:
            if rec.target == NONE_LABEL:
                label_idx = 0
            elif rec.target in cands:
                label_idx = cands.index(rec.target) + 1

        return {
            "chat_id": rec.chat_id,
            "input_ids": input_ids,
            "candidates": cands,
            "num_choices": len(cands) + 1,
            "label_idx": label_idx,
            "weight": rec.weight,
        }


SEQ_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048, 2560)


def _snap_to_bucket(length: int, pad_to_multiple_of: int = 64) -> int:
    for b in SEQ_BUCKETS:
        if length <= b:
            return b
    rem = length % pad_to_multiple_of
    return length if rem == 0 else length + (pad_to_multiple_of - rem)


class RerankerCollator:
    def __init__(
        self,
        pad_token_id: int,
        pad_to_multiple_of: int = 64,
        use_buckets: bool = True,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
        self.use_buckets = use_buckets

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        if self.use_buckets:
            max_len = _snap_to_bucket(max_len, self.pad_to_multiple_of)
        elif self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        last_positions = torch.zeros(bsz, dtype=torch.long)
        labels = torch.tensor([x["label_idx"] for x in batch], dtype=torch.long)
        num_choices = torch.tensor([x["num_choices"] for x in batch], dtype=torch.long)
        weights = torch.tensor([x["weight"] for x in batch], dtype=torch.float32)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :n] = 1
            last_positions[i] = n - 1

        return {
            "chat_ids": [x["chat_id"] for x in batch],
            "candidates_list": [x["candidates"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "last_positions": last_positions,
            "labels": labels,
            "num_choices": num_choices,
            "weights": weights,
        }


def masked_choice_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_choices: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Per-example CE over valid choice slots only, without leaking smoothing onto masked slots."""
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(1)).squeeze(1)
    if label_smoothing <= 0.0:
        return nll
    ar = torch.arange(logits.size(1), device=logits.device).unsqueeze(0)
    valid_mask = ar < num_choices.unsqueeze(1)
    safe_lp = log_probs.masked_fill(~valid_mask, 0.0)
    smooth_loss = -safe_lp.sum(dim=-1) / num_choices.float().clamp_min(1.0)
    return (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss


def compute_reranker_choice_logits(
    model: torch.nn.Module,
    batch: dict[str, Any],
    choice_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return [B, max_choices] logits at each example's final prompt token."""
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    last_positions = batch["last_positions"].to(device, non_blocking=True)

    hidden, lm_head = forward_hidden_states_and_lm_head(model, input_ids, attention_mask)
    batch_idx = torch.arange(input_ids.size(0), device=device)
    last_hidden = hidden[batch_idx, last_positions]
    vocab_logits = lm_head(last_hidden).float()
    choice_logits = vocab_logits[:, choice_token_ids]

    # Mask invalid option slots beyond num_choices for each item.
    num_choices = batch["num_choices"].to(device)
    ar = torch.arange(choice_logits.size(1), device=device).unsqueeze(0)
    invalid_mask = ar >= num_choices.unsqueeze(1)
    return choice_logits.masked_fill(invalid_mask, -1e9)


def build_train_reranker_records(
    df: pd.DataFrame,
    pools_map: dict[str, DialogueCandidatePool],
    cfg: RerankerConfig,
) -> tuple[list[RerankerRecord], dict[str, int]]:
    records: list[RerankerRecord] = []
    stats = {
        "total_rows": len(df),
        "skipped_unrouted": 0,
        "skipped_missing_target": 0,
        "injected_services": 0,
        "kept_pos": 0,
        "kept_none": 0,
    }
    for row in df.itertuples():
        cid = str(row.chat_id)
        vertical = str(row.vertical)
        target = str(row.target)
        pool = pools_map[cid]

        if cfg.route_only and not should_route_pool(pool):
            stats["skipped_unrouted"] += 1
            continue

        cands = unique_pool_candidates(pool, cfg.max_candidates)
        if not cands:
            stats["skipped_unrouted"] += 1
            continue

        if target != NONE_LABEL and target not in cands:
            if cfg.inject_missed_services and vertical == "Services":
                dialogue_raw = json.loads(str(row.payload))
                buyer_texts = [
                    str(m.get("text", "")) for m in dialogue_raw if not bool(m.get("side", False))
                ]
                if any(target in bt for bt in buyer_texts):
                    if len(cands) >= cfg.max_candidates:
                        cands[-1] = target
                    else:
                        cands.append(target)
                    stats["injected_services"] += 1
                else:
                    stats["skipped_missing_target"] += 1
                    continue
            else:
                stats["skipped_missing_target"] += 1
                continue

        dialogue_text = format_llm_dialogue(
            str(row.payload),
            collapse_media_spam=cfg.collapse_media_spam,
            max_chars=cfg.max_dialogue_chars,
        )
        weight = float(cfg.vertical_weights.get(vertical, 1.0))
        records.append(
            RerankerRecord(
                chat_id=cid,
                vertical=vertical,
                dialogue_text=dialogue_text,
                candidates=cands,
                target=target,
                weight=weight,
            )
        )
        if target == NONE_LABEL:
            stats["kept_none"] += 1
        else:
            stats["kept_pos"] += 1
    return records, stats


@torch.inference_mode()
def predict_reranker_df(
    model: torch.nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    pools_map: dict[str, DialogueCandidatePool],
    cfg: RerankerConfig,
    max_candidates: int | None = None,
    desc: str = "reranker_eval",
) -> pd.DataFrame:
    model.eval()
    k_limit = max_candidates or cfg.max_candidates
    device = next(model.parameters()).device
    torch_dtype = resolve_torch_dtype(cfg.model.dtype)
    choice_ids = torch.tensor(
        get_digit_choice_token_ids(tokenizer, max_choices=max(k_limit, 8)),
        dtype=torch.long,
        device=device,
    )

    routed_records: list[RerankerRecord] = []
    routed_ids: set[str] = set()
    for row in df.itertuples():
        cid = str(row.chat_id)
        pool = pools_map[cid]
        if cfg.route_only and not should_route_pool(pool):
            continue
        cands = unique_pool_candidates(pool, k_limit)
        if not cands:
            continue
        routed_ids.add(cid)
        routed_records.append(
            RerankerRecord(
                chat_id=cid,
                vertical=str(row.vertical),
                dialogue_text=format_llm_dialogue(
                    str(row.payload),
                    collapse_media_spam=cfg.collapse_media_spam,
                    max_chars=cfg.max_dialogue_chars,
                ),
                candidates=cands,
                target=str(row.target) if hasattr(row, "target") else None,
            )
        )

    def _run_pass(reverse: bool) -> dict[str, tuple[float, dict[str, float]]]:
        ds = RerankerDataset(
            records=routed_records,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            few_shot=cfg.few_shot,
            enable_thinking=cfg.model.enable_thinking,
            shuffle_candidates=False,
            reverse_candidates=reverse,
            seed=cfg.seed,
        )
        # Sort by estimated length descending for fast batched prefill.
        order = np.argsort(-np.array(ds.estimate_lengths())).tolist()
        sorted_ds = [ds[i] for i in order]
        collator = RerankerCollator(
            pad_token_id=int(tokenizer.pad_token_id),
            use_buckets=cfg.use_seq_buckets,
        )
        results: dict[str, tuple[float, dict[str, float]]] = {}
        pbar = tqdm(
            range(0, len(sorted_ds), cfg.eval_batch_size),
            desc=f"{desc}{'_rev' if reverse else ''}",
            leave=False,
        )
        for start in pbar:
            batch = collator(sorted_ds[start : start + cfg.eval_batch_size])
            with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=torch.cuda.is_available()):
                logits = compute_reranker_choice_logits(model, batch, choice_ids)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            for i, cid in enumerate(batch["chat_ids"]):
                cands = batch["candidates_list"][i]
                p_none = float(probs[i, 0])
                cand_probs = {c: float(probs[i, j + 1]) for j, c in enumerate(cands)}
                results[cid] = (p_none, cand_probs)
        return results

    fwd_probs = _run_pass(reverse=False) if routed_records else {}
    rev_probs = _run_pass(reverse=True) if (routed_records and cfg.tta_reverse) else None

    rows: list[dict[str, Any]] = []
    for row in df.itertuples():
        cid = str(row.chat_id)
        vertical = str(row.vertical)
        target = str(row.target) if hasattr(row, "target") else None
        if cid not in routed_ids:
            pred_row: dict[str, Any] = {
                "chat_id": cid,
                "vertical": vertical,
                "pred": NONE_LABEL,
                "top1_cand": NONE_LABEL,
                "margin_llm": -15.0,
                "p_none": 1.0,
                "p_best": 0.0,
                "routed": False,
                "candidate_probs": "{}",
            }
            if target is not None:
                pred_row["target"] = target
            rows.append(pred_row)
            continue

        p_none, cand_probs = fwd_probs[cid]
        if rev_probs is not None and cid in rev_probs:
            p_none_r, cand_probs_r = rev_probs[cid]
            p_none = 0.5 * (p_none + p_none_r)
            cand_probs = {c: 0.5 * (cand_probs[c] + cand_probs_r.get(c, 0.0)) for c in cand_probs}

        best_cand, p_best = max(cand_probs.items(), key=lambda kv: kv[1])
        eps = 1e-7
        margin_llm = float(math.log(max(p_best, eps)) - math.log(max(p_none, eps)))
        pred = best_cand if margin_llm > 0.0 else NONE_LABEL
        pred_row = {
            "chat_id": cid,
            "vertical": vertical,
            "pred": pred,
            "top1_cand": best_cand,
            "margin_llm": margin_llm,
            "p_none": p_none,
            "p_best": p_best,
            "routed": True,
            "candidate_probs": json.dumps(cand_probs, ensure_ascii=False),
        }
        if target is not None:
            pred_row["target"] = target
        rows.append(pred_row)

    return pd.DataFrame(rows)


def _save_eval_artifacts(
    out_dir: Path,
    prefix: str,
    val_pred_df: pd.DataFrame,
    test_pred_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, stats = compute_metrics(
        val_pred_df["vertical"], val_pred_df["target"], val_pred_df["pred"]
    )
    val_pred_df.to_csv(out_dir / f"{prefix}_val_predictions.csv", index=False)

    summary = {
        "metrics": metrics,
        "per_vertical": {v: asdict(stats[v]) for v in VERTICALS},
    }
    (out_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if test_pred_df is not None and test_df is not None:
        test_pred_df.to_csv(out_dir / f"{prefix}_test_predictions.csv", index=False)
        sub = pd.DataFrame(
            {
                "chat_id": test_pred_df["chat_id"].astype(str),
                "target_price": test_pred_df["pred"].astype(str),
            }
        )
        validate_submission(sub, test_df)
        sub.to_csv(out_dir / f"{prefix}_answer.csv", index=False)
    return metrics


def run_reranker_inference_experiment(cfg: RerankerConfig) -> dict[str, Any]:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(cfg), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    val_df = load_csv(cfg.val_path)
    test_df = load_csv(cfg.test_path, is_test=True)
    val_pools = {p.chat_id: p for p in load_candidate_pools(cfg.val_pools_path)}
    test_pools = {p.chat_id: p for p in load_candidate_pools(cfg.test_pools_path)}

    t0 = time.time()
    model, tokenizer = load_model_for_inference(cfg.model, adapter_path=cfg.adapter_path)

    results: dict[str, Any] = {}
    with start_run(
        run_name=cfg.run_name,
        experiment_name=cfg.experiment_name,
        params={
            "mode": cfg.mode,
            "model_name": cfg.model.model_name,
            "load_in_4bit": cfg.model.load_in_4bit,
            "dtype": cfg.model.dtype,
            "few_shot": cfg.few_shot,
            "route_only": cfg.route_only,
            "max_candidates": cfg.max_candidates,
            "tta_reverse": cfg.tta_reverse,
            "adapter_path": cfg.adapter_path or "none",
        },
    ):
        log_dataset_version(
            val_df,
            "val_real",
            "validation",
            cfg.val_path,
            target_col="target",
            artifact_dir=out_dir,
        )

        val_pred = predict_reranker_df(
            model, tokenizer, val_df, val_pools, cfg, desc=f"val_{cfg.eval_prefix}"
        )
        test_pred = predict_reranker_df(
            model, tokenizer, test_df, test_pools, cfg, desc=f"test_{cfg.eval_prefix}"
        )
        m_primary = _save_eval_artifacts(out_dir, cfg.eval_prefix, val_pred, test_pred, test_df)
        results[cfg.eval_prefix] = m_primary
        mlflow.log_metrics(m_primary)

        if cfg.extra_val_union_csv and Path(cfg.extra_val_union_csv).exists():
            u_val_pools = load_union_scores_as_pools(
                cfg.extra_val_union_csv,
                val_df["chat_id"].astype(str).tolist(),
                top_k=cfg.union_max_candidates,
            )
            u_val_pred = predict_reranker_df(
                model,
                tokenizer,
                val_df,
                u_val_pools,
                cfg,
                max_candidates=cfg.union_max_candidates,
                desc="val_union",
            )
            u_test_pred = None
            if cfg.extra_test_union_csv and Path(cfg.extra_test_union_csv).exists():
                u_test_pools = load_union_scores_as_pools(
                    cfg.extra_test_union_csv,
                    test_df["chat_id"].astype(str).tolist(),
                    top_k=cfg.union_max_candidates,
                )
                u_test_pred = predict_reranker_df(
                    model,
                    tokenizer,
                    test_df,
                    u_test_pools,
                    cfg,
                    max_candidates=cfg.union_max_candidates,
                    desc="test_union",
                )
            m_union = _save_eval_artifacts(out_dir, "union5", u_val_pred, u_test_pred, test_df)
            results["union5"] = m_union
            mlflow.log_metrics({f"union5_{k}": v for k, v in m_union.items()})

        elapsed = round(time.time() - t0, 1)
        results["elapsed_sec"] = elapsed
        mlflow.log_metric("elapsed_sec", elapsed)
        (out_dir / "summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(out_dir / "summary.json"))

    return results


def train_reranker(cfg: RerankerConfig) -> dict[str, Any]:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(cfg), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    train_raw = load_csv(cfg.train_path)
    train_df, dup_info = deduplicate_train(train_raw)
    val_df = load_csv(cfg.val_path)
    test_df = load_csv(cfg.test_path, is_test=True)

    train_pools = {p.chat_id: p for p in load_candidate_pools(cfg.train_pools_path)}
    val_pools = {p.chat_id: p for p in load_candidate_pools(cfg.val_pools_path)}
    test_pools = {p.chat_id: p for p in load_candidate_pools(cfg.test_pools_path)}

    train_records, rec_stats = build_train_reranker_records(train_df, train_pools, cfg)
    logger.info("Built %d reranker training records: %s", len(train_records), rec_stats)

    t0 = time.time()
    model, tokenizer, model_info = load_model_for_training(
        cfg.model, resume_adapter_path=cfg.adapter_path
    )
    device = next(model.parameters()).device
    torch_dtype = resolve_torch_dtype(cfg.model.dtype)
    choice_ids = torch.tensor(
        get_digit_choice_token_ids(tokenizer, max_choices=max(cfg.max_candidates, 8)),
        dtype=torch.long,
        device=device,
    )

    train_ds = RerankerDataset(
        records=train_records,
        tokenizer=tokenizer,
        max_seq_len=cfg.max_seq_len,
        few_shot=cfg.few_shot,
        enable_thinking=cfg.model.enable_thinking,
        shuffle_candidates=True,
        seed=cfg.seed,
    )
    collator = RerankerCollator(
        pad_token_id=int(tokenizer.pad_token_id),
        use_buckets=cfg.use_seq_buckets,
    )
    sampler = LengthGroupedBatchSampler(
        train_ds.estimate_lengths(), batch_size=cfg.batch_size, seed=cfg.seed
    )
    train_loader = DataLoader(
        train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2, pin_memory=True
    )

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, int(round(steps_per_epoch * cfg.epochs)))
    eval_interval = max(1, int(round(steps_per_epoch * cfg.eval_every_epochs)))
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if cfg.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_macro = -1.0
    best_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    step_history: list[tuple[int, float]] = []
    best_adapter_dir = out_dir / "best_adapter"

    with start_run(
        run_name=cfg.run_name,
        experiment_name=cfg.experiment_name,
        params={
            "mode": "train_reranker",
            "model_name": cfg.model.model_name,
            "load_in_4bit": cfg.model.load_in_4bit,
            "dtype": cfg.model.dtype,
            "lora_r": cfg.model.lora_r,
            "lora_alpha": cfg.model.lora_alpha,
            "lora_dropout": cfg.model.lora_dropout,
            "use_rslora": cfg.model.use_rslora,
            "trainable_params": model_info["trainable_params"],
            "trainable_pct": model_info["trainable_pct"],
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "lr": cfg.learning_rate,
            "label_smoothing": cfg.label_smoothing,
            "route_only": cfg.route_only,
            "services_weight": cfg.vertical_weights.get("Services", 1.0),
            "train_records": len(train_records),
            "dedup_dropped": dup_info["identical_dropped"] + dup_info["conflicting_dropped"],
        },
    ):
        log_dataset_version(
            train_df,
            "train_real_dedup",
            "training",
            cfg.train_path,
            target_col="target",
            artifact_dir=out_dir,
        )
        log_dataset_version(
            val_df,
            "val_real",
            "validation",
            cfg.val_path,
            target_col="target",
            artifact_dir=out_dir,
        )

        global_step = 0
        micro_step = 0
        running_loss = 0.0
        running_count = 0
        eval_loss_sum = 0.0
        eval_loss_cnt = 0
        epoch_int = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(total=total_steps, desc=cfg.run_name)
        while global_step < total_steps:
            epoch_int += 1
            train_ds.set_epoch(epoch_int)
            sampler.set_epoch(epoch_int)

            for batch in train_loader:
                with torch.amp.autocast(
                    "cuda", dtype=torch_dtype, enabled=torch.cuda.is_available()
                ):
                    logits = compute_reranker_choice_logits(model, batch, choice_ids)
                    labels = batch["labels"].to(device)
                    weights = batch["weights"].to(device)
                    per_ex_loss = masked_choice_cross_entropy(
                        logits,
                        labels,
                        batch["num_choices"].to(device),
                        label_smoothing=cfg.label_smoothing,
                    )
                    loss = (per_ex_loss * weights).sum() / weights.sum().clamp_min(1e-6)
                    scaled_loss = loss / cfg.grad_accum_steps

                scaled_loss.backward()
                loss_val = float(loss.detach().item())
                running_loss += loss_val
                running_count += 1
                eval_loss_sum += loss_val
                eval_loss_cnt += 1
                micro_step += 1

                if micro_step % cfg.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    pbar.update(1)

                    if global_step % 25 == 0 or global_step == total_steps:
                        avg_loss = running_loss / max(running_count, 1)
                        lr_now = float(scheduler.get_last_lr()[0])
                        step_history.append((global_step, avg_loss))
                        mlflow.log_metrics({"train_loss": avg_loss, "lr": lr_now}, step=global_step)
                        pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr_now:.2e}")
                        running_loss = 0.0
                        running_count = 0

                    if global_step % eval_interval == 0 or global_step == total_steps:
                        val_pred = predict_reranker_df(
                            model, tokenizer, val_df, val_pools, cfg, desc=f"val_step{global_step}"
                        )
                        metrics, stats = compute_metrics(
                            val_pred["vertical"], val_pred["target"], val_pred["pred"]
                        )
                        epoch_frac = round(global_step / steps_per_epoch, 3)
                        period_loss = eval_loss_sum / max(eval_loss_cnt, 1)
                        eval_loss_sum = 0.0
                        eval_loss_cnt = 0
                        mlflow.log_metrics(
                            {f"eval_{k}": v for k, v in metrics.items()},
                            step=global_step,
                        )
                        row_hist = {
                            "step": global_step,
                            "epoch": epoch_frac,
                            "train_loss": period_loss,
                            "val_macro_f1": metrics["macro_f1"],
                            **{f"val_f1_{v}": metrics[f"f1_{v}"] for v in VERTICALS},
                            **metrics,
                        }
                        history.append(row_hist)
                        curves_path = save_learning_curves(
                            history,
                            out_dir / "learning_curves.png",
                            step_history=step_history or None,
                            title=f"Learning Curves — {cfg.run_name}",
                        )
                        mlflow.log_artifact(str(curves_path))
                        logger.info(
                            "Step %d (ep %.2f) macro_f1=%.5f | G=%.4f T=%.4f R=%.4f S=%.4f",
                            global_step,
                            epoch_frac,
                            metrics["macro_f1"],
                            metrics["f1_Goods"],
                            metrics["f1_Transport"],
                            metrics["f1_Realty"],
                            metrics["f1_Services"],
                        )
                        if cfg.save_all_eval_adapters:
                            ep_tag = f"ep_{epoch_frac:.2f}"
                            ep_dir = out_dir / "checkpoints" / ep_tag
                            ep_dir.mkdir(parents=True, exist_ok=True)
                            model.save_pretrained(ep_dir)
                            val_pred.to_csv(ep_dir / "val_predictions.csv", index=False)
                        if cfg.save_trainer_state:
                            torch.save(
                                {
                                    "global_step": global_step,
                                    "epoch_frac": epoch_frac,
                                    "optimizer": optimizer.state_dict(),
                                    "scheduler": scheduler.state_dict(),
                                    "best_macro": best_macro,
                                },
                                out_dir / "trainer_state.pt",
                            )
                        if metrics["macro_f1"] > best_macro:
                            best_macro = metrics["macro_f1"]
                            best_metrics = dict(metrics)
                            best_adapter_dir.mkdir(parents=True, exist_ok=True)
                            model.save_pretrained(best_adapter_dir)
                            tokenizer.save_pretrained(best_adapter_dir)
                            val_pred.to_csv(
                                out_dir / f"{cfg.eval_prefix}_val_predictions.csv", index=False
                            )
                        model.train()

                    if global_step >= total_steps:
                        break

        pbar.close()

        # Reload best adapter weights and run final eval on Ablation 2 + 5-model union + test.
        from peft import load_peft_weights, set_peft_model_state_dict

        if best_adapter_dir.exists():
            set_peft_model_state_dict(model, load_peft_weights(str(best_adapter_dir)))

        val_pred_best = predict_reranker_df(
            model, tokenizer, val_df, val_pools, cfg, desc=f"final_val_{cfg.eval_prefix}"
        )
        test_pred_best = predict_reranker_df(
            model, tokenizer, test_df, test_pools, cfg, desc=f"final_test_{cfg.eval_prefix}"
        )
        final_primary = _save_eval_artifacts(
            out_dir, cfg.eval_prefix, val_pred_best, test_pred_best, test_df
        )
        mlflow.log_metrics(final_primary)

        final_union: dict[str, float] | None = None
        if cfg.extra_val_union_csv and Path(cfg.extra_val_union_csv).exists():
            u_val_pools = load_union_scores_as_pools(
                cfg.extra_val_union_csv,
                val_df["chat_id"].astype(str).tolist(),
                top_k=cfg.union_max_candidates,
            )
            u_val_pred = predict_reranker_df(
                model,
                tokenizer,
                val_df,
                u_val_pools,
                cfg,
                max_candidates=cfg.union_max_candidates,
                desc="final_val_union",
            )
            u_test_pred = None
            if cfg.extra_test_union_csv and Path(cfg.extra_test_union_csv).exists():
                u_test_pools = load_union_scores_as_pools(
                    cfg.extra_test_union_csv,
                    test_df["chat_id"].astype(str).tolist(),
                    top_k=cfg.union_max_candidates,
                )
                u_test_pred = predict_reranker_df(
                    model,
                    tokenizer,
                    test_df,
                    u_test_pools,
                    cfg,
                    max_candidates=cfg.union_max_candidates,
                    desc="final_test_union",
                )
            final_union = _save_eval_artifacts(out_dir, "union5", u_val_pred, u_test_pred, test_df)
            mlflow.log_metrics({f"union5_{k}": v for k, v in final_union.items()})

        elapsed = round(time.time() - t0, 1)
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        mlflow.log_metrics({"elapsed_sec": elapsed, "peak_vram_gb": peak_vram_gb})

        summary = {
            "model_info": model_info,
            "train_record_stats": rec_stats,
            "best_val_metrics": best_metrics,
            f"final_{cfg.eval_prefix}": final_primary,
            "final_union5": final_union,
            "history": history,
            "elapsed_sec": elapsed,
            "peak_vram_gb": peak_vram_gb,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(out_dir / "summary.json"))

    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Run LLM candidate reranker (zero/few-shot or LoRA)."
    )
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()
    cfg = load_reranker_config(args.config)
    if cfg.mode in {"zero_shot", "few_shot"}:
        res = run_reranker_inference_experiment(cfg)
    elif cfg.mode == "train":
        res = train_reranker(cfg)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
