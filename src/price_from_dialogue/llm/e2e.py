from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import Counter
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

from price_from_dialogue.data import LengthGroupedBatchSampler, deduplicate_train, load_csv
from price_from_dialogue.llm.modeling import (
    LLMModelConfig,
    apply_chat_template_safe,
    forward_hidden_states_and_lm_head,
    load_model_for_inference,
    load_model_for_training,
    resolve_torch_dtype,
)
from price_from_dialogue.llm.prompts import (
    build_e2e_messages,
    buyer_has_price_like,
    format_llm_dialogue,
    postprocess_e2e_prediction,
)
from price_from_dialogue.metrics import NONE_LABEL, VERTICALS, compute_metrics, validate_submission
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import log_dataset_version, start_run
from price_from_dialogue.train import seed_everything

logger = logging.getLogger(__name__)


@dataclass
class E2EConfig:
    run_name: str = "llm_qwen35_4b_e2e"
    experiment_name: str = "price_from_dialogue"
    mode: str = "train"  # "zero_shot" | "few_shot" | "train"
    train_path: str = "../data/train.csv"
    val_path: str = "../data/val.csv"
    test_path: str = "../data/test.csv"
    output_dir: str = "outputs/llm_qwen35_4b_e2e"
    adapter_path: str | None = None

    model: LLMModelConfig = field(default_factory=lambda: LLMModelConfig(lora_r=32, lora_alpha=64))

    max_dialogue_chars: int = 4800
    max_seq_len: int = 2048
    max_new_tokens: int = 24
    collapse_media_spam: bool = True
    few_shot: bool = False
    filter_lexical_train: bool = False
    filter_lexical_eval: bool = False
    snap_to_buyer: bool = True
    fallback_non_buyer_to_none: bool = False

    epochs: float = 2.0
    eval_every_epochs: float = 0.5
    batch_size: int = 2
    grad_accum_steps: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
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


def load_e2e_config(path: Path | str) -> E2EConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    model_raw = raw.pop("model", {})
    model_cfg = LLMModelConfig(**model_raw)
    return E2EConfig(model=model_cfg, **raw)


@dataclass
class E2ETrainRecord:
    chat_id: str
    vertical: str
    input_ids: list[int]
    labels: list[int]
    weight: float


def build_e2e_train_records(
    df: pd.DataFrame,
    tokenizer: Any,
    cfg: E2EConfig,
) -> tuple[list[E2ETrainRecord], dict[str, int]]:
    eos_id = int(tokenizer.eos_token_id)
    records: list[E2ETrainRecord] = []
    skipped_filter = 0
    truncated = 0

    for row in df.itertuples():
        payload = str(row.payload)
        if cfg.filter_lexical_train and not buyer_has_price_like(payload):
            skipped_filter += 1
            continue

        vertical = str(row.vertical)
        target = str(row.target)
        dialogue_text = format_llm_dialogue(
            payload,
            collapse_media_spam=cfg.collapse_media_spam,
            max_chars=cfg.max_dialogue_chars,
        )
        messages = build_e2e_messages(vertical, dialogue_text, few_shot=cfg.few_shot)
        prompt_text = apply_chat_template_safe(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=cfg.model.enable_thinking,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False) + [eos_id]

        max_prompt = cfg.max_seq_len - len(target_ids)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
            truncated += 1

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        records.append(
            E2ETrainRecord(
                chat_id=str(row.chat_id),
                vertical=vertical,
                input_ids=input_ids,
                labels=labels,
                weight=float(cfg.vertical_weights.get(vertical, 1.0)),
            )
        )

    stats = {
        "total_rows": len(df),
        "kept_records": len(records),
        "skipped_lexical_filter": skipped_filter,
        "truncated_prompts": truncated,
    }
    return records, stats


class E2ETrainDataset(Dataset):
    def __init__(self, records: list[E2ETrainRecord]) -> None:
        self.records = records

    def lengths(self) -> list[int]:
        return [len(r.input_ids) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> E2ETrainRecord:
        return self.records[idx]


SEQ_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048, 2560)


def _snap_to_bucket(length: int, pad_to_multiple_of: int = 64) -> int:
    for b in SEQ_BUCKETS:
        if length <= b:
            return b
    rem = length % pad_to_multiple_of
    return length if rem == 0 else length + (pad_to_multiple_of - rem)


class E2ETrainCollator:
    def __init__(
        self,
        pad_token_id: int,
        pad_to_multiple_of: int = 64,
        use_buckets: bool = True,
    ) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
        self.use_buckets = use_buckets

    def __call__(self, batch: list[E2ETrainRecord]) -> dict[str, torch.Tensor]:
        max_len = max(len(x.input_ids) for x in batch)
        if self.use_buckets:
            max_len = _snap_to_bucket(max_len, self.pad_to_multiple_of)
        elif self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        weights = torch.tensor([x.weight for x in batch], dtype=torch.float32)

        for i, rec in enumerate(batch):
            n = len(rec.input_ids)
            input_ids[i, :n] = torch.tensor(rec.input_ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(rec.labels, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "weights": weights,
        }


def compute_sliced_example_normalized_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute completion-only CE loss via sliced lm_head, normalized per example."""
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    weights = batch["weights"].to(device, non_blocking=True)

    # Shift targets: position t predicts label at t+1.
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100

    # Pad a trailing False column so mask aligns with hidden_states[:, :-1, :].
    full_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
    full_mask[:, :-1] = valid_mask

    selected_hidden, lm_head = forward_hidden_states_and_lm_head(
        model, input_ids, attention_mask, positions_mask=full_mask
    )
    selected_logits = lm_head(selected_hidden).float()
    selected_targets = shift_labels[valid_mask]
    token_losses = F.cross_entropy(selected_logits, selected_targets, reduction="none")

    # Average loss per example so 1-token NONE and multi-token prices weigh equally.
    example_indices = torch.nonzero(valid_mask, as_tuple=False)[:, 0]
    bsz = input_ids.size(0)
    per_ex_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
    per_ex_cnt = torch.zeros(bsz, device=device, dtype=torch.float32)
    per_ex_sum.scatter_add_(0, example_indices, token_losses)
    per_ex_cnt.scatter_add_(0, example_indices, torch.ones_like(token_losses))
    per_ex_loss = per_ex_sum / per_ex_cnt.clamp_min(1.0)
    return (per_ex_loss * weights).sum() / weights.sum().clamp_min(1e-6)


@torch.inference_mode()
def predict_e2e_df(
    model: torch.nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    cfg: E2EConfig,
    desc: str = "e2e_eval",
) -> tuple[pd.DataFrame, dict[str, int]]:
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", False)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    model.eval()
    try:
        return _predict_e2e_df_inner(model, tokenizer, df, cfg, desc=desc)
    finally:
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = prev_use_cache
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )


def _predict_e2e_df_inner(
    model: torch.nn.Module,
    tokenizer: Any,
    df: pd.DataFrame,
    cfg: E2EConfig,
    desc: str = "e2e_eval",
) -> tuple[pd.DataFrame, dict[str, int]]:
    device = next(model.parameters()).device
    torch_dtype = resolve_torch_dtype(cfg.model.dtype)

    none_ids = tokenizer.encode(NONE_LABEL, add_special_tokens=False)
    none_first_id = int(none_ids[0])
    eos_id = int(tokenizer.eos_token_id)

    eval_items: list[dict[str, Any]] = []
    skipped_ids: set[str] = set()
    for row in df.itertuples():
        cid = str(row.chat_id)
        payload = str(row.payload)
        if cfg.filter_lexical_eval and not buyer_has_price_like(payload):
            skipped_ids.add(cid)
            continue

        dialogue_text = format_llm_dialogue(
            payload,
            collapse_media_spam=cfg.collapse_media_spam,
            max_chars=cfg.max_dialogue_chars,
        )
        messages = build_e2e_messages(str(row.vertical), dialogue_text, few_shot=cfg.few_shot)
        prompt_text = apply_chat_template_safe(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=cfg.model.enable_thinking,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        max_prompt = cfg.max_seq_len - cfg.max_new_tokens
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        eval_items.append({"chat_id": cid, "input_ids": prompt_ids})

    # Length-sort descending for minimal left-padding waste during batched generation.
    eval_items.sort(key=lambda x: len(x["input_ids"]), reverse=True)
    pad_id = int(tokenizer.pad_token_id)

    gen_map: dict[str, tuple[str, float, float]] = {}
    pbar = tqdm(range(0, len(eval_items), cfg.eval_batch_size), desc=desc, leave=False)
    for start in pbar:
        chunk = eval_items[start : start + cfg.eval_batch_size]
        max_len = _snap_to_bucket(max(len(x["input_ids"]) for x in chunk))

        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, item in enumerate(chunk):
            n = len(item["input_ids"])
            input_ids[i, max_len - n :] = torch.tensor(
                item["input_ids"], dtype=torch.long, device=device
            )
            attention_mask[i, max_len - n :] = 1

        with torch.amp.autocast("cuda", dtype=torch_dtype, enabled=torch.cuda.is_available()):
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        sequences = gen_out.sequences[:, max_len:]
        scores = gen_out.scores  # tuple of [B, vocab] per generated step
        step0_logprobs = F.log_softmax(scores[0].float(), dim=-1) if scores else None

        for i, item in enumerate(chunk):
            gen_ids = sequences[i].tolist()
            # Truncate at first EOS token.
            if eos_id in gen_ids:
                eos_pos = gen_ids.index(eos_id)
                eff_ids = gen_ids[:eos_pos]
                score_steps = min(eos_pos + 1, len(scores))
            else:
                eff_ids = gen_ids
                score_steps = len(scores)

            raw_text = tokenizer.decode(eff_ids, skip_special_tokens=True)

            # Sequence mean log-prob and first-token NONE log-prob proxy for calibration/blending.
            logp_none_0 = (
                float(step0_logprobs[i, none_first_id].item())
                if step0_logprobs is not None
                else -10.0
            )
            step_lps: list[float] = []
            for t in range(score_steps):
                tok_id = int(sequences[i, t].item())
                lp = float(F.log_softmax(scores[t][i].float(), dim=-1)[tok_id].item())
                step_lps.append(lp)
            mean_logp_gen = float(np.mean(step_lps)) if step_lps else -10.0
            gen_map[item["chat_id"]] = (raw_text, mean_logp_gen, logp_none_0)

    status_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for row in df.itertuples():
        cid = str(row.chat_id)
        vertical = str(row.vertical)
        target = str(row.target) if hasattr(row, "target") else None
        payload = str(row.payload)

        if cid in skipped_ids:
            status_counts["skipped_lexical"] += 1
            pred_row: dict[str, Any] = {
                "chat_id": cid,
                "vertical": vertical,
                "raw_pred": NONE_LABEL,
                "pred": NONE_LABEL,
                "status": "skipped_lexical",
                "mean_logp_gen": 0.0,
                "logp_none_0": 0.0,
                "margin_llm": -15.0,
            }
            if target is not None:
                pred_row["target"] = target
            rows.append(pred_row)
            continue

        raw_text, mean_logp_gen, logp_none_0 = gen_map[cid]
        msgs = json.loads(payload)
        buyer_texts = [str(m.get("text", "")) for m in msgs if not bool(m.get("side", False))]
        seller_texts = [str(m.get("text", "")) for m in msgs if bool(m.get("side", False))]
        pred, status = postprocess_e2e_prediction(
            raw_text,
            buyer_texts=buyer_texts,
            seller_texts=seller_texts,
            snap_to_buyer=cfg.snap_to_buyer,
            fallback_non_buyer_to_none=cfg.fallback_non_buyer_to_none,
        )
        status_counts[status] += 1
        p_none0 = min(max(math.exp(logp_none_0), 1e-7), 1.0 - 1e-7)
        margin_llm = float(math.log(1.0 - p_none0) - math.log(p_none0))

        pred_row = {
            "chat_id": cid,
            "vertical": vertical,
            "raw_pred": raw_text,
            "pred": pred,
            "status": status,
            "mean_logp_gen": mean_logp_gen,
            "logp_none_0": logp_none_0,
            "margin_llm": margin_llm,
        }
        if target is not None:
            pred_row["target"] = target
        rows.append(pred_row)

    return pd.DataFrame(rows), dict(status_counts)


def _save_e2e_artifacts(
    out_dir: Path,
    val_pred_df: pd.DataFrame,
    val_status: dict[str, int],
    test_pred_df: pd.DataFrame | None,
    test_status: dict[str, int] | None,
    test_df: pd.DataFrame | None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics, stats = compute_metrics(
        val_pred_df["vertical"], val_pred_df["target"], val_pred_df["pred"]
    )
    val_pred_df.to_csv(out_dir / "val_predictions.csv", index=False)

    # Also evaluate strict fallback (non-buyer predictions -> NONE) for diagnostic comparison.
    strict_preds = val_pred_df["pred"].where(
        ~val_pred_df["status"].isin(["seller_only", "not_in_buyer"]), NONE_LABEL
    )
    strict_metrics, _ = compute_metrics(
        val_pred_df["vertical"], val_pred_df["target"], strict_preds
    )

    payload: dict[str, Any] = {
        "metrics": metrics,
        "strict_non_buyer_fallback_metrics": strict_metrics,
        "per_vertical": {v: asdict(stats[v]) for v in VERTICALS},
        "val_status_counts": val_status,
        "test_status_counts": test_status,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if test_pred_df is not None and test_df is not None:
        test_pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
        sub = pd.DataFrame(
            {
                "chat_id": test_pred_df["chat_id"].astype(str),
                "target_price": test_pred_df["pred"].astype(str),
            }
        )
        validate_submission(sub, test_df)
        sub.to_csv(out_dir / "answer.csv", index=False)
    return payload


def run_e2e_inference_experiment(cfg: E2EConfig) -> dict[str, Any]:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(cfg), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    val_df = load_csv(cfg.val_path)
    test_df = load_csv(cfg.test_path, is_test=True)

    t0 = time.time()
    model, tokenizer = load_model_for_inference(cfg.model, adapter_path=cfg.adapter_path)

    with start_run(
        run_name=cfg.run_name,
        experiment_name=cfg.experiment_name,
        params={
            "mode": cfg.mode,
            "model_name": cfg.model.model_name,
            "load_in_4bit": cfg.model.load_in_4bit,
            "dtype": cfg.model.dtype,
            "few_shot": cfg.few_shot,
            "filter_lexical_eval": cfg.filter_lexical_eval,
            "snap_to_buyer": cfg.snap_to_buyer,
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

        val_pred, val_status = predict_e2e_df(model, tokenizer, val_df, cfg, desc="val_e2e")
        test_pred, test_status = predict_e2e_df(model, tokenizer, test_df, cfg, desc="test_e2e")
        res = _save_e2e_artifacts(out_dir, val_pred, val_status, test_pred, test_status, test_df)
        mlflow.log_metrics(res["metrics"])
        mlflow.log_metrics(
            {f"strict_{k}": v for k, v in res["strict_non_buyer_fallback_metrics"].items()}
        )

        elapsed = round(time.time() - t0, 1)
        res["elapsed_sec"] = elapsed
        mlflow.log_metric("elapsed_sec", elapsed)
        (out_dir / "summary.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(out_dir / "summary.json"))

    return res


def train_e2e(cfg: E2EConfig) -> dict[str, Any]:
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

    t0 = time.time()
    model, tokenizer, model_info = load_model_for_training(
        cfg.model, resume_adapter_path=cfg.adapter_path
    )
    torch_dtype = resolve_torch_dtype(cfg.model.dtype)

    train_records, rec_stats = build_e2e_train_records(train_df, tokenizer, cfg)
    logger.info("Built %d E2E training records: %s", len(train_records), rec_stats)

    train_ds = E2ETrainDataset(train_records)
    collator = E2ETrainCollator(pad_token_id=int(tokenizer.pad_token_id))
    sampler = LengthGroupedBatchSampler(
        train_ds.lengths(), batch_size=cfg.batch_size, seed=cfg.seed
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
            "mode": "train_e2e",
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
            "filter_lexical_train": cfg.filter_lexical_train,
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
            sampler.set_epoch(epoch_int)

            for batch in train_loader:
                with torch.amp.autocast(
                    "cuda", dtype=torch_dtype, enabled=torch.cuda.is_available()
                ):
                    loss = compute_sliced_example_normalized_loss(model, batch)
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
                        val_pred, val_status = predict_e2e_df(
                            model, tokenizer, val_df, cfg, desc=f"val_e2e_s{global_step}"
                        )
                        metrics, _ = compute_metrics(
                            val_pred["vertical"], val_pred["target"], val_pred["pred"]
                        )
                        epoch_frac = round(global_step / steps_per_epoch, 3)
                        period_loss = eval_loss_sum / max(eval_loss_cnt, 1)
                        eval_loss_sum = 0.0
                        eval_loss_cnt = 0
                        mlflow.log_metrics(
                            {f"eval_{k}": v for k, v in metrics.items()}, step=global_step
                        )
                        history.append(
                            {
                                "step": global_step,
                                "epoch": epoch_frac,
                                "train_loss": period_loss,
                                "val_macro_f1": metrics["macro_f1"],
                                **{f"val_f1_{v}": metrics[f"f1_{v}"] for v in VERTICALS},
                                "status": val_status,
                                **metrics,
                            }
                        )
                        curves_path = save_learning_curves(
                            history,
                            out_dir / "learning_curves.png",
                            step_history=step_history or None,
                            title=f"Learning Curves — {cfg.run_name}",
                        )
                        mlflow.log_artifact(str(curves_path))
                        logger.info(
                            "Step %d (ep %.2f) macro=%.5f G=%.4f T=%.4f R=%.4f S=%.4f status=%s",
                            global_step,
                            epoch_frac,
                            metrics["macro_f1"],
                            metrics["f1_Goods"],
                            metrics["f1_Transport"],
                            metrics["f1_Realty"],
                            metrics["f1_Services"],
                            val_status,
                        )
                        if metrics["macro_f1"] > best_macro:
                            best_macro = metrics["macro_f1"]
                            best_metrics = dict(metrics)
                            best_adapter_dir.mkdir(parents=True, exist_ok=True)
                            model.save_pretrained(best_adapter_dir)
                            tokenizer.save_pretrained(best_adapter_dir)
                            val_pred.to_csv(out_dir / "val_predictions.csv", index=False)
                        model.train()

                    if global_step >= total_steps:
                        break

        pbar.close()

        from peft import load_peft_weights, set_peft_model_state_dict

        if best_adapter_dir.exists():
            set_peft_model_state_dict(model, load_peft_weights(str(best_adapter_dir)))

        val_pred_best, val_status_best = predict_e2e_df(
            model, tokenizer, val_df, cfg, desc="final_val_e2e"
        )
        test_pred_best, test_status_best = predict_e2e_df(
            model, tokenizer, test_df, cfg, desc="final_test_e2e"
        )
        final_res = _save_e2e_artifacts(
            out_dir, val_pred_best, val_status_best, test_pred_best, test_status_best, test_df
        )
        mlflow.log_metrics(final_res["metrics"])
        mlflow.log_metrics(
            {f"strict_{k}": v for k, v in final_res["strict_non_buyer_fallback_metrics"].items()}
        )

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
            "final": final_res,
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
        description="Run LLM end-to-end price extraction (zero/few-shot or LoRA)."
    )
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()
    cfg = load_e2e_config(args.config)
    if cfg.mode in {"zero_shot", "few_shot"}:
        res = run_e2e_inference_experiment(cfg)
    elif cfg.mode == "train":
        res = train_e2e(cfg)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
