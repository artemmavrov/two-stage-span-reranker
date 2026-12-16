from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Adafactor, AutoTokenizer, get_cosine_schedule_with_warmup

from price_from_dialogue.candidates import save_candidate_pools
from price_from_dialogue.data import (
    FormattedDialogue,
    LengthGroupedBatchSampler,
    QADataCollator,
    QADataset,
    QAFeature,
    build_qa_features,
    deduplicate_train,
    format_dataframe,
    load_csv,
)
from price_from_dialogue.decoding import (
    DialogueCandidatePool,
    SpanCandidate,
    aggregate_dialogue_topk,
    apply_threshold,
    compute_topk_metrics,
    tune_global_threshold,
)
from price_from_dialogue.metrics import VERTICALS, compute_metrics, validate_submission
from price_from_dialogue.model import ExtractivePriceModel, ModelConfig
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import log_dataset_version, start_run


@dataclass
class TrainConfig:
    run_name: str = "baseline_rumodernbert_base"
    experiment_name: str = "price_from_dialogue"
    train_path: str = "../data/train.csv"
    val_path: str = "../data/val.csv"
    test_path: str = "../data/test.csv"
    output_dir: str = "outputs/baseline_rumodernbert_base"
    dataset_name: str = ""
    dataset_version: str = ""
    shuffle_train: bool = False
    filter_vertical: str | None = None
    init_from_checkpoint: str | None = None

    model: ModelConfig = field(default_factory=ModelConfig)

    max_length: int = 768
    stride: int = 128
    collapse_media_spam: bool = True
    include_vertical: bool = True
    pair_vertical: bool = False
    mask_seller_logits: bool = True
    vertical_weights: dict[str, float] = field(default_factory=dict)
    synthetic_weight: float = 1.0

    epochs: int = 5
    evals_per_epoch: int = 1
    batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 2
    learning_rate: float = 3e-5
    head_lr_mult: float = 5.0
    optimizer_name: str = "adamw"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True
    bf16: bool = False
    grad_scaler_init_scale: float = 2048.0
    seed: int = 42
    num_workers: int = 2
    log_every_steps: int = 50

    max_answer_tokens: int = 16
    max_answer_chars: int = 0
    forbid_mid_alpha_word: bool = False
    filter_non_price_like: bool = False
    max_per_cluster: int = 0
    overlap_penalty: float = 0.0
    n_best: int = 20
    top_k_candidates: int = 5
    enforce_same_message: bool = True
    cls_score_weight: float = 0.0
    selection_metric: str = "macro_f1"
    generate_test_predictions: bool = True

    @classmethod
    def from_yaml(cls, path: Path | str) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        model_raw = raw.pop("model", {})
        model_cfg = ModelConfig(**model_raw)
        return cls(model=model_cfg, **raw)

    def flat_params(self) -> dict[str, Any]:
        data = asdict(self)
        model_data = data.pop("model")
        for k, v in model_data.items():
            data[f"model_{k}"] = v
        vw = data.pop("vertical_weights", {})
        if vw:
            for k, v in vw.items():
                data[f"weight_{k}"] = v
        return data


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: ExtractivePriceModel, cfg: TrainConfig
) -> torch.optim.Optimizer:
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    encoder_decay, encoder_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = not name.startswith("encoder.")
        is_no_decay = any(nd in name for nd in no_decay)
        if is_head:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (encoder_no_decay if is_no_decay else encoder_decay).append(param)

    head_lr = cfg.learning_rate * cfg.head_lr_mult
    groups = [
        {"params": encoder_decay, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": encoder_no_decay, "lr": cfg.learning_rate, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": cfg.weight_decay},
        {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    if cfg.optimizer_name.lower() == "adafactor":
        return Adafactor(
            groups,
            lr=cfg.learning_rate,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    return torch.optim.AdamW(groups)


@torch.no_grad()
def predict_topk_candidates(
    model: ExtractivePriceModel,
    dialogues: list[FormattedDialogue],
    features: list[QAFeature],
    collator: QADataCollator,
    device: torch.device,
    batch_size: int = 32,
    use_fp16: bool = True,
    use_bf16: bool = False,
    top_k: int = 5,
    max_answer_tokens: int = 16,
    n_best: int = 20,
    enforce_same_message: bool = True,
    max_answer_chars: int = 0,
    forbid_mid_alpha_word: bool = False,
    filter_non_price_like: bool = False,
    max_per_cluster: int = 0,
    overlap_penalty: float = 0.0,
    num_workers: int = 2,
) -> tuple[list[DialogueCandidatePool], float | None]:
    model.eval()
    # Sort windows by length for fast inference, then restore original order.
    order = sorted(range(len(features)), key=lambda i: len(features[i].input_ids), reverse=True)
    sorted_feats = [features[i] for i in order]
    loader = DataLoader(
        QADataset(sorted_feats),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_start: list[np.ndarray | None] = [None] * len(features)
    all_end: list[np.ndarray | None] = [None] * len(features)
    all_cls: list[float | None] = [None] * len(features)
    all_span: list[np.ndarray | None] = [None] * len(features)
    has_cls = model.cls_head is not None
    has_span = False
    losses: list[float] = []

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_enabled = (use_fp16 or use_bf16) and device.type == "cuda"
    cursor = 0
    for batch in loader:
        bsz = batch["input_ids"].size(0)
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(**inputs)

        if "loss" in out:
            losses.append(float(out["loss"].item()))

        s_np = out["start_logits"].detach().cpu().numpy()
        e_np = out["end_logits"].detach().cpu().numpy()
        c_np = out["cls_logits"].detach().cpu().numpy() if has_cls and "cls_logits" in out else None
        sp_np = out["span_logits"].detach().cpu().numpy() if "span_logits" in out else None
        if sp_np is not None:
            has_span = True

        for j in range(bsz):
            orig_idx = order[cursor + j]
            seq_len = len(features[orig_idx].input_ids)
            all_start[orig_idx] = s_np[j, :seq_len]
            all_end[orig_idx] = e_np[j, :seq_len]
            if c_np is not None:
                all_cls[orig_idx] = float(c_np[j])
            if sp_np is not None:
                all_span[orig_idx] = sp_np[j, :seq_len]
        cursor += bsz

    start_list = [arr for arr in all_start if arr is not None]
    end_list = [arr for arr in all_end if arr is not None]
    cls_list = [float(x) for x in all_cls if x is not None] if has_cls else None
    span_list = [arr for arr in all_span if arr is not None] if has_span else None

    pools = aggregate_dialogue_topk(
        dialogues=dialogues,
        features=features,
        all_start_logits=start_list,
        all_end_logits=end_list,
        all_cls_logits=cls_list,
        all_span_logits=span_list,
        top_k=top_k,
        max_answer_tokens=max_answer_tokens,
        n_best=n_best,
        enforce_same_message=enforce_same_message,
        max_answer_chars=max_answer_chars,
        forbid_mid_alpha_word=forbid_mid_alpha_word,
        filter_non_price_like=filter_non_price_like,
        max_per_cluster=max_per_cluster,
        overlap_penalty=overlap_penalty,
    )
    mean_loss = float(np.mean(losses)) if losses else None
    return pools, mean_loss


@torch.no_grad()
def predict_candidates(
    model: ExtractivePriceModel,
    dialogues: list[FormattedDialogue],
    features: list[QAFeature],
    collator: QADataCollator,
    device: torch.device,
    batch_size: int = 32,
    use_fp16: bool = True,
    use_bf16: bool = False,
    max_answer_tokens: int = 16,
    n_best: int = 20,
    enforce_same_message: bool = True,
    num_workers: int = 2,
) -> tuple[list[SpanCandidate], float | None]:
    pools, mean_loss = predict_topk_candidates(
        model=model,
        dialogues=dialogues,
        features=features,
        collator=collator,
        device=device,
        batch_size=batch_size,
        use_fp16=use_fp16,
        use_bf16=use_bf16,
        top_k=1,
        max_answer_tokens=max_answer_tokens,
        n_best=n_best,
        enforce_same_message=enforce_same_message,
        num_workers=num_workers,
    )
    return [p.top1 for p in pools], mean_loss


def train_and_evaluate(cfg: TrainConfig, config_path: Path | None = None) -> dict[str, float]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    seed_everything(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"price_from_dialogue.{cfg.run_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    train_df_raw = load_csv(cfg.train_path, is_test=False)
    train_df, dedup_stats = deduplicate_train(train_df_raw)
    val_df = load_csv(cfg.val_path, is_test=False)

    if cfg.filter_vertical is not None:
        if cfg.filter_vertical not in VERTICALS:
            raise ValueError(f"Unknown filter_vertical: {cfg.filter_vertical!r}")
        train_df = train_df[train_df["vertical"] == cfg.filter_vertical].reset_index(drop=True)
        val_df = val_df[val_df["vertical"] == cfg.filter_vertical].reset_index(drop=True)
        active_verticals: tuple[str, ...] = (cfg.filter_vertical,)
    else:
        active_verticals = VERTICALS

    if cfg.shuffle_train:
        train_df = train_df.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)

    tokenizer_src = cfg.init_from_checkpoint or cfg.model.model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    use_inline_vertical = cfg.include_vertical and not cfg.pair_vertical
    use_pair_vertical = cfg.include_vertical and cfg.pair_vertical

    train_dialogues = format_dataframe(
        train_df,
        collapse_media_spam=cfg.collapse_media_spam,
        include_vertical=use_inline_vertical,
    )
    val_dialogues = format_dataframe(
        val_df,
        collapse_media_spam=cfg.collapse_media_spam,
        include_vertical=use_inline_vertical,
    )

    train_features, train_feat_stats = build_qa_features(
        train_dialogues,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        stride=cfg.stride,
        is_train=True,
        mask_seller_logits=cfg.mask_seller_logits,
        pair_vertical=use_pair_vertical,
        vertical_weights=cfg.vertical_weights or None,
        synthetic_weight=cfg.synthetic_weight,
    )
    val_features, val_feat_stats = build_qa_features(
        val_dialogues,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        stride=cfg.stride,
        is_train=False,
        mask_seller_logits=cfg.mask_seller_logits,
        pair_vertical=use_pair_vertical,
    )

    lengths = [len(f.input_ids) for f in train_features]
    batch_sampler = LengthGroupedBatchSampler(
        lengths=lengths,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        QADataset(train_features),
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if cfg.init_from_checkpoint is not None:
        model = ExtractivePriceModel.load_checkpoint(
            cfg.init_from_checkpoint, map_location=device
        )
        model.cfg.dropout = cfg.model.dropout
        model.cfg.label_smoothing = cfg.model.label_smoothing
        model.cfg.aux_cls_weight = cfg.model.aux_cls_weight
        for drop in model.dropouts:
            drop.p = cfg.model.dropout
        if cfg.model.gradient_checkpointing:
            model.encoder.gradient_checkpointing_enable()
        model.to(device)
    else:
        model = ExtractivePriceModel(cfg.model, pretrained=True).to(device)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    amp_enabled = (cfg.fp16 or cfg.bf16) and device.type == "cuda"
    scaler_enabled = cfg.fp16 and (not cfg.bf16) and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=cfg.grad_scaler_init_scale, enabled=scaler_enabled
    )

    val_verticals = list(val_df["vertical"])
    val_targets = list(val_df["target"])

    params = cfg.flat_params()
    params.update({f"dedup_{k}": v for k, v in dedup_stats.items()})
    params["train_windows"] = train_feat_stats["num_windows"]
    params["train_skipped_unalignable"] = train_feat_stats["skipped_unalignable"]
    params["val_windows"] = val_feat_stats["num_windows"]
    params["device"] = str(device)
    if device.type == "cuda":
        params["gpu_name"] = torch.cuda.get_device_name(0)

    best_selection_score = -1.0
    best_epoch = -1.0
    best_model_dir = output_dir / "best_model"

    tags: dict[str, str] = {"model_name": cfg.model.model_name, "task": "extractive_qa"}
    if cfg.filter_vertical is not None:
        tags["filter_vertical"] = cfg.filter_vertical
    if cfg.init_from_checkpoint is not None:
        tags["init_from_checkpoint"] = cfg.init_from_checkpoint

    with start_run(
        run_name=cfg.run_name,
        experiment_name=cfg.experiment_name,
        params=params,
        tags=tags,
    ):
        cfg_dump_path = output_dir / "resolved_config.yaml"
        cfg_dump_path.write_text(
            yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(cfg_dump_path))
        if config_path is not None:
            mlflow.log_artifact(str(config_path))

        train_ds_name = cfg.dataset_name or Path(cfg.train_path).stem
        log_dataset_version(
            df=train_df,
            name=train_ds_name,
            context="training",
            source=cfg.train_path,
            version=cfg.dataset_version or None,
            target_col="target",
            artifact_dir=output_dir,
        )
        log_dataset_version(
            df=val_df,
            name=(
                f"{Path(cfg.val_path).stem}_{cfg.filter_vertical.lower()}"
                if cfg.filter_vertical
                else Path(cfg.val_path).stem
            ),
            context="validation",
            source=cfg.val_path,
            target_col="target",
            artifact_dir=output_dir,
        )

        t0 = time.perf_counter()
        global_opt_step = 0
        eval_counter = 0
        epoch_history: list[dict[str, float]] = []
        step_history: list[tuple[int, float]] = []
        evals_per_ep = max(int(cfg.evals_per_epoch), 1)
        n_loader = len(train_loader)
        eval_step_points = sorted(
            {max(1, round(n_loader * k / evals_per_ep)) for k in range(1, evals_per_ep + 1)}
        )

        if cfg.init_from_checkpoint is not None:
            init_cands, _ = predict_candidates(
                model=model,
                dialogues=val_dialogues,
                features=val_features,
                collator=collator,
                device=device,
                batch_size=cfg.eval_batch_size,
                use_fp16=cfg.fp16,
                max_answer_tokens=cfg.max_answer_tokens,
                n_best=cfg.n_best,
                enforce_same_message=cfg.enforce_same_message,
                num_workers=cfg.num_workers,
            )
            init_preds = apply_threshold(
                init_cands, threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            init_metrics_raw, _ = compute_metrics(val_verticals, val_targets, init_preds)
            init_metrics = {f"f1_{v}": init_metrics_raw[f"f1_{v}"] for v in active_verticals}
            init_metrics["macro_f1"] = sum(
                init_metrics[f"f1_{v}"] for v in active_verticals
            ) / len(active_verticals)
            mlflow.log_metrics(
                {
                    "init_val_macro_f1": init_metrics["macro_f1"],
                    **{f"init_val_{k}": v for k, v in init_metrics.items() if k != "macro_f1"},
                },
                step=0,
            )
            logger.info(
                "Epoch 0.00/%d (init checkpoint) | val_macro_f1=%.4f | %s",
                cfg.epochs,
                init_metrics["macro_f1"],
                " ".join(f"{v}={init_metrics[f'f1_{v}']:.4f}" for v in active_verticals),
            )
            best_selection_score = init_metrics["macro_f1"]
            best_epoch = 0.0
            model.save_checkpoint(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            batch_sampler.set_epoch(epoch)
            optimizer.zero_grad(set_to_none=True)

            running_loss = 0.0
            eval_window_loss = 0.0
            eval_window_batches = 0
            window_loss = 0.0
            window_batches = 0
            n_batches = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)

            for step, batch in enumerate(pbar, start=1):
                inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = model(**inputs)
                    loss = out["loss"] / cfg.grad_accum_steps

                scaler.scale(loss).backward()
                raw_loss = float(out["loss"].item())
                running_loss += raw_loss
                eval_window_loss += raw_loss
                eval_window_batches += 1
                window_loss += raw_loss
                window_batches += 1
                n_batches += 1

                if step % cfg.grad_accum_steps == 0 or step == n_loader:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scale_before = scaler.get_scale() if scaler_enabled else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if not scaler_enabled or scaler.get_scale() >= scale_before:
                        scheduler.step()
                    global_opt_step += 1

                    if cfg.log_every_steps > 0 and global_opt_step % cfg.log_every_steps == 0:
                        avg_win_loss = window_loss / max(window_batches, 1)
                        step_history.append((global_opt_step, avg_win_loss))
                        mlflow.log_metrics(
                            {
                                "train_loss_step": avg_win_loss,
                                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                            },
                            step=global_opt_step,
                        )
                        window_loss = 0.0
                        window_batches = 0

                if step % 50 == 0:
                    pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

                if step in eval_step_points:
                    eval_counter += 1
                    epoch_frac = round((epoch - 1) + step / n_loader, 2)
                    seg_loss = eval_window_loss / max(eval_window_batches, 1)
                    eval_window_loss = 0.0
                    eval_window_batches = 0

                    val_pools_eval, val_loss = predict_topk_candidates(
                        model=model,
                        dialogues=val_dialogues,
                        features=val_features,
                        collator=collator,
                        device=device,
                        batch_size=cfg.eval_batch_size,
                        use_fp16=cfg.fp16,
                        use_bf16=cfg.bf16,
                        top_k=cfg.top_k_candidates,
                        max_answer_tokens=cfg.max_answer_tokens,
                        n_best=cfg.n_best,
                        enforce_same_message=cfg.enforce_same_message,
                        max_answer_chars=cfg.max_answer_chars,
                        forbid_mid_alpha_word=cfg.forbid_mid_alpha_word,
                        filter_non_price_like=cfg.filter_non_price_like,
                        max_per_cluster=cfg.max_per_cluster,
                        overlap_penalty=cfg.overlap_penalty,
                        num_workers=cfg.num_workers,
                    )
                    val_candidates = [p.top1 for p in val_pools_eval]
                    val_preds = apply_threshold(
                        val_candidates, threshold=0.0, cls_weight=cfg.cls_score_weight
                    )
                    val_metrics_raw, _ = compute_metrics(val_verticals, val_targets, val_preds)
                    val_metrics = {f"f1_{v}": val_metrics_raw[f"f1_{v}"] for v in active_verticals}
                    val_metrics["macro_f1"] = sum(
                        val_metrics[f"f1_{v}"] for v in active_verticals
                    ) / len(active_verticals)
                    topk_metrics = compute_topk_metrics(
                        val_pools_eval, val_verticals, val_targets, active_verticals
                    )

                    epoch_log: dict[str, float] = {
                        "epoch_frac": epoch_frac,
                        "train_loss": seg_loss,
                        "val_macro_f1": val_metrics["macro_f1"],
                        **{f"val_{k}": v for k, v in val_metrics.items() if k != "macro_f1"},
                        "val_macro_recall_at_k": topk_metrics["macro_recall_at_k"],
                        "val_oracle_macro_f1": topk_metrics["oracle_macro_f1"],
                        "val_routed_rate": topk_metrics["routed_rate"],
                        **{
                            f"val_recall_at_k_{v}": topk_metrics[f"recall_at_k_{v}"]
                            for v in active_verticals
                        },
                    }
                    if val_loss is not None:
                        epoch_log["val_loss"] = val_loss
                    mlflow.log_metrics(epoch_log, step=eval_counter)

                    epoch_row = {"epoch": epoch_frac, **epoch_log}
                    epoch_history.append(epoch_row)
                    history_csv = output_dir / "epoch_history.csv"
                    pd.DataFrame(epoch_history).to_csv(history_csv, index=False, encoding="utf-8")
                    curves_png = save_learning_curves(
                        epoch_history=epoch_history,
                        output_path=output_dir / "learning_curves.png",
                        step_history=step_history or None,
                        title=f"Learning Curves — {cfg.run_name}",
                    )
                    mlflow.log_artifact(str(curves_png))
                    mlflow.log_artifact(str(history_csv))

                    logger.info(
                        "Epoch %.2f/%d | train_loss=%.4f | val_f1=%.4f | "
                        "R@%d=%.4f (oracle=%.4f routed=%.1f%%) | %s",
                        epoch_frac,
                        cfg.epochs,
                        seg_loss,
                        val_metrics["macro_f1"],
                        cfg.top_k_candidates,
                        topk_metrics["macro_recall_at_k"],
                        topk_metrics["oracle_macro_f1"],
                        100.0 * topk_metrics["routed_rate"],
                        " ".join(
                            f"{v}={val_metrics[f'f1_{v}']:.4f}/R={topk_metrics[f'recall_at_k_{v}']:.4f}"
                            for v in active_verticals
                        ),
                    )

                    if cfg.selection_metric == "macro_recall_at_5":
                        sel_score = topk_metrics["macro_recall_at_k"] + 0.05 * val_metrics[
                            "macro_f1"
                        ]
                    else:
                        sel_score = val_metrics["macro_f1"]

                    if sel_score > best_selection_score:
                        best_selection_score = sel_score
                        best_epoch = epoch_frac
                        model.save_checkpoint(best_model_dir)
                        tokenizer.save_pretrained(best_model_dir)

                    model.train()

        train_seconds = time.perf_counter() - t0
        mlflow.log_metric("train_seconds", train_seconds)
        mlflow.log_metric("best_epoch", best_epoch)

        # Final evaluation from best checkpoint.
        best_model = ExtractivePriceModel.load_checkpoint(best_model_dir, map_location=device)
        best_model.to(device)
        val_pools, _ = predict_topk_candidates(
            model=best_model,
            dialogues=val_dialogues,
            features=val_features,
            collator=collator,
            device=device,
            batch_size=cfg.eval_batch_size,
            use_fp16=cfg.fp16,
            use_bf16=cfg.bf16,
            top_k=cfg.top_k_candidates,
            max_answer_tokens=cfg.max_answer_tokens,
            n_best=cfg.n_best,
            enforce_same_message=cfg.enforce_same_message,
            max_answer_chars=cfg.max_answer_chars,
            forbid_mid_alpha_word=cfg.forbid_mid_alpha_word,
            filter_non_price_like=cfg.filter_non_price_like,
            max_per_cluster=cfg.max_per_cluster,
            overlap_penalty=cfg.overlap_penalty,
            num_workers=cfg.num_workers,
        )
        final_topk_metrics = compute_topk_metrics(
            val_pools, val_verticals, val_targets, active_verticals
        )
        mlflow.log_metrics(final_topk_metrics)
        val_cand_path = save_candidate_pools(
            val_pools, output_dir / f"val_candidates_top{cfg.top_k_candidates}.jsonl"
        )
        mlflow.log_artifact(str(val_cand_path))
        val_candidates = [p.top1 for p in val_pools]

        final_preds = apply_threshold(
            val_candidates, threshold=0.0, cls_weight=cfg.cls_score_weight
        )
        final_metrics_raw, final_stats_raw = compute_metrics(
            val_verticals, val_targets, final_preds
        )
        final_metrics = {f"f1_{v}": final_metrics_raw[f"f1_{v}"] for v in active_verticals}
        final_metrics["macro_f1"] = sum(
            final_metrics[f"f1_{v}"] for v in active_verticals
        ) / len(active_verticals)
        final_stats = {v: final_stats_raw[v] for v in active_verticals}
        mlflow.log_metrics(final_metrics)

        for v, st in final_stats.items():
            mlflow.log_metrics(
                {
                    f"precision_{v}": st.precision,
                    f"recall_{v}": st.recall,
                    f"fp_on_none_{v}": float(st.fp_on_none),
                    f"wrong_span_{v}": float(st.wrong_span_on_pos),
                    f"missed_pos_{v}": float(st.missed_pos),
                }
            )

        tuned_thr, tuned_metrics_raw = tune_global_threshold(
            val_candidates, val_verticals, val_targets, cls_weight=cfg.cls_score_weight
        )
        tuned_metrics = {f"f1_{v}": tuned_metrics_raw[f"f1_{v}"] for v in active_verticals}
        tuned_metrics["macro_f1"] = sum(
            tuned_metrics[f"f1_{v}"] for v in active_verticals
        ) / len(active_verticals)
        mlflow.log_metrics(
            {
                "tuned_threshold": tuned_thr,
                "tuned_macro_f1": tuned_metrics["macro_f1"],
                **{f"tuned_{k}": v for k, v in tuned_metrics.items() if k != "macro_f1"},
            }
        )

        # Save detailed val predictions and errors for inspection.
        val_pred_df = pd.DataFrame(
            {
                "chat_id": [c.chat_id for c in val_candidates],
                "vertical": val_verticals,
                "target": val_targets,
                "pred": final_preds,
                "candidate": [c.text for c in val_candidates],
                "margin": [c.margin for c in val_candidates],
                "cls_logit": [c.cls_logit for c in val_candidates],
            }
        )
        val_pred_path = output_dir / "val_predictions.csv"
        val_pred_df.to_csv(val_pred_path, index=False, encoding="utf-8")
        mlflow.log_artifact(str(val_pred_path))

        val_errors_path = output_dir / "val_errors.csv"
        val_pred_df[val_pred_df["target"] != val_pred_df["pred"]].to_csv(
            val_errors_path, index=False, encoding="utf-8"
        )
        mlflow.log_artifact(str(val_errors_path))

        summary = {
            "best_epoch": best_epoch,
            "train_seconds": round(train_seconds, 1),
            "selection_metric": cfg.selection_metric,
            "default_threshold_metrics": final_metrics,
            "topk_metrics": final_topk_metrics,
            "tuned_threshold": tuned_thr,
            "tuned_metrics": tuned_metrics,
            "per_vertical_stats": {v: asdict(st) for v, st in final_stats.items()},
        }
        summary_path = output_dir / "metrics_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(summary_path))

        if cfg.generate_test_predictions and Path(cfg.test_path).exists():
            test_df = load_csv(cfg.test_path, is_test=True)
            if cfg.filter_vertical is not None:
                test_df = test_df[test_df["vertical"] == cfg.filter_vertical].reset_index(
                    drop=True
                )
            test_dialogues = format_dataframe(
                test_df,
                collapse_media_spam=cfg.collapse_media_spam,
                include_vertical=use_inline_vertical,
            )
            test_features, _ = build_qa_features(
                test_dialogues,
                tokenizer=tokenizer,
                max_length=cfg.max_length,
                stride=cfg.stride,
                is_train=False,
                mask_seller_logits=cfg.mask_seller_logits,
                pair_vertical=use_pair_vertical,
            )
            test_pools, _ = predict_topk_candidates(
                model=best_model,
                dialogues=test_dialogues,
                features=test_features,
                collator=collator,
                device=device,
                batch_size=cfg.eval_batch_size,
                use_fp16=cfg.fp16,
                use_bf16=cfg.bf16,
                top_k=cfg.top_k_candidates,
                max_answer_tokens=cfg.max_answer_tokens,
                n_best=cfg.n_best,
                enforce_same_message=cfg.enforce_same_message,
                max_answer_chars=cfg.max_answer_chars,
                forbid_mid_alpha_word=cfg.forbid_mid_alpha_word,
                filter_non_price_like=cfg.filter_non_price_like,
                max_per_cluster=cfg.max_per_cluster,
                overlap_penalty=cfg.overlap_penalty,
                num_workers=cfg.num_workers,
            )
            test_cand_path = save_candidate_pools(
                test_pools, output_dir / f"test_candidates_top{cfg.top_k_candidates}.jsonl"
            )
            mlflow.log_artifact(str(test_cand_path))
            test_candidates = [p.top1 for p in test_pools]
            test_preds = apply_threshold(
                test_candidates, threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            test_pred_df = pd.DataFrame(
                {
                    "chat_id": [c.chat_id for c in test_candidates],
                    "vertical": list(test_df["vertical"]),
                    "pred": test_preds,
                    "candidate": [c.text for c in test_candidates],
                    "margin": [c.margin for c in test_candidates],
                    "cls_logit": [c.cls_logit for c in test_candidates],
                }
            )
            test_pred_path = output_dir / "test_predictions.csv"
            test_pred_df.to_csv(test_pred_path, index=False, encoding="utf-8")
            mlflow.log_artifact(str(test_pred_path))

            if cfg.filter_vertical is None:
                sub_df = pd.DataFrame(
                    {
                        "chat_id": test_df["chat_id"].astype(str),
                        "target_price": test_preds,
                    }
                )
                validate_submission(sub_df, test_df)
                answer_path = output_dir / "answer.csv"
                sub_df.to_csv(answer_path, index=False, encoding="utf-8")
                mlflow.log_artifact(str(answer_path))

            pos_rate = float((sub_df["target_price"] != "NONE").mean())
            mlflow.log_metric("test_positive_rate", pos_rate)

        print("\n=== FINAL BEST CHECKPOINT RESULTS ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return final_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train extractive QA model for Avito price task.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    train_and_evaluate(cfg, config_path=args.config)


if __name__ == "__main__":
    main()
