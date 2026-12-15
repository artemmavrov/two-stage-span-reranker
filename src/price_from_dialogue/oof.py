from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from price_from_dialogue.candidates import load_candidate_pools, save_candidate_pools
from price_from_dialogue.data import (
    LengthGroupedBatchSampler,
    QADataCollator,
    QADataset,
    build_qa_features,
    deduplicate_train,
    format_dataframe,
    format_dialogue,
    load_csv,
)
from price_from_dialogue.decoding import (
    DialogueCandidatePool,
    SpanCandidate,
    apply_threshold,
    compute_topk_metrics,
)
from price_from_dialogue.metrics import NONE_LABEL, VERTICALS, compute_metrics, validate_submission
from price_from_dialogue.model import ExtractivePriceModel
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import start_run
from price_from_dialogue.train import (
    TrainConfig,
    build_optimizer,
    predict_topk_candidates,
    seed_everything,
)


def make_grouped_stratified_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Stratify by (vertical, has_price) while keeping identical payloads in the same fold."""
    has_target = (df["target"] != NONE_LABEL).astype(int).astype(str)
    strat_key = df["vertical"].astype(str) + "_" + has_target
    groups = df["payload"].astype(str).map(lambda s: re.sub(r"\s+", " ", s.strip().lower()))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=df.index, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, strat_key, groups)):
        folds.iloc[val_idx] = fold_idx
    return folds


def merge_fold_candidate_pools(
    fold_pool_lists: list[list[DialogueCandidatePool]],
    top_k: int = 5,
) -> list[DialogueCandidatePool]:
    """Average span margins/scores across K fold models on the same dataset (val/test)."""
    if not fold_pool_lists:
        return []
    n_folds = len(fold_pool_lists)
    chat_order = [p.chat_id for p in fold_pool_lists[0]]
    by_fold = [{p.chat_id: p for p in pools} for pools in fold_pool_lists]

    merged: list[DialogueCandidatePool] = []
    for cid in chat_order:
        null_scores: list[float] = []
        cls_logits: list[float] = []
        span_acc: dict[str, list[SpanCandidate]] = {}

        for f_map in by_fold:
            pool = f_map[cid]
            null_scores.append(float(pool.null_score))
            if pool.cls_logit is not None:
                cls_logits.append(float(pool.cls_logit))
            for cand in pool.candidates:
                span_acc.setdefault(cand.text, []).append(cand)

        mean_null = float(np.mean(null_scores))
        mean_cls = float(np.mean(cls_logits)) if cls_logits else None

        avg_cands: list[SpanCandidate] = []
        for text, cands in span_acc.items():
            # Penalize candidates missing from other folds using a conservative negative floor.
            missing = n_folds - len(cands)
            margins = [c.margin for c in cands] + [-15.0] * missing
            scores = [c.span_score for c in cands] + [mean_null - 15.0] * missing
            rep = max(cands, key=lambda c: c.margin)
            avg_cands.append(
                SpanCandidate(
                    chat_id=cid,
                    text=text,
                    span_score=float(np.mean(scores)),
                    null_score=mean_null,
                    margin=float(np.mean(margins)),
                    cls_logit=mean_cls,
                    char_start=rep.char_start,
                    char_end=rep.char_end,
                    msg_idx=rep.msg_idx,
                )
            )
        avg_cands.sort(key=lambda c: c.margin, reverse=True)
        merged.append(
            DialogueCandidatePool(
                chat_id=cid,
                null_score=mean_null,
                cls_logit=mean_cls,
                candidates=avg_cands[:top_k],
            )
        )
    return merged


def run_oof_training(
    cfg: TrainConfig,
    output_dir: Path,
    n_folds: int = 5,
    folds_to_run: list[int] | None = None,
    extra_train_path: Path | None = None,
    top_k: int = 5,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Train K-fold Stage-1 models on train.csv and export OOF/val/test Top-K candidates."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df_raw = load_csv(cfg.train_path, is_test=False)
    train_df, _ = deduplicate_train(train_df_raw)
    folds = make_grouped_stratified_folds(train_df, n_splits=n_folds, seed=cfg.seed)
    train_df = train_df.copy()
    train_df["fold"] = folds.values
    train_df[["chat_id", "vertical", "fold"]].to_csv(
        output_dir / "folds.csv", index=False, encoding="utf-8"
    )

    extra_df = load_csv(extra_train_path, is_test=False) if extra_train_path is not None else None
    val_df = load_csv(cfg.val_path, is_test=False) if Path(cfg.val_path).exists() else None
    test_df = load_csv(cfg.test_path, is_test=True) if Path(cfg.test_path).exists() else None

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    use_inline_vertical = cfg.include_vertical and not cfg.pair_vertical
    use_pair_vertical = cfg.include_vertical and cfg.pair_vertical

    val_dialogues = (
        format_dataframe(
            val_df,
            collapse_media_spam=cfg.collapse_media_spam,
            include_vertical=use_inline_vertical,
        )
        if val_df is not None
        else None
    )
    val_features = (
        build_qa_features(
            val_dialogues,
            tokenizer=tokenizer,
            max_length=cfg.max_length,
            stride=cfg.stride,
            is_train=False,
            mask_seller_logits=cfg.mask_seller_logits,
            pair_vertical=use_pair_vertical,
        )[0]
        if val_dialogues is not None
        else None
    )
    test_dialogues = (
        format_dataframe(
            test_df,
            collapse_media_spam=cfg.collapse_media_spam,
            include_vertical=use_inline_vertical,
        )
        if test_df is not None
        else None
    )
    test_features = (
        build_qa_features(
            test_dialogues,
            tokenizer=tokenizer,
            max_length=cfg.max_length,
            stride=cfg.stride,
            is_train=False,
            mask_seller_logits=cfg.mask_seller_logits,
            pair_vertical=use_pair_vertical,
        )[0]
        if test_dialogues is not None
        else None
    )

    target_folds = list(range(n_folds)) if folds_to_run is None else sorted(set(folds_to_run))
    fold_metrics: dict[str, dict[str, float]] = {}

    for fold_idx in target_folds:
        fold_dir = output_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        oof_cand_path = fold_dir / f"oof_candidates_top{top_k}.jsonl"
        val_cand_path = fold_dir / f"val_candidates_top{top_k}.jsonl"
        test_cand_path = fold_dir / f"test_candidates_top{top_k}.jsonl"

        if skip_existing and oof_cand_path.exists():
            print(f"[Fold {fold_idx}] Skipping existing fold outputs in {fold_dir}", flush=True)
            continue

        seed_everything(cfg.seed + fold_idx)
        tr_part = train_df[train_df["fold"] != fold_idx].drop(columns=["fold"])
        if extra_df is not None:
            tr_part = pd.concat([tr_part, extra_df], ignore_index=True)
        va_part = train_df[train_df["fold"] == fold_idx].drop(columns=["fold"]).reset_index(
            drop=True
        )

        tr_dlgs = format_dataframe(
            tr_part,
            collapse_media_spam=cfg.collapse_media_spam,
            include_vertical=use_inline_vertical,
        )
        va_dlgs = format_dataframe(
            va_part,
            collapse_media_spam=cfg.collapse_media_spam,
            include_vertical=use_inline_vertical,
        )
        tr_feats, _ = build_qa_features(
            tr_dlgs,
            tokenizer=tokenizer,
            max_length=cfg.max_length,
            stride=cfg.stride,
            is_train=True,
            mask_seller_logits=cfg.mask_seller_logits,
            pair_vertical=use_pair_vertical,
            vertical_weights=cfg.vertical_weights or None,
            synthetic_weight=cfg.synthetic_weight,
        )
        va_feats, _ = build_qa_features(
            va_dlgs,
            tokenizer=tokenizer,
            max_length=cfg.max_length,
            stride=cfg.stride,
            is_train=False,
            mask_seller_logits=cfg.mask_seller_logits,
            pair_vertical=use_pair_vertical,
        )

        batch_sampler = LengthGroupedBatchSampler(
            lengths=[len(f.input_ids) for f in tr_feats],
            batch_size=cfg.batch_size,
            seed=cfg.seed + fold_idx,
        )
        train_loader = DataLoader(
            QADataset(tr_feats),
            batch_sampler=batch_sampler,
            collate_fn=collator,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model = ExtractivePriceModel(cfg.model, pretrained=True).to(device)
        optimizer = build_optimizer(model, cfg)
        steps_per_epoch = (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps
        total_steps = steps_per_epoch * cfg.epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(total_steps * cfg.warmup_ratio), total_steps
        )
        amp_dtype = torch.bfloat16 if cfg.bf16 else torch.float16
        amp_enabled = (cfg.fp16 or cfg.bf16) and device.type == "cuda"
        scaler_enabled = cfg.fp16 and (not cfg.bf16) and device.type == "cuda"
        scaler = torch.amp.GradScaler(
            "cuda", init_scale=cfg.grad_scaler_init_scale, enabled=scaler_enabled
        )

        logger = logging.getLogger(f"price_from_dialogue.{cfg.run_name}.fold{fold_idx}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
        fh = logging.FileHandler(fold_dir / "train.log", mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)

        best_sel_score = -1.0
        best_epoch = -1.0
        best_dir = fold_dir / "best_model"
        va_verticals = list(va_part["vertical"])
        va_targets = list(va_part["target"])

        params = cfg.flat_params()
        params["fold"] = fold_idx
        params["n_folds"] = n_folds
        if extra_train_path is not None:
            params["extra_train_path"] = str(extra_train_path)

        with start_run(
            run_name=f"{cfg.run_name}_fold{fold_idx}",
            experiment_name=cfg.experiment_name,
            params=params,
            tags={"model_name": cfg.model.model_name, "task": "extractive_qa_oof"},
        ):
            (fold_dir / "resolved_config.yaml").write_text(
                yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            evals_per_ep = max(int(cfg.evals_per_epoch), 1)
            n_loader = len(train_loader)
            eval_points = sorted(
                {max(1, round(n_loader * k / evals_per_ep)) for k in range(1, evals_per_ep + 1)}
            )
            epoch_history: list[dict[str, float]] = []
            step_history: list[tuple[int, float]] = []
            global_step = 0
            eval_counter = 0

            for epoch in range(1, cfg.epochs + 1):
                model.train()
                batch_sampler.set_epoch(epoch)
                optimizer.zero_grad(set_to_none=True)
                eval_loss = 0.0
                eval_batches = 0
                win_loss = 0.0
                win_batches = 0
                pbar = tqdm(
                    train_loader, desc=f"Fold {fold_idx} Ep {epoch}/{cfg.epochs}", leave=False
                )

                for step, batch in enumerate(pbar, start=1):
                    inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                    ):
                        out = model(**inputs)
                        loss = out["loss"] / cfg.grad_accum_steps
                    scaler.scale(loss).backward()
                    raw_loss = float(out["loss"].item())
                    eval_loss += raw_loss
                    eval_batches += 1
                    win_loss += raw_loss
                    win_batches += 1

                    if step % cfg.grad_accum_steps == 0 or step == n_loader:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        scale_before = scaler.get_scale() if scaler_enabled else 1.0
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if not scaler_enabled or scaler.get_scale() >= scale_before:
                            scheduler.step()
                        global_step += 1
                        if cfg.log_every_steps > 0 and global_step % cfg.log_every_steps == 0:
                            avg_l = win_loss / max(win_batches, 1)
                            step_history.append((global_step, avg_l))
                            mlflow.log_metrics({"train_loss_step": avg_l}, step=global_step)
                            win_loss = 0.0
                            win_batches = 0

                    if step in eval_points:
                        eval_counter += 1
                        epoch_frac = round((epoch - 1) + step / n_loader, 2)
                        seg_loss = eval_loss / max(eval_batches, 1)
                        eval_loss = 0.0
                        eval_batches = 0

                        va_pools_eval, _ = predict_topk_candidates(
                            model=model,
                            dialogues=va_dlgs,
                            features=va_feats,
                            collator=collator,
                            device=device,
                            batch_size=cfg.eval_batch_size,
                            use_fp16=cfg.fp16,
                            use_bf16=cfg.bf16,
                            top_k=top_k,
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
                        va_cands = [p.top1 for p in va_pools_eval]
                        va_preds = apply_threshold(
                            va_cands, threshold=0.0, cls_weight=cfg.cls_score_weight
                        )
                        va_metrics, _ = compute_metrics(va_verticals, va_targets, va_preds)
                        va_topk = compute_topk_metrics(va_pools_eval, va_verticals, va_targets)
                        ep_log = {
                            "epoch_frac": epoch_frac,
                            "train_loss": seg_loss,
                            "val_macro_f1": va_metrics["macro_f1"],
                            **{f"val_{k}": v for k, v in va_metrics.items() if k != "macro_f1"},
                            "val_macro_recall_at_k": va_topk["macro_recall_at_k"],
                            "val_oracle_macro_f1": va_topk["oracle_macro_f1"],
                            "val_routed_rate": va_topk["routed_rate"],
                            **{
                                f"val_recall_at_k_{v}": va_topk[f"recall_at_k_{v}"]
                                for v in VERTICALS
                            },
                        }
                        mlflow.log_metrics(ep_log, step=eval_counter)
                        epoch_history.append({"epoch": epoch_frac, **ep_log})
                        curves_png = save_learning_curves(
                            epoch_history=epoch_history,
                            output_path=fold_dir / "learning_curves.png",
                            step_history=step_history or None,
                            title=f"{cfg.run_name} Fold {fold_idx}",
                        )
                        mlflow.log_artifact(str(curves_png))
                        logger.info(
                            "Fold %d Ep %.2f/%d | loss=%.4f | oof_f1=%.4f | "
                            "R@%d=%.4f (routed=%.1f%%) | %s",
                            fold_idx,
                            epoch_frac,
                            cfg.epochs,
                            seg_loss,
                            va_metrics["macro_f1"],
                            top_k,
                            va_topk["macro_recall_at_k"],
                            100.0 * va_topk["routed_rate"],
                            " ".join(
                                f"{v}={va_metrics[f'f1_{v}']:.4f}/R={va_topk[f'recall_at_k_{v}']:.4f}"
                                for v in VERTICALS
                            ),
                        )
                        if cfg.selection_metric == "macro_recall_at_5":
                            sel_score = va_topk["macro_recall_at_k"] + 0.05 * va_metrics["macro_f1"]
                        else:
                            sel_score = va_metrics["macro_f1"]
                        if sel_score > best_sel_score:
                            best_sel_score = sel_score
                            best_epoch = epoch_frac
                            model.save_checkpoint(best_dir)
                            tokenizer.save_pretrained(best_dir)
                        model.train()

            (fold_dir / "epoch_history.json").write_text(
                json.dumps(epoch_history, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            best_model = ExtractivePriceModel.load_checkpoint(best_dir, map_location=device).to(
                device
            )
            oof_pools, _ = predict_topk_candidates(
                model=best_model,
                dialogues=va_dlgs,
                features=va_feats,
                collator=collator,
                device=device,
                batch_size=cfg.eval_batch_size,
                use_fp16=cfg.fp16,
                use_bf16=cfg.bf16,
                top_k=top_k,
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
            save_candidate_pools(oof_pools, oof_cand_path)
            oof_preds = apply_threshold(
                [p.top1 for p in oof_pools], threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            f_metrics, _ = compute_metrics(va_verticals, va_targets, oof_preds)
            f_topk = compute_topk_metrics(oof_pools, va_verticals, va_targets)
            fold_metrics[f"fold_{fold_idx}"] = {**f_metrics, **f_topk}
            mlflow.log_metrics({**f_metrics, **f_topk})
            mlflow.log_metric("best_epoch", best_epoch)
            mlflow.log_metric("train_seconds", time.perf_counter() - t0)

            if val_dialogues is not None and val_features is not None:
                val_pools, _ = predict_topk_candidates(
                    model=best_model,
                    dialogues=val_dialogues,
                    features=val_features,
                    collator=collator,
                    device=device,
                    batch_size=cfg.eval_batch_size,
                    use_fp16=cfg.fp16,
                    use_bf16=cfg.bf16,
                    top_k=top_k,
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
                save_candidate_pools(val_pools, val_cand_path)

            if test_dialogues is not None and test_features is not None:
                test_pools, _ = predict_topk_candidates(
                    model=best_model,
                    dialogues=test_dialogues,
                    features=test_features,
                    collator=collator,
                    device=device,
                    batch_size=cfg.eval_batch_size,
                    use_fp16=cfg.fp16,
                    use_bf16=cfg.bf16,
                    top_k=top_k,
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
                save_candidate_pools(test_pools, test_cand_path)

        del model, best_model, optimizer, scheduler, scaler, train_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Combine completed folds into full OOF + averaged val/test candidate pools.
    all_oof_map: dict[str, DialogueCandidatePool] = {}
    val_fold_pools: list[list[DialogueCandidatePool]] = []
    test_fold_pools: list[list[DialogueCandidatePool]] = []
    completed_folds: list[int] = []

    for f_idx in range(n_folds):
        f_dir = output_dir / f"fold_{f_idx}"
        f_oof = f_dir / f"oof_candidates_top{top_k}.jsonl"
        if not f_oof.exists():
            continue
        completed_folds.append(f_idx)
        f_pools = load_candidate_pools(f_oof)
        for p in f_pools:
            all_oof_map[p.chat_id] = p
        if f"fold_{f_idx}" not in fold_metrics:
            va_part_df = train_df[train_df["fold"] == f_idx]
            ordered_f_pools = [all_oof_map[str(cid)] for cid in va_part_df["chat_id"]]
            f_preds = apply_threshold(
                [p.top1 for p in ordered_f_pools], threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            f_m, _ = compute_metrics(
                list(va_part_df["vertical"]), list(va_part_df["target"]), f_preds
            )
            fold_metrics[f"fold_{f_idx}"] = f_m
        f_val = f_dir / f"val_candidates_top{top_k}.jsonl"
        if f_val.exists():
            val_fold_pools.append(load_candidate_pools(f_val))
        f_test = f_dir / f"test_candidates_top{top_k}.jsonl"
        if f_test.exists():
            test_fold_pools.append(load_candidate_pools(f_test))

    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "completed_folds": completed_folds,
        "fold_metrics": fold_metrics,
    }
    if len(completed_folds) == n_folds:
        ordered_oof = [all_oof_map[str(cid)] for cid in train_df["chat_id"]]
        save_candidate_pools(ordered_oof, output_dir / f"oof_candidates_top{top_k}.jsonl")
        oof_preds = apply_threshold(
            [p.top1 for p in ordered_oof], threshold=0.0, cls_weight=cfg.cls_score_weight
        )
        oof_metrics, oof_stats = compute_metrics(
            list(train_df["vertical"]), list(train_df["target"]), oof_preds
        )
        summary["full_oof_metrics"] = oof_metrics
        summary["full_oof_breakdown"] = {v: asdict(s) for v, s in oof_stats.items()}

        oracle_preds = []
        for target, pool in zip(train_df["target"], ordered_oof, strict=True):
            if target == NONE_LABEL:
                oracle_preds.append(NONE_LABEL)
            elif any(c.text == target for c in pool.candidates):
                oracle_preds.append(target)
            else:
                oracle_preds.append(NONE_LABEL)
        oracle_metrics, _ = compute_metrics(
            list(train_df["vertical"]), list(train_df["target"]), oracle_preds
        )
        summary["oof_oracle_top_k_metrics"] = oracle_metrics
        summary["oof_topk_metrics"] = compute_topk_metrics(
            ordered_oof, list(train_df["vertical"]), list(train_df["target"])
        )

        oof_rows: list[dict[str, Any]] = []
        error_rows: list[dict[str, Any]] = []
        for row, pool, pred in zip(
            train_df.itertuples(index=False), ordered_oof, oof_preds, strict=True
        ):
            top1 = pool.top1
            top2 = pool.candidates[1] if len(pool.candidates) > 1 else None
            top3 = pool.candidates[2] if len(pool.candidates) > 2 else None
            target = str(row.target)
            if pred == target:
                err_type = "ok"
            elif target == NONE_LABEL:
                err_type = "fp_on_none"
            elif pred == NONE_LABEL:
                err_type = "missed_pos"
            else:
                err_type = "wrong_span_on_pos"

            in_topk = target == NONE_LABEL or any(c.text == target for c in pool.candidates)
            rec = {
                "chat_id": str(row.chat_id),
                "vertical": str(row.vertical),
                "fold": int(row.fold),
                "target": target,
                "pred": pred,
                "is_error": int(pred != target),
                "error_type": err_type,
                "target_in_topk": int(in_topk),
                "top1_text": top1.text,
                "top1_margin": round(float(top1.margin), 4),
                "cls_logit": round(float(pool.cls_logit), 4) if pool.cls_logit is not None else "",
                "top2_text": top2.text if top2 is not None else NONE_LABEL,
                "top2_margin": round(float(top2.margin), 4) if top2 is not None else "",
                "top3_text": top3.text if top3 is not None else NONE_LABEL,
                "top3_margin": round(float(top3.margin), 4) if top3 is not None else "",
            }
            oof_rows.append(rec)
            if pred != target:
                formatted_dlg = format_dialogue(
                    chat_id=str(row.chat_id),
                    vertical=str(row.vertical),
                    payload=str(row.payload),
                    target=target,
                    collapse_media_spam=cfg.collapse_media_spam,
                    include_vertical=False,
                )
                error_rows.append({**rec, "dialogue_text": formatted_dlg.text})

        oof_pred_df = pd.DataFrame(oof_rows)
        oof_pred_df.to_csv(output_dir / "oof_predictions.csv", index=False, encoding="utf-8")
        oof_err_df = pd.DataFrame(error_rows)
        if not oof_err_df.empty:
            oof_err_df = oof_err_df.sort_values(
                ["vertical", "error_type", "top1_margin"], ascending=[True, True, False]
            )
        oof_err_df.to_csv(output_dir / "oof_errors.csv", index=False, encoding="utf-8")
        services_err_df = (
            oof_err_df[oof_err_df["vertical"] == "Services"]
            if not oof_err_df.empty
            else oof_err_df
        )
        services_err_df.to_csv(
            output_dir / "oof_services_errors.csv", index=False, encoding="utf-8"
        )

        if len(val_fold_pools) == n_folds and val_df is not None:
            merged_val = merge_fold_candidate_pools(val_fold_pools, top_k=top_k)
            save_candidate_pools(merged_val, output_dir / f"val_candidates_top{top_k}.jsonl")
            val_preds = apply_threshold(
                [p.top1 for p in merged_val], threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            val_metrics, _ = compute_metrics(
                list(val_df["vertical"]), list(val_df["target"]), val_preds
            )
            summary["fold_avg_val_metrics"] = val_metrics
            summary["fold_avg_val_topk_metrics"] = compute_topk_metrics(
                merged_val, list(val_df["vertical"]), list(val_df["target"])
            )
            pd.DataFrame(
                {
                    "chat_id": val_df["chat_id"].astype(str),
                    "vertical": val_df["vertical"].astype(str),
                    "target": val_df["target"].astype(str),
                    "pred": val_preds,
                    "top1_text": [p.top1.text for p in merged_val],
                    "top1_margin": [round(float(p.top1.margin), 4) for p in merged_val],
                }
            ).to_csv(output_dir / "val_predictions.csv", index=False, encoding="utf-8")

        if len(test_fold_pools) == n_folds and test_df is not None:
            merged_test = merge_fold_candidate_pools(test_fold_pools, top_k=top_k)
            save_candidate_pools(merged_test, output_dir / f"test_candidates_top{top_k}.jsonl")
            test_preds = apply_threshold(
                [p.top1 for p in merged_test], threshold=0.0, cls_weight=cfg.cls_score_weight
            )
            sub_df = pd.DataFrame(
                {"chat_id": test_df["chat_id"].astype(str), "target_price": test_preds}
            )
            validate_submission(sub_df, test_df)
            sub_df.to_csv(output_dir / "answer.csv", index=False, encoding="utf-8")

        (output_dir / "oof_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        summary_params = cfg.flat_params()
        summary_params["n_folds"] = n_folds
        if extra_train_path is not None:
            summary_params["extra_train_path"] = str(extra_train_path)
        summary_metrics: dict[str, float] = {
            **oof_metrics,
            "oof_oracle_top_k_macro_f1": oracle_metrics["macro_f1"],
            "oof_total_errors": float(len(error_rows)),
            "oof_services_errors": float(len(services_err_df)),
        }
        for v, s in oof_stats.items():
            summary_metrics[f"oof_fp_{v}"] = float(s.fp_on_none)
            summary_metrics[f"oof_fn_{v}"] = float(s.missed_pos)
            summary_metrics[f"oof_wrong_span_{v}"] = float(s.wrong_span_on_pos)
        if "fold_avg_val_metrics" in summary:
            for k, v in summary["fold_avg_val_metrics"].items():
                summary_metrics[f"fold_avg_val_{k}"] = float(v)

        with start_run(
            run_name=f"{cfg.run_name}_summary",
            experiment_name=cfg.experiment_name,
            params=summary_params,
            tags={"model_name": cfg.model.model_name, "task": "extractive_qa_oof_summary"},
        ):
            mlflow.log_metrics(summary_metrics)
            mlflow.log_artifact(str(output_dir / "oof_summary.json"))
            mlflow.log_artifact(str(output_dir / "folds.csv"))
            mlflow.log_artifact(str(output_dir / "oof_errors.csv"))
            mlflow.log_artifact(str(output_dir / "oof_services_errors.csv"))
    else:
        (output_dir / "oof_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run K-fold OOF training for Stage-1 encoder.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--extra-train-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig.from_yaml(args.config)
    summary = run_oof_training(
        cfg=cfg,
        output_dir=args.output_dir,
        n_folds=args.n_folds,
        folds_to_run=args.folds,
        extra_train_path=args.extra_train_path,
        top_k=args.top_k,
        skip_existing=not args.no_skip_existing,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
