from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from transformers import AutoTokenizer

from price_from_dialogue.candidates import load_inference_settings
from price_from_dialogue.data import QADataCollator, build_qa_features, format_dataframe, load_csv
from price_from_dialogue.decoding import DialogueCandidatePool, apply_threshold
from price_from_dialogue.download import download_artifacts, is_artifact_present
from price_from_dialogue.llm.modeling import LLMModelConfig, load_model_for_inference
from price_from_dialogue.llm.reranker import RerankerConfig, predict_reranker_df
from price_from_dialogue.metrics import NONE_LABEL, compute_metrics, validate_submission
from price_from_dialogue.model import ExtractivePriceModel
from price_from_dialogue.registry import (
    LLMBranchSpec,
    ModelProfile,
    ModelRegistry,
    format_registry_table,
    load_registry,
    resolve_profile,
)
from price_from_dialogue.tracking import start_run
from price_from_dialogue.train import predict_candidates, predict_topk_candidates

logger = logging.getLogger(__name__)


def _supports_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8 and torch.cuda.is_bf16_supported()


def resolve_runtime_dtype(requested: str = "auto") -> str:
    """Pick optimal compute dtype for the current hardware (bf16 on Ampere+, fp16 on Turing/T4)."""
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "float32"
    if _supports_native_bf16():
        return "bfloat16"
    return "float16"


def _clear_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_candidate_probs_map(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Parse per-dialogue normalized probability distributions from reranker output dataframe."""
    out: dict[str, dict[str, float]] = {}
    for row in df.itertuples(index=False):
        cid = str(row.chat_id)
        raw_str = getattr(row, "candidate_probs", "")
        raw = json.loads(raw_str) if isinstance(raw_str, str) and raw_str.strip() else {}
        probs = {str(k): float(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        if NONE_LABEL not in probs:
            probs[NONE_LABEL] = float(row.p_none)
        total = sum(probs.values())
        if total > 0.0:
            probs = {k: v / total for k, v in probs.items()}
        out[cid] = probs
    return out


def blend_branch_predictions(
    branch_dfs: dict[str, pd.DataFrame],
    weights: dict[str, float],
    chat_ids: list[str],
) -> list[str]:
    """Compute weighted probability average across branches, breaking ties in favor of NONE."""
    w_sum = sum(weights[name] for name in branch_dfs)
    if w_sum <= 0.0:
        raise ValueError("Sum of branch weights must be positive.")
    norm_w = {name: weights[name] / w_sum for name in branch_dfs}
    prob_maps = {name: parse_candidate_probs_map(df) for name, df in branch_dfs.items()}

    preds: list[str] = []
    for cid in chat_ids:
        agg: dict[str, float] = {}
        for name, w in norm_w.items():
            for cand, prob in prob_maps[name][cid].items():
                agg[cand] = agg.get(cand, 0.0) + w * prob
        if not agg:
            preds.append(NONE_LABEL)
            continue
        best = max(agg.items(), key=lambda kv: (kv[1], kv[0] == NONE_LABEL))[0]
        preds.append(best)
    return preds


def _resolve_encoder_precision(settings: dict[str, Any], device: torch.device) -> tuple[bool, bool]:
    if device.type != "cuda":
        return False, False
    use_bf16 = bool(settings.get("bf16", False)) and _supports_native_bf16()
    use_fp16 = (bool(settings.get("fp16", False)) or bool(settings.get("bf16", False))) and (
        not use_bf16
    )
    return use_fp16, use_bf16


def _run_encoder_standalone(
    checkpoint_dir: Path,
    df: pd.DataFrame,
    threshold: float,
    cls_score_weight: float,
    batch_size_override: int | None = None,
) -> list[str]:
    settings = load_inference_settings(checkpoint_dir)
    if batch_size_override is not None:
        settings["batch_size"] = batch_size_override

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16, use_bf16 = _resolve_encoder_precision(settings, device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    model = ExtractivePriceModel.load_checkpoint(checkpoint_dir, map_location=device).to(device)
    use_inline = settings["include_vertical"] and not settings["pair_vertical"]
    use_pair = settings["include_vertical"] and settings["pair_vertical"]
    dialogues = format_dataframe(
        df,
        collapse_media_spam=settings["collapse_media_spam"],
        include_vertical=use_inline,
    )
    features, _ = build_qa_features(
        dialogues,
        tokenizer=tokenizer,
        max_length=settings["max_length"],
        stride=settings["stride"],
        is_train=False,
        mask_seller_logits=settings["mask_seller_logits"],
        pair_vertical=use_pair,
    )
    candidates, _ = predict_candidates(
        model=model,
        dialogues=dialogues,
        features=features,
        collator=collator,
        device=device,
        batch_size=settings["batch_size"],
        use_fp16=use_fp16,
        use_bf16=use_bf16,
        max_answer_tokens=settings["max_answer_tokens"],
        n_best=settings["n_best"],
        enforce_same_message=settings["enforce_same_message"],
        num_workers=0,
    )
    del model
    _clear_cuda_memory()
    return apply_threshold(candidates, threshold=threshold, cls_weight=cls_score_weight)


def _extract_topk_pools_in_memory(
    checkpoint_dir: Path,
    df: pd.DataFrame,
    top_k: int = 5,
    batch_size_override: int | None = None,
) -> dict[str, DialogueCandidatePool]:
    settings = load_inference_settings(checkpoint_dir)
    if batch_size_override is not None:
        settings["batch_size"] = batch_size_override

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16, use_bf16 = _resolve_encoder_precision(settings, device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    model = ExtractivePriceModel.load_checkpoint(checkpoint_dir, map_location=device).to(device)
    use_inline = settings["include_vertical"] and not settings["pair_vertical"]
    use_pair = settings["include_vertical"] and settings["pair_vertical"]
    dialogues = format_dataframe(
        df,
        collapse_media_spam=settings["collapse_media_spam"],
        include_vertical=use_inline,
    )
    features, _ = build_qa_features(
        dialogues,
        tokenizer=tokenizer,
        max_length=settings["max_length"],
        stride=settings["stride"],
        is_train=False,
        mask_seller_logits=settings["mask_seller_logits"],
        pair_vertical=use_pair,
    )
    pools, _ = predict_topk_candidates(
        model=model,
        dialogues=dialogues,
        features=features,
        collator=collator,
        device=device,
        batch_size=settings["batch_size"],
        use_fp16=use_fp16,
        use_bf16=use_bf16,
        top_k=top_k,
        max_answer_tokens=settings["max_answer_tokens"],
        n_best=settings["n_best"],
        enforce_same_message=settings["enforce_same_message"],
        max_answer_chars=settings["max_answer_chars"],
        forbid_mid_alpha_word=settings["forbid_mid_alpha_word"],
        filter_non_price_like=settings["filter_non_price_like"],
        max_per_cluster=settings["max_per_cluster"],
        overlap_penalty=settings["overlap_penalty"],
        num_workers=0,
    )
    del model
    _clear_cuda_memory()
    return {p.chat_id: p for p in pools}


def _ensure_artifacts(
    profile: ModelProfile,
    registry: ModelRegistry,
    models_dir: Path,
    auto_download: bool,
) -> dict[str, Path]:
    missing = [
        aid
        for aid in profile.required_artifacts()
        if not is_artifact_present(registry.artifacts[aid], models_dir)
    ]
    if missing:
        if auto_download:
            logger.info("Downloading missing artifacts for '%s': %s", profile.name, missing)
            return download_artifacts(
                model_selection=profile.name,
                models_dir=models_dir,
                registry=registry,
            )
        raise FileNotFoundError(
            f"Missing local artifacts for profile '{profile.name}' in '{models_dir}': {missing}. "
            f"Run `uv run download-models --model {profile.name}` or pass `--auto-download`."
        )
    return {aid: models_dir / aid for aid in profile.required_artifacts()}


def _run_llm_branches(
    branches: tuple[LLMBranchSpec, ...],
    artifact_paths: dict[str, Path],
    df: pd.DataFrame,
    runtime_dtype: str,
    encoder_batch_size: int | None = None,
    llm_batch_size: int | None = None,
    force_4bit: bool = False,
) -> dict[str, pd.DataFrame]:
    # Step 1: Extract candidate pools once per unique Stage-1 encoder artifact.
    pools_by_encoder: dict[str, dict[str, DialogueCandidatePool]] = {}
    for br in branches:
        if br.encoder_artifact not in pools_by_encoder:
            logger.info("Stage-1 candidate extraction with encoder '%s'...", br.encoder_artifact)
            pools_by_encoder[br.encoder_artifact] = _extract_topk_pools_in_memory(
                checkpoint_dir=artifact_paths[br.encoder_artifact],
                df=df,
                top_k=br.max_candidates,
                batch_size_override=encoder_batch_size,
            )

    # Step 2: Group branches by LLM backbone+adapter so each LLM is loaded once into VRAM.
    grouped: dict[tuple[str, str, bool, bool], list[LLMBranchSpec]] = defaultdict(list)
    has_cuda = torch.cuda.is_available()
    for br in branches:
        use_4bit = (br.load_in_4bit or force_4bit) and has_cuda
        key = (br.llm_base_model, br.llm_adapter_artifact, use_4bit, br.drop_vision_tower)
        grouped[key].append(br)

    branch_dfs: dict[str, pd.DataFrame] = {}
    for (base_model, adapter_id, use_4bit, drop_vision), group_branches in grouped.items():
        logger.info(
            "Stage-2 loading LLM '%s' + adapter '%s' (4bit=%s, dtype=%s)...",
            base_model,
            adapter_id,
            use_4bit,
            runtime_dtype,
        )
        llm_cfg = LLMModelConfig(
            model_name=base_model,
            load_in_4bit=use_4bit,
            dtype=runtime_dtype,
            drop_vision_tower=drop_vision,
            gradient_checkpointing=False,
            enable_thinking=False,
        )
        model, tokenizer = load_model_for_inference(
            llm_cfg,
            adapter_path=str(artifact_paths[adapter_id]),
        )
        for br in group_branches:
            rerank_cfg = RerankerConfig(
                model=llm_cfg,
                max_candidates=br.max_candidates,
                max_seq_len=br.max_seq_len,
                use_seq_buckets=br.use_seq_buckets,
                tta_reverse=br.tta_reverse,
                eval_batch_size=llm_batch_size or br.eval_batch_size,
            )
            branch_dfs[br.name] = predict_reranker_df(
                model=model,
                tokenizer=tokenizer,
                df=df,
                pools_map=pools_by_encoder[br.encoder_artifact],
                cfg=rerank_cfg,
                max_candidates=br.max_candidates,
                desc=f"infer_{br.name}",
            )
        del model, tokenizer
        _clear_cuda_memory()

    return branch_dfs


def run_profile_inference(
    input_path: Path | str,
    output_path: Path | str,
    model_profile: str | None = None,
    models_dir: Path | str | None = None,
    registry_path: Path | str | None = None,
    auto_download: bool = False,
    evaluate: bool = False,
    log_mlflow: bool = True,
    experiment_name: str | None = None,
    dtype: str = "auto",
    force_4bit: bool = False,
    encoder_batch_size: int | None = None,
    llm_batch_size: int | None = None,
    limit: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float] | None]:
    """Run end-to-end inference for a named model profile and write validated answer.csv."""
    registry = load_registry(registry_path)
    profile = resolve_profile(model_profile, registry=registry)
    target_models_dir = Path(models_dir or registry.default_models_dir)
    artifact_paths = _ensure_artifacts(profile, registry, target_models_dir, auto_download)

    raw_peek = pd.read_csv(input_path, nrows=1)
    has_target = "target" in raw_peek.columns
    df = load_csv(input_path, is_test=not has_target)
    if limit is not None and limit > 0:
        df = df.head(limit).reset_index(drop=True)

    runtime_dtype = resolve_runtime_dtype(dtype)
    t0 = time.perf_counter()

    if profile.kind == "encoder_only":
        assert profile.encoder_artifact is not None
        preds = _run_encoder_standalone(
            checkpoint_dir=artifact_paths[profile.encoder_artifact],
            df=df,
            threshold=profile.threshold,
            cls_score_weight=profile.cls_score_weight,
            batch_size_override=encoder_batch_size,
        )
    elif profile.kind in {"two_stage_llm", "ensemble_llm"}:
        branch_dfs = _run_llm_branches(
            branches=profile.branches,
            artifact_paths=artifact_paths,
            df=df,
            runtime_dtype=runtime_dtype,
            encoder_batch_size=encoder_batch_size,
            llm_batch_size=llm_batch_size,
            force_4bit=force_4bit,
        )
        if len(profile.branches) == 1:
            only_df = branch_dfs[profile.branches[0].name]
            preds = only_df["pred"].fillna(NONE_LABEL).astype(str).tolist()
        else:
            weights = {br.name: br.weight for br in profile.branches}
            preds = blend_branch_predictions(
                branch_dfs=branch_dfs,
                weights=weights,
                chat_ids=df["chat_id"].astype(str).tolist(),
            )
    else:
        raise ValueError(f"Unsupported profile kind: {profile.kind}")

    elapsed = time.perf_counter() - t0
    sub_df = pd.DataFrame(
        {
            "chat_id": df["chat_id"].astype(str),
            "target_price": preds,
        }
    )
    validate_submission(sub_df, df)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False, encoding="utf-8")

    metrics: dict[str, float] | None = None
    if evaluate or has_target:
        if not has_target:
            raise ValueError("--evaluate requested, but input CSV has no 'target' column.")
        metrics, _ = compute_metrics(
            df["vertical"].astype(str).tolist(),
            df["target"].astype(str).tolist(),
            preds,
        )

    pos_rate = float((sub_df["target_price"] != NONE_LABEL).mean()) if len(sub_df) else 0.0
    if log_mlflow:
        run_name = f"infer_{profile.name}"
        params: dict[str, Any] = {
            "profile": profile.name,
            "profile_kind": profile.kind,
            "artifacts": ",".join(profile.required_artifacts()),
            "input_path": str(input_path),
            "num_rows": len(sub_df),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "runtime_dtype": runtime_dtype,
            "force_4bit": force_4bit,
        }
        with start_run(
            run_name=run_name,
            experiment_name=experiment_name,
            params=params,
            tags={"stage": "inference", "profile": profile.name},
        ):
            mlflow.log_metrics(
                {
                    "positive_rate": pos_rate,
                    "inference_seconds": elapsed,
                    **(metrics or {}),
                }
            )
            mlflow.log_artifact(str(out_path))

    return sub_df, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run production inference to generate validated answer.csv."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model profile: qwen-reranker (default), ensemble-champion, or encoder-fast.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("../data/test.csv"),
        help="Input CSV file (test.csv or val.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("answer.csv"),
        help="Output submission CSV path (default: answer.csv).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory with downloaded artifacts (default: models/).",
    )
    parser.add_argument("--registry", type=Path, default=None, help="Path to configs/models.yaml.")
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download missing artifacts from Hugging Face.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compute Macro-F1 metrics when input CSV contains ground-truth 'target' column.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging for this inference run.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Compute dtype for LLM inference (default: auto).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Force 4-bit NF4 quantization for all LLM branches (useful for low-VRAM GPUs).",
    )
    parser.add_argument("--encoder-batch-size", type=int, default=None)
    parser.add_argument("--llm-batch-size", type=int, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only on the first N rows (for quick smoke tests).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print available model profiles and exit.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    registry = load_registry(args.registry)
    if args.list_models:
        print(format_registry_table(registry))
        return

    sub_df, metrics = run_profile_inference(
        input_path=args.input,
        output_path=args.output,
        model_profile=args.model,
        models_dir=args.models_dir,
        registry_path=args.registry,
        auto_download=args.auto_download,
        evaluate=args.evaluate,
        log_mlflow=not args.no_mlflow,
        dtype=args.dtype,
        force_4bit=args.load_in_4bit,
        encoder_batch_size=args.encoder_batch_size,
        llm_batch_size=args.llm_batch_size,
        limit=args.limit,
    )
    pos_rate = float((sub_df["target_price"] != NONE_LABEL).mean()) if len(sub_df) else 0.0
    print(f"Saved {len(sub_df)} predictions to {args.output} (positive_rate={pos_rate:.3f})")
    if metrics:
        print(
            f"Macro-F1={metrics['macro_f1']:.5f} "
            f"(Goods={metrics['f1_Goods']:.4f}, Transport={metrics['f1_Transport']:.4f}, "
            f"Realty={metrics['f1_Realty']:.4f}, Services={metrics['f1_Services']:.4f})"
        )


if __name__ == "__main__":
    main()
