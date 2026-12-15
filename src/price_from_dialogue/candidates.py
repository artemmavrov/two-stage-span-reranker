from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoTokenizer

from price_from_dialogue.data import QADataCollator, build_qa_features, format_dataframe, load_csv
from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate
from price_from_dialogue.model import ExtractivePriceModel


def save_candidate_pools(pools: list[DialogueCandidatePool], path: Path | str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pool in pools:
            record = {
                "chat_id": pool.chat_id,
                "null_score": pool.null_score,
                "cls_logit": pool.cls_logit,
                "candidates": [asdict(c) for c in pool.candidates],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path


def load_candidate_pools(path: Path | str) -> list[DialogueCandidatePool]:
    pools: list[DialogueCandidatePool] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cands = [SpanCandidate(**c) for c in rec.get("candidates", [])]
            pools.append(
                DialogueCandidatePool(
                    chat_id=str(rec["chat_id"]),
                    null_score=float(rec["null_score"]),
                    cls_logit=None if rec.get("cls_logit") is None else float(rec["cls_logit"]),
                    candidates=cands,
                )
            )
    return pools


def load_inference_settings(checkpoint_dir: Path | str) -> dict[str, Any]:
    """Read inference preprocessing settings from resolved_config.yaml next to checkpoint."""
    ckpt = Path(checkpoint_dir)
    candidates = [
        ckpt / "resolved_config.yaml",
        ckpt.parent / "resolved_config.yaml",
    ]
    for cfg_path in candidates:
        if cfg_path.exists():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            return {
                "max_length": int(raw.get("max_length", 768)),
                "stride": int(raw.get("stride", 128)),
                "batch_size": int(raw.get("eval_batch_size", 32)),
                "collapse_media_spam": bool(raw.get("collapse_media_spam", True)),
                "include_vertical": bool(raw.get("include_vertical", True)),
                "pair_vertical": bool(raw.get("pair_vertical", False)),
                "mask_seller_logits": bool(raw.get("mask_seller_logits", True)),
                "max_answer_tokens": int(raw.get("max_answer_tokens", 16)),
                "max_answer_chars": int(raw.get("max_answer_chars", 0)),
                "forbid_mid_alpha_word": bool(raw.get("forbid_mid_alpha_word", False)),
                "filter_non_price_like": bool(raw.get("filter_non_price_like", False)),
                "max_per_cluster": int(raw.get("max_per_cluster", 0)),
                "overlap_penalty": float(raw.get("overlap_penalty", 0.0)),
                "n_best": int(raw.get("n_best", 20)),
                "enforce_same_message": bool(raw.get("enforce_same_message", True)),
                "fp16": bool(raw.get("fp16", True)),
                "bf16": bool(raw.get("bf16", False)),
                "num_workers": int(raw.get("num_workers", 2)),
            }
    return {
        "max_length": 768,
        "stride": 128,
        "batch_size": 32,
        "collapse_media_spam": True,
        "include_vertical": True,
        "pair_vertical": False,
        "mask_seller_logits": True,
        "max_answer_tokens": 16,
        "max_answer_chars": 0,
        "forbid_mid_alpha_word": False,
        "filter_non_price_like": False,
        "max_per_cluster": 0,
        "overlap_penalty": 0.0,
        "n_best": 20,
        "enforce_same_message": True,
        "fp16": True,
        "bf16": False,
        "num_workers": 2,
    }


def extract_candidates_for_checkpoint(
    checkpoint_dir: Path | str,
    data_path: Path | str,
    output_path: Path | str,
    is_test: bool = False,
    top_k: int = 5,
    batch_size_override: int | None = None,
) -> list[DialogueCandidatePool]:
    from price_from_dialogue.train import predict_topk_candidates

    ckpt = Path(checkpoint_dir)
    settings = load_inference_settings(ckpt)
    if batch_size_override is not None:
        settings["batch_size"] = batch_size_override

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    model = ExtractivePriceModel.load_checkpoint(ckpt, map_location=device).to(device)
    df = load_csv(data_path, is_test=is_test)
    use_inline_vertical = settings["include_vertical"] and not settings["pair_vertical"]
    use_pair_vertical = settings["include_vertical"] and settings["pair_vertical"]

    dialogues = format_dataframe(
        df,
        collapse_media_spam=settings["collapse_media_spam"],
        include_vertical=use_inline_vertical,
    )
    features, _ = build_qa_features(
        dialogues,
        tokenizer=tokenizer,
        max_length=settings["max_length"],
        stride=settings["stride"],
        is_train=False,
        mask_seller_logits=settings["mask_seller_logits"],
        pair_vertical=use_pair_vertical,
    )
    pools, _ = predict_topk_candidates(
        model=model,
        dialogues=dialogues,
        features=features,
        collator=collator,
        device=device,
        batch_size=settings["batch_size"],
        use_fp16=settings["fp16"],
        use_bf16=settings["bf16"],
        top_k=top_k,
        max_answer_tokens=settings["max_answer_tokens"],
        n_best=settings["n_best"],
        enforce_same_message=settings["enforce_same_message"],
        max_answer_chars=settings["max_answer_chars"],
        forbid_mid_alpha_word=settings["forbid_mid_alpha_word"],
        filter_non_price_like=settings["filter_non_price_like"],
        max_per_cluster=settings["max_per_cluster"],
        overlap_penalty=settings["overlap_penalty"],
        num_workers=settings["num_workers"],
    )
    save_candidate_pools(pools, output_path)
    return pools


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract top-K span candidates from trained checkpoints."
    )
    parser.add_argument(
        "--run-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more run output directories containing best_model/.",
    )
    parser.add_argument("--val-path", type=Path, default=Path("../data/val.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("../data/test.csv"))
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["val", "test"],
        default=["val", "test"],
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for run_dir in args.run_dirs:
        ckpt_dir = run_dir / "best_model"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_dir}")
        for split in args.splits:
            data_path = args.val_path if split == "val" else args.test_path
            out_path = run_dir / f"{split}_candidates_top{args.top_k}.jsonl"
            pools = extract_candidates_for_checkpoint(
                checkpoint_dir=ckpt_dir,
                data_path=data_path,
                output_path=out_path,
                is_test=(split == "test"),
                top_k=args.top_k,
                batch_size_override=args.batch_size,
            )
            avg_cands = sum(len(p.candidates) for p in pools) / max(len(pools), 1)
            print(
                f"[{run_dir.name}] {split}: saved {len(pools)} pools "
                f"(avg {avg_cands:.2f} cands) -> {out_path}",
                flush=True,
            )


if __name__ == "__main__":
    main()
