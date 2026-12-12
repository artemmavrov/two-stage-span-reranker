from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from price_from_dialogue.candidates import load_inference_settings
from price_from_dialogue.data import QADataCollator, build_qa_features, format_dataframe, load_csv
from price_from_dialogue.decoding import apply_threshold
from price_from_dialogue.metrics import validate_submission
from price_from_dialogue.model import ExtractivePriceModel
from price_from_dialogue.train import predict_candidates


def run_inference(
    checkpoint_dir: Path,
    test_path: Path,
    output_path: Path,
    threshold: float = 0.0,
    cls_score_weight: float = 0.0,
    max_length: int | None = None,
    stride: int | None = None,
    batch_size: int | None = None,
    collapse_media_spam: bool | None = None,
    include_vertical: bool | None = None,
    pair_vertical: bool | None = None,
    mask_seller_logits: bool | None = None,
    max_answer_tokens: int | None = None,
    n_best: int | None = None,
    enforce_same_message: bool | None = None,
    fp16: bool | None = None,
) -> pd.DataFrame:
    settings = load_inference_settings(checkpoint_dir)
    overrides = {
        "max_length": max_length,
        "stride": stride,
        "batch_size": batch_size,
        "collapse_media_spam": collapse_media_spam,
        "include_vertical": include_vertical,
        "pair_vertical": pair_vertical,
        "mask_seller_logits": mask_seller_logits,
        "max_answer_tokens": max_answer_tokens,
        "n_best": n_best,
        "enforce_same_message": enforce_same_message,
        "fp16": fp16,
    }
    for k, v in overrides.items():
        if v is not None:
            settings[k] = v

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    model = ExtractivePriceModel.load_checkpoint(checkpoint_dir, map_location=device).to(device)
    test_df = load_csv(test_path, is_test=True)
    use_inline = settings["include_vertical"] and not settings["pair_vertical"]
    use_pair = settings["include_vertical"] and settings["pair_vertical"]

    dialogues = format_dataframe(
        test_df,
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
        use_fp16=settings["fp16"],
        max_answer_tokens=settings["max_answer_tokens"],
        n_best=settings["n_best"],
        enforce_same_message=settings["enforce_same_message"],
    )
    preds = apply_threshold(candidates, threshold=threshold, cls_weight=cls_score_weight)
    sub_df = pd.DataFrame(
        {
            "chat_id": test_df["chat_id"].astype(str),
            "target_price": preds,
        }
    )
    validate_submission(sub_df, test_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(output_path, index=False, encoding="utf-8")
    return sub_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate answer.csv from trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-path", type=Path, default=Path("../data/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--cls-score-weight", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sub = run_inference(
        checkpoint_dir=args.checkpoint,
        test_path=args.test_path,
        output_path=args.output,
        threshold=args.threshold,
        cls_score_weight=args.cls_score_weight,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    pos_rate = float((sub["target_price"] != "NONE").mean())
    print(f"Saved {len(sub)} rows to {args.output} (positive_rate={pos_rate:.3f})")


if __name__ == "__main__":
    main()
