from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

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
    max_length: int = 768,
    stride: int = 128,
    batch_size: int = 32,
    collapse_media_spam: bool = True,
    include_vertical: bool = True,
    pair_vertical: bool = False,
    mask_seller_logits: bool = True,
    max_answer_tokens: int = 16,
    n_best: int = 20,
    enforce_same_message: bool = True,
    fp16: bool = True,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = QADataCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    model = ExtractivePriceModel.load_checkpoint(checkpoint_dir, map_location=device).to(device)
    test_df = load_csv(test_path, is_test=True)
    dialogues = format_dataframe(
        test_df,
        collapse_media_spam=collapse_media_spam,
        include_vertical=(include_vertical and not pair_vertical),
    )
    features, _ = build_qa_features(
        dialogues,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride,
        is_train=False,
        mask_seller_logits=mask_seller_logits,
        pair_vertical=(include_vertical and pair_vertical),
    )
    candidates, _ = predict_candidates(
        model=model,
        dialogues=dialogues,
        features=features,
        collator=collator,
        device=device,
        batch_size=batch_size,
        use_fp16=fp16,
        max_answer_tokens=max_answer_tokens,
        n_best=n_best,
        enforce_same_message=enforce_same_message,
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
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=32)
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
