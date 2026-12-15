from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, Sampler
from transformers import PreTrainedTokenizerBase

from price_from_dialogue.metrics import NONE_LABEL

MEDIA_PLACEHOLDERS = frozenset({"<IMAGE>", "<VIDEO>", "<FILE>", "<VOICE>"})


@dataclass
class FormattedDialogue:
    chat_id: str
    vertical: str
    text: str
    char_msg_ids: list[int]
    buyer_msg_spans: dict[int, tuple[int, int]]
    target: str | None = None


@dataclass
class QAFeature:
    sample_idx: int
    chat_id: str
    input_ids: list[int]
    attention_mask: list[int]
    offset_mapping: list[tuple[int, int]]
    token_msg_ids: list[int]
    valid_span_mask: list[bool]
    start_positions: list[int] | None = None
    end_positions: list[int] | None = None
    has_price: float | None = None
    sample_weight: float = 1.0
    target_spans: list[tuple[int, int]] | None = None


def load_csv(path: Path | str, is_test: bool = False) -> pd.DataFrame:
    dtype: dict[str, Any] = {"chat_id": str, "vertical": str, "payload": str}
    if not is_test:
        dtype["target"] = str
    return pd.read_csv(path, dtype=dtype, keep_default_na=False)


def deduplicate_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate train by chat_id, dropping ids with conflicting targets."""
    dup_mask = df.duplicated("chat_id", keep=False)
    if not dup_mask.any():
        return df.reset_index(drop=True), {"identical_dropped": 0, "conflicting_dropped": 0}

    conflicting_ids: set[str] = set()
    for chat_id, group in df[dup_mask].groupby("chat_id"):
        if group["target"].nunique() > 1:
            conflicting_ids.add(str(chat_id))

    before = len(df)
    clean = df[~df["chat_id"].isin(conflicting_ids)]
    conflicting_dropped = before - len(clean)
    after_conflict = len(clean)
    clean = clean.drop_duplicates(subset=["chat_id"], keep="first").reset_index(drop=True)
    identical_dropped = after_conflict - len(clean)
    return clean, {
        "identical_dropped": identical_dropped,
        "conflicting_dropped": conflicting_dropped,
    }


def make_stratified_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.Series:
    has_target_flag = (df["target"] != NONE_LABEL).astype(int).astype(str)
    strat_key = df["vertical"].astype(str) + "_" + has_target_flag
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=df.index, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, strat_key)):
        folds.iloc[val_idx] = fold_idx
    return folds


def _collapse_consecutive_media(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    collapsed: list[dict[str, Any]] = []
    for msg in messages:
        text = str(msg.get("text", ""))
        side = bool(msg.get("side", False))
        stripped = text.strip()
        if (
            collapsed
            and stripped in MEDIA_PLACEHOLDERS
            and bool(collapsed[-1].get("side", False)) == side
            and str(collapsed[-1].get("text", "")).strip() == stripped
        ):
            continue
        collapsed.append({"side": side, "text": text})
    return collapsed


def format_dialogue(
    chat_id: str,
    vertical: str,
    payload: str,
    target: str | None = None,
    collapse_media_spam: bool = True,
    include_vertical: bool = True,
) -> FormattedDialogue:
    messages: list[dict[str, Any]] = json.loads(payload)
    if collapse_media_spam:
        messages = _collapse_consecutive_media(messages)

    parts: list[str] = []
    char_msg_ids: list[int] = []
    buyer_msg_spans: dict[int, tuple[int, int]] = {}
    cursor = 0

    if include_vertical:
        header = f"Категория: {vertical}\n"
        parts.append(header)
        char_msg_ids.extend([-1] * len(header))
        cursor += len(header)

    for msg_idx, msg in enumerate(messages):
        is_seller = bool(msg["side"])
        prefix = "Продавец: " if is_seller else "Покупатель: "
        parts.append(prefix)
        char_msg_ids.extend([-1] * len(prefix))
        cursor += len(prefix)

        body = str(msg["text"])
        body_start = cursor
        body_end = cursor + len(body)
        parts.append(body)
        if is_seller:
            char_msg_ids.extend([-1] * len(body))
        else:
            char_msg_ids.extend([msg_idx] * len(body))
            buyer_msg_spans[msg_idx] = (body_start, body_end)
        cursor = body_end

        sep = "\n"
        parts.append(sep)
        char_msg_ids.append(-1)
        cursor += 1

    return FormattedDialogue(
        chat_id=chat_id,
        vertical=vertical,
        text="".join(parts),
        char_msg_ids=char_msg_ids,
        buyer_msg_spans=buyer_msg_spans,
        target=target,
    )


def format_dataframe(
    df: pd.DataFrame,
    collapse_media_spam: bool = True,
    include_vertical: bool = True,
) -> list[FormattedDialogue]:
    has_target = "target" in df.columns
    dialogues: list[FormattedDialogue] = []
    for row in df.itertuples(index=False):
        target = str(row.target) if has_target else None
        dialogues.append(
            format_dialogue(
                chat_id=str(row.chat_id),
                vertical=str(row.vertical),
                payload=str(row.payload),
                target=target,
                collapse_media_spam=collapse_media_spam,
                include_vertical=include_vertical,
            )
        )
    return dialogues


def find_target_char_spans(dialogue: FormattedDialogue) -> list[tuple[int, int]]:
    """Find exact occurrences of target inside buyer messages, preferring clean boundaries."""
    target = dialogue.target
    if not target or target == NONE_LABEL:
        return []

    first_ch = target[0]
    last_ch = target[-1]
    clean_matches: list[tuple[int, int]] = []
    raw_matches: list[tuple[int, int]] = []

    for msg_start, msg_end in dialogue.buyer_msg_spans.values():
        msg_text = dialogue.text[msg_start:msg_end]
        search_from = 0
        while True:
            pos = msg_text.find(target, search_from)
            if pos == -1:
                break
            end_pos = pos + len(target)
            abs_span = (msg_start + pos, msg_start + end_pos)
            raw_matches.append(abs_span)

            left_ok = pos == 0 or (
                (not first_ch.isdigit() or not msg_text[pos - 1].isdigit())
                and (not first_ch.isalpha() or not msg_text[pos - 1].isalpha())
            )
            right_ok = end_pos == len(msg_text) or (
                (not last_ch.isdigit() or not msg_text[end_pos].isdigit())
                and (not last_ch.isalpha() or not msg_text[end_pos].isalpha())
            )
            if left_ok and right_ok:
                clean_matches.append(abs_span)
            search_from = pos + 1

    return clean_matches if clean_matches else raw_matches


def _clip_offset_to_buyer_msg(
    cs: int,
    ce: int,
    char_msg_ids: list[int],
    buyer_msg_spans: dict[int, tuple[int, int]],
) -> tuple[int, int, int]:
    """Return (msg_id, clipped_start, clipped_end) for a token offset, or (-1, cs, ce)."""
    if cs >= ce:
        return -1, cs, ce
    msg_id = -1
    for idx in range(cs, ce):
        mid = char_msg_ids[idx]
        if mid >= 0:
            msg_id = mid
            break
    if msg_id < 0:
        return -1, cs, ce
    msg_s, msg_e = buyer_msg_spans[msg_id]
    clipped_s = max(cs, msg_s)
    clipped_e = min(ce, msg_e)
    return msg_id, clipped_s, clipped_e


def build_qa_features(
    dialogues: list[FormattedDialogue],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 768,
    stride: int = 128,
    is_train: bool = True,
    mask_seller_logits: bool = True,
    pair_vertical: bool = False,
    vertical_weights: dict[str, float] | None = None,
    synthetic_weight: float = 1.0,
) -> tuple[list[QAFeature], dict[str, int]]:
    if not 0.0 < synthetic_weight <= 1.0:
        raise ValueError("synthetic_weight must be in (0, 1]")
    texts = [d.text for d in dialogues]
    if pair_vertical:
        questions = [f"Категория: {d.vertical}" for d in dialogues]
        encoded = tokenizer(
            questions,
            texts,
            truncation="only_second",
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        context_seq_id = 1
    else:
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        context_seq_id = 0

    sample_mapping = encoded["overflow_to_sample_mapping"]
    all_input_ids = encoded["input_ids"]
    all_attention_mask = encoded["attention_mask"]
    all_offsets = encoded["offset_mapping"]

    # Precompute target char spans per dialogue when training.
    target_spans_by_sample: dict[int, list[tuple[int, int]]] = {}
    unalignable_samples: set[int] = set()
    if is_train:
        for idx, dlg in enumerate(dialogues):
            if dlg.target and dlg.target != NONE_LABEL:
                spans = find_target_char_spans(dlg)
                if spans:
                    target_spans_by_sample[idx] = spans
                else:
                    unalignable_samples.add(idx)

    features: list[QAFeature] = []
    stats = {
        "num_dialogues": len(dialogues),
        "num_windows": 0,
        "skipped_unalignable": len(unalignable_samples),
        "positive_windows": 0,
        "negative_windows": 0,
    }

    for win_idx in range(len(all_input_ids)):
        sample_idx = int(sample_mapping[win_idx])
        if is_train and sample_idx in unalignable_samples:
            continue

        dlg = dialogues[sample_idx]
        input_ids = list(all_input_ids[win_idx])
        attention_mask = list(all_attention_mask[win_idx])
        raw_offsets = [(int(cs), int(ce)) for cs, ce in all_offsets[win_idx]]
        seq_ids = encoded.sequence_ids(win_idx)

        token_msg_ids: list[int] = []
        clipped_offsets: list[tuple[int, int]] = []
        valid_span_mask: list[bool] = []

        for tok_idx, ((cs, ce), sid) in enumerate(zip(raw_offsets, seq_ids, strict=True)):
            if tok_idx == 0:
                token_msg_ids.append(-1)
                clipped_offsets.append((0, 0))
                valid_span_mask.append(True)
                continue
            if sid != context_seq_id or cs >= ce:
                token_msg_ids.append(-1)
                clipped_offsets.append((0, 0))
                valid_span_mask.append(False)
                continue

            mid, clip_s, clip_e = _clip_offset_to_buyer_msg(
                cs, ce, dlg.char_msg_ids, dlg.buyer_msg_spans
            )
            token_msg_ids.append(mid)
            if mid >= 0:
                clipped_offsets.append((clip_s, clip_e))
                valid_span_mask.append(True)
            else:
                clipped_offsets.append((cs, ce))
                valid_span_mask.append(not mask_seller_logits)

        start_positions: list[int] | None = None
        end_positions: list[int] | None = None
        target_spans: list[tuple[int, int]] | None = None
        has_price: float | None = None

        if is_train:
            spans = target_spans_by_sample.get(sample_idx, [])
            matched_starts: set[int] = set()
            matched_ends: set[int] = set()
            matched_pairs: set[tuple[int, int]] = set()

            for t_start, t_end in spans:
                tok_start = -1
                tok_end = -1
                for tok_idx in range(1, len(input_ids)):
                    if not valid_span_mask[tok_idx]:
                        continue
                    cs, ce = clipped_offsets[tok_idx]
                    if cs >= ce:
                        continue
                    if tok_start == -1 and cs <= t_start < ce:
                        tok_start = tok_idx
                    if cs < t_end <= ce:
                        tok_end = tok_idx
                if tok_start != -1 and tok_end != -1 and tok_start <= tok_end:
                    matched_starts.add(tok_start)
                    matched_ends.add(tok_end)
                    matched_pairs.add((tok_start, tok_end))

            if matched_starts and matched_ends:
                start_positions = sorted(matched_starts)
                end_positions = sorted(matched_ends)
                target_spans = sorted(matched_pairs)
                has_price = 1.0
                stats["positive_windows"] += 1
            else:
                start_positions = [0]
                end_positions = [0]
                target_spans = []
                has_price = 0.0
                stats["negative_windows"] += 1

        weight = float(vertical_weights.get(dlg.vertical, 1.0)) if vertical_weights else 1.0
        if is_train and dlg.chat_id.startswith("syn_"):
            weight *= synthetic_weight
        features.append(
            QAFeature(
                sample_idx=sample_idx,
                chat_id=dlg.chat_id,
                input_ids=input_ids,
                attention_mask=attention_mask,
                offset_mapping=clipped_offsets,
                token_msg_ids=token_msg_ids,
                valid_span_mask=valid_span_mask,
                start_positions=start_positions,
                end_positions=end_positions,
                has_price=has_price,
                sample_weight=weight,
                target_spans=target_spans,
            )
        )
        stats["num_windows"] += 1

    return features, stats


class QADataset(Dataset[QAFeature]):
    def __init__(self, features: list[QAFeature]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> QAFeature:
        return self.features[idx]


class QADataCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[QAFeature]) -> dict[str, Any]:
        max_len = max(len(f.input_ids) for f in batch)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        valid_span_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        token_msg_ids = torch.full((bsz, max_len), -1, dtype=torch.long)

        has_labels = batch[0].start_positions is not None
        start_targets = torch.zeros((bsz, max_len), dtype=torch.bool) if has_labels else None
        end_targets = torch.zeros((bsz, max_len), dtype=torch.bool) if has_labels else None
        has_price = torch.zeros(bsz, dtype=torch.float32) if has_labels else None
        sample_weights = torch.ones(bsz, dtype=torch.float32) if has_labels else None
        max_pairs = (
            max(1, max(len(f.target_spans or []) for f in batch)) if has_labels else 1
        )
        target_span_pairs = (
            torch.full((bsz, max_pairs, 2), -1, dtype=torch.long) if has_labels else None
        )

        for i, feat in enumerate(batch):
            seq_len = len(feat.input_ids)
            input_ids[i, :seq_len] = torch.tensor(feat.input_ids, dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(feat.attention_mask, dtype=torch.long)
            valid_span_mask[i, :seq_len] = torch.tensor(feat.valid_span_mask, dtype=torch.bool)
            token_msg_ids[i, :seq_len] = torch.tensor(feat.token_msg_ids, dtype=torch.long)
            if (
                has_labels
                and start_targets is not None
                and end_targets is not None
                and has_price is not None
                and sample_weights is not None
                and target_span_pairs is not None
            ):
                assert feat.start_positions is not None and feat.end_positions is not None
                for pos in feat.start_positions:
                    start_targets[i, pos] = True
                for pos in feat.end_positions:
                    end_targets[i, pos] = True
                pairs = feat.target_spans
                if pairs is None and (feat.has_price or 0.0) > 0.5:
                    pairs = [
                        (s, e)
                        for s in feat.start_positions
                        for e in feat.end_positions
                        if s <= e
                    ]
                if pairs:
                    for p_idx, (s_pos, e_pos) in enumerate(pairs[:max_pairs]):
                        target_span_pairs[i, p_idx, 0] = s_pos
                        target_span_pairs[i, p_idx, 1] = e_pos
                has_price[i] = float(feat.has_price or 0.0)
                sample_weights[i] = float(feat.sample_weight)

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "valid_span_mask": valid_span_mask,
            "token_msg_ids": token_msg_ids,
        }
        if has_labels:
            out["start_targets"] = start_targets
            out["end_targets"] = end_targets
            out["target_span_pairs"] = target_span_pairs
            out["has_price"] = has_price
            out["sample_weight"] = sample_weights
        return out


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Group similar-length examples into batches to minimize padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        mega_batch_mult: int = 32,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_batch_size = max(batch_size * mega_batch_mult, batch_size)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.lengths), generator=g).tolist()

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_batch_size):
            mega = indices[start : start + self.mega_batch_size]
            mega.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])

        batch_order = torch.randperm(len(batches), generator=g).tolist()
        for b_idx in batch_order:
            yield batches[b_idx]

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
