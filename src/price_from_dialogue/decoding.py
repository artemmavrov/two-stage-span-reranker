from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from price_from_dialogue.data import FormattedDialogue, QAFeature
from price_from_dialogue.metrics import NONE_LABEL, compute_metrics

_LEADING_PREFIX_RE = re.compile(
    r"^(?:за|до|от|максимум|макс\.?|примерно|около)\s+",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SpanCandidate:
    chat_id: str
    text: str
    span_score: float
    null_score: float
    margin: float
    cls_logit: float | None = None


def clean_span_text(text: str) -> str:
    """Trim whitespace, filler prefixes, leading dashes, and non-abbreviation trailing punct."""
    s = text.strip()
    s = _LEADING_PREFIX_RE.sub("", s).strip()
    s = s.lstrip("([{\"'«-–—")
    s = s.rstrip("?!,;:])}\"'»")
    s = re.sub(r"(?<=\d)\.$", "", s)
    return s.strip()


def decode_window(
    feature: QAFeature,
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    dialogue_text: str,
    max_answer_tokens: int = 16,
    n_best: int = 20,
    enforce_same_message: bool = True,
    cls_logit: float | None = None,
) -> SpanCandidate:
    seq_len = len(feature.input_ids)
    s_logits = start_logits[:seq_len]
    e_logits = end_logits[:seq_len]
    null_score = float(s_logits[0] + e_logits[0])

    valid_indices = [i for i in range(1, seq_len) if feature.valid_span_mask[i]]
    if not valid_indices:
        return SpanCandidate(
            chat_id=feature.chat_id,
            text=NONE_LABEL,
            span_score=-1e9,
            null_score=null_score,
            margin=-1e9,
            cls_logit=cls_logit,
        )

    valid_arr = np.asarray(valid_indices, dtype=np.int64)
    k = min(n_best, len(valid_arr))
    top_s = valid_arr[np.argsort(s_logits[valid_arr])[-k:][::-1]]
    top_e = valid_arr[np.argsort(e_logits[valid_arr])[-k:][::-1]]

    best_score = -1e9
    best_text = NONE_LABEL

    for si in top_s:
        si_int = int(si)
        cs = feature.offset_mapping[si_int][0]
        s_mid = feature.token_msg_ids[si_int]
        for ei in top_e:
            ei_int = int(ei)
            if ei_int < si_int or (ei_int - si_int) >= max_answer_tokens:
                continue
            if enforce_same_message and s_mid >= 0 and feature.token_msg_ids[ei_int] != s_mid:
                continue
            ce = feature.offset_mapping[ei_int][1]
            if ce <= cs:
                continue
            score = float(s_logits[si_int] + e_logits[ei_int])
            if score > best_score:
                cleaned = clean_span_text(dialogue_text[cs:ce])
                if cleaned:
                    best_score = score
                    best_text = cleaned

    margin = (best_score - null_score) if best_text != NONE_LABEL else -1e9
    return SpanCandidate(
        chat_id=feature.chat_id,
        text=best_text,
        span_score=best_score,
        null_score=null_score,
        margin=margin,
        cls_logit=cls_logit,
    )


def aggregate_dialogue_candidates(
    dialogues: list[FormattedDialogue],
    features: list[QAFeature],
    all_start_logits: list[np.ndarray],
    all_end_logits: list[np.ndarray],
    all_cls_logits: list[float] | None = None,
    max_answer_tokens: int = 16,
    n_best: int = 20,
    enforce_same_message: bool = True,
) -> list[SpanCandidate]:
    best_by_sample: dict[int, SpanCandidate] = {}

    for idx, feat in enumerate(features):
        cls_val = all_cls_logits[idx] if all_cls_logits is not None else None
        cand = decode_window(
            feature=feat,
            start_logits=all_start_logits[idx],
            end_logits=all_end_logits[idx],
            dialogue_text=dialogues[feat.sample_idx].text,
            max_answer_tokens=max_answer_tokens,
            n_best=n_best,
            enforce_same_message=enforce_same_message,
            cls_logit=cls_val,
        )
        prev = best_by_sample.get(feat.sample_idx)
        if prev is None or cand.margin > prev.margin:
            best_by_sample[feat.sample_idx] = cand

    results: list[SpanCandidate] = []
    for sample_idx, dlg in enumerate(dialogues):
        cand = best_by_sample.get(sample_idx)
        if cand is None:
            cand = SpanCandidate(
                chat_id=dlg.chat_id,
                text=NONE_LABEL,
                span_score=-1e9,
                null_score=0.0,
                margin=-1e9,
                cls_logit=None,
            )
        results.append(cand)
    return results


def candidate_score(cand: SpanCandidate, cls_weight: float = 0.0) -> float:
    if cand.text == NONE_LABEL:
        return -1e9
    if cls_weight != 0.0 and cand.cls_logit is not None:
        return cand.margin + cls_weight * cand.cls_logit
    return cand.margin


def apply_threshold(
    candidates: list[SpanCandidate],
    threshold: float = 0.0,
    cls_weight: float = 0.0,
) -> list[str]:
    preds: list[str] = []
    for cand in candidates:
        if cand.text != NONE_LABEL and candidate_score(cand, cls_weight) > threshold:
            preds.append(cand.text)
        else:
            preds.append(NONE_LABEL)
    return preds


def tune_global_threshold(
    candidates: list[SpanCandidate],
    verticals: list[str],
    targets: list[str],
    cls_weight: float = 0.0,
) -> tuple[float, dict[str, float]]:
    scores = np.array([candidate_score(c, cls_weight) for c in candidates], dtype=np.float64)
    finite = scores[scores > -1e8]
    if len(finite) == 0:
        metrics, _ = compute_metrics(verticals, targets, [NONE_LABEL] * len(candidates))
        return 0.0, metrics

    lo = float(np.percentile(finite, 1))
    hi = float(np.percentile(finite, 99))
    grid = np.unique(np.concatenate([np.linspace(lo, hi, 81), np.array([0.0])]))

    best_thr = 0.0
    best_metrics, _ = compute_metrics(
        verticals, targets, apply_threshold(candidates, threshold=0.0, cls_weight=cls_weight)
    )
    for thr in grid:
        preds = apply_threshold(candidates, threshold=float(thr), cls_weight=cls_weight)
        metrics, _ = compute_metrics(verticals, targets, preds)
        if metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_metrics = metrics
            best_thr = float(thr)
    return best_thr, best_metrics
