from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from price_from_dialogue.candidates import load_candidate_pools
from price_from_dialogue.data import (
    FormattedDialogue,
    LengthGroupedBatchSampler,
    deduplicate_train,
    format_dataframe,
    load_csv,
)
from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate
from price_from_dialogue.metrics import (
    NONE_LABEL,
    VERTICALS,
    compute_metrics,
    validate_submission,
)
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import log_dataset_version, start_run
from price_from_dialogue.train import seed_everything

PRICE_OPEN_TAG = "[PRICE]"
PRICE_CLOSE_TAG = "[/PRICE]"

PRICE_LIKE_RE = re.compile(
    r"\d|тыс|тыщ|сотен|сотн|сотк|лям|млн|миллион|рубл|косар|полтор|полтин|"
    r"пятьсот|триста|двести|четыреста|шестьсот|семьсот|восемьсот|девятьсот|"
    r"двадцат|тридцат|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
    r"сто\b|десят|пятнадцат|двенадцат",
    re.IGNORECASE,
)


@dataclass
class CrossEncoderModelConfig:
    model_name: str = "deepvk/RuModernBERT-base"
    head_hidden_dim: int = 256
    dropout: float = 0.15
    num_msd_samples: int = 5
    label_smoothing: float = 0.02
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = False
    vocab_size: int | None = None


@dataclass
class CrossEncoderConfig:
    run_name: str = "cross_encoder_rumodernbert_oof"
    experiment_name: str = "price_from_dialogue"
    train_path: str = "../data/train.csv"
    val_path: str = "../data/val.csv"
    test_path: str = "../data/test.csv"
    train_pools_path: str = (
        "outputs/oof_ablation2_rumodernbert_services_weight/oof_candidates_top5.jsonl"
    )
    val_pools_path: str = (
        "outputs/oof_ablation2_rumodernbert_services_weight/val_candidates_top5.jsonl"
    )
    test_pools_path: str = (
        "outputs/oof_ablation2_rumodernbert_services_weight/test_candidates_top5.jsonl"
    )
    output_dir: str = "outputs/cross_encoder_rumodernbert_oof"
    dataset_name: str = "train_v1_real_oof_candidates"
    dataset_version: str = "v1_real_oof"

    model: CrossEncoderModelConfig = field(default_factory=CrossEncoderModelConfig)

    max_length: int = 1024
    collapse_media_spam: bool = True
    filter_min_margin: float = -6.0
    filter_require_price_like: bool = True
    max_candidates_per_dialogue: int = 5
    vertical_weights: dict[str, float] = field(default_factory=dict)

    epochs: int = 3
    evals_per_epoch: int = 2
    batch_size: int = 4
    eval_batch_size: int = 16
    grad_accum_steps: int = 8
    learning_rate: float = 2.0e-5
    head_lr_mult: float = 3.0
    weight_decay: float = 0.02
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True
    grad_scaler_init_scale: float = 2048.0
    seed: int = 42
    num_workers: int = 0
    log_every_steps: int = 50
    generate_test_predictions: bool = True

    @classmethod
    def from_yaml(cls, path: Path | str) -> CrossEncoderConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        model_raw = raw.pop("model", {})
        model_cfg = CrossEncoderModelConfig(**model_raw)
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


@dataclass
class CandidateFeature:
    dialogue_idx: int
    cand_idx: int
    chat_id: str
    vertical: str
    cand_text: str
    stage1_margin: float
    input_ids: np.ndarray
    price_start_idx: int
    price_end_idx: int
    label: float | None = None
    sample_weight: float = 1.0


def is_price_like(text: str) -> bool:
    return bool(PRICE_LIKE_RE.search(text))


def filter_pool_candidates(
    pool: DialogueCandidatePool,
    min_margin: float = -6.0,
    require_price_like: bool = True,
    max_candidates: int = 5,
) -> list[SpanCandidate]:
    """Retain plausible candidates while preserving recall on digit/price-word spans."""
    kept: list[SpanCandidate] = []
    for cand in pool.candidates[:max_candidates]:
        if cand.text == NONE_LABEL:
            continue
        if not require_price_like or cand.margin >= min_margin or is_price_like(cand.text):
            kept.append(cand)
    return kept


def mark_candidate_in_dialogue(
    dialogue: FormattedDialogue,
    cand: SpanCandidate,
    open_tag: str = PRICE_OPEN_TAG,
    close_tag: str = PRICE_CLOSE_TAG,
) -> tuple[str, bool]:
    """Insert open/close markers around the exact candidate occurrence in dialogue text."""
    text = dialogue.text
    cand_text = cand.text
    cs = cand.char_start
    ce = cand.char_end

    exact_start: int | None = None
    exact_end: int | None = None

    if cs is not None and ce is not None and 0 <= cs < ce <= len(text):
        raw_slice = text[cs:ce]
        local = raw_slice.find(cand_text)
        if local >= 0:
            exact_start = cs + local
            exact_end = exact_start + len(cand_text)
        else:
            exact_start = cs
            exact_end = ce

    if (
        exact_start is None
        and cand.msg_idx is not None
        and cand.msg_idx in dialogue.buyer_msg_spans
    ):
        ms, me = dialogue.buyer_msg_spans[cand.msg_idx]
        local = text[ms:me].rfind(cand_text)
        if local >= 0:
            exact_start = ms + local
            exact_end = exact_start + len(cand_text)

    if exact_start is None:
        # Fallback: search buyer messages in reverse order (final offers tend to appear later).
        for msg_idx in sorted(dialogue.buyer_msg_spans.keys(), reverse=True):
            ms, me = dialogue.buyer_msg_spans[msg_idx]
            local = text[ms:me].rfind(cand_text)
            if local >= 0:
                exact_start = ms + local
                exact_end = exact_start + len(cand_text)
                break

    if exact_start is None or exact_end is None:
        return text, False

    marked = (
        f"{text[:exact_start]}{open_tag} {text[exact_start:exact_end]} "
        f"{close_tag}{text[exact_end:]}"
    )
    return marked, True


def encode_marked_candidate(
    vertical: str,
    cand_text: str,
    marked_text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    price_open_id: int,
    price_close_id: int,
) -> tuple[np.ndarray, int, int]:
    """Tokenize (query, marked_dialogue) and center the window around [PRICE]...[/PRICE]."""
    query = f"Категория: {vertical} | Кандидат: {cand_text}"
    q_ids = tokenizer.encode(query, add_special_tokens=False)
    d_ids = tokenizer.encode(marked_text, add_special_tokens=False)

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 1

    max_q = min(len(q_ids), 64)
    q_ids = q_ids[:max_q]
    budget = max(max_length - len(q_ids) - 3, 16)

    start_pos = d_ids.index(price_open_id) if price_open_id in d_ids else -1
    end_pos = d_ids.index(price_close_id) if price_close_id in d_ids else -1

    if len(d_ids) > budget:
        if start_pos >= 0 and end_pos >= start_pos:
            center = (start_pos + end_pos) // 2
            win_start = max(0, center - budget // 2)
            win_end = win_start + budget
            if win_end > len(d_ids):
                win_end = len(d_ids)
                win_start = max(0, win_end - budget)
            if start_pos < win_start:
                win_start = start_pos
                win_end = min(len(d_ids), win_start + budget)
            if end_pos >= win_end:
                win_end = min(len(d_ids), end_pos + 1)
                win_start = max(0, win_end - budget)
            d_ids = d_ids[win_start:win_end]
            start_pos = start_pos - win_start
            end_pos = end_pos - win_start
        else:
            d_ids = d_ids[-budget:]
            start_pos = -1
            end_pos = -1

    offset = 1 + len(q_ids) + 1
    input_ids = [cls_id] + q_ids + [sep_id] + d_ids + [sep_id]
    price_start_idx = offset + start_pos if 0 <= start_pos < len(d_ids) else 0
    price_end_idx = offset + end_pos if 0 <= end_pos < len(d_ids) else 0
    return np.asarray(input_ids, dtype=np.int32), price_start_idx, price_end_idx


def build_candidate_features(
    dialogues: list[FormattedDialogue],
    pools: list[DialogueCandidatePool],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    min_margin: float = -6.0,
    require_price_like: bool = True,
    max_candidates: int = 5,
    is_train: bool = False,
    vertical_weights: dict[str, float] | None = None,
) -> tuple[list[CandidateFeature], dict[str, int]]:
    pool_by_id = {p.chat_id: p for p in pools}
    price_open_id = int(tokenizer.convert_tokens_to_ids(PRICE_OPEN_TAG))
    price_close_id = int(tokenizer.convert_tokens_to_ids(PRICE_CLOSE_TAG))

    features: list[CandidateFeature] = []
    marked_ok = 0
    pos_count = 0

    for dlg_idx, dlg in enumerate(dialogues):
        pool = pool_by_id.get(dlg.chat_id)
        if pool is None:
            continue
        kept = filter_pool_candidates(
            pool,
            min_margin=min_margin,
            require_price_like=require_price_like,
            max_candidates=max_candidates,
        )
        weight = float(vertical_weights.get(dlg.vertical, 1.0)) if vertical_weights else 1.0
        for cand_idx, cand in enumerate(kept):
            marked_text, ok = mark_candidate_in_dialogue(dlg, cand)
            if ok:
                marked_ok += 1
            input_ids, ps_idx, pe_idx = encode_marked_candidate(
                vertical=dlg.vertical,
                cand_text=cand.text,
                marked_text=marked_text,
                tokenizer=tokenizer,
                max_length=max_length,
                price_open_id=price_open_id,
                price_close_id=price_close_id,
            )
            label: float | None = None
            if is_train and dlg.target is not None:
                is_pos = dlg.target != NONE_LABEL and cand.text == dlg.target
                label = 1.0 if is_pos else 0.0
                if is_pos:
                    pos_count += 1
            features.append(
                CandidateFeature(
                    dialogue_idx=dlg_idx,
                    cand_idx=cand_idx,
                    chat_id=dlg.chat_id,
                    vertical=dlg.vertical,
                    cand_text=cand.text,
                    stage1_margin=float(cand.margin),
                    input_ids=input_ids,
                    price_start_idx=ps_idx,
                    price_end_idx=pe_idx,
                    label=label,
                    sample_weight=weight,
                )
            )

    stats = {
        "num_candidates": len(features),
        "num_marked_ok": marked_ok,
        "num_positives": pos_count,
    }
    return features, stats


class CandidateDataset(Dataset[CandidateFeature]):
    def __init__(self, features: list[CandidateFeature]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> CandidateFeature:
        return self.features[index]


class CandidateCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[CandidateFeature]) -> dict[str, torch.Tensor]:
        max_len = max(len(f.input_ids) for f in batch)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        price_start_idx = torch.zeros(bsz, dtype=torch.long)
        price_end_idx = torch.zeros(bsz, dtype=torch.long)

        for i, feat in enumerate(batch):
            seq_len = len(feat.input_ids)
            input_ids[i, :seq_len] = torch.from_numpy(feat.input_ids).long()
            attention_mask[i, :seq_len] = 1
            price_start_idx[i] = feat.price_start_idx
            price_end_idx[i] = feat.price_end_idx

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "price_start_idx": price_start_idx,
            "price_end_idx": price_end_idx,
        }
        if batch[0].label is not None:
            out["labels"] = torch.tensor([float(f.label) for f in batch], dtype=torch.float32)
            out["sample_weight"] = torch.tensor(
                [float(f.sample_weight) for f in batch], dtype=torch.float32
            )
        return out


class CandidateCrossEncoder(nn.Module):
    def __init__(
        self,
        cfg: CrossEncoderModelConfig,
        pretrained: bool = True,
        hf_config_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        config_source = str(hf_config_path) if hf_config_path is not None else cfg.model_name
        hf_config = AutoConfig.from_pretrained(config_source)
        if hasattr(hf_config, "reference_compile"):
            hf_config.reference_compile = False

        if pretrained:
            kwargs: dict[str, object] = {"config": hf_config, "use_kernels": False}
            if cfg.attn_implementation:
                kwargs["attn_implementation"] = cfg.attn_implementation
            try:
                self.encoder = AutoModel.from_pretrained(cfg.model_name, **kwargs)
            except (ValueError, TypeError):
                self.encoder = AutoModel.from_pretrained(cfg.model_name, config=hf_config)
        else:
            self.encoder = AutoModel.from_config(hf_config)

        if hasattr(self.encoder, "set_use_kernels"):
            self.encoder.set_use_kernels(False)

        if (
            cfg.vocab_size is not None
            and self.encoder.get_input_embeddings().num_embeddings != cfg.vocab_size
        ):
            try:
                self.encoder.resize_token_embeddings(cfg.vocab_size, mean_resizing=True)
            except TypeError:
                self.encoder.resize_token_embeddings(cfg.vocab_size)

        self.encoder.float()
        if cfg.gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(hf_config.hidden_size)
        pooled_dim = hidden_size * 3
        self.pool_norm = nn.LayerNorm(pooled_dim)
        self.head_proj = nn.Sequential(
            nn.Linear(pooled_dim, cfg.head_hidden_dim),
            nn.GELU(),
        )
        n_drop = max(int(cfg.num_msd_samples), 1)
        self.dropouts = nn.ModuleList([nn.Dropout(cfg.dropout) for _ in range(n_drop)])
        self.classifier = nn.Linear(cfg.head_hidden_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        price_start_idx: torch.Tensor,
        price_end_idx: torch.Tensor,
        labels: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        h_cls = hidden[:, 0, :]
        h_start = hidden[batch_idx, price_start_idx]
        h_end = hidden[batch_idx, price_end_idx]

        pooled = self.pool_norm(torch.cat([h_cls, h_start, h_end], dim=-1))
        proj = self.head_proj(pooled)
        logits = (
            sum(self.classifier(drop(proj)) for drop in self.dropouts) / len(self.dropouts)
        ).squeeze(-1).float()

        result: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            targets = labels.float()
            eps = float(self.cfg.label_smoothing)
            if eps > 0.0:
                targets = targets * (1.0 - eps) + 0.5 * eps
            per_sample = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            if sample_weight is not None:
                w = sample_weight.float()
                loss = (per_sample * w).sum() / w.sum().clamp(min=1e-6)
            else:
                loss = per_sample.mean()
            result["loss"] = loss
        return result

    def save_checkpoint(self, save_dir: Path | str) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.vocab_size = int(self.encoder.get_input_embeddings().num_embeddings)
        (out_dir / "model_config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.encoder.config.save_pretrained(out_dir)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out_dir / "model.safetensors"))

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path | str,
        map_location: str | torch.device = "cpu",
    ) -> CandidateCrossEncoder:
        in_dir = Path(load_dir)
        raw_cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        cfg = CrossEncoderModelConfig(**raw_cfg)
        cfg.gradient_checkpointing = False
        hf_cfg_path = in_dir if (in_dir / "config.json").exists() else None
        model = cls(cfg, pretrained=False, hf_config_path=hf_cfg_path)
        state = load_file(str(in_dir / "model.safetensors"), device=str(map_location))
        model.load_state_dict(state)
        return model


def build_optimizer(
    model: CandidateCrossEncoder, cfg: CrossEncoderConfig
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
    return torch.optim.AdamW([g for g in groups if g["params"]])


@torch.no_grad()
def score_candidate_features(
    model: CandidateCrossEncoder,
    features: list[CandidateFeature],
    collator: CandidateCollator,
    device: torch.device,
    batch_size: int,
    use_fp16: bool,
    num_workers: int = 0,
) -> tuple[np.ndarray, float | None]:
    if not features:
        return np.zeros(0, dtype=np.float32), None

    model.eval()
    # Sort by length for faster evaluation, then restore original ordering.
    order = sorted(range(len(features)), key=lambda i: len(features[i].input_ids))
    sorted_feats = [features[i] for i in order]
    loader = DataLoader(
        CandidateDataset(sorted_feats),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    amp_enabled = use_fp16 and device.type == "cuda"
    sorted_logits: list[np.ndarray] = []
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            out = model(**inputs)
        sorted_logits.append(out["logits"].detach().cpu().numpy())
        if "loss" in out:
            n = int(inputs["input_ids"].size(0))
            total_loss += float(out["loss"].item()) * n
            total_count += n

    cat_logits = np.concatenate(sorted_logits, axis=0)
    restored = np.empty_like(cat_logits)
    for pos, orig_idx in enumerate(order):
        restored[orig_idx] = cat_logits[pos]

    mean_loss = (total_loss / total_count) if total_count > 0 else None
    return restored, mean_loss


def decode_dialogue_predictions(
    num_dialogues: int,
    features: list[CandidateFeature],
    ce_logits: np.ndarray,
    threshold: float = 0.0,
    blend_alpha: float = 1.0,
) -> tuple[list[str], list[float], list[str]]:
    """Select highest-scoring candidate per dialogue using alpha*ce + (1-alpha)*margin."""
    best_scores = [-1e9] * num_dialogues
    best_texts = [NONE_LABEL] * num_dialogues

    for feat, logit in zip(features, ce_logits, strict=True):
        score = float(blend_alpha * float(logit) + (1.0 - blend_alpha) * feat.stage1_margin)
        d_idx = feat.dialogue_idx
        if score > best_scores[d_idx]:
            best_scores[d_idx] = score
            best_texts[d_idx] = feat.cand_text

    preds = [
        text if (text != NONE_LABEL and score > threshold) else NONE_LABEL
        for text, score in zip(best_texts, best_scores, strict=True)
    ]
    return preds, best_scores, best_texts


def tune_blend_and_threshold(
    num_dialogues: int,
    verticals: list[str],
    targets: list[str],
    features: list[CandidateFeature],
    ce_logits: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 0.85, 0.7, 0.5, 0.3),
) -> tuple[float, float, dict[str, float]]:
    best_alpha = 1.0
    best_thr = 0.0
    preds0, _, _ = decode_dialogue_predictions(
        num_dialogues, features, ce_logits, threshold=0.0, blend_alpha=1.0
    )
    best_metrics, _ = compute_metrics(verticals, targets, preds0)

    for alpha in alphas:
        _, scores, _ = decode_dialogue_predictions(
            num_dialogues, features, ce_logits, threshold=-1e9, blend_alpha=alpha
        )
        finite = np.array([s for s in scores if s > -1e8], dtype=np.float64)
        if len(finite) == 0:
            continue
        lo = float(np.percentile(finite, 5))
        hi = float(np.percentile(finite, 95))
        grid = np.unique(np.concatenate([np.linspace(lo, hi, 61), np.array([0.0])]))
        for thr in grid:
            preds, _, _ = decode_dialogue_predictions(
                num_dialogues, features, ce_logits, threshold=float(thr), blend_alpha=alpha
            )
            metrics, _ = compute_metrics(verticals, targets, preds)
            if metrics["macro_f1"] > best_metrics["macro_f1"]:
                best_metrics = metrics
                best_alpha = float(alpha)
                best_thr = float(thr)
    return best_alpha, best_thr, best_metrics


def _setup_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("price_from_dialogue.cross_encoder")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(output_dir / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def prepare_tokenizer(model_name_or_dir: str | Path) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_dir)
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in (PRICE_OPEN_TAG, PRICE_CLOSE_TAG) if t not in existing]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
    return tokenizer


def train_cross_encoder(
    cfg: CrossEncoderConfig,
    config_path: Path | None = None,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = prepare_tokenizer(cfg.model.model_name)
    cfg.model.vocab_size = len(tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = CandidateCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)

    raw_train_df = load_csv(cfg.train_path, is_test=False)
    train_df, dedup_stats = deduplicate_train(raw_train_df)
    val_df = load_csv(cfg.val_path, is_test=False)

    train_dialogues = format_dataframe(
        train_df,
        collapse_media_spam=cfg.collapse_media_spam,
        include_vertical=False,
    )
    val_dialogues = format_dataframe(
        val_df,
        collapse_media_spam=cfg.collapse_media_spam,
        include_vertical=False,
    )
    train_pools = load_candidate_pools(cfg.train_pools_path)
    val_pools = load_candidate_pools(cfg.val_pools_path)

    train_features, train_feat_stats = build_candidate_features(
        dialogues=train_dialogues,
        pools=train_pools,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        min_margin=cfg.filter_min_margin,
        require_price_like=cfg.filter_require_price_like,
        max_candidates=cfg.max_candidates_per_dialogue,
        is_train=True,
        vertical_weights=cfg.vertical_weights or None,
    )
    val_features, val_feat_stats = build_candidate_features(
        dialogues=val_dialogues,
        pools=val_pools,
        tokenizer=tokenizer,
        max_length=cfg.max_length,
        min_margin=cfg.filter_min_margin,
        require_price_like=cfg.filter_require_price_like,
        max_candidates=cfg.max_candidates_per_dialogue,
        is_train=True,
        vertical_weights=None,
    )
    logger.info(
        "Built features | train=%d (pos=%d, marked=%d) | val=%d (pos=%d, marked=%d)",
        train_feat_stats["num_candidates"],
        train_feat_stats["num_positives"],
        train_feat_stats["num_marked_ok"],
        val_feat_stats["num_candidates"],
        val_feat_stats["num_positives"],
        val_feat_stats["num_marked_ok"],
    )

    lengths = [len(f.input_ids) for f in train_features]
    batch_sampler = LengthGroupedBatchSampler(
        lengths=lengths,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        CandidateDataset(train_features),
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = CandidateCrossEncoder(cfg.model, pretrained=True).to(device)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_enabled = cfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=cfg.grad_scaler_init_scale, enabled=amp_enabled
    )

    val_verticals = list(val_df["vertical"])
    val_targets = list(val_df["target"])
    val_labels_arr = np.array([float(f.label or 0.0) for f in val_features], dtype=np.float32)

    params = cfg.flat_params()
    params.update({f"dedup_{k}": v for k, v in dedup_stats.items()})
    params.update({f"train_{k}": v for k, v in train_feat_stats.items()})
    params.update({f"val_{k}": v for k, v in val_feat_stats.items()})
    params["device"] = str(device)
    if device.type == "cuda":
        params["gpu_name"] = torch.cuda.get_device_name(0)

    best_macro_f1 = -1.0
    best_epoch = -1.0
    best_model_dir = output_dir / "best_model"

    tags = {"model_name": cfg.model.model_name, "task": "candidate_cross_encoder"}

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

        log_dataset_version(
            df=train_df,
            name=cfg.dataset_name or Path(cfg.train_path).stem,
            context="training",
            source=cfg.train_path,
            version=cfg.dataset_version or None,
            target_col="target",
            artifact_dir=output_dir,
        )
        log_dataset_version(
            df=val_df,
            name=Path(cfg.val_path).stem,
            context="validation",
            source=cfg.val_path,
            target_col="target",
            artifact_dir=output_dir,
        )

        # Log Stage-1 baseline on the exact same validation candidate pool.
        s1_preds, _, _ = decode_dialogue_predictions(
            len(val_df),
            val_features,
            np.zeros(len(val_features), dtype=np.float32),
            threshold=0.0,
            blend_alpha=0.0,
        )
        s1_metrics, _ = compute_metrics(val_verticals, val_targets, s1_preds)
        mlflow.log_metrics({f"stage1_val_{k}": v for k, v in s1_metrics.items()}, step=0)
        logger.info(
            "Stage-1 pool baseline | val_macro_f1=%.4f | %s",
            s1_metrics["macro_f1"],
            " ".join(f"{v}={s1_metrics[f'f1_{v}']:.4f}" for v in VERTICALS),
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
                    device_type=device.type, dtype=torch.float16, enabled=amp_enabled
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
                    scale_before = scaler.get_scale() if amp_enabled else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if not amp_enabled or scaler.get_scale() >= scale_before:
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

                if step % 100 == 0:
                    pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

                if step in eval_step_points:
                    eval_counter += 1
                    epoch_frac = round((epoch - 1) + step / n_loader, 2)
                    seg_loss = eval_window_loss / max(eval_window_batches, 1)
                    eval_window_loss = 0.0
                    eval_window_batches = 0

                    val_logits, val_loss = score_candidate_features(
                        model=model,
                        features=val_features,
                        collator=collator,
                        device=device,
                        batch_size=cfg.eval_batch_size,
                        use_fp16=cfg.fp16,
                        num_workers=cfg.num_workers,
                    )
                    val_preds, _, _ = decode_dialogue_predictions(
                        len(val_df), val_features, val_logits, threshold=0.0, blend_alpha=1.0
                    )
                    val_metrics, _ = compute_metrics(val_verticals, val_targets, val_preds)

                    val_pr_auc = (
                        float(average_precision_score(val_labels_arr, val_logits))
                        if len(np.unique(val_labels_arr)) > 1
                        else 0.0
                    )
                    val_roc_auc = (
                        float(roc_auc_score(val_labels_arr, val_logits))
                        if len(np.unique(val_labels_arr)) > 1
                        else 0.0
                    )

                    epoch_log: dict[str, float] = {
                        "epoch_frac": epoch_frac,
                        "train_loss": seg_loss,
                        "val_macro_f1": val_metrics["macro_f1"],
                        "val_pr_auc": val_pr_auc,
                        "val_roc_auc": val_roc_auc,
                        **{f"val_{k}": v for k, v in val_metrics.items() if k != "macro_f1"},
                    }
                    if val_loss is not None and math.isfinite(val_loss):
                        epoch_log["val_loss"] = val_loss
                    mlflow.log_metrics(epoch_log, step=eval_counter)

                    epoch_history.append({"epoch": epoch_frac, **epoch_log})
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
                        "Epoch %.2f/%d | train_loss=%.4f | val_loss=%.4f | pr_auc=%.4f | "
                        "val_macro_f1=%.4f | %s",
                        epoch_frac,
                        cfg.epochs,
                        seg_loss,
                        val_loss or 0.0,
                        val_pr_auc,
                        val_metrics["macro_f1"],
                        " ".join(f"{v}={val_metrics[f'f1_{v}']:.4f}" for v in VERTICALS),
                    )

                    if val_metrics["macro_f1"] > best_macro_f1:
                        best_macro_f1 = val_metrics["macro_f1"]
                        best_epoch = epoch_frac
                        model.save_checkpoint(best_model_dir)
                        tokenizer.save_pretrained(best_model_dir)

                    model.train()

        train_seconds = time.perf_counter() - t0
        mlflow.log_metric("train_seconds", train_seconds)
        mlflow.log_metric("best_epoch", best_epoch)

        # Final evaluation from best checkpoint.
        best_model = CandidateCrossEncoder.load_checkpoint(best_model_dir, map_location=device).to(
            device
        )
        val_logits, val_loss = score_candidate_features(
            model=best_model,
            features=val_features,
            collator=collator,
            device=device,
            batch_size=cfg.eval_batch_size,
            use_fp16=cfg.fp16,
            num_workers=cfg.num_workers,
        )

        # Save per-candidate scores for downstream analysis / ensembling.
        val_cand_df = pd.DataFrame(
            {
                "chat_id": [f.chat_id for f in val_features],
                "vertical": [f.vertical for f in val_features],
                "cand_idx": [f.cand_idx for f in val_features],
                "candidate": [f.cand_text for f in val_features],
                "stage1_margin": [f.stage1_margin for f in val_features],
                "ce_logit": val_logits.tolist(),
                "label": [int(f.label or 0.0) for f in val_features],
            }
        )
        val_cand_path = output_dir / "val_candidate_scores.csv"
        val_cand_df.to_csv(val_cand_path, index=False, encoding="utf-8")
        mlflow.log_artifact(str(val_cand_path))

        final_preds, final_scores, final_best_spans = decode_dialogue_predictions(
            len(val_df), val_features, val_logits, threshold=0.0, blend_alpha=1.0
        )
        final_metrics, final_stats = compute_metrics(val_verticals, val_targets, final_preds)
        mlflow.log_metrics(final_metrics)

        # Also evaluate pure CE tuned threshold and CE + Stage-1 blend.
        ce_alpha, ce_thr, ce_tuned_metrics = tune_blend_and_threshold(
            len(val_df), val_verticals, val_targets, val_features, val_logits, alphas=(1.0,)
        )
        blend_alpha, blend_thr, blend_metrics = tune_blend_and_threshold(
            len(val_df), val_verticals, val_targets, val_features, val_logits
        )
        mlflow.log_metric("ce_tuned_threshold", ce_thr)
        mlflow.log_metrics({f"ce_tuned_{k}": v for k, v in ce_tuned_metrics.items()})
        mlflow.log_metric("blend_alpha", blend_alpha)
        mlflow.log_metric("blend_threshold", blend_thr)
        mlflow.log_metrics({f"blend_{k}": v for k, v in blend_metrics.items()})

        val_pred_df = pd.DataFrame(
            {
                "chat_id": val_df["chat_id"],
                "vertical": val_verticals,
                "target": val_targets,
                "pred": final_preds,
                "candidate": final_best_spans,
                "ce_logit": final_scores,
            }
        )
        val_pred_path = output_dir / "val_predictions.csv"
        val_pred_df.to_csv(val_pred_path, index=False, encoding="utf-8")
        mlflow.log_artifact(str(val_pred_path))

        val_err_df = val_pred_df[val_pred_df["pred"] != val_pred_df["target"]]
        val_err_path = output_dir / "val_errors.csv"
        val_err_df.to_csv(val_err_path, index=False, encoding="utf-8")
        mlflow.log_artifact(str(val_err_path))

        summary: dict[str, Any] = {
            "best_epoch": best_epoch,
            "train_seconds": round(train_seconds, 1),
            "stage1_baseline_metrics": s1_metrics,
            "default_ce_metrics": final_metrics,
            "ce_tuned_threshold": ce_thr,
            "ce_tuned_metrics": ce_tuned_metrics,
            "blend_alpha": blend_alpha,
            "blend_threshold": blend_thr,
            "blend_metrics": blend_metrics,
            "per_vertical_stats": {v: asdict(s) for v, s in final_stats.items()},
        }
        summary_path = output_dir / "metrics_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(summary_path))

        if cfg.generate_test_predictions and Path(cfg.test_pools_path).exists():
            test_df = load_csv(cfg.test_path, is_test=True)
            test_dialogues = format_dataframe(
                test_df,
                collapse_media_spam=cfg.collapse_media_spam,
                include_vertical=False,
            )
            test_pools = load_candidate_pools(cfg.test_pools_path)
            test_features, _ = build_candidate_features(
                dialogues=test_dialogues,
                pools=test_pools,
                tokenizer=tokenizer,
                max_length=cfg.max_length,
                min_margin=cfg.filter_min_margin,
                require_price_like=cfg.filter_require_price_like,
                max_candidates=cfg.max_candidates_per_dialogue,
                is_train=False,
            )
            test_logits, _ = score_candidate_features(
                model=best_model,
                features=test_features,
                collator=collator,
                device=device,
                batch_size=cfg.eval_batch_size,
                use_fp16=cfg.fp16,
                num_workers=cfg.num_workers,
            )
            test_cand_df = pd.DataFrame(
                {
                    "chat_id": [f.chat_id for f in test_features],
                    "vertical": [f.vertical for f in test_features],
                    "cand_idx": [f.cand_idx for f in test_features],
                    "candidate": [f.cand_text for f in test_features],
                    "stage1_margin": [f.stage1_margin for f in test_features],
                    "ce_logit": test_logits.tolist(),
                }
            )
            test_cand_path = output_dir / "test_candidate_scores.csv"
            test_cand_df.to_csv(test_cand_path, index=False, encoding="utf-8")
            mlflow.log_artifact(str(test_cand_path))

            test_preds, _, _ = decode_dialogue_predictions(
                len(test_df), test_features, test_logits, threshold=0.0, blend_alpha=1.0
            )
            sub_df = pd.DataFrame({"chat_id": test_df["chat_id"], "target_price": test_preds})
            validate_submission(sub_df, test_df)
            ans_path = output_dir / "answer.csv"
            sub_df.to_csv(ans_path, index=False, encoding="utf-8")
            mlflow.log_artifact(str(ans_path))

        mlflow.log_artifact(str(output_dir / "train.log"))

    return summary


def evaluate_checkpoint_on_pools(
    checkpoint_dir: Path | str,
    data_path: Path | str,
    pools_paths: list[Path | str],
    output_dir: Path | str,
    max_length: int = 1024,
    batch_size: int = 16,
    min_margin: float = -6.0,
    require_price_like: bool = True,
    max_candidates: int = 10,
    is_test: bool = False,
    fp16: bool = True,
) -> dict[str, Any]:
    """Score a single pool or union of multi-model candidate pools with a trained Cross-Encoder."""
    ckpt = Path(checkpoint_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = prepare_tokenizer(ckpt)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = CandidateCollator(pad_token_id=pad_token_id, pad_to_multiple_of=8)
    model = CandidateCrossEncoder.load_checkpoint(ckpt, map_location=device).to(device)

    df = load_csv(data_path, is_test=is_test)
    dialogues = format_dataframe(df, collapse_media_spam=True, include_vertical=False)

    # Merge multiple pools by chat_id keeping average Stage-1 margin across models.
    loaded_pools = [load_candidate_pools(p) for p in pools_paths]
    merged_pools: list[DialogueCandidatePool] = []
    n_models = len(loaded_pools)
    pools_maps = [{p.chat_id: p for p in lp} for lp in loaded_pools]

    for dlg in dialogues:
        cid = dlg.chat_id
        cand_map: dict[str, list[SpanCandidate]] = {}
        null_scores: list[float] = []
        for pm in pools_maps:
            pool = pm.get(cid)
            if pool is None:
                continue
            null_scores.append(pool.null_score)
            for c in filter_pool_candidates(
                pool,
                min_margin=min_margin,
                require_price_like=require_price_like,
                max_candidates=5,
            ):
                cand_map.setdefault(c.text, []).append(c)

        merged_cands: list[SpanCandidate] = []
        for text, clist in cand_map.items():
            best_c = max(clist, key=lambda x: x.margin)
            # Penalize missing models with a conservative floor (-10.0) when averaging margins.
            avg_margin = (
                sum(c.margin for c in clist) + (-10.0) * (n_models - len(clist))
            ) / n_models
            merged_cands.append(
                SpanCandidate(
                    chat_id=cid,
                    text=text,
                    span_score=best_c.span_score,
                    null_score=best_c.null_score,
                    margin=float(avg_margin),
                    cls_logit=best_c.cls_logit,
                    char_start=best_c.char_start,
                    char_end=best_c.char_end,
                    msg_idx=best_c.msg_idx,
                )
            )
        merged_cands.sort(key=lambda c: c.margin, reverse=True)
        merged_pools.append(
            DialogueCandidatePool(
                chat_id=cid,
                null_score=float(np.mean(null_scores)) if null_scores else 0.0,
                cls_logit=None,
                candidates=merged_cands[:max_candidates],
            )
        )

    features, feat_stats = build_candidate_features(
        dialogues=dialogues,
        pools=merged_pools,
        tokenizer=tokenizer,
        max_length=max_length,
        min_margin=-1e9,
        require_price_like=False,
        max_candidates=max_candidates,
        is_train=not is_test,
    )
    ce_logits, _ = score_candidate_features(
        model=model,
        features=features,
        collator=collator,
        device=device,
        batch_size=batch_size,
        use_fp16=fp16,
    )

    scores_df = pd.DataFrame(
        {
            "chat_id": [f.chat_id for f in features],
            "vertical": [f.vertical for f in features],
            "cand_idx": [f.cand_idx for f in features],
            "candidate": [f.cand_text for f in features],
            "stage1_margin": [f.stage1_margin for f in features],
            "ce_logit": ce_logits.tolist(),
        }
    )
    scores_df.to_csv(out / "candidate_scores.csv", index=False, encoding="utf-8")

    result: dict[str, Any] = {"feat_stats": feat_stats, "num_models": n_models}
    if not is_test:
        verticals = list(df["vertical"])
        targets = list(df["target"])
        preds0, _, _ = decode_dialogue_predictions(
            len(df), features, ce_logits, threshold=0.0, blend_alpha=1.0
        )
        m0, st0 = compute_metrics(verticals, targets, preds0)
        blend_a, blend_thr, m_blend = tune_blend_and_threshold(
            len(df), verticals, targets, features, ce_logits
        )
        result["default_ce_metrics"] = m0
        result["blend_alpha"] = blend_a
        result["blend_threshold"] = blend_thr
        result["blend_metrics"] = m_blend
        result["per_vertical_stats"] = {v: asdict(s) for v, s in st0.items()}
        (out / "eval_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate Candidate-Aware Cross-Encoder Verifier."
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML config for training.")
    parser.add_argument("--eval-only", action="store_true", help="Run inference/eval on pools.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=Path("../data/val.csv"))
    parser.add_argument("--pools", type=Path, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--is-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eval_only:
        if args.checkpoint is None or not args.pools or args.output_dir is None:
            raise ValueError("--eval-only requires --checkpoint, --pools, and --output-dir.")
        res = evaluate_checkpoint_on_pools(
            checkpoint_dir=args.checkpoint,
            data_path=args.data_path,
            pools_paths=args.pools,
            output_dir=args.output_dir,
            max_candidates=args.max_candidates,
            is_test=args.is_test,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.config is None:
        raise ValueError("Provide --config <yaml> for training.")
    cfg = CrossEncoderConfig.from_yaml(args.config)
    summary = train_cross_encoder(cfg, config_path=args.config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
