import json
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig

from price_from_dialogue.cross_encoder import (
    PRICE_CLOSE_TAG,
    PRICE_OPEN_TAG,
    CandidateCollator,
    CandidateCrossEncoder,
    CandidateFeature,
    CrossEncoderModelConfig,
    decode_dialogue_predictions,
    encode_marked_candidate,
    filter_pool_candidates,
    mark_candidate_in_dialogue,
)
from price_from_dialogue.data import format_dialogue
from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate


class _DummyTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self.vocab = {
            "[PAD]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            PRICE_OPEN_TAG: 3,
            PRICE_CLOSE_TAG: 4,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
            ids.append(self.vocab[tok])
        return ids

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab[token]


def test_mark_candidate_exact_substring_and_fallback() -> None:
    payload = json.dumps(
        [
            {"side": True, "text": "За сколько готовы отдать?"},
            {"side": False, "text": "За 6500 заберу?"},
        ],
        ensure_ascii=False,
    )
    dlg = format_dialogue("c1", "Services", payload, include_vertical=False)
    raw_start = dlg.text.index("За 6500")
    raw_end = raw_start + len("За 6500")
    cand = SpanCandidate(
        chat_id="c1",
        text="6500",
        span_score=5.0,
        null_score=1.0,
        margin=4.0,
        char_start=raw_start,
        char_end=raw_end,
        msg_idx=1,
    )
    marked, ok = mark_candidate_in_dialogue(dlg, cand)
    assert ok
    assert f"За {PRICE_OPEN_TAG} 6500 {PRICE_CLOSE_TAG} заберу?" in marked

    # Fallback when offsets are missing
    cand_no_off = SpanCandidate(
        chat_id="c1",
        text="6500",
        span_score=5.0,
        null_score=1.0,
        margin=4.0,
    )
    marked2, ok2 = mark_candidate_in_dialogue(dlg, cand_no_off)
    assert ok2
    assert f"{PRICE_OPEN_TAG} 6500 {PRICE_CLOSE_TAG}" in marked2


def test_encode_marked_candidate_centers_around_price_in_long_dialogue() -> None:
    tok = _DummyTokenizer()
    prefix = " ".join(f"w{i}" for i in range(60))
    suffix = " ".join(f"z{i}" for i in range(60))
    marked = f"{prefix} {PRICE_OPEN_TAG} 6500 {PRICE_CLOSE_TAG} {suffix}"

    ids, ps, pe = encode_marked_candidate(
        vertical="Services",
        cand_text="6500",
        marked_text=marked,
        tokenizer=tok,  # type: ignore[arg-type]
        max_length=40,
        price_open_id=tok.convert_tokens_to_ids(PRICE_OPEN_TAG),
        price_close_id=tok.convert_tokens_to_ids(PRICE_CLOSE_TAG),
    )
    assert len(ids) <= 40
    assert int(ids[ps]) == tok.convert_tokens_to_ids(PRICE_OPEN_TAG)
    assert int(ids[pe]) == tok.convert_tokens_to_ids(PRICE_CLOSE_TAG)
    assert pe == ps + 2


def test_filter_and_decode_dialogue_predictions() -> None:
    pool = DialogueCandidatePool(
        chat_id="c1",
        null_score=2.0,
        cls_logit=None,
        candidates=[
            SpanCandidate("c1", "ответ", -10.0, 2.0, -12.0),
            SpanCandidate("c1", "6500", -8.0, 2.0, -10.0),
            SpanCandidate("c1", "привет", -2.0, 2.0, -4.0),
        ],
    )
    kept = filter_pool_candidates(pool, min_margin=-6.0, require_price_like=True)
    assert [c.text for c in kept] == ["6500", "привет"]

    arr = np.array([1, 2], dtype=np.int32)
    feats = [
        CandidateFeature(0, 0, "c0", "Services", "6500", -2.0, arr, 0, 1),
        CandidateFeature(0, 1, "c0", "Services", "4000", 1.0, arr, 0, 1),
        CandidateFeature(1, 0, "c1", "Goods", "500", -1.0, arr, 0, 1),
    ]
    preds, _, _ = decode_dialogue_predictions(
        num_dialogues=2,
        features=feats,
        ce_logits=np.array([1.5, -0.5, -2.0], dtype=np.float32),
        threshold=0.0,
        blend_alpha=1.0,
    )
    assert preds == ["6500", "NONE"]


def test_cross_encoder_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    tiny_cfg_dir = tmp_path / "tiny_hf"
    tiny_cfg_dir.mkdir()
    BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    ).save_pretrained(tiny_cfg_dir)

    cfg = CrossEncoderModelConfig(
        model_name="tiny-bert",
        head_hidden_dim=16,
        dropout=0.15,
        num_msd_samples=3,
        vocab_size=66,
    )
    model = CandidateCrossEncoder(cfg, pretrained=False, hf_config_path=tiny_cfg_dir)
    assert model.encoder.get_input_embeddings().num_embeddings == 66

    feats = [
        CandidateFeature(
            0, 0, "c0", "Services", "6500", 1.0,
            np.array([1, 5, 2, 6, 3, 7, 4, 2], dtype=np.int32),
            4, 6, label=1.0, sample_weight=2.0,
        ),
        CandidateFeature(
            1, 0, "c1", "Goods", "500", -1.0,
            np.array([1, 5, 2, 3, 8, 4, 2], dtype=np.int32),
            3, 5, label=0.0, sample_weight=1.0,
        ),
    ]
    batch = CandidateCollator(pad_token_id=0, pad_to_multiple_of=8)(feats)
    out = model(**batch)
    assert out["logits"].shape == (2,)
    assert torch.isfinite(out["loss"])

    ckpt_dir = tmp_path / "ce_ckpt"
    model.save_checkpoint(ckpt_dir)
    reloaded = CandidateCrossEncoder.load_checkpoint(ckpt_dir, map_location="cpu")
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        a = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            price_start_idx=batch["price_start_idx"],
            price_end_idx=batch["price_end_idx"],
        )["logits"]
        b = reloaded(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            price_start_idx=batch["price_start_idx"],
            price_end_idx=batch["price_end_idx"],
        )["logits"]
    assert torch.allclose(a, b, atol=1e-5)
