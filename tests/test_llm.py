from __future__ import annotations

import json

import torch.nn as nn

from price_from_dialogue.decoding import DialogueCandidatePool, SpanCandidate
from price_from_dialogue.llm.modeling import discover_text_lora_target_regex
from price_from_dialogue.llm.prompts import (
    build_e2e_messages,
    build_reranker_messages,
    buyer_has_price_like,
    format_llm_dialogue,
    is_price_like,
    postprocess_e2e_prediction,
    should_route_pool,
)
from price_from_dialogue.llm.reranker import RerankerCollator, masked_choice_cross_entropy


def _make_payload(msgs: list[tuple[bool, str]]) -> str:
    return json.dumps([{"side": side, "text": text} for side, text in msgs], ensure_ascii=False)


def test_is_price_like_covers_digits_and_russian_words() -> None:
    assert is_price_like("12,5к")
    assert is_price_like("миллион")
    assert is_price_like("Сотку")
    assert is_price_like("шесть сотен")
    assert is_price_like("два")
    assert not is_price_like("Здравствуйте, актуально?")


def test_format_llm_dialogue_preserves_head_and_tail_when_long() -> None:
    msgs = (
        [(False, "Выкупаете авто?")]
        + [(True, "текст " * 60) for _ in range(25)]
        + [(False, "За 500000 отдам")]
    )
    formatted = format_llm_dialogue(_make_payload(msgs), max_chars=400, head_messages=1)
    assert "Выкупаете авто?" in formatted
    assert "За 500000 отдам" in formatted
    assert "пропущены сообщения" in formatted


def test_should_route_pool() -> None:
    empty_pool = DialogueCandidatePool(chat_id="1", null_score=0.0, cls_logit=None, candidates=[])
    assert not should_route_pool(empty_pool)

    text_only_pool = DialogueCandidatePool(
        chat_id="2",
        null_score=0.0,
        cls_logit=None,
        candidates=[
            SpanCandidate("2", "актуально", -5.0, 0.0, -5.0, None, 0, 9, 0),
        ],
    )
    assert not should_route_pool(text_only_pool)

    word_price_pool = DialogueCandidatePool(
        chat_id="3",
        null_score=0.0,
        cls_logit=None,
        candidates=[
            SpanCandidate("3", "лям", -3.0, 0.0, -3.0, None, 0, 3, 0),
        ],
    )
    assert should_route_pool(word_price_pool)


def test_postprocess_e2e_prediction_exact_snapped_and_seller() -> None:
    buyer = ["За 500тыс заберу сегодня"]
    seller = ["Нет, минимум 600 тыс"]

    assert postprocess_e2e_prediction("NONE", buyer, seller) == ("NONE", "none")
    assert postprocess_e2e_prediction("500тыс", buyer, seller) == ("500тыс", "exact")
    assert postprocess_e2e_prediction("500 тыс", buyer, seller) == ("500тыс", "snapped")
    assert postprocess_e2e_prediction("600 тыс", buyer, seller) == ("600 тыс", "seller_only")
    assert postprocess_e2e_prediction(
        "600 тыс", buyer, seller, fallback_non_buyer_to_none=True
    ) == ("NONE", "seller_only")
    assert postprocess_e2e_prediction("<think>abc</think>\n500тыс", buyer, seller) == (
        "500тыс",
        "exact",
    )


def test_messages_and_reranker_collator() -> None:
    msgs_r = build_reranker_messages("Services", "Покупатель: 5000", ["5000"], few_shot=True)
    assert msgs_r[0]["role"] == "system"
    assert msgs_r[-1]["role"] == "user"
    assert "0. NONE" in msgs_r[-1]["content"]
    assert "1. 5000" in msgs_r[-1]["content"]

    msgs_e = build_e2e_messages("Goods", "Покупатель: 12,5к", few_shot=False)
    assert len(msgs_e) == 2

    collator = RerankerCollator(pad_token_id=0, pad_to_multiple_of=8, use_buckets=False)
    batch = collator(
        [
            {
                "chat_id": "a",
                "input_ids": [1, 2, 3],
                "candidates": ["50"],
                "num_choices": 2,
                "label_idx": 1,
                "weight": 2.0,
            },
            {
                "chat_id": "b",
                "input_ids": [4, 5, 6, 7, 8],
                "candidates": ["10", "20"],
                "num_choices": 3,
                "label_idx": 0,
                "weight": 1.0,
            },
        ]
    )
    assert batch["input_ids"].shape == (2, 8)
    assert batch["last_positions"].tolist() == [2, 4]


def test_discover_text_lora_target_regex_skips_vision_and_lm_head() -> None:
    class FakeHybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.visual = nn.Module()
            self.model.visual.q_proj = nn.Linear(4, 4)
            self.model.language_model = nn.Module()
            layer0 = nn.Module()
            layer0.linear_attn = nn.Module()
            layer0.linear_attn.in_proj_qkv = nn.Linear(4, 4)
            layer0.linear_attn.out_proj = nn.Linear(4, 4)
            layer0.mlp = nn.Module()
            layer0.mlp.gate_proj = nn.Linear(4, 4)
            layer1 = nn.Module()
            layer1.self_attn = nn.Module()
            layer1.self_attn.q_proj = nn.Linear(4, 4)
            self.model.language_model.layers = nn.ModuleList([layer0, layer1])
            self.lm_head = nn.Linear(4, 10)

    fake = FakeHybrid()
    regex, matched = discover_text_lora_target_regex(fake)
    assert len(matched) == 4
    assert all("visual" not in m and "lm_head" not in m for m in matched)
    assert "model.language_model.layers.0.linear_attn.in_proj_qkv" in matched
    assert "model.language_model.layers.1.self_attn.q_proj" in matched
    assert isinstance(regex, str) and "language_model" in regex


def test_buyer_has_price_like() -> None:
    p1 = _make_payload([(True, "Отдам за 5000"), (False, "Дорого")])
    assert not buyer_has_price_like(p1)
    p2 = _make_payload([(True, "Сколько дадите?"), (False, "За полторы тысячи")])
    assert buyer_has_price_like(p2)


def test_masked_choice_cross_entropy_ignores_masked_slots() -> None:
    import torch

    logits = torch.tensor([[2.0, 0.5, -1e9, -1e9], [0.1, 1.5, 0.2, -1e9]])
    labels = torch.tensor([0, 1])
    num_choices = torch.tensor([2, 3])
    loss = masked_choice_cross_entropy(logits, labels, num_choices, label_smoothing=0.02)
    assert torch.isfinite(loss).all()
    assert (loss < 2.0).all()

