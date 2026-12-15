import numpy as np

from price_from_dialogue.data import QAFeature
from price_from_dialogue.decoding import clean_span_text, decode_window


def test_clean_span_text_preserves_abbreviation_dot() -> None:
    assert clean_span_text(" 3.5млн.,") == "3.5млн."
    assert clean_span_text(" 2500 руб.,") == "2500 руб."
    assert clean_span_text(" 12,5к?") == "12,5к"
    assert clean_span_text("За 13 тысяч?") == "13 тысяч"
    assert clean_span_text("максимум 5000!") == "5000"


def test_decode_window_enforces_same_message() -> None:
    text = "Покупатель: 100\nПокупатель: 200\n"
    # Token 0: CLS, Token 1: "100" (msg 0), Token 2: "200" (msg 1)
    feat = QAFeature(
        sample_idx=0,
        chat_id="1",
        input_ids=[1, 10, 20],
        attention_mask=[1, 1, 1],
        offset_mapping=[(0, 0), (12, 15), (28, 31)],
        token_msg_ids=[-1, 0, 1],
        valid_span_mask=[True, True, True],
    )
    # Start strongly prefers token 1 (msg 0), end strongly prefers token 2 (msg 1).
    start_logits = np.array([0.0, 5.0, 4.0], dtype=np.float32)
    end_logits = np.array([0.0, 1.0, 5.0], dtype=np.float32)

    cand = decode_window(feat, start_logits, end_logits, text, enforce_same_message=True)
    # Best same-message pair is (2, 2) with score 4+5=9, rather than cross-message (1, 2) with 10.
    assert cand.text == "200"
    assert cand.span_score == 9.0


def test_diverse_topk_caps_overlapping_clones_and_surfaces_second_price() -> None:
    from price_from_dialogue.decoding import decode_window_topk

    text = "Покупатель: 180 заберу без вопросов. Или 190\n"
    # Tokens: 0=CLS, 1="180", 2="заберу", 3="без", 4="вопросов", 5="190"
    offsets = [(0, 0), (12, 15), (16, 22), (23, 26), (27, 35), (41, 44)]
    feat = QAFeature(
        sample_idx=0,
        chat_id="1",
        input_ids=[1, 2, 3, 4, 5, 6],
        attention_mask=[1] * 6,
        offset_mapping=offsets,
        token_msg_ids=[-1, 0, 0, 0, 0, 0],
        valid_span_mask=[True] * 6,
    )
    start_logits = np.array([0.0, 8.0, -2.0, -2.0, -2.0, 3.0], dtype=np.float32)
    end_logits = np.array([0.0, 5.0, 4.0, 3.5, 3.0, 3.0], dtype=np.float32)

    _, cands = decode_window_topk(
        feat,
        start_logits,
        end_logits,
        text,
        top_k=3,
        max_answer_tokens=6,
        max_answer_chars=32,
        forbid_mid_alpha_word=True,
        filter_non_price_like=True,
        max_per_cluster=2,
        overlap_penalty=2.0,
    )
    texts = [c.text for c in cands]
    assert texts[0] == "180"
    assert "190" in texts
