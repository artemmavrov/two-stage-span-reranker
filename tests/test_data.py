import json

import pandas as pd

from price_from_dialogue.data import (
    deduplicate_train,
    find_target_char_spans,
    format_dialogue,
)


def test_deduplicate_train_handles_identical_and_conflicting() -> None:
    df = pd.DataFrame(
        {
            "chat_id": ["1", "1", "2", "2", "3"],
            "vertical": ["Goods", "Goods", "Services", "Services", "Realty"],
            "payload": ["[]"] * 5,
            "target": ["NONE", "NONE", "NONE", "200", "500"],
        }
    )
    clean, stats = deduplicate_train(df)
    assert list(clean["chat_id"]) == ["1", "3"]
    assert stats == {"identical_dropped": 1, "conflicting_dropped": 2}


def test_format_dialogue_buyer_mask_and_media_collapse() -> None:
    payload = json.dumps(
        [
            {"side": False, "text": "<IMAGE>"},
            {"side": False, "text": "<IMAGE>"},
            {"side": True, "text": "Цена 500"},
            {"side": False, "text": "За 500 не возьму, максимум 50"},
        ],
        ensure_ascii=False,
    )
    dlg = format_dialogue("10", "Goods", payload, target="50", collapse_media_spam=True)
    assert dlg.text.count("<IMAGE>") == 1

    spans = find_target_char_spans(dlg)
    assert len(spans) == 1
    s, e = spans[0]
    assert dlg.text[s:e] == "50"
    # Must match the standalone "50", not the prefix of "500" nor the seller message.
    assert dlg.text[s - 9 : e] == "максимум 50"
    assert all(dlg.char_msg_ids[i] >= 0 for i in range(s, e))


def test_find_target_char_spans_ignores_seller_only() -> None:
    payload = json.dumps(
        [
            {"side": False, "text": "Торг возможен?"},
            {"side": True, "text": "За 14 тысяч отдам"},
        ],
        ensure_ascii=False,
    )
    dlg = format_dialogue("11", "Goods", payload, target="14 тысяч")
    assert find_target_char_spans(dlg) == []
