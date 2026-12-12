from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from price_from_dialogue.data import _collapse_consecutive_media
from price_from_dialogue.metrics import NONE_LABEL

_NUM_TOKEN_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:[\s\u00a0]\d{3})+|\d+(?:[.,]\d+)?)"
    r"\s*(кк|млн\.?|миллион\w*|лям\w*|т\.?\s*р\.?|тыс\.?|тысяч\w*|косар\w*|к|т(?![а-яё])|р\.?|руб\w*)?",
    flags=re.IGNORECASE,
)

_THOUSAND_SUFFIX_RE = re.compile(
    r"(?:^|[\d\s])(?:тыс\.?|тысяч\w*|т\.?\s*р\.?|косар\w*|к(?![а-яёк])|т(?![а-яё]))(?:\b|\.|,|$)",
    flags=re.IGNORECASE,
)
_MILLION_SUFFIX_RE = re.compile(
    r"(?:^|[\d\s])(?:кк|млн\.?|миллион\w*|лям\w*)(?:\b|\.|,|$)",
    flags=re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(?:руб\w*|₽|р\.?(?:\b|$)|т\.?\s*р\.?|\$|€|usd|eur|доллар\w*)",
    flags=re.IGNORECASE,
)

_OFFER_CUE_RE = re.compile(
    r"\b(?:заберу|возьму|дам|готов[аы]?|предлож\w*|максимум|макс\.?|край|потолок|"
    r"бюджет\w*|уложит\w*|рассчитыва\w*|оплачу|закажу|отдадите|отдашь|соглас\w*|"
    r"устроит|на руках|купил\s+бы|куплю|могу\s+за|за\s+\d)\b",
    flags=re.IGNORECASE,
)
_CORRECTION_AFTER_RE = re.compile(
    r"\b(?:ошибся|ошиблась|перепутал\w*|хотел[а]?\s+написать|хотел[а]?\s+\d|"
    r"имел[а]?\s+в\s+виду|точнее|сорян|опечатал\w*|ой\b|поправк\w*|не\s+\d+\s*,?\s*а\s+\d)\b",
    flags=re.IGNORECASE,
)
_BUYBACK_CUE_RE = re.compile(
    r"\b(?:выкуп\w*|скупк\w*|сдать|продам|продаю|хочу\s+продать|оцените|"
    r"за\s+сколько\s+(?:возьм|куп|забер)|сколько\s+дадите|отдам\s+за|"
    r"моя\s+цена|желаем\w*\s+цен\w*)\b",
    flags=re.IGNORECASE,
)
_COMPETITOR_CUE_RE = re.compile(
    r"\b(?:в\s+другом\s+месте|другая\s+(?:фирм|компани)|другие\s+предлож|"
    r"конкурент\w*|предложили|предлагали|оценили|наш[её]л\s+за|нашла\s+за|"
    r"нашли\s+за|звонил\w*\s+в|мастер\s+сказал|в\s+салоне|у\s+официал\w*|"
    r"у\s+других|другой\s+мастер|тоже\s+самое\s+за)\b",
    flags=re.IGNORECASE,
)
_DISCOUNT_CUE_RE = re.compile(
    r"\b(?:скидк\w*|скине\w*|скинуть|уступ\w*|дешевле\s+на|торг\s+на|минус\s+\d)\b",
    flags=re.IGNORECASE,
)
_DELIVERY_CUE_RE = re.compile(
    r"\b(?:доставк\w*|курьер\w*|почт\w*|сдэк|пересыл\w*|отправк\w*|авито\s+доставк\w*)\b",
    flags=re.IGNORECASE,
)
_REPAIR_CUE_RE = re.compile(
    r"\b(?:ремонт\w*|влож\w*|замен\w*|покрас\w*|чистк\w*|диагностик\w*|запчаст\w*|"
    r"перетяжк\w*|переборк\w*|сварк\w*|дефект\w*|работ\w*\s+на)\b",
    flags=re.IGNORECASE,
)
_TRADE_CUE_RE = re.compile(
    r"\b(?:доплат\w*|обмен\w*|трейд|поменя\w*|с\s+моей\s+доплат|с\s+вашей\s+доплат)\b",
    flags=re.IGNORECASE,
)
_UNIT_SPEC_CUE_RE = re.compile(
    r"(?:\b(?:в\s+час|за\s+час|за\s+м2|за\s+кв|кв\.?\s*м|за\s+слайд|за\s+шт\w*|"
    r"за\s+метр|за\s+кг|в\s+день|в\s+месяц|в\s+сутки|минут\w*|часов|дней|"
    r"лет|год[ау]?|пробег\w*|км|размер\w*|объ[её]м|л\.?\s*с\.?|гб|тб|см|мм|тонн\w*|квт)\b|/час|/шт|/м2)",
    flags=re.IGNORECASE,
)
_NEGATION_CUE_RE = re.compile(
    r"\b(?:не\s+готов\w*|дорого|нет\s+столько|не\s+потяну|не\s+дам|"
    r"не\s+больше|не\s+дороже|не\s+выше|не\s+устроит|откажусь)\b",
    flags=re.IGNORECASE,
)

_WORD_NUMBERS: dict[str, float] = {
    "пол": 0.5,
    "полтора": 1.5,
    "полторы": 1.5,
    "один": 1.0,
    "одна": 1.0,
    "одну": 1.0,
    "два": 2.0,
    "две": 2.0,
    "три": 3.0,
    "четыре": 4.0,
    "пять": 5.0,
    "шесть": 6.0,
    "семь": 7.0,
    "восемь": 8.0,
    "девять": 9.0,
    "десять": 10.0,
    "одиннадцать": 11.0,
    "двенадцать": 12.0,
    "тринадцать": 13.0,
    "четырнадцать": 14.0,
    "пятнадцать": 15.0,
    "шестнадцать": 16.0,
    "семнадцать": 17.0,
    "восемнадцать": 18.0,
    "девятнадцать": 19.0,
    "двадцать": 20.0,
    "тридцать": 30.0,
    "сорок": 40.0,
    "пятьдесят": 50.0,
    "шестьдесят": 60.0,
    "семьдесят": 70.0,
    "восемьдесят": 80.0,
    "девяносто": 90.0,
    "сто": 100.0,
    "сотка": 100.0,
    "сотки": 100.0,
    "двести": 200.0,
    "триста": 300.0,
    "четыреста": 400.0,
    "пятьсот": 500.0,
    "шестьсот": 600.0,
    "семьсот": 700.0,
    "восемьсот": 800.0,
    "девятьсот": 900.0,
}


def _suffix_multiplier(suffix: str | None) -> float:
    if not suffix:
        return 1.0
    low = suffix.lower().strip()
    if low.startswith(("кк", "млн", "миллион", "лям")):
        return 1_000_000.0
    if low.startswith(("тыс", "т.р", "т р", "тр", "косар")) or low in {"к", "т", "т."}:
        return 1_000.0
    return 1.0


def parse_russian_price(text: str) -> float | None:
    """Parse a Russian price phrase into a normalized float for feature comparison."""
    s = text.strip()
    if not s or s == NONE_LABEL:
        return None

    m = _NUM_TOKEN_RE.search(s)
    if m:
        raw_num = m.group(1).replace(" ", "").replace("\u00a0", "")
        if raw_num.count(".") > 1:
            raw_num = raw_num.replace(".", "")
        elif raw_num.count(",") > 1:
            raw_num = raw_num.replace(",", "")
        elif "." in raw_num and len(raw_num.split(".")[-1]) == 3 and not m.group(2):
            # Treat e.g. "1.450" or "25.000" as thousands separator when 3 digits follow.
            raw_num = raw_num.replace(".", "")
        elif "," in raw_num and len(raw_num.split(",")[-1]) == 3 and not m.group(2):
            raw_num = raw_num.replace(",", "")
        else:
            raw_num = raw_num.replace(",", ".")
        try:
            base = float(raw_num)
        except ValueError:
            base = None
        if base is not None:
            mult = _suffix_multiplier(m.group(2))
            if mult == 1.0:
                if _MILLION_SUFFIX_RE.search(s):
                    mult = 1_000_000.0
                elif _THOUSAND_SUFFIX_RE.search(s):
                    mult = 1_000.0
            return base * mult

    # Fallback for verbal Russian numbers (e.g., "шесть сотен", "полторы тысячи").
    words = re.findall(r"[а-яё]+", s.lower())
    if not words:
        return None
    total = 0.0
    found = False
    mult = 1.0
    for w in words:
        if w in _WORD_NUMBERS:
            total += _WORD_NUMBERS[w]
            found = True
        elif w.startswith(("сотн", "сотен")):
            mult = max(mult, 100.0)
        elif w.startswith(("тыс", "косар", "рубл")):
            if w.startswith(("тыс", "косар")):
                mult = max(mult, 1_000.0)
        elif w.startswith(("миллион", "млн", "лям")):
            mult = max(mult, 1_000_000.0)
    if found:
        return total * mult
    return None


@dataclass
class DialogueContext:
    chat_id: str
    vertical: str
    messages: list[dict[str, Any]]
    buyer_msg_indices: list[int]
    seller_msg_indices: list[int]
    buyer_numbers: list[tuple[int, float]]
    seller_numbers: list[tuple[int, float]]
    dialogue_has_buyback: int
    dialogue_has_competitor: int
    dialogue_has_trade: int
    dialogue_has_repair: int
    dialogue_has_delivery: int


def build_dialogue_context(
    chat_id: str,
    vertical: str,
    payload: str,
    collapse_media_spam: bool = True,
) -> DialogueContext:
    messages: list[dict[str, Any]] = json.loads(payload)
    if collapse_media_spam:
        messages = _collapse_consecutive_media(messages)

    buyer_indices: list[int] = []
    seller_indices: list[int] = []
    buyer_nums: list[tuple[int, float]] = []
    seller_nums: list[tuple[int, float]] = []
    all_texts: list[str] = []

    for idx, msg in enumerate(messages):
        text = str(msg.get("text", ""))
        all_texts.append(text)
        is_seller = bool(msg.get("side", False))
        target_nums = seller_nums if is_seller else buyer_nums
        if is_seller:
            seller_indices.append(idx)
        else:
            buyer_indices.append(idx)

        for match in _NUM_TOKEN_RE.finditer(text):
            val = parse_russian_price(match.group(0))
            if val is not None and val > 0:
                target_nums.append((idx, val))

    joined = "\n".join(all_texts)
    return DialogueContext(
        chat_id=str(chat_id),
        vertical=str(vertical),
        messages=messages,
        buyer_msg_indices=buyer_indices,
        seller_msg_indices=seller_indices,
        buyer_numbers=buyer_nums,
        seller_numbers=seller_nums,
        dialogue_has_buyback=int(bool(_BUYBACK_CUE_RE.search(joined))),
        dialogue_has_competitor=int(bool(_COMPETITOR_CUE_RE.search(joined))),
        dialogue_has_trade=int(bool(_TRADE_CUE_RE.search(joined))),
        dialogue_has_repair=int(bool(_REPAIR_CUE_RE.search(joined))),
        dialogue_has_delivery=int(bool(_DELIVERY_CUE_RE.search(joined))),
    )


def _find_occurrences_in_buyer(
    ctx: DialogueContext, text: str
) -> list[tuple[int, int, int]]:
    """Return list of (msg_idx, start_in_msg, end_in_msg) inside buyer messages."""
    matches: list[tuple[int, int, int]] = []
    if not text or text == NONE_LABEL:
        return matches
    for msg_idx in ctx.buyer_msg_indices:
        body = str(ctx.messages[msg_idx].get("text", ""))
        start = 0
        while True:
            pos = body.find(text, start)
            if pos == -1:
                break
            matches.append((msg_idx, pos, pos + len(text)))
            start = pos + 1
    return matches


def extract_candidate_text_features(
    ctx: DialogueContext,
    cand_text: str,
    preferred_msg_idx: int | None = None,
    other_cand_texts: list[str] | None = None,
) -> dict[str, float]:
    """Compute dialogue-level and span-level linguistic/numeric features for one candidate."""
    n_msgs = max(len(ctx.messages), 1)
    n_buyer = len(ctx.buyer_msg_indices)
    n_seller = len(ctx.seller_msg_indices)
    buyer_vals = [v for _, v in ctx.buyer_numbers]
    seller_vals = [v for _, v in ctx.seller_numbers]
    distinct_buyer_vals = set(buyer_vals)

    feats: dict[str, float] = {
        "n_msgs": float(len(ctx.messages)),
        "n_buyer_msgs": float(n_buyer),
        "n_seller_msgs": float(n_seller),
        "buyer_msg_share": float(n_buyer / n_msgs),
        "n_buyer_num_mentions": float(len(buyer_vals)),
        "n_distinct_buyer_nums": float(len(distinct_buyer_vals)),
        "has_multiple_buyer_nums": float(len(distinct_buyer_vals) >= 2),
        "n_seller_num_mentions": float(len(seller_vals)),
        "dialogue_has_buyback": float(ctx.dialogue_has_buyback),
        "dialogue_has_competitor": float(ctx.dialogue_has_competitor),
        "dialogue_has_trade": float(ctx.dialogue_has_trade),
        "dialogue_has_repair": float(ctx.dialogue_has_repair),
        "dialogue_has_delivery": float(ctx.dialogue_has_delivery),
    }

    is_none = cand_text == NONE_LABEL
    feats["is_none"] = float(is_none)
    if is_none:
        feats.update(
            {
                "parsed_value": -1.0,
                "log_value": -1.0,
                "has_parsed_value": 0.0,
                "is_max_buyer_num": 0.0,
                "is_min_buyer_num": 0.0,
                "ratio_to_max_buyer_num": 0.0,
                "ratio_to_last_buyer_num": 0.0,
                "ratio_to_max_seller_num": 0.0,
                "has_higher_num_later": 0.0,
                "has_lower_num_later": 0.0,
                "has_higher_num_earlier": 0.0,
                "has_lower_num_earlier": 0.0,
                "msg_idx_norm": -1.0,
                "buyer_msg_idx_norm": -1.0,
                "is_first_buyer_msg": 0.0,
                "is_last_buyer_msg": 0.0,
                "msgs_after_cand": -1.0,
                "buyer_msgs_after_cand": -1.0,
                "n_occurrences_buyer": 0.0,
                "appears_in_seller": 0.0,
                "char_pos_in_msg_norm": -1.0,
                "ctx_offer_cue": 0.0,
                "ctx_correction_after": 0.0,
                "ctx_buyback_cue": 0.0,
                "ctx_competitor_cue": 0.0,
                "ctx_discount_cue": 0.0,
                "ctx_delivery_cue": 0.0,
                "ctx_repair_cue": 0.0,
                "ctx_trade_cue": 0.0,
                "ctx_unit_spec_cue": 0.0,
                "ctx_negation_cue": 0.0,
                "ctx_question_mark": 0.0,
                "char_len": 0.0,
                "word_count": 0.0,
                "has_digit": 0.0,
                "all_digits": 0.0,
                "digit_ratio": 0.0,
                "has_currency": 0.0,
                "has_thousand_suffix": 0.0,
                "has_million_suffix": 0.0,
                "ends_with_dot": 0.0,
                "has_comma": 0.0,
                "has_space": 0.0,
                "is_substring_of_other": 0.0,
                "is_superstring_of_other": 0.0,
                "same_value_other_cands": 0.0,
                "is_shorter_same_value": 0.0,
            }
        )
        return feats

    val = parse_russian_price(cand_text)
    has_val = val is not None and val > 0
    feats["parsed_value"] = float(val) if has_val and val is not None else -1.0
    feats["log_value"] = math.log1p(val) if has_val and val is not None else -1.0
    feats["has_parsed_value"] = float(has_val)

    occurrences = _find_occurrences_in_buyer(ctx, cand_text)
    chosen_occ: tuple[int, int, int] | None = None
    if occurrences:
        if preferred_msg_idx is not None:
            for occ in occurrences:
                if occ[0] == preferred_msg_idx:
                    chosen_occ = occ
                    break
        if chosen_occ is None:
            chosen_occ = occurrences[-1]

    msg_idx = chosen_occ[0] if chosen_occ is not None else (preferred_msg_idx or -1)
    if has_val and val is not None and buyer_vals:
        max_b = max(buyer_vals)
        min_b = min(buyer_vals)
        last_b = buyer_vals[-1]
        feats["is_max_buyer_num"] = float(abs(val - max_b) <= 1e-6 * max(max_b, 1.0))
        feats["is_min_buyer_num"] = float(abs(val - min_b) <= 1e-6 * max(min_b, 1.0))
        feats["ratio_to_max_buyer_num"] = float(val / max(max_b, 1e-6))
        feats["ratio_to_last_buyer_num"] = float(val / max(last_b, 1e-6))
        later_vals = [v for m_i, v in ctx.buyer_numbers if msg_idx >= 0 and m_i > msg_idx]
        earlier_vals = [v for m_i, v in ctx.buyer_numbers if msg_idx >= 0 and m_i < msg_idx]
        feats["has_higher_num_later"] = float(any(v > val * 1.001 for v in later_vals))
        feats["has_lower_num_later"] = float(any(v < val * 0.999 for v in later_vals))
        feats["has_higher_num_earlier"] = float(any(v > val * 1.001 for v in earlier_vals))
        feats["has_lower_num_earlier"] = float(any(v < val * 0.999 for v in earlier_vals))
    else:
        feats["is_max_buyer_num"] = 0.0
        feats["is_min_buyer_num"] = 0.0
        feats["ratio_to_max_buyer_num"] = 0.0
        feats["ratio_to_last_buyer_num"] = 0.0
        feats["has_higher_num_later"] = 0.0
        feats["has_lower_num_later"] = 0.0
        feats["has_higher_num_earlier"] = 0.0
        feats["has_lower_num_earlier"] = 0.0

    if has_val and val is not None and seller_vals:
        max_s = max(seller_vals)
        feats["ratio_to_max_seller_num"] = float(min(val / max(max_s, 1e-6), 10.0))
    else:
        feats["ratio_to_max_seller_num"] = 0.0

    if msg_idx >= 0 and ctx.buyer_msg_indices:
        buyer_pos = (
            ctx.buyer_msg_indices.index(msg_idx)
            if msg_idx in ctx.buyer_msg_indices
            else len(ctx.buyer_msg_indices) - 1
        )
        feats["msg_idx_norm"] = float(msg_idx / max(n_msgs - 1, 1))
        feats["buyer_msg_idx_norm"] = float(buyer_pos / max(n_buyer - 1, 1))
        feats["is_first_buyer_msg"] = float(buyer_pos == 0)
        feats["is_last_buyer_msg"] = float(buyer_pos == n_buyer - 1)
        feats["msgs_after_cand"] = float((len(ctx.messages) - 1) - msg_idx)
        feats["buyer_msgs_after_cand"] = float((n_buyer - 1) - buyer_pos)
    else:
        feats["msg_idx_norm"] = -1.0
        feats["buyer_msg_idx_norm"] = -1.0
        feats["is_first_buyer_msg"] = 0.0
        feats["is_last_buyer_msg"] = 0.0
        feats["msgs_after_cand"] = -1.0
        feats["buyer_msgs_after_cand"] = -1.0

    feats["n_occurrences_buyer"] = float(len(occurrences))
    appears_seller = any(
        cand_text in str(ctx.messages[idx].get("text", "")) for idx in ctx.seller_msg_indices
    )
    feats["appears_in_seller"] = float(appears_seller)

    if chosen_occ is not None:
        m_idx, c_start, c_end = chosen_occ
        body = str(ctx.messages[m_idx].get("text", ""))
        feats["char_pos_in_msg_norm"] = float(c_start / max(len(body), 1))
        local_win = body[max(0, c_start - 55) : min(len(body), c_end + 55)]
        after_same = body[c_end:]
        next_buyer_texts = [
            str(ctx.messages[bi].get("text", ""))
            for bi in ctx.buyer_msg_indices
            if bi > m_idx
        ][:2]
        after_all = after_same + "\n" + "\n".join(next_buyer_texts)

        feats["ctx_offer_cue"] = float(bool(_OFFER_CUE_RE.search(local_win)))
        feats["ctx_correction_after"] = float(bool(_CORRECTION_AFTER_RE.search(after_all)))
        feats["ctx_buyback_cue"] = float(bool(_BUYBACK_CUE_RE.search(body)))
        feats["ctx_competitor_cue"] = float(bool(_COMPETITOR_CUE_RE.search(body)))
        feats["ctx_discount_cue"] = float(bool(_DISCOUNT_CUE_RE.search(local_win)))
        feats["ctx_delivery_cue"] = float(bool(_DELIVERY_CUE_RE.search(local_win)))
        feats["ctx_repair_cue"] = float(bool(_REPAIR_CUE_RE.search(local_win)))
        feats["ctx_trade_cue"] = float(bool(_TRADE_CUE_RE.search(local_win)))
        feats["ctx_unit_spec_cue"] = float(bool(_UNIT_SPEC_CUE_RE.search(local_win)))
        feats["ctx_negation_cue"] = float(bool(_NEGATION_CUE_RE.search(local_win)))
        feats["ctx_question_mark"] = float("?" in body)
    else:
        feats["char_pos_in_msg_norm"] = -1.0
        for key in (
            "ctx_offer_cue",
            "ctx_correction_after",
            "ctx_buyback_cue",
            "ctx_competitor_cue",
            "ctx_discount_cue",
            "ctx_delivery_cue",
            "ctx_repair_cue",
            "ctx_trade_cue",
            "ctx_unit_spec_cue",
            "ctx_negation_cue",
            "ctx_question_mark",
        ):
            feats[key] = 0.0

    n_digits = sum(ch.isdigit() for ch in cand_text)
    feats["char_len"] = float(len(cand_text))
    feats["word_count"] = float(len(cand_text.split()))
    feats["has_digit"] = float(n_digits > 0)
    feats["all_digits"] = float(cand_text.isdigit())
    feats["digit_ratio"] = float(n_digits / max(len(cand_text), 1))
    feats["has_currency"] = float(bool(_CURRENCY_RE.search(cand_text)))
    feats["has_thousand_suffix"] = float(bool(_THOUSAND_SUFFIX_RE.search(cand_text)))
    feats["has_million_suffix"] = float(bool(_MILLION_SUFFIX_RE.search(cand_text)))
    feats["ends_with_dot"] = float(cand_text.endswith("."))
    feats["has_comma"] = float("," in cand_text)
    feats["has_space"] = float(" " in cand_text)

    others = [o for o in (other_cand_texts or []) if o != cand_text and o != NONE_LABEL]
    feats["is_substring_of_other"] = float(any(cand_text in o for o in others))
    feats["is_superstring_of_other"] = float(any(o in cand_text for o in others))

    same_val_others: list[str] = []
    if has_val and val is not None:
        for o in others:
            ov = parse_russian_price(o)
            if ov is not None and abs(ov - val) <= 1e-6 * max(val, 1.0):
                same_val_others.append(o)
    feats["same_value_other_cands"] = float(len(same_val_others))
    feats["is_shorter_same_value"] = float(
        bool(same_val_others) and all(len(cand_text) <= len(o) for o in same_val_others)
    )

    return feats
