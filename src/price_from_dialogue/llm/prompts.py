from __future__ import annotations

import json
import re
from typing import Any

from price_from_dialogue.data import _collapse_consecutive_media
from price_from_dialogue.decoding import DialogueCandidatePool
from price_from_dialogue.metrics import NONE_LABEL

PRICE_LIKE_RE = re.compile(
    r"\d|тыс|тыщ|сотен|сотн|сотк|лям|млн|милл|мильон|рубл|руб\b|косар|касар|рубас|пятихат|"
    r"штук|полтор|полтин|пол\s*цен|пятьсот|триста|двести|четыреста|шестьсот|семьсот|"
    r"восемьсот|девятьсот|двадцат|тридцат|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяност|сто\b|два\b|двух\b|три\b|трех\b|трёх\b|четыр|пять|шесть|семь|восем|девят|"
    r"десят|одиннадцат|двенадцат|пятнадцат",
    re.IGNORECASE,
)

RERANKER_SYSTEM_PROMPT = (
    "Ты эксперт по анализу диалогов Авито. Определи максимальную цену, за которую ПОКУПАТЕЛЬ "
    "готов купить товар или услугу.\n"
    "Правила:\n"
    "1. Учитывай только цену, которую покупатель сам предложил или назвал как бюджет.\n"
    "2. Если покупатель назвал несколько своих цен — выбери самую высокую (не отменённую). "
    "Для диапазона — верхнюю границу.\n"
    "3. Цена только от продавца (без согласия/своей цены покупателя) — это NONE.\n"
    "4. Сумма скидки, стоимость доставки, доплата при обмене, чужая оценка без своего предложения "
    "и неценовые числа (даты, размеры, пробег) — это NONE.\n"
    "5. Если инициатор диалога фактически сам продаёт свой товар (например, на выкуп) и просто "
    "называет цену продажи — внимательно оцени, является ли это ценой покупки услуги/товара; "
    "при отсутствии приемлемой цены покупки выбирай NONE.\n"
    "6. Верни ТОЛЬКО одну цифру (номер выбранного варианта: 0, 1, 2, ...) без пояснений."
)

E2E_SYSTEM_PROMPT = (
    "Ты эксперт по анализу диалогов Авито. Найди максимальную цену, за которую ПОКУПАТЕЛЬ "
    "готов купить товар или услугу.\n"
    "Правила:\n"
    "1. Учитывай только цену, которую покупатель сам предложил или назвал как бюджет.\n"
    "2. Если покупатель назвал несколько своих цен — верни самую высокую (не отменённую). "
    "Для диапазона — верхнюю границу.\n"
    "3. Цена только от продавца (без согласия/своей цены покупателя), сумма скидки, доставка, "
    "доплата при обмене и неценовые числа — верни NONE.\n"
    "4. Скопируй цену ДОСЛОВНО из сообщения покупателя: сохрани регистр, пробелы внутри суммы, "
    "знаки, валюту и разрядность (например, «13 тысяч», «12,5к», «5000 руб»). "
    "НЕ включай слова «за», «до», «максимум», пробелы по краям и вопросительный знак.\n"
    "5. Если подходящей цены нет — верни ровно NONE. Верни ТОЛЬКО ответ без пояснений."
)

RERANKER_FEW_SHOT: list[tuple[str, str]] = [
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: За 12 тысяч заберу.\n"
        "Продавец: Могу за 14.\n"
        "Покупатель: Ну максимум 13 тысяч.\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 12 тысяч\n"
        "2. 13 тысяч\n"
        "Выбери один номер:",
        "2",
    ),
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: Торг возможен?\n"
        "Продавец: За 14 тысяч отдам.\n"
        "Покупатель: Дорого, подумаю.\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 14 тысяч\n"
        "Выбери один номер:",
        "0",
    ),
    (
        "Категория: Transport\n"
        "Диалог:\n"
        "Покупатель: Готов забрать сегодня за 11-12,5к, если без дефектов.\n"
        "Продавец: Нет, мало.\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 12,5к\n"
        "2. 11\n"
        "Выбери один номер:",
        "1",
    ),
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: Скинете 500 руб на доставку?\n"
        "Продавец: Нет, цена окончательная.\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 500 руб\n"
        "Выбери один номер:",
        "0",
    ),
    (
        "Категория: Services\n"
        "Диалог:\n"
        "Покупатель: Здравствуйте, нужен ремонт балкона, у меня бюджет до 45 000 р.\n"
        "Продавец: Нужно посмотреть фото.\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 45 000 р\n"
        "2. 45 000\n"
        "Выбери один номер:",
        "1",
    ),
    (
        "Категория: Services\n"
        "Диалог:\n"
        "Покупатель: Здравствуйте, выкупаете авто? У меня солярис 2015 года.\n"
        "Продавец: Какая сумма для вас минимально приемлемой будет?\n"
        "Покупатель: 550000\n\n"
        "Варианты:\n"
        "0. NONE\n"
        "1. 550000\n"
        "2. 2015\n"
        "Выбери один номер:",
        "0",
    ),
]

E2E_FEW_SHOT: list[tuple[str, str]] = [
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: За 12 тысяч заберу.\n"
        "Продавец: Могу за 14.\n"
        "Покупатель: Ну максимум 13 тысяч.",
        "13 тысяч",
    ),
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: Торг возможен?\n"
        "Продавец: За 14 тысяч отдам.\n"
        "Покупатель: Дорого, подумаю.",
        "NONE",
    ),
    (
        "Категория: Transport\n"
        "Диалог:\n"
        "Покупатель: Готов забрать сегодня за 11-12,5к, если без дефектов.\n"
        "Продавец: Нет, мало.",
        "12,5к",
    ),
    (
        "Категория: Goods\n"
        "Диалог:\n"
        "Покупатель: Скинете 500 руб на доставку?\n"
        "Продавец: Нет, цена окончательная.",
        "NONE",
    ),
    (
        "Категория: Services\n"
        "Диалог:\n"
        "Покупатель: Здравствуйте, нужен ремонт балкона, у меня бюджет до 45 000 р.\n"
        "Продавец: Нужно посмотреть фото.",
        "45 000 р",
    ),
    (
        "Категория: Services\n"
        "Диалог:\n"
        "Покупатель: Здравствуйте, выкупаете авто? У меня солярис 2015 года.\n"
        "Продавец: Какая сумма для вас минимально приемлемой будет?\n"
        "Покупатель: 550000",
        "NONE",
    ),
]


def is_price_like(text: str) -> bool:
    return bool(PRICE_LIKE_RE.search(text))


def extract_buyer_texts(payload: str) -> list[str]:
    messages: list[dict[str, Any]] = json.loads(payload)
    return [str(m.get("text", "")) for m in messages if not bool(m.get("side", False))]


def buyer_has_price_like(payload: str) -> bool:
    return any(is_price_like(t) for t in extract_buyer_texts(payload))


def should_route_pool(pool: DialogueCandidatePool) -> bool:
    if not pool.candidates:
        return False
    if pool.candidates[0].margin > 0.0:
        return True
    return any(is_price_like(c.text) for c in pool.candidates)


def format_llm_dialogue(
    payload: str,
    collapse_media_spam: bool = True,
    max_chars: int = 4800,
    head_messages: int = 2,
) -> str:
    """Format payload for LLM input with head+tail preservation on ultra-long chats."""
    messages: list[dict[str, Any]] = json.loads(payload)
    if collapse_media_spam:
        messages = _collapse_consecutive_media(messages)

    lines = [
        ("Продавец: " if bool(m.get("side", False)) else "Покупатель: ") + str(m.get("text", ""))
        for m in messages
    ]
    joined = "\n".join(lines)
    if max_chars <= 0 or len(joined) <= max_chars:
        return joined

    marker = "... [пропущены сообщения] ..."
    head = lines[: min(head_messages, len(lines))]
    head_text = "\n".join(head)
    if len(head_text) > max_chars // 3:
        head_text = head_text[: max_chars // 3]

    budget = max(max_chars - len(head_text) - len(marker) - 4, 256)
    tail_lines: list[str] = []
    used = 0
    for line in reversed(lines[len(head) :]):
        add = len(line) + 1
        if used + add > budget and tail_lines:
            break
        tail_lines.append(line)
        used += add
    tail_lines.reverse()
    tail_text = "\n".join(tail_lines)
    if len(tail_text) > budget:
        tail_text = tail_text[-budget:]
    return f"{head_text}\n{marker}\n{tail_text}"


def build_reranker_user_prompt(
    vertical: str,
    dialogue_text: str,
    candidates: list[str],
) -> str:
    options = ["0. NONE"] + [f"{i}. {cand}" for i, cand in enumerate(candidates, start=1)]
    options_block = "\n".join(options)
    return (
        f"Категория: {vertical}\n"
        f"Диалог:\n{dialogue_text}\n\n"
        f"Варианты:\n{options_block}\n"
        f"Выбери один номер:"
    )


def build_reranker_messages(
    vertical: str,
    dialogue_text: str,
    candidates: list[str],
    few_shot: bool = False,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": RERANKER_SYSTEM_PROMPT}]
    if few_shot:
        for user_ex, assistant_ex in RERANKER_FEW_SHOT:
            messages.append({"role": "user", "content": user_ex})
            messages.append({"role": "assistant", "content": assistant_ex})
    messages.append(
        {
            "role": "user",
            "content": build_reranker_user_prompt(vertical, dialogue_text, candidates),
        }
    )
    return messages


def build_e2e_user_prompt(vertical: str, dialogue_text: str) -> str:
    return f"Категория: {vertical}\nДиалог:\n{dialogue_text}"


def build_e2e_messages(
    vertical: str,
    dialogue_text: str,
    few_shot: bool = False,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": E2E_SYSTEM_PROMPT}]
    if few_shot:
        for user_ex, assistant_ex in E2E_FEW_SHOT:
            messages.append({"role": "user", "content": user_ex})
            messages.append({"role": "assistant", "content": assistant_ex})
    messages.append(
        {
            "role": "user",
            "content": build_e2e_user_prompt(vertical, dialogue_text),
        }
    )
    return messages


def _strip_thinking_and_wrappers(raw_text: str) -> str:
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    if "\n" in text:
        first_non_empty = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        text = first_non_empty
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"', "`"}:
        text = text[1:-1].strip()
    return text


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def postprocess_e2e_prediction(
    raw_text: str,
    buyer_texts: list[str],
    seller_texts: list[str] | None = None,
    snap_to_buyer: bool = True,
    fallback_non_buyer_to_none: bool = False,
) -> tuple[str, str]:
    """Clean raw E2E generation and verify verbatim presence in buyer messages.

    Returns (final_prediction, status) where status is one of:
    'none', 'exact', 'snapped', 'seller_only', 'not_in_buyer'.
    """
    cleaned = _strip_thinking_and_wrappers(raw_text)
    if not cleaned or cleaned.upper() == NONE_LABEL:
        return NONE_LABEL, "none"

    if any(cleaned in msg for msg in buyer_texts):
        return cleaned, "exact"

    if snap_to_buyer:
        norm_pred = _normalize_ws(cleaned)
        if norm_pred:
            matches: list[str] = []
            for msg in buyer_texts:
                # Try case-insensitive match preserving original characters first.
                m = re.search(re.escape(cleaned), msg, flags=re.IGNORECASE)
                if m:
                    matches.append(m.group(0))
                    continue
                # Try whitespace-flexible match for spacing slips like '500 тыс' vs '500тыс'.
                pattern = r"\s*".join(re.escape(ch) for ch in norm_pred)
                m_ws = re.search(pattern, msg, flags=re.IGNORECASE)
                if m_ws:
                    matches.append(m_ws.group(0))
            unique_matches = list(dict.fromkeys(matches))
            if len(unique_matches) == 1:
                return unique_matches[0], "snapped"

    if seller_texts is not None and any(cleaned in msg for msg in seller_texts):
        return (NONE_LABEL if fallback_non_buyer_to_none else cleaned), "seller_only"

    return (NONE_LABEL if fallback_non_buyer_to_none else cleaned), "not_in_buyer"
