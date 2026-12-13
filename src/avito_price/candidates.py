"""Извлечение кандидатов-сумм из реплик покупателя.

Кандидат — точная подстрока реплики покупателя (side == 0) с позицией (msg_i, start, end).
Правила v2: числа с масштабом (тыс, к, млн …) и валютой, суммы словами, варианты границы
(без валюты, без хвостовой точки). Правила v3 (extend) добавляют редкие формы: «2м 400»,
«1 500 000» с группами, «25 тыс/мес», «тыс 15», «20000 + ку».

На train экстрактор находит точную строку эталона у ~98 % чатов с ценой. Ответ модели второго
уровня всегда выбирается из этого списка, поэтому ответ гарантированно является подстрокой
реплики покупателя.
"""
import re

import numpy as np
import pandas as pd

__all__ = ["extract_candidates", "extend", "build_candidates", "price_value", "core_digits", "MONEY", "AMOUNT"]

SPACE = r"[ \u00a0\u202f]"
AMOUNT = r"(?:\d{1,3}(?:\.\d{3}){2,}|\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?"
SCALE = (r"(?:т\.?[ \u00a0]?р\.?|тр|т\.|т|тыс(?:яч(?:а|и|у)?)?\.?|тыщ(?:и|у)?|тыч|млн\.?|мл\.?|"
         r"мил(?:л)?(?:ион(?:а|ов)?)?|м\.?(?=[ \u00a0]?р)|лям(?:а|ов)?|лимон(?:а|ов)?|кк|[кk])")
CURRENCY = r"(?:рублей|рубля|рубль|руб\.?|[рp]\.?|₽|rub|\$|€|у\.?е\.?|нал)"
MONEY = re.compile(rf"(?<!\d){AMOUNT}(?:{SPACE}*{SCALE}(?![а-яёa-z]))?(?:{SPACE}*{CURRENCY}(?![а-яёa-z]))?(?!\d)", re.I)
NUM_WORD = (r"(?:полтора|полторы|пол|один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|пятнадцать|"
            r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|"
            r"четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяч[уаи]?|тыщ[уи]?|миллион(?:а|ов)?|"
            r"лям(?:а|ов)?|лимон(?:а|ов)?|сотк[уаи]|сотен|сотни)")
WORDS = re.compile(rf"(?<![а-яё]){NUM_WORD}(?:[ \u00a0-]+{NUM_WORD})*(?:[ \u00a0]+(?:рублей|рубля|руб|р))?(?![а-яё])", re.I)
BIG_WORD = re.compile(r"тысяч|тыщ|миллион|лям|лимон|сотк|сотен|сотни|полтор", re.I)
TR_DOT = re.compile(r"\.\s*[рp]\.$", re.I)
SERVICE = re.compile(r"<[^<>\n]{1,120}>|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}")

NUMBER_WORDS = {
    "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
    "восемь": 8, "девять": 9, "десять": 10, "пятнадцать": 15, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100,
    "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900, "пол": .5, "полтора": 1.5, "полторы": 1.5,
}
offer_before = re.compile(r"\b(?:за|предлагаю|могу предложить|готов дать|максимум|бюджет(?: до)?|готов купить за|"
                          r"от \d+(?:[.,]\d+)?\s*до)\s*[:—-]?\s*$", re.I)
offer_after = re.compile(r"^\s*[,—-]?\s*(?:заберу|возьму|куплю|забрал бы|готов забрать|отдадите|продадите|устроит)\b", re.I)
extra_before = re.compile(r"\b(?:доставк[ауи]|доплат[ауые]|скидк[ауи])(?:\s+(?:за|в|на))?\s*[:—-]?\s*$", re.I)
extra_after = re.compile(r"^\s*(?:за доставку|доплат[аыу]|скидк[аиу])\b", re.I)
rejection = re.compile(r"^\s*(?:я\s+)?не\s+(?:возьму|куплю|заберу|готов)\b", re.I)

def words_value(raw):
    total, current = 0., 0.
    for w in re.findall(r"[а-яё]+", raw.lower()):
        if w in NUMBER_WORDS:
            current += NUMBER_WORDS[w]
        elif w.startswith(("тысяч", "тыщ")):
            total, current = total + (current or 1) * 1e3, 0.
        elif w.startswith(("миллион", "лям", "лимон")):
            total, current = total + (current or 1) * 1e6, 0.
        elif w.startswith(("сотен", "сотни")):
            total, current = total + (current or 1) * 100, 0.
        elif w.startswith("сотк"):
            return np.nan
    return total + current or np.nan

def price_value(raw):
    m = re.match(AMOUNT, raw)
    if not m:
        return words_value(raw)
    number = m.group()
    value = float(number.replace(".", "")) if re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}", number) \
        else float(re.sub(r"\s+", "", number).replace(",", "."))
    suffix = raw[len(number):].strip().lower()
    return value * 1e6 if suffix.startswith(("м", "лям", "лимон", "кк")) else value * 1e3 if suffix.startswith(("т", "к", "k")) else value

def core_digits(raw):
    m = re.match(AMOUNT, str(raw))
    return re.sub(r"\D", "", m.group()) if m else ""

def tokens(text):
    return re.findall(r"[а-яёa-z]+|\d+|[?!₽%]", text.lower())

def mask_numbers(words):
    return ["число" if w.isdigit() else w for w in words]

def cand_spans(text, clean):
    money = list(MONEY.finditer(clean))
    found = [(m, False) for m in money]
    taken = [m.span() for m in money]
    for m in WORDS.finditer(clean):
        if not any(m.start() < e and s < m.end() for s, e in taken) and (BIG_WORD.search(m[0]) or len(m[0].split()) > 1):
            found.append((m, True))
    for m, is_word in found:
        start, end = m.span()
        yield start, end, 0, is_word
        if not is_word:
            raw = text[start:end]
            ends = {start + len(re.match(AMOUNT, raw).group()), start + len(raw.rstrip())}
            if raw.endswith(".") and not TR_DOT.search(raw):
                ends.add(end - 1)
            for e in sorted(ends - {end}):
                yield start, e, end - e, False

def extract_candidates(part):
    records = []
    for chat_id, row in part.iterrows():
        n = len(row.messages)
        prev = []
        for i, msg in enumerate(row.messages):
            text = msg["text"]
            if msg["side"]:
                prev = mask_numbers(tokens(SERVICE.sub(" ", text)))[-8:]
                continue
            clean = SERVICE.sub(lambda m: "|" * len(m[0]), text)
            for start, end, trim, is_word in cand_spans(text, clean):
                raw = text[start:end]
                left, right = clean[:start], clean[end:]
                short = not left.strip() and right.strip() == "?"
                offer = bool(offer_before.search(left) or offer_after.match(right) or short)
                excluded = bool(extra_before.search(left) or extra_after.match(right) or rejection.match(right))
                records.append((chat_id, row.vertical, raw, price_value(raw), mask_numbers(tokens(left)[-8:]),
                                mask_numbers(tokens(right)[:8]), prev, i / max(1, n - 1), i, start, end,
                                raw == row.target, offer and not excluded, trim, is_word, len(text), "?" in text))
    return pd.DataFrame(records, columns=["chat_id", "vertical", "raw", "amount", "left", "right", "prev", "position",
                                          "msg_i", "start", "end", "hit", "rule", "trim", "isword", "msg_len", "has_q"])


MILLIONS=r'(?:млн|мил(?:л)?(?:ион(?:а|ов)?)?|лям(?:а|ов)?|лимон(?:а|ов)?|м)'
THOUSANDS=r'(?:тысяч[аиу]?|тыс|тыщ[аиу]?|т|к|k)'
CASH=r'(?:рублей|рубля|рубль|руб|р|₽)'
NUM=r'(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?'
MONEY2=rf'{NUM}(?:\s*{THOUSANDS}\.?)?(?:\s*{CASH})?'
CHECKS = {
    'millions':rf'(?<!\w)(?:\d{{1,3}}\s*{MILLIONS}|миллион|лям|лимон)\.?\s*\d{{1,3}}(?:[. ]\d{{3}})?(?:\s*{THOUSANDS}\.?)?(?:\s*{CASH})?(?!\w)',
    'grouped':rf'(?<!\w)\d{{4}}[ \u00a0\u202f]000(?:\s*{CASH})?(?!\w)',
    'period':rf'(?<!\w){MONEY2}\s*(?:/\s*|в\s+)(?:месяц|мес|сутки|час)(?!\w)',
    'reverse':r'(?<!\w)(?:тысяч|тыс|тыщ)\.?\s+(?:за\s+)?\d{1,3}(?!\w)',
    'utilities':rf'(?<!\w){MONEY2}\s*\+\s*(?:ку|к/у|коммуналка|счетчики|счётчики)(?!\w)',
}
CHECKS={k:re.compile(v,re.I) for k,v in CHECKS.items()}

def extra_value(raw, kind):
    groups = re.findall(r"\d+(?:[.,]\d+)?", raw)
    if kind == "grouped":
        return float("".join(groups[:2]))
    if kind == "reverse":
        return float(groups[0]) * 1000
    if kind == "millions":
        head = re.match(r"\d+", raw)
        main = int(head[0]) if head else 1
        tail = groups[-1].replace(".", "").replace(",", "")
        # 2м 400 ≈ 2 400 000. Сокращения неоднозначны, строка ответа остаётся исходной.
        return main * 1e6 + float(tail) * (1 if len(tail) > 3 else 1e3)
    return price_value(raw)

def extend(part, base):
    new = []
    known = set(base[["chat_id", "raw"]].itertuples(index=False, name=None))
    for cid, row in part.iterrows():
        prev = []
        for i, msg in enumerate(row.messages):
            text = msg["text"]
            if msg["side"]:
                prev = mask_numbers(tokens(SERVICE.sub(" ", text)))[-8:]
                continue
            clean = SERVICE.sub(lambda m: "|" * len(m[0]), text)
            for name, pattern in CHECKS.items():
                for m in pattern.finditer(clean):
                    a, b = m.span()
                    raw = text[a:b]
                    if (cid, raw) in known:
                        continue
                    known.add((cid, raw))
                    left, right = clean[:a], clean[b:]
                    offer = bool(offer_before.search(left) or offer_after.match(right))
                    block = bool(extra_before.search(left) or extra_after.match(right) or rejection.match(right))
                    new.append((cid, row.vertical, raw, extra_value(raw, name), mask_numbers(tokens(left)[-8:]),
                                mask_numbers(tokens(right)[:8]), prev, i / max(1, len(row.messages)-1),
                                i, a, b, raw == row.target, offer and not block, 0, False, len(text),
                                "?" in text, name))
    old = base.assign(source="v2")
    return pd.concat([old, pd.DataFrame(new, columns=old.columns)], ignore_index=True) if new else old.copy()

def build_candidates(chats: pd.DataFrame, rules: str = "v3") -> pd.DataFrame:
    """Кандидаты для таблицы чатов (индекс — chat_id; столбцы vertical, messages, target)."""
    assert rules in {"v2", "v3"}
    cand = extract_candidates(chats)
    if rules == "v3":
        cand = extend(chats, cand).drop(columns="source")
    return cand
