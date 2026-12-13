"""Проверка и запись файла ответа для Stepik."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from .data import NONE

COLUMNS = ["chat_id", "target_price"]


def check_answer(answer: pd.DataFrame, test: pd.DataFrame) -> None:
    """Порядок и полнота chat_id как в test; каждая цена — точная подстрока реплики покупателя."""
    assert list(answer.columns) == COLUMNS, f"Нужны столбцы {COLUMNS}"
    assert answer.chat_id.is_unique, "Повторяющиеся chat_id"
    assert answer.chat_id.tolist() == test.chat_id.tolist(), "Порядок или состав chat_id не совпадает с test"
    messages = test.set_index("chat_id").messages
    for cid, price in zip(answer.chat_id, answer.target_price):
        assert isinstance(price, str) and price.strip(), f"Пустой ответ у {cid}"
        if price != NONE:
            assert any(not m["side"] and price in m["text"] for m in messages[cid]), f"{cid}: ответа нет в репликах покупателя"


def write_answer(answer: pd.DataFrame, path: str | Path, test: pd.DataFrame | None = None) -> Path:
    """UTF-8 без BOM, перевод строки LF. После записи файл перечитывается и сверяется."""
    if test is not None:
        check_answer(answer, test)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(answer[COLUMNS].itertuples(index=False, name=None))
    path = Path(path)
    path.write_bytes(stream.getvalue().encode("utf-8"))
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert back.to_dict("list") == answer[COLUMNS].astype(str).to_dict("list"), "Файл изменился при перечитывании"
    return path


def read_answer(path: str | Path) -> pd.Series:
    """Ответ как Series chat_id → строка. Важно dtype=str: иначе pandas съест ведущие нули и NONE."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.set_index("chat_id").target_price
