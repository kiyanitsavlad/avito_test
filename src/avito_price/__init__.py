"""Извлечение максимальной цены покупателя из диалогов Авито.

Модули:
    data        — чтение, очистка, фолды (одинаковые во всех экспериментах G3–G9)
    candidates  — правила извлечения кандидатов-сумм из реплик покупателя
    metrics     — F1 по вертикалям, macro, парный бутстреп
    submission  — проверка и запись answer.csv
"""
from .data import NONE, VERTICALS, load_data
from .metrics import boot_delta, macro, per_vertical, report, states_of

__all__ = ["NONE", "VERTICALS", "load_data", "states_of", "macro", "per_vertical", "report", "boot_delta"]
__version__ = "1.0.0"
