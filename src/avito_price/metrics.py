"""Метрика задачи и парный бутстреп.

Для каждой вертикали F1 = 2C / (P + T):
P — сколько раз выдана цена (не NONE), T — сколько чатов с ценой в разметке,
C — сколько выданных цен совпали с эталоном посимвольно. Итог — среднее четырёх F1 (macro).

Каждый чат сводится к одному из пяти состояний, через которые считаются P, T и C:

    0 — верный NONE, 1 — лишняя цена (эталон NONE), 2 — пропуск (выдан NONE при цене),
    3 — не та строка (цена есть и там, и там, но строки разные), 4 — точное совпадение.

Состояние 3 штрафуется дважды: увеличивает и P, и T, не добавляя C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import NONE, VERTICALS

STATE_NAMES = {0: "верный NONE", 1: "лишняя цена", 2: "пропуск", 3: "не та строка", 4: "точно"}


def states_of(pred, target) -> np.ndarray:
    pred = pd.Series(pred).fillna(NONE).to_numpy()
    target = pd.Series(target).to_numpy()
    has, said = target != NONE, pred != NONE
    return np.select([said & (pred == target), said & has, said, has], [4, 3, 1, 2], 0)


def counts(states) -> np.ndarray:
    """Столбцы P, T, C для каждого состояния."""
    s = np.asarray(states)
    return np.column_stack([np.isin(s, [1, 3, 4]), np.isin(s, [2, 3, 4]), s == 4]).astype(np.float64)


def f1_of(m: np.ndarray) -> np.ndarray:
    return 2 * m[..., 2] / np.maximum(m[..., 0] + m[..., 1], 1)


def per_vertical(states, vertical) -> dict[str, float]:
    states, vertical = np.asarray(states), np.asarray(vertical)
    return {v: float(f1_of(counts(states[vertical == v]).sum(0))) for v in VERTICALS}


def macro(states, vertical) -> float:
    return float(np.mean(list(per_vertical(states, vertical).values())))


def report(pred: pd.Series, target: pd.Series, vertical: pd.Series) -> pd.DataFrame:
    """Таблица P, T, C, F1, ошибок по типам для каждой вертикали и строка macro."""
    s = states_of(pred, target)
    vertical = np.asarray(vertical)
    rows = []
    for v in VERTICALS:
        sv = s[vertical == v]
        p, t, c = counts(sv).sum(0)
        rows.append(dict(vertical=v, chats=len(sv), P=int(p), T=int(t), C=int(c), F1=2 * c / max(p + t, 1),
                         extra=int((sv == 1).sum()), miss=int((sv == 2).sum()), wrong=int((sv == 3).sum())))
    table = pd.DataFrame(rows).set_index("vertical")
    table.loc["macro"] = table.sum(numeric_only=True)
    table.loc["macro", "F1"] = table.loc[VERTICALS, "F1"].mean()
    return table


def boot_delta(ref, new, vertical, n: int = 10_000, seed: int = 42) -> dict:
    """Парный бутстреп разности macro (new − ref) внутри вертикалей.

    Пересэмплируются пары состояний одного чата, поэтому интервал учитывает, что обе модели
    оценены на одних и тех же диалогах. Вероятности пар оцениваются по наблюдаемым частотам 5×5.
    """
    ref, new, vertical = np.asarray(ref), np.asarray(new), np.asarray(vertical)
    assert len(ref) == len(new) == len(vertical)
    rng = np.random.default_rng(seed)
    delta = np.zeros(n)
    m = counts(range(5))
    for v in VERTICALS:
        mask = vertical == v
        freq = np.bincount(ref[mask].astype(int) * 5 + new[mask].astype(int), minlength=25)
        b = rng.multinomial(int(mask.sum()), freq / mask.sum(), size=n).reshape(-1, 5, 5)
        delta += (f1_of(b.sum(1) @ m) - f1_of(b.sum(2) @ m)) / len(VERTICALS)
    lo, hi = np.quantile(delta, [0.025, 0.975])
    return dict(delta=macro(new, vertical) - macro(ref, vertical), lo=float(lo), hi=float(hi), p_positive=float((delta > 0).mean()),
                fixed=int((~np.isin(ref, [0, 4]) & np.isin(new, [0, 4])).sum()),
                broken=int((np.isin(ref, [0, 4]) & ~np.isin(new, [0, 4])).sum()))
