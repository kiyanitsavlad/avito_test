"""Что стоит за баллами Stepik: сколько верных цен было в каждой вертикали теста.

    python scripts/stepik_breakdown.py --data data/ --scores results/stepik_submissions.csv --answers answers/

Stepik показывает macro-F1 до 5 знаков (и F1 по вертикалям до 3 знаков для части отправок).
Для каждой вертикали F1 = 2C / (P + T): P известно из файла, T (число цен в разметке теста) общее
для всех отправок, C — неизвестное целое. Если две отправки совпадают в вертикали построчно, C у них
одинаковое; если отличаются в k чатах, C отличается не больше чем на k. Перебор целых T и C,
совместимых со всеми баллами, обычно оставляет одно-два решения.

Зачем: понять масштаб шума. В тесте всего ~52 чата с ценой в «Услугах», поэтому один ответ там
меняет итог на ~0,005 — столько же, сколько разница между лучшими отправками.
Скрипт не использует разметку теста и ничего не отправляет.

Формат --scores: file,macro,Goods,Transport,Realty,Services (баллы вертикалей можно оставить пустыми).
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_price.data import VERTICALS, load_data  # noqa: E402
from avito_price.submission import read_answer  # noqa: E402

T_RANGE = dict(Goods=(250, 420), Transport=(550, 800), Realty=(100, 220), Services=(25, 90))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--answers", required=True, help="папка с файлами отправок")
    args = ap.parse_args()

    data = load_data(args.data)
    test = data[data.split == "test"]
    sc = pd.read_csv(args.scores)
    subs = {r.file: read_answer(Path(args.answers) / r.file).reindex(test.index) for r in sc.itertuples()}
    names = list(subs)
    P = {n: {v: int(subs[n][test.vertical == v].ne("NONE").sum()) for v in VERTICALS} for n in names}
    diff = {(a, b, v): int((subs[a][test.vertical == v] != subs[b][test.vertical == v]).sum())
            for a in names for b in names for v in VERTICALS}
    macro = dict(zip(sc.file, sc.macro))
    known = {r.file: {v: getattr(r, v) for v in VERTICALS if pd.notna(getattr(r, v))} for r in sc.itertuples()}
    full = [n for n in names if len(known[n]) == 4]
    assert full, "Нужна хотя бы одна отправка с баллами всех вертикалей"

    # 1) вертикаль отдельно: T и C отправок с известными баллами вертикалей
    options = {}
    for v in VERTICALS:
        lo, hi = T_RANGE[v]
        opts = []
        for t in range(lo, hi):
            per = [[c for c in range(t + 1) if abs(round(2 * c / (P[n][v] + t), 3) - known[n][v]) < 1e-9] for n in full]
            opts += [(t, dict(zip(full, cs))) for cs in itertools.product(*per)]
        options[v] = opts
    # 2) все вертикали вместе: macro этих отправок до 5 знаков
    solutions = []
    for combo in itertools.product(*[options[v] for v in VERTICALS]):
        T = {v: combo[i][0] for i, v in enumerate(VERTICALS)}
        sol = {n: {v: combo[i][1][n] for i, v in enumerate(VERTICALS)} for n in full}
        if all(round(np.mean([2 * sol[n][v] / (P[n][v] + T[v]) for v in VERTICALS]), 5) == round(macro[n], 5) for n in full):
            solutions.append((T, sol))
    # 3) остальные по одной: от ближайшей решённой отправки, перебор C только в отличающихся вертикалях
    final = []
    for T, sol in solutions:
        sol, ok = dict(sol), True
        todo = [n for n in names if n not in sol]
        while todo and ok:
            n, ref = min(((n, r) for n in todo for r in sol), key=lambda x: sum(diff[(x[1], x[0], v)] for v in VERTICALS))
            grids = [np.arange(sol[ref][v] - diff[(ref, n, v)], sol[ref][v] + diff[(ref, n, v)] + 1) for v in VERTICALS]
            f1 = [2 * g / (P[n][v] + T[v]) / len(VERTICALS) for g, v in zip(grids, VERTICALS)]
            total = f1[0][:, None, None, None] + f1[1][None, :, None, None] + f1[2][None, None, :, None] + f1[3][None, None, None, :]
            hits = np.argwhere(np.round(total, 5) == round(macro[n], 5))
            if len(hits) != 1:
                ok = len(hits) > 0
                if ok:
                    print(f"{n}: {len(hits)} вариантов C, беру первый")
            if ok:
                sol[n] = {v: int(grids[i][hits[0][i]]) for i, v in enumerate(VERTICALS)}
                todo.remove(n)
        if ok:
            final.append((T, sol))
    solutions = final
    print(f"Совместимых решений: {len(solutions)}")
    for T, sol in solutions:
        print("\nЦен в разметке теста T:", T)
        rows = []
        for n in names:
            C = sol[n]
            rows.append({"файл": n, **{v: f"{C[v]} из {P[n][v]}" for v in VERTICALS}, "macro": macro[n]})
        print(pd.DataFrame(rows).to_string(index=False))
    if solutions:
        T = solutions[0][0]
        print("\nЦена одного верного ответа в итоговом балле:",
              {v: round(2 / (P[full[0]][v] + T[v]) / 4, 5) for v in VERTICALS})


if __name__ == "__main__":
    main()
