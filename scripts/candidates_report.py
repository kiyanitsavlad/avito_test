"""Кандидаты-суммы и покрытие эталона правилами экстрактора.

    python scripts/candidates_report.py --data data/ [--rules v3] [--out candidates.csv.gz]

Покрытие — доля чатов с ценой, у которых точная строка эталона есть среди кандидатов.
Это потолок для любого выбора из списка: при правилах v3 он ≈ 97,7 % (train + val).
В --out пишутся только координаты и признаки кандидатов (без текстов реплик).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_price.candidates import build_candidates  # noqa: E402
from avito_price.data import VERTICALS, load_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rules", default="v3", choices=["v2", "v3"])
    ap.add_argument("--out")
    args = ap.parse_args()

    data = load_data(args.data)
    t0 = time.perf_counter()
    cand = build_candidates(data, args.rules)
    print(f"Кандидатов: {len(cand)} за {time.perf_counter() - t0:.0f} с, в среднем {len(cand) / len(data):.2f} на чат")
    rows = []
    hit_chats = set(cand.loc[cand.hit, "chat_id"])
    for split in ["train", "val"]:
        part = data[(data.split == split) & data.target.ne("NONE")]
        for v in VERTICALS + ["все"]:
            sub = part if v == "все" else part[part.vertical == v]
            rows.append(dict(split=split, vertical=v, chats_with_price=len(sub), covered=sub.index.isin(hit_chats).mean()))
    print(pd.DataFrame(rows).pivot(index="vertical", columns="split", values="covered").round(4).to_string())
    if args.out:
        keep = ["chat_id", "vertical", "msg_i", "start", "end", "amount", "position", "hit", "rule", "trim", "isword", "has_q"]
        cand[keep].to_csv(args.out, index=False)
        print("Записано:", args.out)


if __name__ == "__main__":
    main()
