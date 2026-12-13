"""Оценка файла прогнозов на val (или на train-OOF) по метрике задачи.

    python scripts/evaluate.py --data data/ --pred predictions/val.csv
    python scripts/evaluate.py --data data/ --pred new.csv --ref old.csv     # + парный бутстреп new − old

Файл прогнозов — CSV с колонками chat_id,target_price (как answer.csv), но для чатов val.
Чаты, которых нет в файле, считаются ответом NONE (выводится предупреждение).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_price.data import load_data  # noqa: E402
from avito_price.metrics import boot_delta, report, states_of  # noqa: E402
from avito_price.submission import read_answer  # noqa: E402


def aligned(path, chats):
    pred = read_answer(path)
    missing = chats.difference(pred.index)
    if len(missing):
        print(f"⚠ {path}: нет {len(missing)} чатов, для них NONE", file=sys.stderr)
    return pred.reindex(chats).fillna("NONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="папка или ZIP с train.csv, val.csv, test.csv")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", help="второй файл для парного сравнения")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args()

    data = load_data(args.data)
    part = data[data.split == args.split]
    pred = aligned(args.pred, part.index)
    print(f"{args.pred} на {args.split} ({len(part)} чатов)")
    print(report(pred, part.target, part.vertical).round(4).to_string())
    if args.ref:
        ref = aligned(args.ref, part.index)
        r = boot_delta(states_of(ref, part.target), states_of(pred, part.target), part.vertical.to_numpy(), n=args.boot)
        changed = int((ref.to_numpy() != pred.to_numpy()).sum())
        print(f"\nΔ macro {r['delta']:+.4f}, 95 % [{r['lo']:+.4f}; {r['hi']:+.4f}], P(Δ>0) = {r['p_positive']:.3f}; "
              f"изменено ответов {changed}, исправлено {r['fixed']}, испорчено {r['broken']}")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
