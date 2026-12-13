"""Проверка answer.csv перед отправкой на Stepik.

    python scripts/check_answer.py --data data/ --answer answer.csv [--compare other.csv]

Проверяет: столбцы chat_id,target_price; порядок и полнота chat_id как в test.csv; каждая цена —
точная подстрока реплики покупателя; файл в UTF-8. С --compare печатает число отличий по вертикалям.
Не открывай answer.csv в Excel: он съедает ведущие нули и меняет «1.450.» на число.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_price.data import load_data  # noqa: E402
from avito_price.submission import check_answer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--compare")
    args = ap.parse_args()

    data = load_data(args.data)
    test = data[data.split == "test"].reset_index(drop=True)
    raw = Path(args.answer).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "Файл с BOM: сохрани как UTF-8 без BOM"
    answer = pd.read_csv(args.answer, dtype=str, keep_default_na=False)
    check_answer(answer, test)
    prices = answer.target_price.ne("NONE")
    print(f"OK: {len(answer)} строк, цен {prices.sum()}, NONE {(~prices).sum()}")
    print(answer.assign(vertical=test.vertical.to_numpy(), price=prices).groupby("vertical").price.agg(["sum", "size"]).to_string())
    if args.compare:
        other = pd.read_csv(args.compare, dtype=str, keep_default_na=False).set_index("chat_id").target_price
        diff = answer.target_price.to_numpy() != other.reindex(answer.chat_id).to_numpy()
        print(f"\nОтличий от {args.compare}: {diff.sum()}")
        print(pd.Series(diff, index=test.vertical.to_numpy()).groupby(level=0).sum().to_string())


if __name__ == "__main__":
    main()
