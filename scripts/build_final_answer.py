"""Сборка гибрида из готовых прогнозов исходного прогона G8.

Запуск на Python 3.10+ без внешних зависимостей
    python scripts/build_final_answer.py avito_g8_full.zip --out answer.csv
    python scripts/build_final_answer.py avito_g8_full.zip --out answer.csv --new-run   # архив нового прогона

Для проверки можно дополнительно указать --test test.csv.
Разбиение по категориям выбрано по публичным агрегированным баллам двух
отправок на Stepik. Разметка тестовых диалогов при сборке не используется.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

VERTICALS = ("Goods", "Realty", "Services", "Transport")
SOURCE = {d: "LR5" if d == "Realty" else "G8_stable" for d in VERTICALS}
BASE_SHA = "1c2ade7532222ed1a623ef004acfa4fd7abd76a550fb4d5aa6c8010abb6974f9"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_table(stream):
    return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))


def build(archive, output, test=None, new_run=False):
    with ZipFile(archive) as z:
        base_bytes = z.read("answer.csv")
        if hashlib.sha256(base_bytes).hexdigest() != BASE_SHA:
            # Новый прогон ноутбука 08: LoRA, указатель и LLM-судья недетерминированы на GPU,
            # поэтому ответы могут отличаться от отправленных в единичных чатах.
            require(new_run, "Это не архив отправленного прогона G8. Для нового прогона добавь --new-run")
            print("Новый прогон G8: проверки совпадения с отправкой 4 отключены")
        base = read_table(io.BytesIO(base_bytes))
        with z.open("reports/predictions.csv.gz") as file, gzip.GzipFile(fileobj=file) as data:
            rows = [r for r in read_table(data) if r["split"] == "test"]
    by_id = {r["chat_id"]: r for r in rows}
    keys = [r["chat_id"] for r in base]
    require(len(keys) == len(set(keys)) == len(rows) == 3349 and set(keys) == set(by_id),
            "Нарушена полнота или уникальность идентификаторов")
    require({r["vertical"] for r in rows} == set(VERTICALS), "Неожиданные категории")
    result = []
    changes = {d: 0 for d in VERTICALS}
    for ref in base:
        cid = ref["chat_id"]
        row = by_id[cid]
        category = row["vertical"]
        require(row["G8_stable"] == ref["target_price"], "Расхождение с G8")
        answer = row[SOURCE[category]]
        require(answer and answer == answer.strip() and not answer.endswith("?"), "Ошибка фрагмента")
        changes[category] += int(answer != ref["target_price"])
        result.append((cid, answer))
    require(new_run or changes == {"Goods": 0, "Realty": 9, "Services": 0, "Transport": 0},
            "Файл отличается от проверенного прогона")
    require(all(changes[d] == 0 for d in VERTICALS if SOURCE[d] != "LR5"), "LR5 подставлен не в той вертикали")
    if test:
        original = read_table(io.BytesIO(Path(test).read_bytes()))
        lookup = {r["chat_id"]: r for r in original}
        require(len(original) == len(lookup) == 3349 and set(lookup) == set(keys),
                "Другая тестовая выборка")
        for cid, ans in result:
            row = lookup[cid]
            require(row["vertical"] == by_id[cid]["vertical"], "Категория не совпала")
            if ans != "NONE":
                require(any(not m["side"] and ans in m["text"] for m in json.loads(row["payload"])),
                        "Ответ отсутствует в сообщениях покупателя")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["chat_id", "target_price"])
    writer.writerows(result)
    payload = stream.getvalue().encode("utf-8")
    check = read_table(io.BytesIO(payload))
    require([(r["chat_id"], r["target_price"]) for r in check] == result, "Ошибка проверки CSV")
    output = Path(output)
    if output.exists() and output.read_bytes() != payload:
        raise FileExistsError("Укажи новый путь через --out, чтобы сохранить предыдущий файл")
    output.write_bytes(payload)
    print("Строк", len(result), "изменений относительно G8", changes)
    print("SHA-256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", default="avito_g8_full.zip")
    parser.add_argument("--out", default="answer.csv")
    parser.add_argument("--test")
    parser.add_argument("--new-run", action="store_true", help="архив нового прогона ноутбука 08, а не отправленного")
    args = parser.parse_args()
    build(args.archive, args.out, args.test, args.new_run)
