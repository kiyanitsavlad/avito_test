"""Сборка TRX из уже готовых предсказаний. Нужен только Python 3.10+."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

def archive_rows(path, name):
    with zipfile.ZipFile(path) as z:
        full, = [file for file in z.namelist() if Path(file).name == name]
        with z.open(full) as inp:
            raw = gzip.GzipFile(fileobj=inp) if name.endswith('.gz') else inp
            with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as f:
                yield from csv.DictReader(f)

def main(data, g7, lr5, out):
    if out.resolve() in {file.resolve() for file in [data, lr5, g7]}:
        raise ValueError('Укажите отдельный выходной файл')
    test = {r['chat_id']: (r['vertical'], json.loads(r['payload'])) for r in archive_rows(data, 'test.csv')}
    with lr5.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    base = {r['chat_id']: r['target_price'] for r in rows}
    assert len(test) == len(rows) == 3349 and set(test) == set(base)
    assert sum(v != 'NONE' for v in base.values()) == 1222, 'Нужен ответ G6 LR5 из второй отправки'
    available = set()
    for r in archive_rows(g7, 'candidate_scores.csv.gz'):
        if r['split'] != 'test':
            continue
        key = r['chat_id']
        message = test[key][1][int(r['msg_i'])]
        assert not message['side']
        text = message['text'][int(r['start']):int(r['end'])]
        available.add((key, text))
    newer = {}
    for r in archive_rows(g7, 'all_predictions.csv.gz'):
        if r['split'] == 'test' and r['variant'].split()[0] == 'E2':
            assert r['chat_id'] not in newer
            newer[r['chat_id']] = r['pred']
    assert set(newer) == set(test)
    answers = {}
    for key, (vertical, messages) in test.items():
        keep = base[key] != 'NONE' and (key, base[key]) not in available
        use_new = vertical in ('Transport', 'Realty') and not keep
        pred = newer[key] if use_new else base[key]
        assert pred == 'NONE' or (pred and pred.strip() == pred and not pred.endswith('?')
            and any(not m['side'] and pred in m['text'] for m in messages))
        answers[key] = pred
    assert sum(price != 'NONE' for price in answers.values()) == 1220
    assert sum(price != base[k] for k, price in answers.items()) == 29
    memory = io.StringIO(newline='')
    writer = csv.writer(memory, lineterminator='\n')
    writer.writerow(['chat_id', 'target_price'])
    writer.writerows(answers.items())
    payload = memory.getvalue().encode('utf-8')
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == 'a323242d6beaca4fcd947021ef8c08b806f9532abe6a823017b4f48b15c25db8', 'Проверьте версии входных файлов'
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes(payload)
    print(out, digest)
if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for param in ('data', 'g7', 'lr5', 'out'):
        args.add_argument('--' + param, type=Path, required=True)
    main(**vars(args.parse_args()))
