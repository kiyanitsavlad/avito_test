"""Второй уровень LR5: answer.csv из оценок моделей G6 (CPU, ~1 минута).

    python scripts/train_lr5.py --data data/ --g6 avito_g6_full.zip --out answer_lr5.csv [--val-out val_lr5.csv]

Вход --g6: архив, который выдаёт ноутбук notebooks/06_g6_stack_g4_g5.ipynb (или сам candidate_scores.csv.gz
из его reports/). В таблице одна строка на кандидата с координатами (chat_id, msg_i, start, end) и OOF-оценками
пяти нейросетей первого уровня: JL, JM (совместное ранжирование), CR (кросс-энкодер кандидата),
Q2 (QA-фрагмент), N3 (BIO-фрагмент). Тексты кандидатов берутся из исходных CSV по координатам.

Шаги:
1. Логистическая регрессия «кандидат = эталон» на 5 оценках (медианное заполнение пропусков с индикаторами,
   стандартизация, C = 0.1). Обучение на 4 фолдах train, прогноз 5-го; для val и test — среднее 5 моделей.
2. В каждом чате берётся кандидат с наибольшей вероятностью.
3. Порог «цена или NONE»: общий, по вертикали или их среднее. Для OOF порог подбирается на чужих фолдах,
   режим выбирается по OOF. Для val и test — порог по всему OOF.

Результат совпадает с отправкой 2 на Stepik (0,90697): OOF 0,87993, val 0,90960, 1 222 цены.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avito_price.data import NONE, VERTICALS, load_data  # noqa: E402
from avito_price.metrics import macro, per_vertical, states_of  # noqa: E402
from avito_price.submission import write_answer  # noqa: E402

FEATURES = ["s_JL", "s_JM", "s_CR", "sp_Q2_exact", "sp_N3_exact"]


def read_scores(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("reports/candidate_scores.csv.gz")]
            if len(names) != 1:
                raise FileNotFoundError(f"В {path} нет ровно одного reports/candidate_scores.csv.gz")
            raw = z.read(names[0])
        return pd.read_csv(io.BytesIO(raw), compression="gzip", dtype={"chat_id": str})
    return pd.read_csv(path, dtype={"chat_id": str})


def fit_predict(cand: pd.DataFrame) -> np.ndarray:
    x, y, fold = cand[FEATURES].to_numpy(float), cand.hit.to_numpy(int), cand.fold.to_numpy(int)
    prob = np.zeros(len(cand))
    for k in range(5):
        fit, pred = (fold >= 0) & (fold != k), (fold == k) | (fold < 0)
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              LogisticRegression(C=0.1, max_iter=500, random_state=42))
        model.fit(x[fit], y[fit])
        prob[pred] += model.predict_proba(x[pred])[:, 1] / np.where(fold[pred] < 0, 5.0, 1.0)
    return prob


def best_cut(raw, score, gold, vert, scope):
    values = score[np.isfinite(score)]
    cuts = np.unique(np.r_[np.quantile(values, np.linspace(0, 1, 101)), np.nextafter(values.max(), np.inf)])
    accept = np.nan_to_num(score, nan=-np.inf)[:, None] >= cuts
    exact = (raw == gold)[:, None]
    f1 = np.zeros(len(cuts))
    for v in scope:
        m = vert == v
        f1 += 2 * (accept[m] & exact[m]).sum(0) / np.maximum(accept[m].sum(0) + (gold[m] != NONE).sum(), 1)
    return float(cuts[f1.argmax()])


def cuts_by_mode(raw, score, gold, vert):
    g = best_cut(raw, score, gold, vert, VERTICALS)
    per = {v: best_cut(raw[vert == v], score[vert == v], gold[vert == v], vert[vert == v], [v]) for v in VERTICALS}
    return {"global": dict.fromkeys(VERTICALS, g), "vertical": per, "shrink": {v: (per[v] + g) / 2 for v in VERTICALS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--g6", required=True, type=Path)
    ap.add_argument("--out", default="answer_lr5.csv")
    ap.add_argument("--val-out")
    args = ap.parse_args()

    data = load_data(args.data)
    cand = read_scores(args.g6)
    cand["raw"] = [data.at[c, "messages"][m]["text"][a:b] for c, m, a, b in cand[["chat_id", "msg_i", "start", "end"]].itertuples(index=False)]
    assert all(not data.at[c, "messages"][m]["side"] for c, m in cand[["chat_id", "msg_i"]].itertuples(index=False)), "кандидат не из реплики покупателя"
    assert np.array_equal(cand.fold.to_numpy(), data.fold.reindex(cand.chat_id).to_numpy()), "фолды не совпадают с данными"
    cand["hit"] = cand.raw.eq(cand.chat_id.map(data.target)) & cand.fold.ge(0)
    cand["score"] = fit_predict(cand)

    top = (cand.sort_values("score", ascending=False, kind="stable").drop_duplicates("chat_id")
           .set_index("chat_id")[["raw", "score"]].reindex(data.index))
    raw, score = top.raw.fillna("").to_numpy(), top.score.to_numpy(float)
    gold, vert, fold = data.target.to_numpy(), data.vertical.to_numpy(), data.fold.to_numpy()
    train = fold >= 0

    full = cuts_by_mode(raw[train], score[train], gold[train], vert[train])
    per_fold = {k: cuts_by_mode(raw[train & (fold != k)], score[train & (fold != k)], gold[train & (fold != k)], vert[train & (fold != k)])
                for k in range(5)}
    best = None
    for mode in full:
        cut = np.array([full[mode][v] for v in vert])
        for k in range(5):
            m = fold == k
            cut[m] = [per_fold[k][mode][v] for v in vert[m]]
        pred = np.where(score >= cut, raw, NONE)
        oof = macro(states_of(pred[train], gold[train]), vert[train])
        if best is None or oof > best[0]:
            best = (oof, mode, pred)
    oof, mode, pred = best
    data["pred"] = pred
    val = data[data.split == "val"]
    s_val = states_of(val.pred, val.target)
    print(f"Порог: {mode} {dict((v, round(c, 4)) for v, c in full[mode].items())}")
    print(f"OOF {oof:.5f} | val {macro(s_val, val.vertical):.5f} {per_vertical(s_val, val.vertical)}")

    test = data[data.split == "test"]
    answer = pd.DataFrame({"chat_id": test.chat_id.to_numpy(), "target_price": test.pred.to_numpy()})
    write_answer(answer, args.out, test.reset_index(drop=True))
    print(f"{args.out}: {len(answer)} строк, цен {answer.target_price.ne(NONE).sum()}")
    if args.val_out:
        pd.DataFrame({"chat_id": val.chat_id.to_numpy(), "target_price": val.pred.to_numpy()}).to_csv(args.val_out, index=False)


if __name__ == "__main__":
    main()
