"""Чтение и очистка данных, разбиение на фолды.

Схема одинакова во всех экспериментах G3–G9, поэтому OOF разных групп сравнимы построчно:

1. в train удаляются противоречивые дубли (одинаковый chat_id или одинаковый диалог с разными метками),
   затем остаётся одна копия каждого дубля;
2. из train удаляются чаты, совпадающие с val по chat_id или по тексту диалога;
3. StratifiedKFold(5, shuffle=True, random_state=42) по «вертикаль × есть цена».

После очистки: train 19 860 чатов (из 19 876), val 3 621, test 3 349.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
NONE = "NONE"
SPLITS = ["train", "val", "test"]
SEED = 42
N_FOLDS = 5

# SHA-256 исходных файлов задания: так ноутбуки проверяют, что работают с той же версией данных
EXPECTED_SHA = {
    "train": "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70",
    "val": "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
    "test": "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
}


def _read_bytes(source: Path, name: str) -> bytes:
    if source.is_dir():
        return (source / f"{name}.csv").read_bytes()
    with zipfile.ZipFile(source) as z:
        files = [p for p in z.namelist() if Path(p).name == f"{name}.csv"]
        if len(files) != 1:
            raise FileNotFoundError(f"В {source} нет ровно одного {name}.csv")
        return z.read(files[0])


def read_split(source: str | Path, name: str) -> tuple[pd.DataFrame, str]:
    """Одна часть данных: chat_id как строка, messages — список {"side", "text"}, key — кортеж (side, text)."""
    raw = _read_bytes(Path(source), name)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["messages"] = df.pop("payload").map(json.loads)
    df["key"] = df.messages.map(lambda ms: tuple((m["side"], m["text"]) for m in ms))
    if "target" not in df:
        df["target"] = ""
    return df, hashlib.sha256(raw).hexdigest()


def clean_train(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    for key in ["chat_id", "key"]:
        ambiguous = train.groupby(key, sort=False).target.transform("nunique").gt(1)
        train = train.loc[~ambiguous].drop_duplicates(key)
    return train[~train.key.isin(val.key) & ~train.chat_id.isin(val.chat_id)].reset_index(drop=True)


def assign_folds(train: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    strata = train.vertical + "_" + train.target.ne(NONE).astype(str)
    fold = pd.Series(-1, index=train.index)
    for k, (_, idx) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(train, strata)):
        fold.iloc[idx] = k
    return fold


def load_data(source: str | Path, check_sha: bool = True) -> pd.DataFrame:
    """Все три части одной таблицей с индексом chat_id и столбцами split и fold (val: -1, test: -2)."""
    (train, sha_tr), (val, sha_va), (test, sha_te) = (read_split(source, s) for s in SPLITS)
    if check_sha:
        got = dict(train=sha_tr, val=sha_va, test=sha_te)
        if got != EXPECTED_SHA:
            raise ValueError("Файлы отличаются от исходных данных задания: фолды и кеши не совпадут. "
                             "Передай check_sha=False, если это сделано намеренно.")
    train = clean_train(train, val)
    train["fold"] = assign_folds(train)
    val["fold"], test["fold"] = -1, -2
    for df, split in [(train, "train"), (val, "val"), (test, "test")]:
        df["split"] = split
    data = pd.concat([train, val, test], ignore_index=True).set_index("chat_id", drop=False)
    assert data.index.is_unique
    return data


def buyer_text(messages: list[dict]) -> str:
    return "\n".join(m["text"] for m in messages if not m["side"])
