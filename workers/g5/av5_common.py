from pathlib import Path
from collections import defaultdict
import json, re, time, gzip
import numpy as np
import torch
from torch import nn

from transformers import AutoTokenizer, logging

logging.set_verbosity_error()
torch.set_num_threads(1)
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"
VERT = {"Goods": "Товары", "Realty": "Недвижимость", "Transport": "Транспорт", "Services": "Услуги"}
MASK = re.compile(r"<[^<>\n]{1,120}>|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}")


def clean(t):
    return MASK.sub(lambda m: " " * len(m[0]), t)


def load_tok(cfg):
    opts = dict(use_fast=True)
    if "tok_rev" in cfg:
        opts["revision"] = cfg["tok_rev"]
    try:
        tok = AutoTokenizer.from_pretrained(cfg["path"], **opts)
    except Exception:
        if "tok_rev" not in cfg:
            raise
        tok = AutoTokenizer.from_pretrained(cfg["path"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def emit(output, code, paths, stats, started):
    # Ни одна строка диалога в файл не попадает. Сохраняются только координаты и оценки.
    for name, p in paths.items():
        dest = Path(p)
        partial = dest.with_suffix(".tmp")
        with gzip.open(partial, "wt", encoding="utf-8") as f:
            json.dump(
                dict(key=code, name=name, stats=stats | dict(sec=time.time() - started), rows=output[name]),
                f,
                allow_nan=False,
            )
        partial.replace(dest)


def groups_by_length(rows, batch, seed=None, index=1):
    lengths = np.array([len(row[index]) for row in rows])
    rng = np.random.default_rng(seed)
    if seed is not None:
        lengths = lengths + rng.uniform(0, 20, len(rows))
    indices = np.argsort(lengths, kind="stable")
    batches = [indices[k : k + batch] for k in range(0, len(indices), batch)]
    if seed is not None:
        rng.shuffle(batches)
    return batches


def optimization(model, nsteps, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, int(0.06 * nsteps))
    scale = lambda i: min((i + 1) / warm, max(0.0, (nsteps - i) / max(1, nsteps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA)

    def step():
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if scaler.get_scale() >= before:
            sched.step()
            return 0
        return 1

    return scaler, step


def pack_tokens(seqs, pad, left=False):
    width = max(len(s) for s in seqs)
    x = np.full((len(seqs), width), pad, np.int64)
    mask = np.zeros_like(x)
    for k, s in enumerate(seqs):
        a = width - len(s) if left else 0
        x[k, a : a + len(s)] = s
        mask[k, a : a + len(s)] = 1
    return torch.as_tensor(x, device=DEVICE), torch.as_tensor(mask, device=DEVICE)
