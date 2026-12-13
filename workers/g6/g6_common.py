# Общие функции воркеров G6. Воркер — отдельный процесс на одной GPU: память освобождается после каждой задачи.
from pathlib import Path
import gzip, json, math, pickle, re, time
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, logging

logging.set_verbosity_error()
torch.set_num_threads(2)
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"
VERT = {"Goods": "Товары", "Realty": "Недвижимость", "Transport": "Транспорт", "Services": "Услуги"}
MASK = re.compile(r"<[^<>\n]{1,120}>|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}")


def clean(t):
    """Служебные вставки (<IMAGE>, \\uXXXX) заменяем пробелами той же длины: смещения символов не меняются."""
    return MASK.sub(lambda m: " " * len(m[0]), t)


def load_tok(cfg):
    opts = dict(use_fast=True)
    if cfg.get("tok_rev"):
        opts["revision"] = cfg["tok_rev"]
    try:
        tok = AutoTokenizer.from_pretrained(cfg["path"], **opts)
    except Exception:
        if not cfg.get("tok_rev"):
            raise
        tok = AutoTokenizer.from_pretrained(cfg["path"], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def groups_by_length(n_or_lengths, batch, seed=None):
    lengths = np.asarray(n_or_lengths, dtype=float)
    rng = np.random.default_rng(seed)
    if seed is not None:
        lengths = lengths + rng.uniform(0, 20, len(lengths))
    order = np.argsort(lengths, kind="stable")
    batches = [order[k:k + batch] for k in range(0, len(order), batch)]
    if seed is not None:
        rng.shuffle(batches)
    return batches


def optimization(model, nsteps, lr, wd=0.01):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim > 1]
    rest = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}], lr=lr)
    warm = max(1, int(0.06 * nsteps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, max(0.0, (nsteps - i) / max(1, nsteps - warm))))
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
        return 1  # шаг пропущен из-за переполнения fp16

    return scaler, step


def pack_tokens(seqs, pad, left=False):
    width = max(len(s) for s in seqs)
    x = np.full((len(seqs), width), pad, np.int64)
    mask = np.zeros_like(x)
    for k, s in enumerate(seqs):
        a = width - len(s) if left else 0
        x[k, a:a + len(s)] = s
        mask[k, a:a + len(s)] = 1
    return torch.as_tensor(x, device=DEVICE), torch.as_tensor(mask, device=DEVICE)


def write_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(obj, f, allow_nan=False)
    else:
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
    tmp.replace(path)
