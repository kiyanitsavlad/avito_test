# Спан-модели G5 (QA и BIO/CRF поверх RuModernBERT / Conversational RuBERT): код G5 почти без изменений.
# Отличия: ключ — chat_id, в ответе до 24 спанов на окно и до 32 на чат, а не 8.
import math, re
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from g6_common import CUDA, DEVICE, VERT, clean, load_tok, groups_by_length, optimization, pack_tokens


def span_data(rows, tok, cfg):
    if not tok.is_fast:
        raise ValueError("Нужен fast-tokenizer и offset_mapping")
    question = (
        "Какую максимальную цену назвал или предложил покупатель?"
        if cfg["kind"] == "qa"
        else "Цена покупателя."
    )
    pref = {
        v: [tok.cls_token_id] + tok.encode(t + ". " + question, add_special_tokens=False) + [tok.sep_token_id]
        for v, t in VERT.items()
    }
    roles = {
        side: tok.encode("Продавец. " if side else "Покупатель. ", add_special_tokens=False)
        for side in (True, False)
    }
    train, test = [], []
    stat = defaultdict(int)
    for pos in range(0, len(rows), 160):
        block = rows[pos : pos + 160]
        texts = [clean(m["text"]) for r in block for m in r["ms"]]
        enc = tok(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            return_token_type_ids=False,
            return_attention_mask=False,
            verbose=False,
        )
        seq = iter(zip(enc["input_ids"], enc["offset_mapping"]))
        for r in block:
            i, target = r["i"], r.get("y")
            ids, meta = [], []
            for j, m in enumerate(r["ms"]):
                x, offsets = next(seq)
                if not x:
                    continue
                tag = roles[m["side"]]
                ids.extend(tag)
                meta.extend([(-1, 0, 0)] * len(tag))
                ids.extend(x)
                for a, b in offsets:
                    t = m["text"]
                    while a < b and t[a].isspace():
                        a += 1
                    while b > a and t[b - 1].isspace():
                        b -= 1
                    meta.append((j, a, b) if not m["side"] and b > a else (-1, 0, 0))
                ids.append(tok.sep_token_id)
                meta.append((-1, 0, 0))
            starts = {(m, a): t for t, (m, a, b) in enumerate(meta) if m >= 0}
            ends = {(m, b): t for t, (m, a, b) in enumerate(meta) if m >= 0}
            matches = []
            if target and target != "NONE":
                stat["positives"] += 1
                for j, m in enumerate(r["ms"]):
                    if m["side"]:
                        continue
                    t = m["text"]
                    for match in re.finditer(re.escape(target), t):
                        a, b = match.span()
                        if (a and t[a - 1].isdigit() and target[0].isdigit()) or (
                            b < len(t) and t[b].isdigit() and target[-1].isdigit()
                        ):
                            continue
                        l, u = starts.get((j, a)), ends.get((j, b))
                        if l is not None and u is not None and 0 <= u - l < cfg["max_span"]:
                            matches.append((l, u))
                if not matches:
                    stat["not_aligned"] += 1
                    continue
                stat["multiple"] += int(len(matches) > 1)
            pre = pref[r["v"]]
            length = cfg["length"] - len(pre) - 1
            if length < 64:
                raise ValueError("Слишком короткий контекст")
            step = length - min(72, length // 3)
            for a in range(0, len(ids), step):
                b = min(len(ids), a + length)
                win = meta[a:b]
                if not any(x[0] >= 0 for x in win):
                    if b == len(ids):
                        break
                    continue
                shift = len(pre) - a
                ans = [(l + shift, u + shift) for l, u in matches if l >= a and u < b]
                partial = any(l < b and u >= a and (l < a or u >= b) for l, u in matches)
                if not partial or ans:
                    words = np.array(pre + ids[a:b] + [tok.sep_token_id], dtype=np.int32)
                    mapping = np.array([(-1, 0, 0)] * len(pre) + win + [(-1, 0, 0)], dtype=np.int32)
                    (train if target is not None else test).append((i, words, mapping, ans))
                if b == len(ids):
                    break
    stat.update(train_windows=len(train), predict_windows=len(test))
    return train, test, dict(stat)


def crf_loss(z, y, transition):
    # Пары индексов в матрице соответствуют предыдущему и текущему тегам.
    # Складываем по путям в log-пространстве, объединяя соседние позиции попарно.
    trans = transition.float().clone()
    trans[0, 2] = -1e4
    mat = trans[None, None, :, :] + z[:, :, None, :]
    prev = F.pad(y[:, :-1], (1, 0), value=0)
    gold = (z.gather(-1, y.unsqueeze(-1)).squeeze(-1) + trans[prev, y]).sum(dim=1)
    while mat.shape[1] > 1:
        stop = 2 * (mat.shape[1] // 2)
        left, right = mat[:, :stop:2], mat[:, 1:stop:2]
        joined = torch.logsumexp(left.unsqueeze(-1) + right.unsqueeze(-3), dim=-2)
        mat = torch.cat([joined, mat[:, stop:]], dim=1) if stop < mat.shape[1] else joined
    return (torch.logsumexp(mat[:, 0, 0, :], dim=-1) - gold).mean()


class SpanNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = AutoModel.from_pretrained(cfg["path"])
        self.kind = cfg["kind"]
        self.head = nn.Sequential(
            nn.Dropout(0.10), nn.Linear(self.net.config.hidden_size, 2 if self.kind == "qa" else 3)
        )
        if self.kind == "crf":
            self.trans = nn.Parameter(torch.zeros(3, 3))

    def forward(self, x, mask):
        h = self.net(input_ids=x, attention_mask=mask).last_hidden_state
        return self.head(h).float()


def span_loss(net, logits, batch):
    lengths = logits.shape[1]
    mask = np.zeros((len(batch), lengths), bool)
    y = np.zeros_like(mask, dtype=np.int64)
    starts = []
    for j, (_, _, mapping, pairs) in enumerate(batch):
        mask[j, : len(mapping)] = mapping[:, 0] >= 0
        for a, b in pairs:
            y[j, a] = 1
            y[j, a + 1 : b + 1] = 2
        starts.append(pairs or [(0, 0)])
    valid = torch.as_tensor(mask, device=DEVICE)
    if net.kind == "qa":
        valid[:, 0] = True
        z = logits.masked_fill(~valid[:, :, None], -1e4)
        width = max(map(len, starts))
        a = np.zeros((len(batch), width), np.int64)
        b = np.zeros_like(a)
        ok = np.zeros_like(a, dtype=bool)
        for j, pairs in enumerate(starts):
            a[j, : len(pairs)], b[j, : len(pairs)] = zip(*pairs)
            ok[j, : len(pairs)] = True
        a, b, ok = (torch.as_tensor(x, device=DEVICE) for x in (a, b, ok))
        positive = z[:, :, 0].gather(1, a) + z[:, :, 1].gather(1, b)
        return (
            0.5
            * (
                torch.logsumexp(z, dim=1).sum(1) - torch.logsumexp(positive.masked_fill(~ok, -1e4), dim=1)
            ).mean()
        )
    target = torch.as_tensor(y, device=DEVICE)
    if net.kind == "crf":
        neutral = logits.new_tensor([0.0, -1e4, -1e4])
        z = torch.where(valid[:, :, None], logits, neutral)
        return crf_loss(z, target, net.trans)
    weights = logits.new_tensor([1.0, 6.0, 4.0])
    return F.cross_entropy(logits.transpose(1, 2), target.masked_fill(~valid, -100), weight=weights)


def decode(z, mapping, kind, max_span, trans):
    # Находим лучший единичный фрагмент внутри одной реплики, сравнивая с пустым ответом.
    L = len(mapping)
    z = z[:L]
    a = np.arange(L)[:, None]
    stop = a + np.arange(min(max_span, L))[None, :]
    b = np.minimum(stop, L - 1)
    valid = (stop < L) & (mapping[a, 0] >= 0) & (mapping[a, 0] == mapping[b, 0])
    if kind == "qa":
        val = z[a, 0] + z[b, 1] - z[0, 0] - z[0, 1]
    else:
        prefix = np.r_[0, np.cumsum(z[:, 2] - z[:, 0])]
        val = z[a, 1] - z[a, 0] + prefix[b + 1] - prefix[a + 1]
        if kind == "crf":
            d = b - a
            val += (
                trans[0, 1]
                + np.where(d == 0, trans[1, 0], trans[1, 2] + (d - 1) * trans[2, 2] + trans[2, 0])
                - (d + 2) * trans[0, 0]
            )
    val = np.where(valid, val, -np.inf)
    k = min(32, val.size)
    best = np.argpartition(val.ravel(), -k)[-k:]
    result = []
    for ix in best[np.argsort(-val.ravel()[best])]:
        l, offset = divmod(int(ix), val.shape[1])
        u = b[l, offset]
        if not np.isfinite(val[l, offset]):
            continue
        row = (int(mapping[l, 0]), int(mapping[l, 1]), int(mapping[u, 2]), float(val[l, offset]))
        if row not in result:
            result.append(row)
    return result[:24]


def span_run(rows, cfg):
    tok = load_tok(cfg)
    train, test, stats = span_data(rows, tok, cfg)
    print("Окна", stats, flush=True)
    net = SpanNet(cfg).to(DEVICE)
    batch, acc = cfg["batch"], cfg["accum"]
    steps = math.ceil(math.ceil(len(train) / batch) / acc) * cfg["epochs"]
    scaler, step = optimization(net, steps, cfg["lr"])
    losses, skipped = [], 0
    for epoch in range(cfg["epochs"]):
        net.train()
        order = groups_by_length([len(r[1]) for r in train], batch, cfg["seed"] + epoch)
        history = []
        for k, idx in enumerate(order):
            group = [train[i] for i in idx]
            x, m = pack_tokens([r[1] for r in group], tok.pad_token_id)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
                logits = net(x, m)
            loss = span_loss(net, logits, group)
            size = min(acc, len(order) - (k // acc) * acc)
            scaler.scale(loss / size).backward()
            if (k + 1) % acc == 0 or k + 1 == len(order):
                skipped += step()
            history.append(loss.detach())
        avg = float(torch.stack(history).mean())
        if not math.isfinite(avg):
            raise ValueError("loss не конечен")
        losses.append(avg)
        print(cfg["name"], "эпоха", epoch + 1, round(avg, 4), flush=True)
    if skipped >= steps:
        raise ValueError("Нет успешных обновлений весов")
    net.eval()
    tr = net.trans.detach().float().cpu().numpy() if net.kind == "crf" else None
    out = defaultdict(list)
    with torch.inference_mode():
        for idx in groups_by_length([len(r[1]) for r in test], batch * 2):
            group = [test[i] for i in idx]
            x, m = pack_tokens([r[1] for r in group], tok.pad_token_id)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
                values = net(x, m)
            for z, (i, _, mapping, _) in zip(values.cpu().numpy(), group):
                out[i].extend(decode(z, mapping, net.kind, cfg["max_span"], tr))
    merged = {}
    for i, rows_i in out.items():
        best = {}
        for m, a, b, s in rows_i:
            if (m, a, b) not in best or s > best[(m, a, b)]:
                best[(m, a, b)] = s
        merged[i] = sorted(([m, a, b, round(s, 4)] for (m, a, b), s in best.items()), key=lambda r: -r[3])[:32]
    stats.update(losses=losses, skipped=skipped, train_windows=len(train), predict_windows=len(test))
    return merged, stats
