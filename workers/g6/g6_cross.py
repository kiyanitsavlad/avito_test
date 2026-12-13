# Кросс-энкодеры G6. task = "candidate": кандидат в окне диалога, сумма в своей реплике обрамлена маркерами.
# JL и JM используют отдельный модуль g6_joint.py.
# task = "chat": весь хвост диалога → есть ли цена покупателя (модель уровня чата).
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from g6_common import CUDA, DEVICE, VERT, MASK, load_tok, groups_by_length, optimization, pack_tokens

MARKERS = ["[ЦЕНА]", "[/ЦЕНА]"]


def readable(t):
    return " ".join(MASK.sub("…", t).split())


def role(m):
    return "Продавец: " if m["side"] else "Покупатель: "


def candidate_pair(row, c, before, after):
    ms, (mi, start, end, raw) = row["ms"], c
    lines = []
    for j in range(max(0, mi - before), min(len(ms), mi + after + 1)):
        text = ms[j]["text"]
        if j == mi:
            text = readable(f"{text[:start]} {MARKERS[0]} {text[start:end]} {MARKERS[1]} {text[end:]}")
            pos = text.find(MARKERS[0])
            text = text[max(0, pos - 400):pos + 400]
        else:
            text = readable(text)
            text = text[-300:] if j < mi else text[:200]
        lines.append(role(ms[j]) + text)
    return f"{VERT[row['v']]}. Сумма: {raw}", "\n".join(lines)


def chat_pair(row, budget=4000):
    lines, used = [], 0
    for m in reversed(row["ms"]):
        t = role(m) + readable(m["text"])[:600]
        if used + len(t) > budget:
            break
        lines.append(t)
        used += len(t)
    return f"{VERT[row['v']]}. Назвал ли покупатель свою цену?", "\n".join(reversed(lines))


class Scorer(nn.Module):
    def __init__(self, cfg, n_tokens, marker_ids):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(cfg["path"], revision=cfg.get("rev", "main"))
        if n_tokens > self.encoder.get_input_embeddings().num_embeddings:
            self.encoder.resize_token_embeddings(n_tokens)
        self.marker_ids = list(marker_ids)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * (1 + len(self.marker_ids)), 1)
        self.aux = nn.Linear(hidden, 1) if cfg.get("aux") else None

    def forward(self, x, m):
        states = self.encoder(input_ids=x, attention_mask=m).last_hidden_state
        parts = [states[:, 0]]
        rows = torch.arange(len(states), device=states.device)
        for token in self.marker_ids:
            hit = x == token
            pos = torch.where(hit.any(1), hit.float().argmax(1), torch.zeros_like(rows))
            parts.append(states[rows, pos])
        main = self.head(self.dropout(torch.cat(parts, -1))).squeeze(-1).float()
        aux = self.aux(self.dropout(states[:, 0])).squeeze(-1).float() if self.aux is not None else None
        return main, aux


def encode_pairs(tok, firsts, seconds, max_len):
    out = []
    for i in range(0, len(firsts), 2000):
        enc = tok(firsts[i:i + 2000], seconds[i:i + 2000], truncation="only_second", max_length=max_len,
                  return_token_type_ids=False, return_attention_mask=False)
        out += [np.asarray(x, dtype=np.int32) for x in enc["input_ids"]]
    return out


def cross_run(data, cands, fit_chats, predict_chats, cfg):
    """data: chat_id -> {v, ms, y}; cands: DataFrame кандидатов. Возвращает оценки для predict_chats."""
    task = cfg["task"]
    tok = load_tok(cfg)
    tok.truncation_side = "left"
    marker_ids = []
    if task != "chat":
        tok.add_tokens(MARKERS, special_tokens=True)
        marker_ids = tok.convert_tokens_to_ids(MARKERS)
    before, after = cfg.get("before", 4), cfg.get("after", 2)

    def build(chats, with_labels):
        if task == "chat":
            pairs = [chat_pair(data[c]) for c in chats]
            ids = encode_pairs(tok, [p[0] for p in pairs], [p[1] for p in pairs], cfg["max_len"])
            y = np.array([data[c].get("y", "NONE") != "NONE" for c in chats], np.float32) if with_labels else None
            return ids, y, None, list(chats)
        sub = cands[cands.chat_id.isin(set(chats))]
        if with_labels:
            # положительные чаты без эталона среди кандидатов в обучение не берём
            has_hit = sub.groupby("chat_id").hit.transform("any")
            neg_chat = sub.chat_id.map(lambda c: data[c].get("y", "NONE") == "NONE")
            sub = sub[has_hit | neg_chat]
        pairs = [candidate_pair(data[r.chat_id], (r.msg_i, r.start, r.end, r.raw), before, after) for r in sub.itertuples()]
        ids = encode_pairs(tok, [p[0] for p in pairs], [p[1] for p in pairs], cfg["max_len"])
        for i, x in enumerate(ids):
            if all(t in x for t in marker_ids):
                continue
            a, text = pairs[i]
            lo, hi = text.find(MARKERS[0]), text.find(MARKERS[1]) + len(MARKERS[1])
            if lo < 0 or hi <= lo:
                raise ValueError("Не нашёл маркер в тексте")
            for radius in (160, 80, 40, 0):
                shorter = text[max(0,lo-radius):hi+radius]
                retry = encode_pairs(tok, [a], [shorter], cfg["max_len"])[0]
                if all(t in retry for t in marker_ids):
                    ids[i] = retry
                    break
            else:
                raise ValueError("Кандидат не помещается в окно")
        y = sub.hit.to_numpy().astype(np.float32) if with_labels else None
        ychat = sub.chat_id.map(lambda c: data[c].get("y", "NONE") != "NONE").to_numpy().astype(np.float32) if with_labels else None
        return ids, y, ychat, sub.index.to_numpy()

    tr_ids, y, ychat, _ = build(fit_chats, True)
    pr_ids, _, _, keys = build(predict_chats, False)
    lost = 0.0  # наличие обоих маркеров проверено при сборке каждой пары
    print(cfg["name"], "обучение", len(tr_ids), "предсказание", len(pr_ids), "маркер обрезан", round(lost, 4), flush=True)
    torch.manual_seed(cfg["seed"])
    net = Scorer(cfg, len(tok), marker_ids).to(DEVICE)
    batch, acc = cfg["batch"], cfg["accum"]
    steps = math.ceil(math.ceil(len(tr_ids) / batch) / acc) * cfg["epochs"]
    scaler, step = optimization(net, steps, cfg["lr"])
    yt, yct = torch.tensor(y), (torch.tensor(ychat) if ychat is not None else None)
    losses, skipped = [], 0
    lengths = [len(x) for x in tr_ids]
    for epoch in range(cfg["epochs"]):
        net.train()
        order = groups_by_length(lengths, batch, cfg["seed"] + epoch)
        hist = []
        for k, idx in enumerate(order):
            x, m = pack_tokens([tr_ids[i] for i in idx], tok.pad_token_id)
            ti = torch.as_tensor(idx)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
                main, aux = net(x, m)
            loss = F.binary_cross_entropy_with_logits(main, yt[ti].to(DEVICE))
            if aux is not None and yct is not None:
                loss = loss + cfg["aux"] * F.binary_cross_entropy_with_logits(aux, yct[ti].to(DEVICE))
            size = min(acc, len(order) - (k // acc) * acc)
            scaler.scale(loss / size).backward()
            if (k + 1) % acc == 0 or k + 1 == len(order):
                skipped += step()
            hist.append(loss.detach())
        avg = float(torch.stack(hist).mean())
        if not math.isfinite(avg):
            raise ValueError("loss не конечен")
        losses.append(round(avg, 5))
        print(cfg["name"], "эпоха", epoch + 1, losses[-1], flush=True)
    if skipped >= steps:
        raise ValueError("Нет успешных обновлений весов")
    net.eval()
    score = np.zeros(len(pr_ids), np.float32)
    aux_score = np.zeros(len(pr_ids), np.float32) if net.aux is not None else None
    with torch.inference_mode():
        for idx in groups_by_length([len(x) for x in pr_ids], batch * 2):
            x, m = pack_tokens([pr_ids[i] for i in idx], tok.pad_token_id)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
                main, aux = net(x, m)
            score[idx] = main.cpu().numpy()
            if aux_score is not None:
                aux_score[idx] = aux.cpu().numpy()
    out = {"keys": np.asarray(keys), "score": score, "aux": aux_score}
    return out, {"losses": losses, "skipped": skipped, "train_rows": len(tr_ids), "predict_rows": len(pr_ids), "marker_lost": lost}
