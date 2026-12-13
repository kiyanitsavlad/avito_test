# Совместное ранжирование по G4. У каждого кандидата своя пара маркеров и своя позиция в таблице.
import re, math
from collections import defaultdict
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from g6_common import DEVICE as device, CUDA as amp, load_tok

MARKERS = ["[ЦЕНА]", "[/ЦЕНА]"]
VERT_RU = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}
READABLE = [(r"<IMAGE>", "[фото]"), (r"<VOICE>", "[голосовое]"), (r"<VIDEO>", "[видео]"), (r"<URL[^<>]*>", "[ссылка]"),
            (r"<PHONE[^<>]*>", "[телефон]"), (r"<PERSON_NAME[^<>]*>", "[имя]"), (r"<ADDRESS[^<>]*>", "[адрес]"),
            (r"<GEO[^<>]*>", "[геометка]"), (r"<[^<>\n]{1,120}>", "[скрыто]"), (r"\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}", "")]

def readable(text):
    for pattern, repl in READABLE:
        text = re.sub(pattern, repl, text)
    return re.sub(r"\s+", " ", text).strip()

def role(m):
    return "Продавец: " if m["side"] else "Покупатель: "

def usable(c, part):
    ok = c.groupby("chat_id").hit.transform("any").to_numpy()
    return ok | part.target.reindex(c.chat_id).eq("NONE").to_numpy()

def mark_chat(messages, rows):
    """Фрагменты с общим началом получают разные пары открывающих и закрывающих маркеров."""
    events = defaultdict(list)
    for idx, msg, a, b in rows:
        events[msg].append((a, 1, -b, idx))
        events[msg].append((b, 0, -a, idx))
    opened, closed, lines = [], [], []
    for i, m in enumerate(messages):
        text = m["text"]
        start, parts = 0, []
        for pos, is_start, _, idx in sorted(events[i]):
            parts.append(text[start:pos])
            parts.append(" " + MARKERS[0 if is_start else 1] + " ")
            (opened if is_start else closed).append(idx)
            start = pos
        parts.append(text[start:])
        lines.append(role(m) + readable("".join(parts)))
    return "\n".join(lines), opened, closed

def joint_samples(tok, cfg, p, c, training):
    # Один проход по диалогу, все варианты соревнуются с NONE.
    meta = defaultdict(list)
    for i, cid, msg, a, b in c[["chat_id", "msg_i", "start", "end"]].itertuples():
        meta[cid].append((i, msg, a, b))
    tags = tok.convert_tokens_to_ids(MARKERS)
    labels = c.hit.to_numpy() if training else np.zeros(len(c), bool)
    ok = usable(c,p) if training else np.ones(len(c),bool)
    prefix = {v:tok.encode("Раздел " + name + ". Максимальная цена покупателя.", add_special_tokens=False)
              for v,name in VERT_RU.items()}
    keys = list(meta)
    for j in range(0,len(keys),256):
        group = keys[j:j+256]
        marked = [mark_chat(p.at[cid,"messages"],meta[cid]) for cid in group]
        all_ids = tok([a[0] for a in marked], add_special_tokens=False, truncation=False,
                      return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
        for cid, (_, op, cl), ids in zip(group, marked, all_ids):
            starts = [k for k,t in enumerate(ids) if t == tags[0]]
            ends = [k for k,t in enumerate(ids) if t == tags[1]]
            if len(starts)!=len(op) or len(ends)!=len(cl):
                raise ValueError("Токенизатор потерял маркеры фрагментов")
            finish = dict(zip(cl, ends))
            v = p.at[cid,"vertical"]
            pre = [tok.cls_token_id] + prefix[v] + [tok.sep_token_id]
            budget = cfg["max_len"] - len(pre) - 1
            k = 0
            while k < len(op):
                a, b, last = starts[k], finish[op[k]]+1, k+1
                while last < len(op) and max(b,finish[op[last]]+1) - a <= budget - 40:
                    b = max(b,finish[op[last]]+1)
                    last += 1
                if b-a > budget:
                    raise ValueError("Один фрагмент длиннее окна")
                lo = max(0, min(len(ids)-budget, a-int((budget-b+a)*.57)))
                window = pre + ids[lo:lo+budget] + [tok.sep_token_id]
                shift = len(pre)-lo
                items = [(op[t], starts[t]+shift, finish[op[t]]+shift, int(labels[op[t]]))
                         for t in range(k,last)]
                assert all(window[a_] == tags[0] and window[b_] == tags[1] for _,a_,b_,_ in items)
                fold = -1
                yield (np.asarray(window,dtype=np.int32), items, fold, bool(ok[op[k]]), 1.)
                k = last

class PriceModel(nn.Module):
    def __init__(self, cfg, n_tokens):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(cfg["path"], revision=cfg.get("rev", "main"))
        if n_tokens > self.encoder.get_input_embeddings().num_embeddings:
            self.encoder.resize_token_embeddings(n_tokens)
        h = self.encoder.config.hidden_size
        self.task = cfg["task"]
        self.head = nn.Sequential(nn.Dropout(.10), nn.Linear(h if self.task=="chat" else 3*h, 1))
        if self.task == "joint":
            self.none = nn.Linear(h, 1)

    def forward(self, x, mask, left, right):
        z = self.encoder(input_ids=x, attention_mask=mask).last_hidden_state
        cls = z[:,0]
        if self.task == "chat":
            return self.head(cls).float()
        rows = torch.arange(len(x), device=x.device)[:,None]
        h = torch.cat([cls[:,None,:].expand(-1,left.shape[1],-1), z[rows,left], z[rows,right]],dim=-1)
        logits = self.head(h).squeeze(-1).float()
        if self.task == "joint":
            logits = logits - self.none(cls).float()
        return logits

def pack(batch, pad):
    b = len(batch)
    n = max(len(r[1]) for r in batch)
    length = max(len(r[0]) for r in batch)
    x = np.full((b,length),pad,np.int64)
    mask = np.zeros_like(x)
    bounds = np.zeros((b,n,4),np.int64)
    bounds[:,:,0] = -1
    for i,(ids,pairs,*_) in enumerate(batch):
        x[i,:len(ids)] = ids
        mask[i,:len(ids)] = 1
        bounds[i,:len(pairs)] = pairs
    to = lambda a: torch.as_tensor(a,device=device)
    return (to(x),to(mask),to(bounds[:,:,1]),to(bounds[:,:,2])), to(bounds[:,:,3]).float(), bounds[:,:,0], to(bounds[:,:,0]>=0)

def objective(logits,y,valid,cfg):
    bce = F.binary_cross_entropy_with_logits(logits,y,reduction="none")
    bce = (bce * valid).sum(1) / valid.sum(1).clamp(min=1)
    if cfg["task"] != "joint":
        return bce
    # NONE имеет нулевой логит. Допускаем любое точное вхождение правильной строки.
    z = torch.cat([logits.masked_fill(~valid,-1e4), logits.new_zeros(len(logits),1)],dim=1)
    gold = (y > .5) & valid
    good = torch.cat([gold, ~gold.any(1,keepdim=True)],dim=1)
    rank_loss = torch.logsumexp(z,dim=1) - torch.logsumexp(z.masked_fill(~good,-1e4),dim=1)
    return rank_loss + cfg["aux"] * bce

@torch.no_grad()
def score(model, rows, pad, batch):
    model.eval()
    order = sorted(range(len(rows)), key=lambda i:len(rows[i][0]))
    ans, ids = [], []
    for j in range(0,len(order),batch):
        inp, _, indices, _ = pack([rows[k] for k in order[j:j+batch]],pad)
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=amp):
            logits = model(*inp)
        pred = logits.cpu().numpy()
        ans.extend(pred[indices>=0])
        ids.extend(indices[indices>=0])
    order = np.argsort(ids)
    return np.asarray(ids)[order], np.asarray(ans,np.float32)[order]

def joint_run(data, cands, fit_chats, predict_chats, cfg):
    tok = load_tok(cfg)
    tok.add_tokens(MARKERS, special_tokens=True)
    train_ids = set(fit_chats)
    p = pd.DataFrame.from_dict({c:{"messages":r["ms"],"vertical":r["v"],
                    "target":r.get("y","") if c in train_ids else ""} for c,r in data.items()}, orient="index")
    def build(chats, training):
        part = cands[cands.chat_id.isin(chats)]
        rows = list(joint_samples(tok, cfg, p, part.reset_index(drop=True), training))
        assert sorted(item[0] for row in rows for item in row[1]) == list(range(len(part)))
        return [r for r in rows if r[3]], part.index.to_numpy()
    tr, _ = build(fit_chats, True)
    hold, global_keys = build(predict_chats, False)
    batch, accum = cfg["batch"], cfg["accum"]
    pad, n_tokens = tok.pad_token_id, len(tok)
    print("Окон для обучения", len(tr), "для прогноза", len(hold), flush=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PriceModel(cfg, n_tokens).to(device)
    params = list(model.parameters())
    groups = [dict(params=[p for p in params if (p.ndim>1)==decay], weight_decay=.01 if decay else 0.)
              for decay in [True,False]]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    steps = math.ceil(math.ceil(len(tr)/batch)/accum) * cfg["epochs"]
    warm = max(1, round(steps*.06))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/warm, max(0.,(steps-i)/max(1,steps-warm))))
    scaler = torch.amp.GradScaler("cuda",enabled=amp)
    lengths = np.array([len(row[0]) for row in tr])
    skipped = 0
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        order = np.argsort(lengths + rng.uniform(0,24,len(tr)))
        batches = [order[i:i+batch] for i in range(0,len(order),batch)]
        rng.shuffle(batches)
        losses = []
        for i, idx in enumerate(batches):
            rows = [tr[t] for t in idx]
            inp, y, _, valid = pack(rows,pad)
            wt = torch.as_tensor([row[4] for row in rows],device=device,dtype=torch.float32)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(*inp)
            loss = (objective(logits,y,valid,cfg)*wt).mean()
            scale = min(accum,len(batches)-(i//accum)*accum)
            scaler.scale(loss/scale).backward()
            losses.append(loss.detach())
            if (i+1)%accum==0 or i+1==len(batches):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params,1.)
                old = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old:
                    scheduler.step()
                else:
                    skipped += 1
        avg = torch.stack(losses).mean().item()
        if not math.isfinite(avg):
            raise FloatingPointError("Неконечный loss")
        history.append(avg)
        print(cfg["name"], "epoch",epoch+1, "loss",round(avg,4),flush=True)
    del opt, scheduler, scaler
    if skipped >= steps:
        raise ValueError("Нет успешных обновлений весов")
    ids, values = score(model, hold, pad, min(48,batch*2))
    assert np.array_equal(ids, np.arange(len(global_keys))) and np.isfinite(values).all()
    return {"keys": global_keys, "score": values, "aux": None}, {
        "train_rows": len(tr), "predict_rows": len(hold), "skipped":skipped, "losses":history, "marker_lost":0.0}
