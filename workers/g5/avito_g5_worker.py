import sys, json, time, random, gc, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from av5_common import CUDA, DEVICE, clean, emit
from av5_span import span_run
from av5_lora import lora_run


def gliner_run(rows, cfg):
    from gliner import GLiNER

    ner = GLiNER.from_pretrained(cfg["path"]).to(DEVICE)
    ner.eval()
    work = []
    for r in rows:
        if "y" in r:
            continue
        for m, item in enumerate(r["ms"]):
            if item["side"]:
                continue
            t = clean(item["text"])
            for a in range(0, len(t), 540):
                s = t[a : a + 640]
                if s.strip():
                    work.append((r["i"], m, a, s))
                if a + 640 >= len(t):
                    break
    results = defaultdict(list)
    for k in range(0, len(work), cfg["batch"]):
        group = work[k : k + cfg["batch"]]
        seq = ner.batch_predict_entities(
            [r[3] for r in group], ["price", "budget", "amount of money"], threshold=0.18
        )
        for (i, m, a, _), entities in zip(group, seq):
            for hit in entities:
                results[i].append((m, a + int(hit["start"]), a + int(hit["end"]), float(hit["score"])))
    return {cfg["name"]: dict(results)}, {"messages": len(work)}


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    rows = json.loads(Path(job["input"]).read_text())
    cfg = job["cfg"]
    started = time.time()
    if CUDA:
        print("GPU", torch.cuda.get_device_name(0), flush=True)
    for attempt in range(4):
        try:
            torch.manual_seed(cfg["seed"])
            np.random.seed(cfg["seed"])
            random.seed(cfg["seed"])
            run = {"lora": lora_run, "gliner": gliner_run}.get(cfg["kind"], span_run)
            out, stats = run(rows, cfg)
            stats.update(batch=cfg["batch"], accum=cfg["accum"], attempt=attempt + 1)
            if CUDA:
                stats["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
            emit(out, job["key"], job["paths"], stats, started)
            return
        except torch.cuda.OutOfMemoryError:
            if attempt == 3 or cfg["batch"] == 1:
                raise
            eff = cfg["batch"] * cfg["accum"]
            cfg["batch"] = max(1, cfg["batch"] // 2)
            cfg["accum"] = math.ceil(eff / cfg["batch"])
            print("OOM, повтор с batch", cfg["batch"], flush=True)
        except Exception as exc:
            if cfg["kind"] == "lora" and cfg["nf4"] and attempt < 3:
                print("NF4 не удалось запустить", type(exc).__name__, "пробую LoRA FP16", flush=True)
                cfg["nf4"] = False
                cfg["batch"] = 1
                cfg["accum"] = 8
            else:
                raise
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()
    raise RuntimeError("Лимит попыток")


if __name__ == "__main__":
    main()
