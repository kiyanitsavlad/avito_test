# Запуск: python g6_worker.py job.json. Одна задача = одна модель на одном фолде.
# Задача читает общий файл с диалогами (и кандидатами), учится на fit, предсказывает predict, пишет результат атомарно.
import sys, json, time, random, gc, math, pickle
from pathlib import Path
import numpy as np
import torch
from g6_common import CUDA, write_atomic


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    cfg, started = job["cfg"], time.time()
    with open(job["data"], "rb") as f:
        data = pickle.load(f)
    fit, predict = job["fit"], job["predict"]
    if CUDA:
        print("GPU", torch.cuda.get_device_name(0), flush=True)
    for attempt in range(4):
        try:
            torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
            if cfg["kind"] == "span":
                from g6_span import span_run
                rows = [dict(i=c, v=data[c]["v"], ms=data[c]["ms"], y=data[c]["y"]) for c in fit]
                rows += [dict(i=c, v=data[c]["v"], ms=data[c]["ms"]) for c in predict]
                out, stats = span_run(rows, dict(cfg, kind=cfg["task"]))
            elif cfg["kind"] == "cross":
                if cfg["task"] == "joint":
                    from g6_joint import joint_run as cross_run
                else:
                    from g6_cross import cross_run
                cands = pd_read(job["cands"]) if job.get("cands") else None
                out, stats = cross_run(data, cands, fit, predict, cfg)
            elif cfg["kind"] == "lora":
                from g6_lora import lora_run
                opts = pd_read(job["opts"])
                rows = [dict(i=c, v=data[c]["v"], ms=data[c]["ms"], y=data[c]["y"], opts={o[0]: tuple(o[1:]) for o in opts.get(c, [])}) for c in fit]
                rows += [dict(i=c, v=data[c]["v"], ms=data[c]["ms"], opts={o[0]: tuple(o[1:]) for o in opts.get(c, [])}) for c in predict]
                out, stats = lora_run(rows, cfg)
            else:
                raise ValueError(cfg["kind"])
            stats.update(batch=cfg["batch"], accum=cfg["accum"], attempt=attempt + 1, sec=round(time.time() - started, 1))
            if CUDA:
                stats["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            write_atomic(job["out"], {"out": out, "stats": stats, "key": job["key"]})
            print("готово", json.dumps(stats, ensure_ascii=False), flush=True)
            return
        except torch.cuda.OutOfMemoryError:
            if attempt == 3 or cfg["batch"] == 1:
                raise
            eff = cfg["batch"] * cfg["accum"]
            cfg["batch"] = max(1, cfg["batch"] // 2)
            cfg["accum"] = math.ceil(eff / cfg["batch"])
            print("OOM, повтор с batch", cfg["batch"], "accum", cfg["accum"], flush=True)
        except Exception as exc:
            if cfg["kind"] == "lora" and cfg.get("nf4") and attempt < 3:
                print("NF4 не запустился:", type(exc).__name__, exc, "— пробую LoRA FP16", flush=True)
                cfg["nf4"], cfg["batch"], cfg["accum"] = False, 1, 8
            else:
                raise
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()
    raise RuntimeError("Лимит попыток")


def pd_read(path):
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    main()
