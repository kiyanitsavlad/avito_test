import math, random
import numpy as np
import torch
from torch.nn import functional as F
from av5_common import CUDA, DEVICE, load_tok, groups_by_length, optimization, pack_tokens
from av5_prompts import LETTERS, SHORT, user_text


def causal_inputs(rows, tok, cfg):
    letters = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in letters) and len({x[0] for x in letters}) == len(letters)
    letter_ids = [x[0] for x in letters]
    train, test = [], []
    misses = 0
    prompts = []
    for r in rows:
        opts = r["opts"]
        if not opts:
            continue
        y = r.get("y")
        if y and y != "NONE" and y not in opts:
            misses += 1
            continue
        ans = 0 if not y or y == "NONE" else list(opts).index(y) + 1
        prompts.append((r, ans))
    fit = [x for x in prompts if "y" in x[0]]
    if cfg["n_train"] and len(fit) > cfg["n_train"]:
        from sklearn.model_selection import train_test_split

        strata = [r["v"] + str(ans > 0) for r, ans in fit]
        try:
            fit = train_test_split(fit, train_size=cfg["n_train"], stratify=strata, random_state=cfg["seed"])[
                0
            ]
        except ValueError:
            fit = random.Random(cfg["seed"]).sample(fit, cfg["n_train"])
    todo = fit + [x for x in prompts if "y" not in x[0]]
    clipped = 0
    for r, ans in todo:
        for chars in [1300, 850, 500, 240, 100, 30]:
            messages = [{"role": "system", "content": SHORT}, {"role": "user", "content": user_text(r, chars)}]
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = tok.encode(rendered, add_special_tokens=False)
            if len(ids) <= cfg["length"]:
                break
        if chars < 1300:
            clipped += 1
        if len(ids) > cfg["length"]:
            # Список вариантов и начало ответа должны сохраниться.
            ids = ids[-cfg["length"] :]
        row = (r["i"], np.asarray(ids, np.int32), ans, list(r["opts"].values()))
        (train if "y" in r else test).append(row)
    return (
        train,
        test,
        letter_ids,
        dict(train_chats=len(train), inference_chats=len(test), not_in_options=misses, shortened=clipped),
    )


def lora_run(rows, cfg):
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training

    tok = load_tok(cfg)
    train, test, letter_ids, stats = causal_inputs(rows, tok, cfg)
    nf4 = cfg["nf4"] and CUDA
    opts = {"torch_dtype": torch.float16 if CUDA else torch.float32}
    if CUDA:
        opts.update(device_map={"": 0}, attn_implementation="sdpa")
    if nf4:
        from transformers import BitsAndBytesConfig

        opts["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(cfg["path"], **opts)
    model.config.use_cache = False
    if nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if CUDA:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter = LoraConfig(
        r=cfg["rank"],
        lora_alpha=cfg["rank"] * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, adapter)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    stats.update(nf4=nf4, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("LoRA", stats, flush=True)
    label_ids = torch.tensor(letter_ids, device=DEVICE)

    def forward(data, training):
        x, m = pack_tokens([r[1] for r in data], tok.pad_token_id)
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=CUDA):
            # Адаптеры внедрены в attention. В словарь проецируется только последняя позиция.
            core = model.get_base_model()
            states = core.model(input_ids=x, attention_mask=m, use_cache=False).last_hidden_state
            last = states[torch.arange(len(x), device=DEVICE), m.sum(1) - 1]
            logits = core.get_output_embeddings()(last).float()
        if training:
            target = label_ids[torch.tensor([r[2] for r in data], device=DEVICE)]
            return F.cross_entropy(logits, target)
        return logits.index_select(1, label_ids)

    @torch.no_grad()
    def predict():
        model.eval()
        scores = {}
        for idx in groups_by_length(test, max(1, cfg["batch"] * 2)):
            data = [test[i] for i in idx]
            mat = forward(data, False).cpu().numpy()
            for (i, _, _, locs), z in zip(data, mat):
                scores[i] = [(*loc, float(z[j + 1] - z[0])) for j, loc in enumerate(locs)]
        return scores

    # LoRA B инициализируется нулями. Явно выключаем адаптер для парного сравнения.
    with model.disable_adapter():
        base = predict()
    acc = cfg["accum"]
    total = math.ceil(math.ceil(len(train) / cfg["batch"]) / acc) * cfg["epochs"]
    scaler, step = optimization(model, total, cfg["lr"])
    losses, skipped = [], 0
    for ep in range(cfg["epochs"]):
        model.train()
        order = groups_by_length(train, cfg["batch"], cfg["seed"] + ep)
        history = []
        for j, idx in enumerate(order):
            group = [train[i] for i in idx]
            loss = forward(group, True)
            size = min(acc, len(order) - (j // acc) * acc)
            scaler.scale(loss / size).backward()
            if (j + 1) % acc == 0 or j + 1 == len(order):
                skipped += step()
            history.append(loss.detach())
            if (j + 1) % 300 == 0:
                print(
                    "LoRA",
                    ep + 1,
                    j + 1,
                    "из",
                    len(order),
                    round(float(torch.stack(history[-100:]).mean()), 4),
                    flush=True,
                )
        avg = float(torch.stack(history).mean())
        if not math.isfinite(avg):
            raise ValueError("Неконечный loss LoRA")
        losses.append(avg)
    if skipped >= total:
        raise ValueError("Нет успешных обновлений LoRA")
    stats.update(losses=losses, skipped=skipped)
    tuned = predict()
    model.save_pretrained(cfg["adapter"], safe_serialization=True)
    tok.save_pretrained(cfg["adapter"])
    return {"L0_base": base, "L1_adapter": tuned}, stats
