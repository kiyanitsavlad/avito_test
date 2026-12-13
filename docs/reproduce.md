# Воспроизведение

## Данные и окружение

Положи `train.csv`, `val.csv`, `test.csv` из задания в `data/` или передавай путь к ZIP с ними. Код проверяет SHA-256 файлов (`EXPECTED_SHA` в [`data.py`](../src/avito_price/data.py)). С другой версией данных фолды и сохранённые оценки не совпадут.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # ядро: numpy, pandas, scikit-learn, pytest (или pip install -e .)
pytest -q                          # тесты на синтетических примерах, данные не нужны
python scripts/candidates_report.py --data data/
```

GPU-ноутбуки обучались на Kaggle: 2×T4, Python 3.13, torch 2.11. Версии пакетов — в [requirements-gpu.txt](../requirements-gpu.txt).

## Путь 1. Ответ LR5 из сохранённых оценок G6 (CPU, секунды)

```bash
python scripts/train_lr5.py --data data/ --g6 artifacts/g6_candidate_scores.csv.gz --out answer_lr5.csv --val-out val_lr5.csv
# OOF 0.87993 | val 0.90960; 3 349 строк, 1 222 цены; файл побайтово равен отправке 2 (Stepik 0,90697)
```

`artifacts/g6_candidate_scores.csv.gz` — таблица кандидатов из прогона ноутбука 06: координаты и OOF-оценки моделей, без текстов. Чтобы получить её заново, запусти [06_g6](../notebooks/06_g6_stack_g4_g5.ipynb) на Kaggle (~2 ч) и передай скрипту выходной `avito_g6_full.zip` вместо CSV.

## Путь 2. Итоговый ответ (Stepik 0,90835)

1. Kaggle → New Notebook → Import [08_g8_final_routing.ipynb](../notebooks/08_g8_final_routing.ipynb).
2. Input: датасет с исходными CSV и датасет с `artifacts/avito_g8_cache.npz`. Ноутбук найдёт оба сам.
3. Settings: GPU T4 ×2, Internet On. Run All, бюджет 250 минут (меняется в первой ячейке).

   Этапы: на CPU контроль LR5 и TRX, бустинги, выбор по вертикалям; на GPU RuBERT-указатель (5 фолдов), LoRA Qwen3-1.7B (5 фолдов), судья Qwen3.6-35B-A3B через llama.cpp. Без GPU профиль `cpu` даёт вариант `G8_CPU`.
4. Скачай `avito_g8_full.zip` и собери ответ:
   ```bash
   python scripts/build_final_answer.py avito_g8_full.zip --out answer.csv --test data/test.csv --new-run
   python scripts/check_answer.py --data data/ --answer answer.csv
   ```

Скрипт берёт `G8_stable` (Товары — CatBoost, Транспорт — стек G7 с правками трудных чатов при согласии судьи) и подставляет LR5 в Недвижимости. Решение по Недвижимости принято по баллам Stepik отправок 2 и 3.

С архивом исходного прогона (без `--new-run`) ответ побайтово равен отправке 4: SHA-256 `417e669faf95fcdc4dd2f36d824ec4510a13723d26b4635fdea65fc1c8ef1537`. В новом прогоне LoRA и судья на GPU недетерминированы, поэтому возможны отличия в единичных чатах Транспорта.

## Путь 3. С нуля, все нейросети

| Шаг | Ноутбук / скрипт | Вход | Выход | Время на 2×T4 |
|---|---|---|---|---|
| 1 | [04_g4](../notebooks/04_g4_candidate_encoders_stack.ipynb) (необязательно) | данные | `g4_results.zip`: состояния B5 для сравнения | ~3 ч |
| 2 | [06_g6](../notebooks/06_g6_stack_g4_g5.ipynb) | данные | `avito_g6_full.zip`: Q2, N3, JL, JM, CR по фолдам | ~2 ч |
| 3 | [scripts/train_lr5.py](../scripts/train_lr5.py) | данные, G6 | ответ LR5 | секунды |
| 4 | [07_g7](../notebooks/07_g7_big_run.ipynb) | данные, G6 (кеш фолдов), G4 по желанию | `avito_g7_full.zip`: ещё 11 моделей, стеки, разбор | ~7 ч |
| 5 | [08_g8](../notebooks/08_g8_final_routing.ipynb) | данные, `ARCHIVES = (G6, G7)` вместо кеша | `avito_g8_full.zip` и `avito_g8_cache.npz` | до 4 ч |
| 6 | [scripts/build_final_answer.py](../scripts/build_final_answer.py) `--new-run` | G8 | `answer.csv` | секунды |

**Важно для шага 5.** Ноутбук 08 проверяет, что архивы G6 и G7 — те самые, на которых выбраны правила по вертикалям: имена прогонов в `pack_sources` (раздел 2), число кандидатов 38 053 (раздел 2) и контрольные метрики LR5 и TRX (раздел 3). На новых прогонах G6 и G7 эти проверки нужно ослабить: обучение на GPU не повторяется бит в бит, и числа будут немного другими. Так задумано: правила выбора привязаны к конкретным оценкам.

Ноутбуки G1–G3, G5 и G9 — история поиска. На итоговый ответ они не влияют: G6 сам обучает свои Q2 и N3.

На Kaggle при желании можно добавить Secret `WANDB_API_KEY`: в W&B уходят только числа и конфигурации, без текстов. Ноутбуки 06–08 кешируют каждый фолд. Если подключить Output оборвавшегося прогона как Input, расчёт продолжится с места обрыва.

## Проверки G6 и G7 на CPU

[analysis/](../analysis) — независимые проверки готовых прогонов без переобучения нейросетей: повтор порогов и метрик, переобучение LR5 со сверкой со второй отправкой, парные интервалы, потолки, разбор ошибок. Нужны архивы прогонов G4, G6 и G7, см. [analysis/README.md](../analysis/README.md).

## Оценка своих прогнозов

```bash
python scripts/evaluate.py --data data/ --pred my_val.csv                    # P, T, C, F1 по вертикалям
python scripts/evaluate.py --data data/ --pred my_val.csv --ref val_lr5.csv  # + парный бутстреп
python scripts/stepik_breakdown.py --data data/ --scores results/stepik_submissions.csv --answers submissions/
```
