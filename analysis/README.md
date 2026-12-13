# Независимые проверки прогонов G6 и G7

Скрипты работают на CPU по сохранённым архивам результатов и не переобучают нейросети. Нужны данные задания (ZIP) и архивы прогонов: `g4_results.zip`, `avito_g6_full.zip`, `avito_g7_full.zip`. Они хранятся отдельно от репозитория, потому что содержат прогнозы по чатам.

| Папка | Что делает |
|---|---|
| `g6_audit/audit_g6.py` | сверяет хеши, фолды и прогнозы G6; повторяет пороги; считает парный бутстреп к B5, потолки, разбор ошибок; обучает 7 вариантов второго уровня на CPU, в том числе **LR5** (логрегрессия на 5 оценках) |
| `g7_audit/audit_g7.py` | то же для G7 и 45 его вариантов; переобучает LR5 и сверяет с отправкой 2 (OOF 0,879929, val 0,909604); строит TRX; маршрутизация по вертикалям с повторным выбором по фолдам |
| `g7_audit/oracle_check.py` | сколько чатов исправимо выбором среди первых ответов всех моделей (оракул) |

```bash
pip install -r requirements.txt
python g6_audit/audit_g6.py --data data.zip --g4 g4_results.zip --g6 avito_g6_full.zip --output results_g6
cd g7_audit
python audit_g7.py --data data.zip --g4 g4_results.zip --g6 avito_g6_full.zip --g7 avito_g7_full.zip --out check
python oracle_check.py --data data.zip --g4 g4_results.zip --g6 avito_g6_full.zip --g7 avito_g7_full.zip --out check
```

Запускай без `python -O`: проверки сделаны через `assert`. Флаг `--review` у `audit_g7.py` пишет локальный список спорных `chat_id`, его не коммить.
