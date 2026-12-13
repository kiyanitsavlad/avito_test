# Данные

Переписки в репозиторий не входят. Положи сюда файлы задания:

```
data/train.csv   19 876 строк: chat_id, vertical, payload, target
data/val.csv      3 621 строка
data/test.csv     3 349 строк: chat_id, vertical, payload
```

`payload` — JSON-список сообщений `{"side": 0|1, "text": "..."}`; `side = 0` — покупатель. Код проверяет SHA-256 файлов, см. `EXPECTED_SHA` в `src/avito_price/data.py`.

Всё в этой папке, кроме README, исключено через `.gitignore`.
