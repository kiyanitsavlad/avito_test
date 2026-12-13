"""Правила кандидатов на синтетических репликах (тексты придуманы для тестов)."""
import pandas as pd

from avito_price.candidates import build_candidates, core_digits, price_value


def chats(*rows):
    data = pd.DataFrame([dict(chat_id=str(i), vertical="Goods", messages=msgs, target=target) for i, (msgs, target) in enumerate(rows)])
    return data.set_index("chat_id", drop=False)


def raws(c, chat="0"):
    return set(c[c.chat_id == chat].raw)


def test_only_buyer_messages_are_used():
    c = build_candidates(chats(([{"side": 1, "text": "цена 5000"}, {"side": 0, "text": "отдадите за 4000?"}], "4000")))
    assert raws(c) == {"4000"}
    assert c.hit.all()


def test_scale_and_currency_variants():
    c = build_candidates(chats(([{"side": 0, "text": "могу 15к руб."}], "15к руб.")))
    assert {"15к руб.", "15к руб", "15"} <= raws(c)
    row = c[c.raw == "15к руб."].iloc[0]
    assert row.hit and row.amount == 15000


def test_words_and_millions():
    c = build_candidates(chats(([{"side": 0, "text": "дам полтора миллиона"}], "полтора миллиона"),
                               ([{"side": 0, "text": "готов на 2 млн"}], "2 млн")))
    assert "полтора миллиона" in raws(c, "0")
    assert c[(c.chat_id == "0") & c.hit].amount.iloc[0] == 1_500_000
    assert "2 млн" in raws(c, "1")


def test_positions_point_to_exact_substring():
    msgs = [{"side": 0, "text": "Здравствуйте"}, {"side": 1, "text": "да"}, {"side": 0, "text": "а за 1 200 заберу"}]
    c = build_candidates(chats((msgs, "1 200")))
    for r in c.itertuples():
        assert msgs[r.msg_i]["text"][r.start:r.end] == r.raw
    assert "1 200" in raws(c)


def test_helpers():
    assert price_value("1.450.000") == 1_450_000
    assert price_value("30т") == 30_000
    assert core_digits("1 450 руб") == "1450"
