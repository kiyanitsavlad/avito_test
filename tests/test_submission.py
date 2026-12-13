import pandas as pd
import pytest

from avito_price.submission import check_answer, read_answer, write_answer


@pytest.fixture
def test_df():
    return pd.DataFrame(dict(chat_id=["007", "2"], messages=[[{"side": 0, "text": "отдадите за 900?"}],
                                                             [{"side": 1, "text": "цена 500"}, {"side": 0, "text": "ок"}]]))


def test_valid_answer_roundtrip(tmp_path, test_df):
    ans = pd.DataFrame(dict(chat_id=["007", "2"], target_price=["900", "NONE"]))
    path = write_answer(ans, tmp_path / "answer.csv", test_df)
    back = read_answer(path)
    assert back.index.tolist() == ["007", "2"]          # ведущие нули сохранились
    assert back.tolist() == ["900", "NONE"]
    assert not path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_price_from_seller_is_rejected(test_df):
    ans = pd.DataFrame(dict(chat_id=["007", "2"], target_price=["900", "500"]))
    with pytest.raises(AssertionError):
        check_answer(ans, test_df)


def test_order_must_match(test_df):
    ans = pd.DataFrame(dict(chat_id=["2", "007"], target_price=["NONE", "900"]))
    with pytest.raises(AssertionError):
        check_answer(ans, test_df)
