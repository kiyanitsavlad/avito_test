import numpy as np
import pandas as pd

from avito_price.metrics import boot_delta, counts, macro, per_vertical, report, states_of


def test_states_cover_all_cases():
    pred = ["NONE", "500", "NONE", "700", "500"]
    gold = ["NONE", "NONE", "500", "500", "500"]
    assert states_of(pred, gold).tolist() == [0, 1, 2, 3, 4]


def test_wrong_string_counts_twice():
    p, t, c = counts([3]).sum(0)
    assert (p, t, c) == (1, 1, 0)


def test_f1_matches_formula():
    # P = 3, T = 3, C = 2 -> F1 = 4/6
    s = states_of(["10", "20", "30", "NONE"], ["10", "20", "99", "NONE"])
    vert = ["Goods"] * 4
    assert abs(per_vertical(s, vert)["Goods"] - 4 / 6) < 1e-12


def test_macro_is_mean_of_verticals():
    verts = ["Goods", "Transport", "Realty", "Services"]
    s = np.array([4, 4, 2, 1])
    # Goods 1, Transport 1, Realty 0 (T=1, C=0), Services 0 (P=1, C=0)
    assert macro(s, verts) == 0.5


def test_exact_match_is_character_level():
    assert states_of(["3000 руб"], ["3000 руб."]).tolist() == [3]


def test_report_has_macro_row():
    pred = pd.Series(["1", "NONE", "2", "3"])
    gold = pd.Series(["1", "NONE", "NONE", "3"])
    vert = pd.Series(["Goods", "Transport", "Realty", "Services"])
    r = report(pred, gold, vert)
    assert r.loc["macro", "extra"] == 1
    assert abs(r.loc["macro", "F1"] - np.mean([1, 0, 0, 1])) < 1e-12


def test_bootstrap_identical_models_zero_delta():
    rng = np.random.default_rng(0)
    vert = np.array(["Goods", "Transport", "Realty", "Services"] * 50)
    s = rng.choice([0, 1, 2, 3, 4], size=len(vert))
    r = boot_delta(s, s, vert, n=200)
    assert r["delta"] == 0 and r["lo"] == 0 and r["hi"] == 0 and r["fixed"] == r["broken"] == 0


def test_bootstrap_detects_clear_gain():
    vert = np.array(["Goods", "Transport", "Realty", "Services"] * 100)
    ref = np.full(len(vert), 2)        # всё пропущено
    new = np.full(len(vert), 4)        # всё верно
    r = boot_delta(ref, new, vert, n=200)
    assert r["delta"] == 1 and r["lo"] > 0.9 and r["fixed"] == len(vert)
