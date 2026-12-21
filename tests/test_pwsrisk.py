from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pwsrisk import data, features, model


# ---------------------------------------------------------------- parsing
def test_parse_renames_echo_columns():
    csv = ('"PWSName","PWSId","StateCode","PWSTypeCode","PrimarySourceCode",'
           '"PopulationServedCount","PWSActivityCode","OwnerTypeCode","SDWA3yrComplQtrsHistory"\n'
           '"CITY OF ALPHA","TX0000001","TX","CWS","SW","50000","A","L","__VV________U"\n')
    frame = data.parse(csv)
    assert list(frame.columns) == data.NAMES
    assert frame.loc[0, "history"] == "__VV________U"
    assert frame.loc[0, "population"] == "50000"      # kept as text until features are built


# ---------------------------------------------------------------- features
def test_history_is_split_into_known_and_following_quarters():
    #          known 8    | next 4 | extra
    history = "__VV_S_V" + "____" + "U"
    f = features.history_features(history)
    assert f["violations_earlier_year"] == 2          # __VV
    assert f["violations_recent_year"] == 2           # _S_V
    assert f["quarters_significant"] == 1
    assert f["in_violation_last_quarter"] == 1
    assert features.target(history) == 0.0


def test_target_uses_only_the_following_year():
    assert features.target("________" + "__V_") == 1.0
    assert features.target("VVVVVVVV" + "____") == 0.0
    assert features.target("________" + "_S__") == 1.0
    assert features.target("________" + "UUUU") is None      # cannot be told
    assert features.target("________" + "_U__") == 0.0
    assert features.target("____") is None                   # too short


def test_features_do_not_see_the_future():
    """Changing quarters 9-13 must not change any feature."""
    a = features.history_features("_V__V___" + "____" + "_")
    b = features.history_features("_V__V___" + "VVSS" + "V")
    assert a == b
    assert a["violations_recent_year"] == 1 and a["violations_earlier_year"] == 1


def test_clean_history_has_no_violation_features():
    f = features.history_features("_" * 12)
    assert all(value == 0 for value in f.values())


def _systems(n=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        prone = rng.random() < 0.25                      # some systems violate habitually
        rate = 0.5 if prone else 0.04
        history = "".join("V" if rng.random() < rate else "_" for _ in range(12)) + "U"
        rows.append({
            "pws_name": f"System {i}", "pwsid": f"{'AB'[i % 2]}{i:07d}", "state": "AB"[i % 2] * 2,
            "pws_type": rng.choice(["CWS", "TNCWS", "NTNCWS"]),
            "primary_source": rng.choice(["GW", "SW", "SWP", "GWP", "GU"]),
            "population": str(int(10 ** rng.uniform(1.5, 5))), "activity": "A",
            "owner_type": rng.choice(["P", "L"]), "history": history,
        })
    return pd.DataFrame(rows)


def test_build_drops_unusable_rows_and_encodes_attributes():
    systems = _systems(50)
    systems.loc[0, "history"] = "____"                    # too short
    systems.loc[1, "history"] = "________UUUU"            # outcome unknown
    systems.loc[2, ["pws_type", "primary_source", "owner_type", "population", "history"]] = [
        "CWS", "SWP", "P", "999", "_" * 12]
    X, y, info = features.build(systems)
    assert len(X) == len(y) == len(info) == 48
    assert list(X.columns) == features.FEATURES
    row = X[info["pwsid"] == systems.loc[2, "pwsid"]].iloc[0]
    assert row["is_community_system"] == 1 and row["surface_water"] == 1
    assert row["purchased_water"] == 1 and row["privately_owned"] == 1
    assert row["log10_population"] == pytest.approx(3.0)
    assert not X.isna().any().any()


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def fitted():
    X, y, info = features.build(_systems(1200, seed=1))
    return X, y, info, model.make_transparent().fit(X, y)


def test_explanation_adds_up_exactly(fitted):
    X, y, info, clf = fitted
    logistic = clf.named_steps["logisticregression"]
    for row in (0, 17, 400):
        exp = model.explain(clf, X, row, info.loc[row, "pwsid"])
        log_odds = np.log(exp.probability / (1 - exp.probability))
        assert exp.contributions.sum() + logistic.intercept_[0] == pytest.approx(log_odds, abs=1e-9)
        assert set(exp.contributions.index) == set(features.FEATURES)
        assert exp.contributions.abs().is_monotonic_decreasing


def test_explanation_text_names_the_drivers(fitted):
    X, y, info, clf = fitted
    worst = int(clf.predict_proba(X)[:, 1].argmax())
    text = model.explain(clf, X, worst, info.loc[worst, "pwsid"]).text()
    assert info.loc[worst, "pwsid"] in text
    assert "raises risk" in text
    assert "average system" in text


def test_capture_at_counts_violators_in_the_top_slice():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    score = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .1])
    assert model.capture_at(y, score, 0.10) == 0.5
    assert model.capture_at(y, score, 0.30) == 1.0


def test_leave_one_state_out_evaluation(fitted):
    X, y, info, _ = fitted
    result = model.evaluate_by_state(X, y, info["state"])
    assert result["states"] == ["AA", "BB"]
    overall = result["overall"]
    # history is informative in the synthetic data, so every method must beat chance
    for name in ("transparent", "benchmark", "rule_quarters_in_violation"):
        assert overall[name]["auc"] > 0.7
    assert 0 <= overall["transparent"]["brier"] <= 0.25
    assert sum(g["systems"] for g in result["calibration"]) == len(X)
    with pytest.raises(ValueError):
        model.evaluate_by_state(X, y, pd.Series(["AA"] * len(X)))


def test_coefficient_table_is_the_whole_model(fitted):
    X, y, info, clf = fitted
    table = model.coefficients(clf)
    assert len(table) == len(features.FEATURES)
    assert np.allclose(np.exp(table["log_odds_per_sd"]), table["odds_ratio_per_sd"])
    assert table["log_odds_per_sd"].abs().is_monotonic_decreasing
