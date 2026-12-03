import numpy as np
import pytest

from src import bat_pipeline as bp


@pytest.fixture(scope="module")
def prepared():
    raw = bp.load_raw()
    df, report = bp.clean(raw)
    df = bp.add_features(df)
    X, y = bp.make_xy(df)
    return raw, df, report, X, y


def test_raw_shape(prepared):
    raw = prepared[0]
    assert raw.shape == (30496, 18)
    assert raw.isnull().sum().sum() == 0


def test_cleaning_removes_duplicates_and_implausible(prepared):
    raw, df, report, *_ = prepared
    assert report["duplicates_removed"] == 461
    assert report["implausible_removed"] == 39
    assert len(df) == len(raw) - 461 - 39
    assert df["mass"].between(8, 32).all() and df["fa"].between(36, 56).all()


def test_features_have_no_missing_values(prepared):
    X = prepared[3]
    assert list(X.columns) == bp.NUM_FEATS + bp.CAT_FEATS
    assert X.isnull().sum().sum() == 0
    assert np.isfinite(X[bp.NUM_FEATS].to_numpy()).all()


def test_split_is_stratified_and_disjoint(prepared):
    X, y = prepared[3], prepared[4]
    s = bp.split_data(X, y)
    n = len(X)
    assert abs(len(s["X_test"]) / n - 0.2) < 0.01 and abs(len(s["X_val"]) / n - 0.2) < 0.01
    for part in ("y_train", "y_val", "y_test"):
        assert abs(s[part].mean() - y.mean()) < 0.005
    assert not (set(s["X_train"].index) & set(s["X_test"].index))
    assert not (set(s["X_train"].index) & set(s["X_val"].index))


@pytest.mark.parametrize("name", bp.MODEL_NAMES)
def test_each_model_trains_and_predicts_probabilities(prepared, name):
    X, y = prepared[3], prepared[4]
    s = bp.split_data(X, y)
    sub = s["X_train"].iloc[:3000], s["y_train"].iloc[:3000]
    params = {"n_estimators": 20} if name in ("Random Forest", "XGBoost") else {}
    pipe = bp.make_pipeline(name, params).fit(*sub)
    p = pipe.predict_proba(s["X_val"])[:, 1]
    assert p.shape[0] == len(s["X_val"]) and ((p >= 0) & (p <= 1)).all()
    assert bp.compute_metrics(s["y_val"], p)["ROC-AUC"] > 0.7


def test_saved_model_beats_chance(prepared):
    import joblib
    X, y = prepared[3], prepared[4]
    s = bp.split_data(X, y)
    saved = joblib.load(bp.MODEL_PATH)
    p = saved["model"].predict_proba(s["X_test"])[:, 1]
    assert bp.compute_metrics(s["y_test"], p)["ROC-AUC"] > 0.85


def test_build_input_row_matches_training_features():
    row = bp.build_input_row(17.0, 46.0, "female", "OH", 2015, 7, 15, 0, -82.0, 40.0)
    assert list(row.columns) == bp.NUM_FEATS + bp.CAT_FEATS
