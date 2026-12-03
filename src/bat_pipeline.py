"""Shared data / modelling code for the notebook logic and the Streamlit app.

The functions mirror the steps in ML_CW1_bat_age_classification.ipynb so the app
and the notebook always apply the same preprocessing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "SIMONIS_et_al_BigBrownBatData_Dryad.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
TEST_METRICS_PATH = ROOT / "models" / "test_metrics.csv"

RANDOM_STATE = 42
CLASS_NAMES = ["Adult", "Juvenile"]
NUM_FEATS = ["mass", "fa", "mass_fa_ratio", "bci", "doy", "doy_sin", "doy_cos", "year",
             "years_Pd", "county_centroid_lon", "county_centroid_lat", "sex_male"]
CAT_FEATS = ["state"]
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]


# ----------------------------------------------------------------------------- data
def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the Simonis et al. (2022) big brown bat capture records."""
    return pd.read_csv(path)


def iqr_outlier_counts(df: pd.DataFrame, cols=("mass", "fa")) -> pd.Series:
    sub = df[list(cols)]
    q1, q3 = sub.quantile(0.25), sub.quantile(0.75)
    iqr = q3 - q1
    return ((sub < q1 - 1.5 * iqr) | (sub > q3 + 1.5 * iqr)).sum()


def zscore_outlier_counts(df: pd.DataFrame, cols=("mass", "fa")) -> pd.Series:
    z = np.abs(stats.zscore(df[list(cols)]))
    return pd.Series((z > 3).sum(axis=0), index=list(cols))


def clean(df: pd.DataFrame, drop_duplicates: bool = True,
          mass_range=(8.0, 32.0), fa_range=(36.0, 56.0)) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and physically implausible mass / forearm values."""
    report = {"rows_raw": len(df)}
    out = df.drop_duplicates().reset_index(drop=True) if drop_duplicates else df.copy()
    report["duplicates_removed"] = len(df) - len(out)
    bad = ((out["mass"] < mass_range[0]) | (out["mass"] > mass_range[1]) |
           (out["fa"] < fa_range[0]) | (out["fa"] > fa_range[1]))
    report["implausible_removed"] = int(bad.sum())
    out = out[~bad].reset_index(drop=True)
    report["rows_clean"] = len(out)
    return out, report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering used in the notebook (Section 3, Task 4)."""
    out = df.copy()
    out["date"] = pd.to_datetime(dict(year=out.year, month=out.month, day=out.day))
    out["doy"] = out["date"].dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * out.doy / 365)
    out["doy_cos"] = np.cos(2 * np.pi * out.doy / 365)
    out["mass_fa_ratio"] = out.mass / out.fa
    out["bci"] = out.mass / (out.fa ** 3) * 1e4
    out["sex_male"] = (out.sex == "male").astype(int)
    return out


def make_xy(df: pd.DataFrame, include_repstat: bool = False):
    """Return features X and the binary target y (juvenile = 1)."""
    y = (df["age"] == "juvenile").astype(int)
    cat = CAT_FEATS + (["repstat"] if include_repstat else [])
    return df[NUM_FEATS + cat], y


def split_data(X, y, test_size=0.2, val_size=0.2, seed=RANDOM_STATE) -> dict:
    """Stratified train / validation / test split (default 60/20/20)."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), random_state=seed, stratify=y_tmp)
    return dict(X_train=X_train, X_val=X_val, X_test=X_test, y_train=y_train, y_val=y_val, y_test=y_test)


# -------------------------------------------------------------------------- modelling
def make_preprocessor(scaler: str = "standard", include_repstat: bool = False) -> ColumnTransformer:
    """ColumnTransformer: impute (+ scale) numeric columns, one-hot encode categorical ones."""
    scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scalers[scaler])])
    cat_cols = CAT_FEATS + (["repstat"] if include_repstat else [])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUM_FEATS), ("cat", categorical, cat_cols)])


def make_model(name: str, params: dict | None = None, scale_pos_weight: float = 3.77):
    """Create one of the four classifiers; class imbalance is handled as in the notebook."""
    p = dict(params or {})
    if name == "Logistic Regression":
        return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE, **p)
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE, **p)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, **p)
    if name == "XGBoost":
        return XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                             random_state=RANDOM_STATE, n_jobs=1, **p)
    raise ValueError(f"Unknown model: {name}")


def make_pipeline(name: str, params: dict | None = None, scaler: str = "standard",
                  include_repstat: bool = False, scale_pos_weight: float = 3.77) -> Pipeline:
    return Pipeline([("preprocessor", make_preprocessor(scaler, include_repstat)),
                     ("model", make_model(name, params, scale_pos_weight))])


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred),
            "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba)}


def build_input_row(mass, fa, sex, state, year, month, day, years_pd, lon, lat) -> pd.DataFrame:
    """Turn raw user inputs into the model's feature row (same engineering as training)."""
    doy = pd.Timestamp(year=int(year), month=int(month), day=int(day)).dayofyear
    row = {"mass": mass, "fa": fa, "mass_fa_ratio": mass / fa, "bci": mass / fa ** 3 * 1e4,
           "doy": doy, "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
           "year": year, "years_Pd": years_pd, "county_centroid_lon": lon, "county_centroid_lat": lat,
           "sex_male": int(sex == "male"), "state": state}
    return pd.DataFrame([row])[NUM_FEATS + CAT_FEATS]
