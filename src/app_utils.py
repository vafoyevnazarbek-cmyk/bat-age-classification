"""Streamlit helpers shared by all pages (caching, session state, layout)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

from src import bat_pipeline as bp

DEFAULT_CFG = {"drop_duplicates": True, "mass_min": 8.0, "mass_max": 32.0, "fa_min": 36.0, "fa_max": 56.0,
               "scaler": "standard", "include_repstat": False, "test_size": 0.2, "val_size": 0.2}


def page_setup(title: str, icon: str = "🦇"):
    st.set_page_config(page_title=f"{title} | Big brown bat ML", page_icon=icon, layout="wide")
    st.title(f"{icon} {title}")


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return bp.load_raw()


@st.cache_data(show_spinner=False)
def load_clean_featured() -> pd.DataFrame:
    """Dataset with the default cleaning + features (used by the dashboard and inference defaults)."""
    df, _ = bp.clean(bp.load_raw())
    return bp.add_features(df)


@st.cache_data(show_spinner="Preparing data...")
def prepare(cfg_items: tuple):
    """Apply the chosen preprocessing options and return the splits (cached per option set)."""
    cfg = dict(cfg_items)
    df, report = bp.clean(bp.load_raw(), cfg["drop_duplicates"], (cfg["mass_min"], cfg["mass_max"]),
                          (cfg["fa_min"], cfg["fa_max"]))
    df = bp.add_features(df)
    X, y = bp.make_xy(df, cfg["include_repstat"])
    splits = bp.split_data(X, y, cfg["test_size"], cfg["val_size"])
    return df, report, splits


def get_cfg() -> dict:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = dict(DEFAULT_CFG)
    return st.session_state["cfg"]


def get_prepared():
    cfg = get_cfg()
    return cfg, *prepare(tuple(sorted(cfg.items())))


def get_trained() -> dict:
    return st.session_state.setdefault("trained", {})


@st.cache_resource(show_spinner=False)
def load_saved_model():
    """Load the model saved by the notebook; fall back to retraining if the pickle cannot be read."""
    try:
        return joblib.load(bp.MODEL_PATH)
    except Exception:
        df, _ = bp.clean(bp.load_raw())
        df = bp.add_features(df)
        X, y = bp.make_xy(df)
        spw = (y == 0).sum() / (y == 1).sum()
        pipe = bp.make_pipeline("XGBoost", dict(n_estimators=400, learning_rate=0.1, max_depth=5), scale_pos_weight=spw)
        pipe.fit(X, y)
        return {"model": pipe, "name": "XGBoost (retrained)", "classes": bp.CLASS_NAMES}
