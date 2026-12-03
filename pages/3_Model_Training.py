import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import app_utils as au
from src import bat_pipeline as bp

au.page_setup("Model Training")
cfg, df, report, S = au.get_prepared()
trained = au.get_trained()
spw = float((S["y_train"] == 0).sum() / (S["y_train"] == 1).sum())
st.caption(f"Training rows: {len(S['y_train']):,} | scaler: {cfg['scaler']} | class weight handled automatically "
           f"(XGBoost scale_pos_weight = {spw:.2f}).")

name = st.selectbox("Algorithm", bp.MODEL_NAMES, index=3)
params = {}
if name == "Logistic Regression":
    params["C"] = st.select_slider("C (inverse regularisation strength)", [0.001, 0.01, 0.1, 1, 10, 100], 1)
    params["penalty"] = st.selectbox("penalty", ["l2", "l1"]); params["solver"] = "liblinear"
elif name == "Decision Tree":
    params["max_depth"] = st.slider("max_depth", 2, 25, 10)
    params["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 50, 20)
    params["criterion"] = st.selectbox("criterion", ["gini", "entropy"])
elif name == "Random Forest":
    params["n_estimators"] = st.slider("n_estimators", 50, 400, 100, 50)
    params["max_depth"] = st.slider("max_depth", 4, 30, 16)
    params["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 20, 2)
else:
    params["n_estimators"] = st.slider("n_estimators", 50, 600, 400, 50)
    params["learning_rate"] = st.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], 0.1)
    params["max_depth"] = st.slider("max_depth", 2, 10, 5)
do_cv = st.checkbox("Also run 3-fold stratified cross-validation (F1) on the training set", False)

if st.button("Train model", type="primary"):
    with st.spinner("Training..."):
        pipe = bp.make_pipeline(name, params, cfg["scaler"], cfg["include_repstat"], spw)
        pipe.fit(S["X_train"], S["y_train"])
        row = {"train": bp.compute_metrics(S["y_train"], pipe.predict_proba(S["X_train"])[:, 1]),
               "val": bp.compute_metrics(S["y_val"], pipe.predict_proba(S["X_val"])[:, 1])}
        if do_cv:
            cv = StratifiedKFold(3, shuffle=True, random_state=bp.RANDOM_STATE)
            scores = cross_val_score(bp.make_pipeline(name, params, cfg["scaler"], cfg["include_repstat"], spw),
                                     S["X_train"], S["y_train"], cv=cv, scoring="f1", n_jobs=1)
            row["cv"] = (scores.mean(), scores.std())
        trained[name] = {"pipe": pipe, "params": params, **row}
    st.success(f"{name} trained.")

if trained:
    st.subheader("Trained models (this session)")
    rows = []
    for n, t in trained.items():
        rows.append({"Model": n, "Train F1": t["train"]["F1"], "Validation F1": t["val"]["F1"],
                     "Validation ROC-AUC": t["val"]["ROC-AUC"], "Validation PR-AUC": t["val"]["PR-AUC"],
                     "CV F1 (mean)": t["cv"][0] if "cv" in t else None, "Params": str(t["params"])})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption("A large gap between train and validation F1 signals overfitting (typical for unlimited trees).")
else:
    st.info("Train at least one model, then open the **Evaluation** page.")
