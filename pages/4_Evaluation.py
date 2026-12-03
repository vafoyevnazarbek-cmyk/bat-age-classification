import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src import app_utils as au
from src import bat_pipeline as bp

au.page_setup("Model Evaluation")
cfg, df, report, S = au.get_prepared()
trained = au.get_trained()

if not trained:
    st.info("No models trained in this session yet. Go to **Model Training** first.")
    if bp.TEST_METRICS_PATH.exists():
        st.subheader("Final test-set results from the notebook")
        st.dataframe(pd.read_csv(bp.TEST_METRICS_PATH).round(3), hide_index=True, width="stretch")
    st.stop()

which = st.radio("Evaluate on", ["Validation set", "Test set"], horizontal=True)
if which == "Test set":
    st.warning("Use the test set only for the final comparison; tuning on it inflates the score.")
X, y = (S["X_val"], S["y_val"]) if which == "Validation set" else (S["X_test"], S["y_test"])
chosen = st.multiselect("Models", list(trained), default=list(trained))
thr = st.slider("Decision threshold for 'juvenile'", 0.05, 0.95, 0.5, 0.05)

probas = {n: trained[n]["pipe"].predict_proba(X)[:, 1] for n in chosen}
if chosen:
    tbl = pd.DataFrame({n: bp.compute_metrics(y, p, thr) for n, p in probas.items()}).T.round(3)
    st.dataframe(tbl, width="stretch")
    st.caption("Precision: of predicted juveniles, how many are right. Recall: of real juveniles, how many are found. "
               "F1 balances both. ROC-AUC / PR-AUC are threshold-free; PR-AUC is more informative for a rare class. "
               "Accuracy is misleading here because 79% of bats are adults.")
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p); ax.plot(fpr, tpr, label=n)
    ax.plot([0, 1], [0, 1], "k--"); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC"); ax.legend()
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for n, p in probas.items():
        pr, rc, _ = precision_recall_curve(y, p); ax.plot(rc, pr, label=n)
    ax.axhline(y.mean(), color="k", ls="--"); ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall"); ax.legend()
    c2.pyplot(fig)

    pick = st.selectbox("Confusion matrix and importance for", chosen)
    pred = (probas[pick] >= thr).astype(int)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(confusion_matrix(y, pred), annot=True, fmt="d", cmap="Blues", xticklabels=bp.CLASS_NAMES, yticklabels=bp.CLASS_NAMES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual")
    st.pyplot(fig)

    pipe = trained[pick]["pipe"]; model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    imp = getattr(model, "feature_importances_", None)
    if imp is None and hasattr(model, "coef_"):
        imp = np.abs(model.coef_[0])
    if imp is not None:
        s = pd.Series(imp, index=names).sort_values().tail(12)
        st.bar_chart(s)
        st.caption("Impurity-based importances can favour correlated features; the notebook cross-checks with permutation importance.")
