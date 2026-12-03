import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src import app_utils as au
from src import bat_pipeline as bp

au.page_setup("Preprocessing Choices")
cfg = au.get_cfg()
raw = au.load_raw()

with st.form("prep"):
    c1, c2 = st.columns(2)
    drop_dup = c1.checkbox("Remove exact duplicate rows", cfg["drop_duplicates"])
    include_rep = c1.checkbox("Include `repstat` (reproductive status) - causes target leakage", cfg["include_repstat"])
    scaler = c1.selectbox("Numeric scaling", ["standard", "minmax", "none"], ["standard", "minmax", "none"].index(cfg["scaler"]))
    mass_rng = c2.slider("Plausible mass range (g)", 4.0, 45.0, (cfg["mass_min"], cfg["mass_max"]))
    fa_rng = c2.slider("Plausible forearm length range (mm)", 28.0, 65.0, (cfg["fa_min"], cfg["fa_max"]))
    test_size = c2.slider("Test share", 0.1, 0.3, cfg["test_size"], 0.05)
    val_size = c2.slider("Validation share", 0.1, 0.3, cfg["val_size"], 0.05)
    ok = st.form_submit_button("Apply preprocessing")

if ok:
    st.session_state["cfg"] = dict(drop_duplicates=drop_dup, mass_min=mass_rng[0], mass_max=mass_rng[1], fa_min=fa_rng[0],
                                   fa_max=fa_rng[1], scaler=scaler, include_repstat=include_rep, test_size=test_size,
                                   val_size=val_size)
    st.session_state["trained"] = {}          # models trained on old preprocessing are no longer valid
    cfg = st.session_state["cfg"]

cfg, df, report, splits = au.get_prepared()
st.subheader("Effect of the chosen options")
a, b, c, d = st.columns(4)
a.metric("Raw rows", f"{report['rows_raw']:,}")
b.metric("Duplicates removed", report["duplicates_removed"])
c.metric("Implausible removed", report["implausible_removed"])
d.metric("Rows kept", f"{report['rows_clean']:,}")
st.write("**Split sizes** - train", len(splits["y_train"]), "| validation", len(splits["y_val"]), "| test", len(splits["y_test"]),
         "| juvenile share", f"{splits['y_train'].mean():.3f} / {splits['y_val'].mean():.3f} / {splits['y_test'].mean():.3f}")

st.subheader("Outliers: IQR vs Z-score (before removing implausible values)")
base = raw.drop_duplicates()
out = pd.DataFrame({"IQR rule": bp.iqr_outlier_counts(base), "Z-score > 3": bp.zscore_outlier_counts(base)})
st.dataframe(out)
st.caption("Statistical outliers are not removed automatically: large pregnant females and small juveniles are real. "
           "Only physically implausible values (set with the sliders) are treated as errors.")

st.subheader("Scaling preview (mass)")
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
sns.histplot(df["mass"], kde=True, ax=ax[0]).set_title("Original")
sns.histplot(StandardScaler().fit_transform(df[["mass"]]).ravel(), kde=True, color="blue", ax=ax[1]).set_title("StandardScaler")
sns.histplot(MinMaxScaler().fit_transform(df[["mass"]]).ravel(), kde=True, color="red", ax=ax[2]).set_title("MinMaxScaler")
st.pyplot(fig)

st.subheader("Engineered features")
st.dataframe(df[["mass", "fa", "mass_fa_ratio", "bci", "doy", "doy_sin", "doy_cos", "sex_male"]].describe().T)
if cfg["include_repstat"]:
    st.warning("`repstat` is a leaky feature: juveniles are never pregnant or lactating. Expect inflated scores.")
