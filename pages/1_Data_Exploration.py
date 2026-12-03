import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

from src import app_utils as au

au.page_setup("Data Exploration")
df = au.load_raw()
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

t1, t2, t3, t4, t5 = st.tabs(["Overview", "Summary statistics", "Missing & duplicates", "Distributions", "Correlation"])

with t1:
    st.write(f"**Shape:** {df.shape[0]:,} rows x {df.shape[1]} columns")
    st.dataframe(df.head(20), width="stretch")
    st.write("**Column types**")
    st.dataframe(df.dtypes.astype(str).rename("dtype").to_frame(), width="stretch")
    st.caption("Why: checking shape and types first shows which columns are numeric, categorical or identifiers.")

with t2:
    st.dataframe(df.describe(include="all").T, width="stretch")
    st.caption("Mean, standard deviation (spread), quartiles and extremes for numeric columns; unique values and the "
               "most frequent value for text columns.")

with t3:
    miss = df.isnull().sum().rename("missing").to_frame()
    miss["% missing"] = (miss["missing"] / len(df) * 100).round(2)
    st.dataframe(miss, width="stretch")
    st.metric("Fully duplicated rows", int(df.duplicated().sum()))
    st.caption("No missing values. Exact duplicates may be real captures (no bat ID exists) but can leak between "
               "train and test, so the default pipeline removes them.")

with t4:
    col = st.selectbox("Feature", [c for c in num_cols if c not in ("month", "day")], index=num_cols.index("mass"))
    hue = st.selectbox("Colour by", [None, "age", "sex", "disease_time_step", "repstat"], index=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x=col, hue=hue, bins=50, stat="density", common_norm=False, ax=ax[0])
    sns.boxplot(data=df, x=hue, y=col, ax=ax[1]) if hue else sns.boxplot(data=df, y=col, ax=ax[1])
    st.pyplot(fig)
    c1, c2 = st.columns(2)
    cat = c1.selectbox("Categorical feature", [c for c in cat_cols if c not in ("site_mask",)], index=cat_cols.index("age") if "age" in cat_cols else 0)
    st.bar_chart(df[cat].value_counts())
    x, y = c2.columns(2)
    xs = x.selectbox("Scatter x", num_cols, index=num_cols.index("fa"))
    ys = y.selectbox("Scatter y", num_cols, index=num_cols.index("mass"))
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df.sample(5000, random_state=42), x=xs, y=ys, hue="age", alpha=0.4, s=12, ax=ax2)
    st.pyplot(fig2)

with t5:
    cols = st.multiselect("Columns", num_cols, default=["mass", "fa", "month", "day", "year", "years_Pd"])
    if len(cols) >= 2:
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        sns.heatmap(df[cols].assign(juvenile=(df.age == "juvenile").astype(int)).corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax3)
        st.pyplot(fig3)
    st.caption("Mass and forearm length are positively correlated; juveniles are lighter with shorter forearms.")
