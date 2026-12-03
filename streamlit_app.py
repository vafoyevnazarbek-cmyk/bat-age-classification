"""Home page of the multi-page Streamlit app (run: streamlit run streamlit_app.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src import app_utils as au
from src import bat_pipeline as bp

au.page_setup("Big Brown Bat Age Classification")
df = au.load_raw()

st.markdown(
    """
**Question:** can we predict whether a captured big brown bat (*Eptesicus fuscus*) is an **adult or a juvenile**
from its body measurements and capture context? Age structure is a key health indicator of bat populations
after white-nose syndrome (WNS).

**Data:** Simonis et al. (2022), *Big brown bat capture records before and after white-nose syndrome*, Dryad,
https://doi.org/10.5061/dryad.ngf1vhhvv (eastern USA, 1990-2020).
"""
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Captures (raw)", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("States", df["state"].nunique())
c4.metric("Juvenile share", f"{(df['age'] == 'juvenile').mean():.1%}")

st.subheader("How to use this app")
st.markdown(
    """
1. **Data Exploration** - structure, summary statistics, missing values, distributions, correlations.
2. **Preprocessing** - choose cleaning, scaling and split options; see their effect.
3. **Model Training** - train Logistic Regression, Decision Tree, Random Forest or XGBoost with your own hyperparameters.
4. **Evaluation** - compare models with precision, recall, F1, ROC-AUC, PR-AUC and confusion matrices.
5. **Predict** - classify a single bat with the model selected in the notebook.
6. **Dashboard** - interactive overview of the capture data.
"""
)

st.subheader("Final test-set results from the notebook")
if bp.TEST_METRICS_PATH.exists():
    st.dataframe(pd.read_csv(bp.TEST_METRICS_PATH).round(3), hide_index=True, width="stretch")
st.caption("Target: juvenile = positive class (about 21% of captures). Models and tuning are documented in the "
           "Jupyter notebook and the report.")
