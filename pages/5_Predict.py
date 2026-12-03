import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src import app_utils as au
from src import bat_pipeline as bp

au.page_setup("Predict: adult or juvenile?")
ref = au.load_clean_featured()
saved = au.load_saved_model()
trained = au.get_trained()

options = {f"Notebook model ({saved.get('name', 'saved')})": saved["model"]}
options.update({f"Trained in app: {n}": t["pipe"] for n, t in trained.items() if not au.get_cfg()["include_repstat"]})
choice = st.selectbox("Model", list(options))
model = options[choice]

c1, c2, c3 = st.columns(3)
mass = c1.number_input("Body mass (g)", 6.0, 40.0, 17.0, 0.5)
fa = c1.number_input("Forearm length (mm)", 30.0, 60.0, 46.0, 0.5)
sex = c1.selectbox("Sex", ["female", "male"])
state = c2.selectbox("State", sorted(ref["state"].unique()))
year = c2.number_input("Year", 1990, 2030, 2015)
month = c2.slider("Month", 3, 10, 7)
day = c3.slider("Day", 1, 31, 15)
sub = ref[ref["state"] == state]
years_pd = c3.slider("Years since white-nose fungus arrived in the county (negative = before)", -25, 15, 0)
st.caption(f"County centroid coordinates default to the median for {state} (site locations are masked in the data).")
lon, lat = float(sub["county_centroid_lon"].median()), float(sub["county_centroid_lat"].median())
thr = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05)

if st.button("Predict", type="primary"):
    try:
        row = bp.build_input_row(mass, fa, sex, state, year, month, min(day, 28 if month == 2 else 30 if month in (4, 6, 9) else 31),
                                 years_pd, lon, lat)
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Probability of juvenile", f"{p:.1%}")
        st.success("Prediction: **Juvenile**") if p >= thr else st.info("Prediction: **Adult**")
        st.progress(min(max(p, 0.0), 1.0))
    except Exception as e:  # invalid date etc.
        st.error(f"Could not predict: {e}")
st.caption("Model outputs support, but do not replace, expert field judgement. Trained on eastern-US captures, March-October.")
