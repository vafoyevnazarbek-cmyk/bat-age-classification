import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import streamlit as st

from src import app_utils as au

au.page_setup("Dashboard")
df = au.load_clean_featured()

st.sidebar.header("Filters")
states = st.sidebar.multiselect("State", sorted(df["state"].unique()), default=sorted(df["state"].unique()))
yr = st.sidebar.slider("Year", int(df.year.min()), int(df.year.max()), (int(df.year.min()), int(df.year.max())))
sexes = st.sidebar.multiselect("Sex", ["female", "male"], default=["female", "male"])
f = df[df["state"].isin(states) & df["year"].between(*yr) & df["sex"].isin(sexes)]

if f.empty:
    st.warning("No captures match the filters."); st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Captures", f"{len(f):,}")
k2.metric("Juvenile share", f"{(f.age == 'juvenile').mean():.1%}")
k3.metric("Mean mass (g)", f"{f.mass.mean():.1f}")
k4.metric("Mean forearm (mm)", f"{f.fa.mean():.1f}")
k5.metric("Sites", f"{f.site_mask.nunique():,}")

c1, c2 = st.columns(2)
yearly = f.groupby(["year", "age"]).size().reset_index(name="captures")
c1.altair_chart(alt.Chart(yearly).mark_bar().encode(x="year:O", y="captures:Q", color="age:N",
                tooltip=["year", "age", "captures"]).properties(title="Captures per year", height=300), width="stretch")
monthly = f.groupby("month")["age"].apply(lambda s: (s == "juvenile").mean()).reset_index(name="juvenile_share")
c2.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(x="month:O", y=alt.Y("juvenile_share:Q", axis=alt.Axis(format="%")),
                tooltip=["month", alt.Tooltip("juvenile_share:Q", format=".1%")]).properties(title="Juvenile share by month", height=300),
                width="stretch")

c3, c4 = st.columns(2)
c3.altair_chart(alt.Chart(f.sample(min(len(f), 6000), random_state=42)).mark_circle(size=18, opacity=0.4).encode(
    x=alt.X("fa:Q", scale=alt.Scale(zero=False)), y=alt.Y("mass:Q", scale=alt.Scale(zero=False)), color="age:N",
    tooltip=["mass", "fa", "age", "state"]).properties(title="Mass vs forearm length", height=300), width="stretch")
by_state = f.groupby("state").agg(captures=("age", "size"), juvenile_share=("age", lambda s: (s == "juvenile").mean())).reset_index()
c4.altair_chart(alt.Chart(by_state).mark_bar().encode(x=alt.X("state:N", sort="-y"), y="captures:Q",
                tooltip=["state", "captures", alt.Tooltip("juvenile_share:Q", format=".1%")]).properties(title="Captures by state", height=300),
                width="stretch")

st.subheader("County-centroid map of captures")
st.map(f.rename(columns={"county_centroid_lat": "lat", "county_centroid_lon": "lon"})[["lat", "lon"]].drop_duplicates(), size=3000)
st.caption("Exact site locations are masked in the source data; points show county centroids.")
