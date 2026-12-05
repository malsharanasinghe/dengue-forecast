import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sri Lanka Dengue Early Warning", layout="wide")

LOW, HIGH = 0.30, 0.60   # risk thresholds on the predicted probability


@st.cache_resource
def load_models():
    return joblib.load("dengue_models.joblib")


@st.cache_data
def load_features():
    df = pd.read_csv("dengue_weather_weekly.csv",
                     parse_dates=["start.date", "end.date"])
    df = df.sort_values(["district", "start.date"]).reset_index(drop=True)

    # Same feature engineering as in the notebook
    df["district_code"] = df["district"].astype("category").cat.codes
    g = df.groupby("district")
    for lag in [1, 2, 3, 4]:
        df[f"cases_lag{lag}"] = g["cases"].shift(lag)
        df[f"rain_lag{lag}"] = g["rain_mm"].shift(lag)
    df["cases_roll4"] = g["cases"].transform(lambda s: s.rolling(4).mean())
    df["cases_roll8"] = g["cases"].transform(lambda s: s.rolling(8).mean())
    df["rain_roll4"] = g["rain_mm"].transform(lambda s: s.rolling(4).sum())
    df["rain_roll8"] = g["rain_mm"].transform(lambda s: s.rolling(8).sum())
    df["temp_lag2"] = g["temp_mean"].shift(2)
    df["temp_roll4"] = g["temp_mean"].transform(lambda s: s.rolling(4).mean())
    df["week_sin"] = np.sin(2 * np.pi * df["week"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week"] / 52)
    return df


def risk_label(p):
    return "High" if p >= HIGH else "Medium" if p >= LOW else "Low"


bundle = load_models()
regs, clf, features = bundle["regressors"], bundle["classifier"], bundle["features"]
df = load_features()

st.title("🦟 Sri Lanka Dengue Early-Warning (prototype)")
latest_date = df["start.date"].max()
st.caption(f"Latest data week starts: {latest_date.date()}. "
           "Educational prototype, not for medical or official decisions.")

# Latest row for every district
latest = df.groupby("district").tail(1).dropna(subset=features).copy()
latest["p_rise"] = clf.predict_proba(latest[features])[:, 1]
latest["Risk"] = latest["p_rise"].apply(risk_label)

district = st.sidebar.selectbox("District", sorted(latest["district"]))
row = latest[latest["district"] == district]

st.subheader(f"{district}")
p = float(row["p_rise"].iloc[0])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk level (next 4 weeks)", row["Risk"].iloc[0])
c1.caption(f"Probability of a rise: {p:.0%}")
for col, h in zip([c2, c3, c4], [2, 4, 8]):
    pred = float(np.clip(np.expm1(regs[h].predict(row[features])[0]), 0, None))
    col.metric(f"Predicted weekly cases in {h} weeks", f"{pred:.0f}")

st.write("**Last 52 weeks: reported cases**")
hist = df[df["district"] == district].tail(52).set_index("start.date")
st.line_chart(hist["cases"])

st.write("**Recent rainfall (mm per week)**")
st.bar_chart(hist["rain_mm"])

st.subheader("All districts ranked by risk")
table = (latest[["district", "cases", "p_rise", "Risk"]]
         .sort_values("p_rise", ascending=False)
         .rename(columns={"cases": "Cases last week", "p_rise": "Probability of rise"}))
st.dataframe(table.style.format({"Probability of rise": "{:.0%}"}),
             use_container_width=True, hide_index=True)