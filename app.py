"""Urban Heat AI — Streamlit dashboard and What-If simulator."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "uhi_dataset.csv"
MODEL_PATH = ROOT / "artifacts" / "uhi_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "model_metrics.json"

FEATURES = [
    "Elevation (m)",
    "Land Cover",
    "Energy Consumption (kWh)",
    "Urban Greenness Ratio (%)",
    "Wind Speed (km/h)",
    "Albedo",
]
LAND_COVERS = ["Urban", "Industrial", "Green Space", "Water"]

st.set_page_config(
    page_title="Urban Heat AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b0f19; color: #f3f5fb; }
    [data-testid="stHeader"] { background: rgba(11,15,25,.92); }
    [data-testid="stSidebar"] { background: #101827; border-right: 1px solid #243145; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
    .hero { padding: 1.5rem 1.7rem; border-radius: 20px; margin-bottom: 1.1rem;
            background: linear-gradient(115deg, #152b46 0%, #18233a 48%, #23203b 100%);
            border: 1px solid #314560; }
    .eyebrow { color: #93c5fd; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
    .hero h1 { margin: .3rem 0 .45rem 0; font-size: 2.4rem; line-height: 1.15; color: #f8fafc; }
    .hero p { color: #cbd5e1; margin: 0; font-size: 1rem; max-width: 950px; }
    .section-label { color: #9fb4cf; text-transform: uppercase; letter-spacing: .12em; font-size: .76rem; font-weight: 700; margin-bottom: .4rem; }
    .panel { background: #111827; border: 1px solid #293548; border-radius: 16px; padding: 1rem 1.1rem; }
    .note { border-left: 3px solid #60a5fa; padding: .7rem .9rem; background: #111d2d; border-radius: 0 10px 10px 0; color: #cbd5e1; }
    div[data-testid="stMetric"] { background: #111827; border: 1px solid #293548; padding: 1rem 1rem .8rem; border-radius: 14px; }
    div[data-testid="stMetricLabel"] { color: #a6b8d0; }
    div[data-testid="stMetricValue"] { color: #f8fafc; }
    .stButton button { border-radius: 10px; font-weight: 650; }
    hr { border-color: #273548; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def get_risk(value: float) -> tuple[str, str]:
    # Demonstration bands for simulated UHI values, not official health thresholds.
    if value < 2.0:
        return "LOW", "#34d399"
    if value < 5.0:
        return "MODERATE", "#fbbf24"
    return "HIGH", "#fb7185"


def predict(model, scenario: dict) -> float:
    frame = pd.DataFrame([{key: scenario[key] for key in FEATURES}])
    return float(model.predict(frame)[0])


def input_card(label: str, help_text: str | None = None):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)
    if help_text:
        st.caption(help_text)


model = load_model()
df = load_data()
metrics = load_metrics()

if model is None:
    st.error("Trained model not found. From the project folder, run: `python train_model.py`")
    st.stop()
if df.empty:
    st.error("Dataset not found. Confirm `data/uhi_dataset.csv` exists in the project folder.")
    st.stop()

# ----------------------------- Header -----------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Urban Climate • Machine Learning • Scenario Lab</div>
      <h1>🌍 Urban Heat AI</h1>
      <p>Predict simulated Urban Heat Island intensity and explore how environmental planning choices change the model's estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="note">This prototype uses a <b>synthetic dataset</b> generated from predefined environmental relationships. Predictions and scenario changes demonstrate the model; they are not validated measurements of real locations.</div>',
    unsafe_allow_html=True,
)

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## 🌡️ Project Console")
    st.caption("Model: Random Forest Regressor")
    st.caption(f"Dataset: {len(df):,} synthetic rows")
    st.divider()
    page = st.radio("Navigate", ["Live Dashboard", "EDA & Model", "Methodology"], index=0)
    st.divider()
    st.markdown("**Prediction target**")
    st.write("UHI Intensity (°C)")
    st.caption("Model inputs are the six variables used directly in the synthetic target-generation formula.")

# ----------------------------- Input defaults -----------------------------
def default_value(column: str, fallback: float) -> float:
    try:
        return float(df[column].median())
    except Exception:
        return fallback

base_defaults = {
    "Elevation (m)": 210.0,
    "Land Cover": "Urban",
    "Energy Consumption (kWh)": 25000.0,
    "Urban Greenness Ratio (%)": 15.0,
    "Wind Speed (km/h)": 10.0,
    "Albedo": 0.13,
}

if page == "Live Dashboard":
    # Top-line performance
    st.markdown('<div class="section-label">Model performance · held-out synthetic test set</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("MAE", f"{metrics.get('MAE', float('nan')):.2f} °C", help="Mean absolute error on test data")
    with m2:
        st.metric("RMSE", f"{metrics.get('RMSE', float('nan')):.2f} °C", help="Root mean squared error on test data")
    with m3:
        st.metric("R² score", f"{metrics.get('R2', float('nan')):.3f}", help="Coefficient of determination on synthetic test data")
    with m4:
        st.metric("Test samples", f"{metrics.get('test_rows', 0):,}")

    st.divider()
    st.markdown("## 📍 Current Urban Scenario")
    st.caption("Set the baseline scenario. The model uses the six listed variables to predict UHI intensity.")
    c1, c2, c3 = st.columns(3)
    with c1:
        current_elev = st.number_input("Elevation (m)", min_value=180.0, max_value=350.0, value=210.0, step=1.0, key="cur_elev")
        current_land = st.selectbox("Land cover", LAND_COVERS, index=0, key="cur_land")
    with c2:
        current_energy = st.number_input("Energy consumption (kWh)", min_value=800.0, max_value=55000.0, value=25000.0, step=500.0, key="cur_energy")
        current_green = st.slider("Urban greenness (%)", min_value=1.0, max_value=95.0, value=15.0, step=1.0, key="cur_green")
    with c3:
        current_wind = st.slider("Wind speed (km/h)", min_value=4.0, max_value=24.0, value=10.0, step=0.5, key="cur_wind")
        current_albedo = st.slider("Surface albedo", min_value=0.05, max_value=0.26, value=0.13, step=0.005, key="cur_albedo")

    current = {
        "Elevation (m)": current_elev,
        "Land Cover": current_land,
        "Energy Consumption (kWh)": current_energy,
        "Urban Greenness Ratio (%)": current_green,
        "Wind Speed (km/h)": current_wind,
        "Albedo": current_albedo,
    }
    current_pred = predict(model, current)
    risk, risk_color = get_risk(current_pred)

    st.markdown("## 🔥 Current Prediction")
    p1, p2, p3 = st.columns([1, 1, 1.25])
    with p1:
        st.metric("Predicted UHI intensity", f"{current_pred:.2f} °C")
    with p2:
        st.metric("Illustrative heat band", risk)
    with p3:
        st.markdown(
            f'<div class="panel"><div class="section-label">Scenario summary</div><div style="font-size:1rem;color:#e2e8f0">{current_land} • {current_green:.0f}% greenness</div><div style="color:{risk_color};font-weight:700;margin-top:.45rem">{risk} relative UHI band</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("## 🧪 What-If Simulator")
    st.write("Change the scenario below. Results update automatically using the same trained model.")
    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.markdown("### 🌳 Green infrastructure & surface")
        scenario_green = st.slider("What-if greenness (%)", 1.0, 95.0, float(current_green), 1.0, key="sim_green")
        scenario_albedo = st.slider("What-if albedo", 0.05, 0.26, float(current_albedo), 0.005, key="sim_albedo")
        st.markdown("### 🏙️ Urban structure & energy")
        scenario_land = st.selectbox("What-if land cover", LAND_COVERS, index=LAND_COVERS.index(current_land), key="sim_land")
        scenario_energy = st.slider("What-if energy consumption (kWh)", 800.0, 55000.0, float(current_energy), 500.0, key="sim_energy")
        scenario_wind = st.slider("What-if wind speed (km/h)", 4.0, 24.0, float(current_wind), 0.5, key="sim_wind")
        scenario_elev = st.slider("What-if elevation (m)", 180.0, 350.0, float(current_elev), 1.0, key="sim_elev")
    with right:
        scenario = {
            "Elevation (m)": scenario_elev,
            "Land Cover": scenario_land,
            "Energy Consumption (kWh)": scenario_energy,
            "Urban Greenness Ratio (%)": scenario_green,
            "Wind Speed (km/h)": scenario_wind,
            "Albedo": scenario_albedo,
        }
        scenario_pred = predict(model, scenario)
        change = scenario_pred - current_pred
        abs_change = abs(change)
        label = "increase" if change > 0.005 else "decrease" if change < -0.005 else "remain approximately unchanged"
        r1, r2 = st.columns(2)
        with r1:
            st.metric("Current UHI", f"{current_pred:.2f} °C")
        with r2:
            st.metric("What-if UHI", f"{scenario_pred:.2f} °C", delta=f"{change:+.2f} °C", delta_color="inverse")
        if change < -0.005:
            st.success(f"The scenario lowers the model's predicted UHI by {abs_change:.2f} °C.")
        elif change > 0.005:
            st.warning(f"The scenario raises the model's predicted UHI by {abs_change:.2f} °C.")
        else:
            st.info("The model predicts approximately no change for this scenario.")

        compare = pd.DataFrame({"Scenario": ["Current", "What-if"], "Predicted UHI (°C)": [current_pred, scenario_pred]})
        fig = px.bar(compare, x="Scenario", y="Predicted UHI (°C)", color="Scenario", text_auto=".2f", color_discrete_sequence=["#60a5fa", "#fb7185"])
        fig.update_layout(template="plotly_dark", height=330, margin=dict(l=10, r=10, t=25, b=10), showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("This is a model-based scenario comparison, not a causal estimate of the effect of a real-world intervention.")

elif page == "EDA & Model":
    st.markdown("## 📊 Exploratory data analysis")
    st.caption("These charts describe the included synthetic dataset; they do not represent measured city observations.")
    tab1, tab2, tab3 = st.tabs(["Target distribution", "Land cover", "Feature importance"])
    with tab1:
        fig = px.histogram(df, x="UHI Intensity (°C)", nbins=35, title="Distribution of simulated UHI intensity", color_discrete_sequence=["#60a5fa"])
        fig.update_layout(template="plotly_dark", height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        lc = df.groupby("Land Cover", as_index=False)["UHI Intensity (°C)"].mean().sort_values("UHI Intensity (°C)")
        fig = px.bar(lc, x="Land Cover", y="UHI Intensity (°C)", title="Average simulated UHI by land cover", color="Land Cover")
        fig.update_layout(template="plotly_dark", height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        fi = pd.DataFrame(metrics.get("feature_importance", []))
        if not fi.empty:
            fi = fi.sort_values("importance", ascending=True)
            fig = px.bar(fi, x="importance", y="feature", orientation="h", title="Random Forest feature importance", color="importance", color_continuous_scale="Blues")
            fig.update_layout(template="plotly_dark", height=max(350, 38 * len(fi)), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature-importance information is missing. Run `python train_model.py` to regenerate model artifacts.")
    st.markdown("### Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)

else:
    st.markdown("## 🧭 Methodology & limitations")
    st.markdown(
        """
        **Workflow**
        1. Load the synthetic CSV dataset.
        2. Split observations into an 80% training set and 20% test set.
        3. One-hot encode the categorical land-cover feature.
        4. Train a Random Forest regression pipeline.
        5. Evaluate predictions with MAE, RMSE, and R².
        6. Save the trained pipeline and metrics, then load them in this dashboard.

        **Predictor inputs**
        - Elevation (m)
        - Land Cover
        - Energy Consumption (kWh)
        - Urban Greenness Ratio (%)
        - Wind Speed (km/h)
        - Albedo

        **Why are Temperature and Health Impact excluded?**
        Temperature is used to construct the synthetic UHI target, and Health Impact is derived downstream. Using either as an input would risk target leakage.

        **Limitations**
        - The 5,000 rows were generated using a predefined formula and random variation. They are not independent field or satellite measurements.
        - The high score indicates the model learned patterns in this synthetic generator; it is not evidence of equivalent real-world accuracy.
        - The low/moderate/high bands are illustrative dashboard categories, not official health warnings.
        - What-if output compares model predictions under changed inputs and should not be interpreted as a causal or validated urban-planning estimate.
        """
    )

st.divider()
st.caption("Urban Heat AI • Student project prototype • Synthetic-data demonstration")
