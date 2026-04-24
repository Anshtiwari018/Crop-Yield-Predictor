import streamlit as st
import pandas as pd
import numpy as np
import time

# ── Page config (MUST be first Streamlit call) ─────────────
st.set_page_config(
    page_title="AgriYield AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Internal imports ────────────────────────────────────────
from utils.data_generator import generate_crop_dataset
from utils.ml_utils import train_models, predict_yield
from utils.charts import (
    crop_yield_bar, rainfall_yield_scatter, temperature_yield_line,
    production_trend, correlation_heatmap, model_comparison_bar,
    actual_vs_predicted, state_production_map_bar, season_pie,
    fertilizer_yield, gauge_chart,
)

# ══════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a1628 100%);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #112240 100%);
    border-right: 1px solid rgba(46,204,113,0.2);
}
section[data-testid="stSidebar"] * { color: #ccd6f6 !important; }

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(120deg, #0d4f2e 0%, #1a7a4a 40%, #0d3b6e 100%);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    border: 1px solid rgba(46,204,113,0.35);
    box-shadow: 0 8px 40px rgba(46,204,113,0.12);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute; top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(46,204,113,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.8rem; font-weight: 700;
    color: #ffffff; margin: 0; line-height: 1.15;
}
.hero-subtitle {
    font-size: 1.05rem; color: rgba(255,255,255,0.75);
    margin-top: 8px;
}
.hero-badge {
    display: inline-block;
    background: rgba(46,204,113,0.2);
    border: 1px solid rgba(46,204,113,0.5);
    border-radius: 20px; padding: 3px 14px;
    font-size: 0.82rem; color: #2ecc71;
    margin-bottom: 12px; font-weight: 600; letter-spacing: 1px;
}

/* ── KPI cards ── */
.kpi-grid { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }
.kpi-card {
    flex: 1; min-width: 160px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(46,204,113,0.2);
    border-radius: 14px; padding: 20px;
    text-align: center;
    transition: transform .2s, border-color .2s;
}
.kpi-card:hover { transform: translateY(-4px); border-color: rgba(46,204,113,0.5); }
.kpi-value { font-family: 'Space Grotesk',sans-serif; font-size: 2rem; font-weight: 700; color: #2ecc71; }
.kpi-label { font-size: 0.82rem; color: rgba(255,255,255,0.55); margin-top: 4px; letter-spacing: .5px; }
.kpi-icon  { font-size: 1.6rem; margin-bottom: 6px; }

/* ── Section headings ── */
.section-head {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem; font-weight: 700;
    color: #ffffff;
    border-left: 4px solid #2ecc71;
    padding-left: 12px;
    margin: 28px 0 14px;
}

/* ── Prediction result card ── */
.result-card {
    background: linear-gradient(135deg, rgba(46,204,113,0.15) 0%, rgba(52,152,219,0.1) 100%);
    border: 1px solid rgba(46,204,113,0.4);
    border-radius: 18px; padding: 28px;
    text-align: center;
    box-shadow: 0 0 30px rgba(46,204,113,0.1);
}
.result-yield { font-family:'Space Grotesk',sans-serif; font-size:3.2rem; font-weight:700; color:#2ecc71; }
.result-label { color:rgba(255,255,255,0.6); font-size:1rem; margin-top:4px; }
.result-prod  { font-size:1.3rem; color:#3498db; font-weight:600; margin-top:10px; }

/* ── Advice box ── */
.advice-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px; padding: 16px 20px;
    margin-top: 10px; font-size: 0.93rem;
    color: rgba(255,255,255,0.8); line-height: 1.6;
}
.advice-box strong { color: #2ecc71; }

/* ── Streamlit widget tweaks ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stSlider > div { color: #fff !important; }

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(46,204,113,0.2);
    border-radius: 12px; padding: 14px;
}
div[data-testid="stMetric"] label { color: rgba(255,255,255,0.5) !important; }
div[data-testid="stMetricValue"] { color: #2ecc71 !important; }

/* ── Tabs ── */
button[data-baseweb="tab"] {
    color: rgba(255,255,255,0.6) !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #2ecc71 !important;
    border-bottom: 2px solid #2ecc71 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1a7a4a, #0d3b6e);
    color: white; border: 1px solid rgba(46,204,113,0.4);
    border-radius: 10px; font-weight: 700;
    padding: 10px 24px; transition: all .25s;
    font-family: 'Space Grotesk', sans-serif;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2ecc71, #3498db);
    border-color: #2ecc71; transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(46,204,113,0.3);
}

/* ── Plotly chart background ── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(46,204,113,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# CACHED DATA & MODEL LOADING
# ══════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data():
    df, crops_meta = generate_crop_dataset(n_samples=2000)
    return df, crops_meta

@st.cache_resource(show_spinner=False)
def load_models(df):
    results, trained_models, encoders, scaler, feature_cols, best_name = train_models(df)
    return results, trained_models, encoders, scaler, feature_cols, best_name

with st.spinner("🌱 Initializing AgriYield AI — training models on agricultural data…"):
    df, crops_meta = load_data()
    results, trained_models, encoders, scaler, feature_cols, best_name = load_models(df)

CROP_LIST   = sorted(df["Crop"].unique().tolist())
STATE_LIST  = sorted(df["State"].unique().tolist())
SEASON_LIST = sorted(df["Season"].unique().tolist())
SOIL_LIST   = sorted(df["Soil_Type"].unique().tolist())

# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌾 **AgriYield AI**")
    st.markdown("*Intelligent Crop Yield Prediction*")
    st.markdown("---")
    page = st.radio("📌 Navigation", [
        "🏠 Dashboard",
        "🔮 Predict Yield",
        "📊 Data Analysis",
        "🤖 Model Performance",
        "ℹ️ About",
    ])
    st.markdown("---")
    st.markdown("**Dataset Info**")
    st.markdown(f"- 🌾 Crops: **{df['Crop'].nunique()}**")
    st.markdown(f"- 📍 States: **{df['State'].nunique()}**")
    st.markdown(f"- 📋 Records: **{len(df):,}**")
    st.markdown(f"- 🤖 Best Model: **{best_name}**")
    st.markdown(f"- ✅ R² Score: **{results[best_name]['R2']:.3f}**")
    st.markdown("---")
    st.caption("Built for Final Year Project · ML + Streamlit")


# ══════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">🌿 FINAL YEAR PROJECT · AI IN AGRICULTURE</div>
      <div class="hero-title">🌾 AgriYield AI</div>
      <div class="hero-subtitle">Machine Learning–Powered Crop Yield Detection & Agricultural Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    kpi_data = [
        ("🌾", f"{df['Crop'].nunique()}", "Crop Types"),
        ("📍", f"{df['State'].nunique()}", "States Covered"),
        ("📋", f"{len(df):,}", "Data Records"),
        ("🎯", f"{results[best_name]['R2']*100:.1f}%", "Model Accuracy"),
        ("🌧️", f"{df['Rainfall_mm'].mean():.0f} mm", "Avg Rainfall"),
        ("🌡️", f"{df['Temperature_C'].mean():.1f}°C", "Avg Temperature"),
    ]
    cols = st.columns(len(kpi_data))
    for col, (icon, val, label) in zip(cols, kpi_data):
        col.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-icon">{icon}</div>
          <div class="kpi-value">{val}</div>
          <div class="kpi-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-head">📈 Key Insights</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(crop_yield_bar(df), use_container_width=True)
    with c2:
        st.plotly_chart(season_pie(df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(production_trend(df), use_container_width=True)
    with c4:
        st.plotly_chart(state_production_map_bar(df), use_container_width=True)

    st.markdown('<div class="section-head">🔗 Feature Correlation</div>', unsafe_allow_html=True)
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)


# ══════════════════════════════════════════════════════════
# PAGE: PREDICT YIELD
# ══════════════════════════════════════════════════════════
elif page == "🔮 Predict Yield":
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">🔮 AI PREDICTION ENGINE</div>
      <div class="hero-title">Crop Yield Predictor</div>
      <div class="hero-subtitle">Enter field conditions and get instant AI-powered yield estimates</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("predict_form"):
        st.markdown('<div class="section-head">🌱 Crop & Location</div>', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            crop = st.selectbox("🌾 Crop Type", CROP_LIST, index=0)
        with col2:
            season = st.selectbox("🗓️ Season", SEASON_LIST)
        with col3:
            state = st.selectbox("📍 State", STATE_LIST)
        with col4:
            soil_type = st.selectbox("🪨 Soil Type", SOIL_LIST)

        st.markdown('<div class="section-head">🌤️ Climate Conditions</div>', unsafe_allow_html=True)
        col5, col6, col7 = st.columns(3)
        with col5:
            rainfall = st.number_input("🌧️ Rainfall (mm)", 10.0, 500.0, 120.0, step=5.0)
        with col6:
            temperature = st.number_input("🌡️ Temperature (°C)", 5.0, 50.0, 25.0, step=0.5)
        with col7:
            humidity = st.number_input("💧 Humidity (%)", 20.0, 100.0, 65.0, step=1.0)

        st.markdown('<div class="section-head">🌱 Farm Parameters</div>', unsafe_allow_html=True)
        col8, col9, col10, col11, col12, col13 = st.columns(6)
        with col8:
            area = st.number_input("🏞️ Area (ha)", 0.1, 100.0, 5.0, step=0.5)
        with col9:
            fertilizer = st.number_input("💊 Fertilizer (kg/ha)", 0.0, 500.0, 120.0, step=5.0)
        with col10:
            pesticide = st.number_input("🧪 Pesticide (kg/ha)", 0.0, 20.0, 2.0, step=0.1)
        with col11:
            soil_ph = st.number_input("⚗️ Soil pH", 4.0, 9.0, 6.5, step=0.1)
        with col12:
            year = st.number_input("📅 Year", 2010, 2030, 2024, step=1)
        with col13:
            irrigation = st.selectbox("🚿 Irrigation", ["Yes", "No"])

        submitted = st.form_submit_button("🔮 Predict Yield", use_container_width=True)

    if submitted:
        with st.spinner("🤖 Running ML models…"):
            time.sleep(0.6)
            irr_bool = (irrigation == "Yes")
            predictions, best_pred, production = predict_yield(
                crop, season, state, soil_type,
                rainfall, temperature, humidity,
                area, fertilizer, pesticide, soil_ph,
                irr_bool, year,
                trained_models, encoders, scaler, feature_cols, best_name
            )

        st.markdown('<div class="section-head">🎯 Prediction Results</div>', unsafe_allow_html=True)

        # Main result cards
        max_yield = df[df["Crop"] == crop]["Yield_tonnes_ha"].max() if crop in df["Crop"].values else 20
        c_res1, c_res2, c_res3 = st.columns([1.4, 1, 1])
        with c_res1:
            st.markdown(f"""
            <div class="result-card">
              <div class="result-label">🤖 Best Model ({best_name})</div>
              <div class="result-yield">{best_pred} t/ha</div>
              <div class="result-label">Estimated Yield</div>
              <div class="result-prod">📦 Total Production: {production} tonnes</div>
            </div>""", unsafe_allow_html=True)
        with c_res2:
            st.plotly_chart(gauge_chart(best_pred, "Yield", 0, max(max_yield * 1.1, 10), "t/ha"),
                            use_container_width=True)
        with c_res3:
            st.plotly_chart(gauge_chart(production, "Production", 0, max(production * 2, 10), "tonnes"),
                            use_container_width=True)

        # All models comparison
        st.markdown('<div class="section-head">📊 All Models Comparison</div>', unsafe_allow_html=True)
        mcols = st.columns(len(predictions))
        for (mname, mpred), mcol in zip(predictions.items(), mcols):
            delta = round(mpred - best_pred, 2)
            mcol.metric(mname, f"{mpred} t/ha", delta=f"{delta:+.2f}" if mname != best_name else "⭐ Best")

        # Smart advice
        avg_yield = df[df["Crop"] == crop]["Yield_tonnes_ha"].mean() if crop in df["Crop"].values else best_pred
        performance = "🔴 Below Average" if best_pred < avg_yield * 0.8 else \
                      "🟡 Average" if best_pred < avg_yield * 1.15 else "🟢 Above Average"
        tips = []
        if rainfall < 80:
            tips.append("💧 <strong>Low rainfall detected</strong> — consider supplemental irrigation or drought-resistant varieties.")
        if fertilizer < 80:
            tips.append("💊 <strong>Fertilizer usage is low</strong> — optimizing NPK ratios can improve yield by 15–25%.")
        if not irr_bool:
            tips.append("🚿 <strong>No irrigation selected</strong> — adding drip irrigation can boost yield significantly.")
        if soil_ph < 5.8 or soil_ph > 7.5:
            tips.append("⚗️ <strong>Soil pH is suboptimal</strong> — aim for 6.0–7.0 for most crops.")
        if not tips:
            tips.append("✅ <strong>Conditions look good!</strong> Maintain current practices and monitor weather patterns.")

        st.markdown(f"""
        <div class="advice-box">
          <strong>📋 Performance Status: {performance}</strong><br>
          Compared to district average of <strong>{avg_yield:.2f} t/ha</strong> for {crop}.<br><br>
          <strong>💡 Smart Recommendations:</strong><br>
          {"<br>".join(f"• {t}" for t in tips)}
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# PAGE: DATA ANALYSIS
# ══════════════════════════════════════════════════════════
elif page == "📊 Data Analysis":
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">📊 EXPLORATORY DATA ANALYSIS</div>
      <div class="hero-title">Agricultural Data Explorer</div>
      <div class="hero-subtitle">Deep-dive into rainfall, temperature, and crop production patterns</div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🌾 Crop Analysis", "🌧️ Rainfall", "🌡️ Temperature", "💊 Inputs", "📋 Raw Data"])

    with tab1:
        selected_crop = st.selectbox("Filter by Crop", ["All"] + CROP_LIST)
        crop_df = df if selected_crop == "All" else df[df["Crop"] == selected_crop]
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(crop_yield_bar(crop_df if selected_crop == "All" else df), use_container_width=True)
        with c2:
            st.plotly_chart(season_pie(crop_df), use_container_width=True)
        st.plotly_chart(production_trend(crop_df), use_container_width=True)

    with tab2:
        st.plotly_chart(rainfall_yield_scatter(df), use_container_width=True)
        selected_crop2 = st.selectbox("Drill into specific crop", CROP_LIST, key="rain_crop")
        st.plotly_chart(rainfall_yield_scatter(df, selected_crop2), use_container_width=True)

    with tab3:
        st.plotly_chart(temperature_yield_line(df), use_container_width=True)

    with tab4:
        st.plotly_chart(fertilizer_yield(df), use_container_width=True)
        st.plotly_chart(correlation_heatmap(df), use_container_width=True)

    with tab5:
        st.markdown('<div class="section-head">📋 Raw Dataset</div>', unsafe_allow_html=True)
        filter_crop = st.multiselect("Filter by Crop", CROP_LIST, default=CROP_LIST[:3])
        display_df = df[df["Crop"].isin(filter_crop)] if filter_crop else df
        st.dataframe(
            display_df.style.background_gradient(subset=["Yield_tonnes_ha"], cmap="YlGn"),
            use_container_width=True, height=420
        )
        csv = display_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", csv, "crop_data.csv", "text/csv", use_container_width=True)


# ══════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">🤖 MACHINE LEARNING</div>
      <div class="hero-title">Model Performance Dashboard</div>
      <div class="hero-subtitle">Compare ML algorithms trained on agricultural data</div>
    </div>
    """, unsafe_allow_html=True)

    # Summary metrics
    st.markdown('<div class="section-head">📊 Model Metrics Summary</div>', unsafe_allow_html=True)
    mcols = st.columns(len(results))
    for (mname, mres), mcol in zip(results.items(), mcols):
        is_best = (mname == best_name)
        delta_str = "⭐ Best Model" if is_best else None
        mcol.metric(f"{'🏆 ' if is_best else ''}{mname}", f"R² {mres['R2']:.3f}",
                    delta=f"RMSE {mres['RMSE']:.3f}")

    st.plotly_chart(model_comparison_bar(results), use_container_width=True)

    st.markdown('<div class="section-head">📈 Actual vs Predicted</div>', unsafe_allow_html=True)
    sel_model = st.selectbox("Select Model", list(results.keys()), index=list(results.keys()).index(best_name))
    st.plotly_chart(actual_vs_predicted(results, sel_model), use_container_width=True)

    # Metrics table
    st.markdown('<div class="section-head">📋 Detailed Metrics Table</div>', unsafe_allow_html=True)
    metrics_df = pd.DataFrame({
        "Model": list(results.keys()),
        "R² Score": [r["R2"] for r in results.values()],
        "RMSE (t/ha)": [r["RMSE"] for r in results.values()],
        "MAE (t/ha)": [r["MAE"] for r in results.values()],
    }).sort_values("R² Score", ascending=False).reset_index(drop=True)
    metrics_df.index += 1
    st.dataframe(
        metrics_df.style.highlight_max(subset=["R² Score"], color="#1a7a4a")
                        .highlight_min(subset=["RMSE (t/ha)","MAE (t/ha)"], color="#1a7a4a"),
        use_container_width=True
    )

    st.info(f"✅ **Best performing model: {best_name}** with R² = {results[best_name]['R2']:.4f}. "
            f"This model is used for all yield predictions.", icon="🏆")


# ══════════════════════════════════════════════════════════
# PAGE: ABOUT
# ══════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">ℹ️ PROJECT INFO</div>
      <div class="hero-title">About AgriYield AI</div>
      <div class="hero-subtitle">A final year project in Applied Machine Learning for Sustainable Agriculture</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        ### 🎯 Project Objectives
        - Detect and predict **crop yield** across multiple crop types
        - Analyze agricultural datasets: **rainfall, temperature, crop production**
        - Apply **ML algorithms** (Random Forest, Gradient Boosting, Linear/Ridge Regression)
        - Build a **predictive model** for estimating crop production
        - Improve **decision-making** in agriculture using data analysis

        ### 🛠️ Tech Stack
        | Component | Technology |
        |-----------|-----------|
        | Frontend  | Streamlit  |
        | ML Models | Scikit-learn |
        | Data      | Pandas, NumPy |
        | Charts    | Plotly |
        | Deploy    | Streamlit Cloud |
        """)

    with c2:
        st.markdown("""
        ### 🤖 ML Algorithms Used
        1. **Random Forest Regressor** — Ensemble of decision trees; handles non-linearity well
        2. **Gradient Boosting Regressor** — Sequential boosting; typically highest accuracy
        3. **Linear Regression** — Baseline; interpretable but limited
        4. **Ridge Regression** — Regularized linear model; reduces overfitting

        ### 📌 Input Features
        - Crop type, Season, State, Soil type
        - Rainfall (mm), Temperature (°C), Humidity (%)
        - Area (ha), Fertilizer (kg/ha), Pesticide (kg/ha)
        - Soil pH, Irrigation (Yes/No), Year
        """)

    st.markdown("""
    ### 📊 Dataset Overview
    The synthetic dataset is generated using scientifically-informed parameters for 12 crops across 10 Indian states,
    covering 2,000 records with features including climate, soil, and farm management data.
    Yield values are computed using multi-factor formulas reflecting real-world agricultural dynamics.

    ---
    > 🌾 *"Agriculture is the foundation of civilization and any stable economy."*
    > Built with ❤️ for Final Year Engineering Project
    """)
