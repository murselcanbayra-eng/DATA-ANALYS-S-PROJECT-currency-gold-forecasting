"""
Currency and Gold Price Forecasting - Streamlit Interface
MIS 308 Data Science | Ostim Technical University
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FinForecast · Currency & Gold Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

.main {
    background: #0b0f1a;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0d1220;
    border-right: 1px solid #1e2d4a;
}

section[data-testid="stSidebar"] * {
    color: #c8d8f0 !important;
}

section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label {
    color: #7aa8d4 !important;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0e1c35 0%, #12243d 50%, #0e1c35 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 2.5rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}

.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(56,139,255,0.12) 0%, transparent 70%);
    border-radius: 50%;
}

.hero-title {
    font-size: 2rem;
    font-weight: 700;
    color: #e8f0ff;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.02em;
}

.hero-title span {
    background: linear-gradient(90deg, #388bff, #56c1ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #6b8db3;
    font-size: 0.9rem;
    font-weight: 300;
    margin: 0;
    line-height: 1.6;
}

.hero-badge {
    display: inline-block;
    background: rgba(56,139,255,0.12);
    border: 1px solid rgba(56,139,255,0.3);
    color: #388bff;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Metric cards ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.8rem;
}

.metric-card {
    flex: 1;
    background: #0d1220;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    transition: border-color 0.2s;
}

.metric-card:hover { border-color: #388bff; }

.metric-label {
    font-size: 0.72rem;
    color: #4a6a8a;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.4rem;
}

.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #e8f0ff;
}

.metric-unit {
    font-size: 0.75rem;
    color: #4a6a8a;
    margin-top: 0.2rem;
}

/* ── Prediction result box ── */
.prediction-box {
    background: linear-gradient(135deg, #0a1628 0%, #0e1e36 100%);
    border: 1px solid #388bff;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    text-align: center;
    margin: 1.5rem 0;
    box-shadow: 0 0 40px rgba(56,139,255,0.08);
}

.prediction-label {
    font-size: 0.78rem;
    color: #388bff;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 0.6rem;
}

.prediction-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.8rem;
    font-weight: 700;
    color: #e8f0ff;
    line-height: 1.1;
}

.prediction-meta {
    font-size: 0.8rem;
    color: #4a6a8a;
    margin-top: 0.5rem;
}

/* ── Section headers ── */
.section-title {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #388bff;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 0.8rem;
    margin-top: 0.5rem;
}

/* ── Sidebar logo ── */
.sidebar-logo {
    text-align: center;
    padding: 1.2rem 0 1.6rem 0;
    border-bottom: 1px solid #1e2d4a;
    margin-bottom: 1.4rem;
}

.sidebar-logo-text {
    font-size: 1.3rem;
    font-weight: 700;
    color: #e8f0ff !important;
    letter-spacing: -0.02em;
}

.sidebar-logo-sub {
    font-size: 0.7rem;
    color: #3a5a7a !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.2rem;
}

/* ── Divider ── */
hr { border-color: #1e2d4a !important; }

/* ── Streamlit overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #1a4fa0, #388bff);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    font-family: 'Sora', sans-serif;
    font-weight: 600;
    font-size: 0.9rem;
    width: 100%;
    transition: opacity 0.2s, transform 0.1s;
    letter-spacing: 0.02em;
}

.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}

.stSelectbox > div > div,
.stSlider > div {
    background: #111a2e !important;
    border-color: #1e2d4a !important;
    color: #c8d8f0 !important;
}

[data-testid="metric-container"] {
    background: #0d1220;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 0.8rem;
}

/* ── Table ── */
.dataframe {
    background: #0d1220 !important;
    color: #c8d8f0 !important;
    border: 1px solid #1e2d4a !important;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem;
}

/* ── Info / warning boxes ── */
.stInfo { background: rgba(56,139,255,0.06) !important; border-left-color: #388bff !important; }
.stSuccess { background: rgba(40,200,120,0.07) !important; border-left-color: #28c878 !important; }
.stWarning { background: rgba(255,180,50,0.07) !important; border-left-color: #ffb432 !important; }

/* ── spinner ── */
.stSpinner > div { border-top-color: #388bff !important; }

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
WINDOW_SIZE = 30  # LSTM expects 30-day sequences

ASSET_CONFIG = {
    "USD/TRY": {
        "column": "usd_try",
        "model_path": "model_usd_lstm.keras",
        "scaler_path": "scaler_usd.pkl",
        "unit": "₺",
        "color": "#388bff",
        "emoji": "💵",
    },
    "EUR/TRY": {
        "column": "eur_try",
        "model_path": "model_eur_lstm.keras",
        "scaler_path": "scaler_eur.pkl",
        "unit": "₺",
        "color": "#56c1ff",
        "emoji": "💶",
    },
    "Gold (USD/oz)": {
        "column": "gold_usd",
        "model_path": "model_gold_lstm.keras",
        "scaler_path": "scaler_gold.pkl",
        "unit": "$",
        "color": "#f5c842",
        "emoji": "🥇",
    },
}

# ─────────────────────────────────────────────
# Data & Model Loading (cached for performance)
# ─────────────────────────────────────────────

@st.cache_data
def load_data():
    """Load and parse the historical dataset."""
    df = pd.read_csv("data.csv", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


@st.cache_resource
def load_model_and_scaler(model_path: str, scaler_path: str):
    """Load LSTM model and corresponding MinMaxScaler from disk."""
    from tensorflow.keras.models import load_model  # imported here to keep startup fast
    model = load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

# ─────────────────────────────────────────────
# Prediction Logic
# ─────────────────────────────────────────────

def predict_rolling(model, scaler, series: np.ndarray, n_days: int) -> list[float]:
    """
    Rolling (iterative) multi-step forecast.
    For each step, the model predicts the next value using the last WINDOW_SIZE values.
    The new prediction is then appended to the window for the next step.
    """
    # Use the last WINDOW_SIZE values as the seed window
    window = series[-WINDOW_SIZE:].copy().reshape(-1, 1)
    window_scaled = scaler.transform(window).flatten().tolist()

    predictions = []
    for _ in range(n_days):
        # Shape: (1, WINDOW_SIZE, 1)
        x = np.array(window_scaled[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
        pred_scaled = model.predict(x, verbose=0)[0][0]
        # Inverse-transform to original price scale
        pred_value = scaler.inverse_transform([[pred_scaled]])[0][0]
        predictions.append(float(pred_value))
        # Feed prediction back into the window for next step
        window_scaled.append(pred_scaled)

    return predictions


def compute_in_sample_predictions(model, scaler, series: np.ndarray) -> np.ndarray:
    """
    Compute one-step-ahead predictions for the last WINDOW_SIZE+30 days
    to show Actual vs. Predicted comparison chart.
    """
    compare_days = 30  # how many actuals to compare against
    start_idx = len(series) - WINDOW_SIZE - compare_days

    preds = []
    for i in range(compare_days):
        window = series[start_idx + i : start_idx + i + WINDOW_SIZE].reshape(-1, 1)
        window_scaled = scaler.transform(window)
        x = window_scaled.reshape(1, WINDOW_SIZE, 1)
        pred_scaled = model.predict(x, verbose=0)[0][0]
        pred_value = scaler.inverse_transform([[pred_scaled]])[0][0]
        preds.append(pred_value)

    return np.array(preds)

# ─────────────────────────────────────────────
# Chart Helpers (Plotly)
# ─────────────────────────────────────────────

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,18,32,0.95)",
    font=dict(family="Sora, sans-serif", color="#8aabcc"),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(
        gridcolor="#1a2840",
        linecolor="#1e2d4a",
        showgrid=True,
        zeroline=False,
    ),
    yaxis=dict(
        gridcolor="#1a2840",
        linecolor="#1e2d4a",
        showgrid=True,
        zeroline=False,
    ),
    legend=dict(
        bgcolor="rgba(13,18,32,0.7)",
        bordercolor="#1e2d4a",
        borderwidth=1,
    ),
    hovermode="x unified",
)


def chart_historical(df: pd.DataFrame, column: str, color: str, asset_name: str, unit: str):
    """Full historical price chart with a shaded area fill."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"],
        y=df[column],
        mode="lines",
        name=asset_name,
        line=dict(color=color, width=1.8),
        fill="tozeroy",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.06)",
        hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>{unit}%{{y:.4f}}<extra></extra>",
    ))
    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text=f"<b>{asset_name}</b> — Historical Prices", font_size=14, font_color="#c8d8f0"),
        height=360,
    )
    return fig


def chart_forecast(df: pd.DataFrame, column: str, color: str, asset_name: str,
                   unit: str, predictions: list[float], last_date):
    """Historical prices + forecast extension with dashed future line."""
    # Last 90 days for context
    recent = df.tail(90)

    # Generate future dates (skip weekends for fx; here we use calendar days for simplicity)
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(predictions), freq="B")

    fig = go.Figure()

    # Historical context line
    fig.add_trace(go.Scatter(
        x=recent["Date"], y=recent[column],
        mode="lines", name="Historical",
        line=dict(color=color, width=2),
        hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>{unit}%{{y:.4f}}<extra></extra>",
    ))

    # Bridge the gap between last actual and first prediction
    bridge_x = [recent["Date"].iloc[-1], future_dates[0]]
    bridge_y = [recent[column].iloc[-1], predictions[0]]
    fig.add_trace(go.Scatter(
        x=bridge_x, y=bridge_y,
        mode="lines", line=dict(color="#388bff", width=2, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=future_dates, y=predictions,
        mode="lines+markers", name="Forecast",
        line=dict(color="#388bff", width=2.5, dash="dash"),
        marker=dict(size=5, color="#388bff"),
        hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>Forecast: {unit}%{{y:.4f}}<extra></extra>",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text=f"<b>{asset_name}</b> — Price Forecast", font_size=14, font_color="#c8d8f0"),
        height=380,
    )
    return fig


def chart_actual_vs_predicted(dates, actuals: np.ndarray, predicted: np.ndarray,
                               color: str, asset_name: str, unit: str):
    """Side-by-side actual vs. one-step-ahead prediction over last 30 days."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=actuals,
        mode="lines", name="Actual",
        line=dict(color=color, width=2),
        hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>Actual: {unit}%{{y:.4f}}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=predicted,
        mode="lines+markers", name="Predicted",
        line=dict(color="#388bff", width=2, dash="dash"),
        marker=dict(size=4, color="#388bff"),
        hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>Predicted: {unit}%{{y:.4f}}<extra></extra>",
    ))
    fig.update_layout(
        **CHART_LAYOUT,
        title=dict(text=f"<b>Actual vs. Predicted</b> — Last 30 Days", font_size=14, font_color="#c8d8f0"),
        height=340,
    )
    return fig

# ─────────────────────────────────────────────
# Metrics Helpers
# ─────────────────────────────────────────────

def compute_errors(actuals: np.ndarray, predicted: np.ndarray):
    """Compute MAE, RMSE from arrays."""
    mae = float(np.mean(np.abs(actuals - predicted)))
    rmse = float(np.sqrt(np.mean((actuals - predicted) ** 2)))
    return mae, rmse

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-text">📈 FinForecast</div>
        <div class="sidebar-logo-sub">MIS 308 · OSTİM Tech</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-title">Asset Selection</p>', unsafe_allow_html=True)
    selected_asset = st.selectbox(
        "Rate / Commodity",
        options=list(ASSET_CONFIG.keys()),
        label_visibility="collapsed",
    )

    st.markdown('<p class="section-title" style="margin-top:1.2rem;">Forecast Horizon</p>', unsafe_allow_html=True)
    n_days = st.slider(
        "Days ahead",
        min_value=1, max_value=30, value=7,
        label_visibility="collapsed",
    )
    st.caption(f"Predicting **{n_days}** trading day{'s' if n_days > 1 else ''} ahead.")

    st.markdown("<hr>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  Run Forecast")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.7rem; color:#3a5a7a; line-height:1.8;">
        <b style="color:#4a6a8a;">Team Members</b><br>
        220106010 · Metin Özdoğan<br>
        220106011 · Mürselcan Bayrak<br>
        220106017 · Sabri Gündüz<br>
        230106038 · Burak Talu
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Main Panel
# ─────────────────────────────────────────────

cfg = ASSET_CONFIG[selected_asset]

# ── Hero Banner ──
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-badge">MIS 308 · Data Science Project</div>
    <h1 class="hero-title">Currency & Gold <span>Price Forecasting</span></h1>
    <p class="hero-sub">
        LSTM-powered predictions for <b>USD/TRY</b>, <b>EUR/TRY</b> exchange rates and
        <b>Gold</b> prices. Historical data spans <b>2020 – 2024</b> with rolling 30-day
        sequence windows.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load data ──
try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ `data.csv` not found. Please place it in the same directory as `app.py`.")
    st.stop()

# ── Quick summary stats ──
last_row = df.iloc[-1]
col_name = cfg["column"]
last_price = last_row[col_name]
prev_price = df.iloc[-2][col_name]
change_pct = (last_price - prev_price) / prev_price * 100
direction = "▲" if change_pct >= 0 else "▼"
change_color = "#28c878" if change_pct >= 0 else "#f05060"

st.markdown(f"""
<div class="metric-row">
    <div class="metric-card">
        <div class="metric-label">Latest Price</div>
        <div class="metric-value">{cfg['unit']}{last_price:,.4f}</div>
        <div class="metric-unit" style="color:{change_color};">{direction} {abs(change_pct):.2f}% vs prev close</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Date Range</div>
        <div class="metric-value" style="font-size:1.15rem;">{df['Date'].min().strftime('%b %Y')} – {df['Date'].max().strftime('%b %Y')}</div>
        <div class="metric-unit">{len(df):,} trading days</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Period High</div>
        <div class="metric-value">{cfg['unit']}{df[col_name].max():,.4f}</div>
        <div class="metric-unit">5-year maximum</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Period Low</div>
        <div class="metric-value">{cfg['unit']}{df[col_name].min():,.4f}</div>
        <div class="metric-unit">5-year minimum</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Historical Chart ──
st.markdown('<p class="section-title">Historical Price History</p>', unsafe_allow_html=True)
st.plotly_chart(
    chart_historical(df, col_name, cfg["color"], selected_asset, cfg["unit"]),
    use_container_width=True,
)

# ─────────────────────────────────────────────
# Prediction (only when button is pressed)
# ─────────────────────────────────────────────

if predict_btn:
    model_path = cfg["model_path"]
    scaler_path = cfg["scaler_path"]

    # Verify model files exist
    if not os.path.exists(model_path):
        st.error(f"Model file `{model_path}` not found. Please place all `.keras` and `.pkl` files in the app directory.")
        st.stop()

    with st.spinner("Loading LSTM model and generating forecast…"):
        model, scaler = load_model_and_scaler(model_path, scaler_path)
        series = df[col_name].values.astype(float)

        # ── Multi-step rolling forecast ──
        future_preds = predict_rolling(model, scaler, series, n_days)
        last_date = df["Date"].iloc[-1]

        # ── In-sample predictions for Actual vs. Predicted chart ──
        in_sample_preds = compute_in_sample_predictions(model, scaler, series)
        compare_actuals = series[-(30):]
        compare_dates   = df["Date"].values[-30:]

        # ── Error metrics from in-sample comparison ──
        mae, rmse = compute_errors(compare_actuals, in_sample_preds)

    # ── Prediction Result Box ──
    final_pred = future_preds[-1]
    days_label = f"{n_days}-day" if n_days > 1 else "Next-day"
    st.markdown(f"""
    <div class="prediction-box">
        <div class="prediction-label">{cfg['emoji']} {days_label} forecast · {selected_asset}</div>
        <div class="prediction-value">{cfg['unit']}{final_pred:,.4f}</div>
        <div class="prediction-meta">
            Projected for <b>{(last_date + pd.Timedelta(days=n_days)).strftime('%d %b %Y')}</b>
            &nbsp;·&nbsp; LSTM rolling forecast (window = 30)
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Forecast Chart ──
    st.markdown('<p class="section-title">Price Forecast Visualization</p>', unsafe_allow_html=True)
    st.plotly_chart(
        chart_forecast(df, col_name, cfg["color"], selected_asset, cfg["unit"],
                       future_preds, last_date),
        use_container_width=True,
    )

    # If multi-day, show forecast table
    if n_days > 1:
        future_dates_list = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=n_days, freq="B"
        )
        forecast_df = pd.DataFrame({
            "Date": [d.strftime("%d %b %Y") for d in future_dates_list],
            f"Forecast ({cfg['unit']})": [f"{v:,.4f}" for v in future_preds],
        })
        with st.expander("📋 Full forecast table", expanded=False):
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    # ── Actual vs Predicted ──
    st.markdown('<p class="section-title">Actual vs. Predicted — Last 30 Days</p>', unsafe_allow_html=True)
    st.plotly_chart(
        chart_actual_vs_predicted(
            compare_dates, compare_actuals, in_sample_preds,
            cfg["color"], selected_asset, cfg["unit"]
        ),
        use_container_width=True,
    )

    # ── Model Metrics Table ──
    st.markdown('<p class="section-title">Model Performance Metrics</p>', unsafe_allow_html=True)

    # Load pre-computed results from model_results.csv if available
    try:
        results_df = pd.read_csv("model_results.csv")
        asset_map = {"USD/TRY": "usd_try", "EUR/TRY": "eur_try", "Gold (USD/oz)": "gold_usd"}
        target_col = asset_map[selected_asset]
        filtered = results_df[results_df["Target"] == target_col].copy()
        filtered = filtered.rename(columns={"Model": "Algorithm", "Target": "Asset", "R2": "R²"})
        filtered["Asset"] = selected_asset

        # Highlight the LSTM row
        def highlight_lstm(row):
            if row["Algorithm"] == "LSTM":
                return ["background-color: rgba(56,139,255,0.10); color: #c8d8f0"] * len(row)
            return ["color: #6b8db3"] * len(row)

        st.dataframe(
            filtered[["Algorithm", "MAE", "RMSE", "R²"]].style.apply(highlight_lstm, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    except FileNotFoundError:
        # Fallback: show just computed metrics
        metrics_df = pd.DataFrame({
            "Metric": ["MAE", "RMSE"],
            "Value": [f"{mae:.4f}", f"{rmse:.4f}"],
            "Description": ["Mean Absolute Error", "Root Mean Square Error"],
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.info("ℹ️  `model_results.csv` not found — showing live computed metrics only.")

    st.success("✅ Forecast complete! Results shown above.")

else:
    # ── Idle state: show prompt ──
    st.info(
        f"👈 **Select an asset and forecast horizon** in the sidebar, "
        f"then click **Run Forecast** to generate LSTM predictions for **{selected_asset}**."
    )
