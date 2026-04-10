import os
import sys
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Add project root to sys.path so 'config' can be resolved
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from config import FEATURES, PREDICTION_BACKEND_URL, DATASET_PATH
from src.data.preprocess import preprocess

st.set_page_config(page_title="Lenovo NVMe Dashboard", layout="wide", page_icon="💽")

# =========================================================
# LENOVO ENTERPRISE THEME
# =========================================================
st.markdown("""
    <style>
        .reportview-container {
            background: #0f111a;
            color: #ffffff;
        }
        .main {
            background-color: #0f111a;
        }
        h1, h2, h3 {
            color: #E2231A !important;
            font-family: 'Inter', sans-serif;
            font-weight: 800;
        }
        .stButton>button {
            background-color: #E2231A;
            color: white;
            font-weight: bold;
            border-radius: 8px;
            border: none;
            transition: all 0.3s;
            width: 100%;
        }
        .stButton>button:hover {
            background-color: #C01B15;
            color: white;
            transform: translateY(-2px);
            box-shadow: 0px 4px 10px rgba(226,35,26,0.5);
        }
        [data-testid="stMetricValue"] {
            color: #E2231A;
            font-size: 2rem;
            font-weight: 700;
        }
        .stDataFrame {
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
        }
    </style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD CACHED DATA
# =========================================================
@st.cache_data
def load_data():
    try:
        return pd.read_csv("data/processed/cleaned_data.csv")
    except FileNotFoundError:
        # Fallback to raw if processed doesn't exist yet
        return pd.read_csv(DATASET_PATH)

df = load_data()
df = preprocess(df) # Standardizes column names from raw data

def get_prediction_from_api(payload, explain=False):
    url = f"{PREDICTION_BACKEND_URL}?explain=true" if explain else PREDICTION_BACKEND_URL
    response = requests.post(url, json=payload, timeout=5)
    response.raise_for_status()
    return response.json()

# =========================================================
# PARAMETER HELPERS
# =========================================================
def build_payload(temperature, life_used, power_hours, media_errors, crc_errors,
                  shutdowns, total_bytes_written, total_bytes_read, read_error_rate, write_error_rate):
    return {
        "Temperature": temperature,
        "Percent_Life_Used": life_used,
        "Power_On_Hours": power_hours,
        "Media_Errors": media_errors,
        "CRC_Errors": crc_errors,
        "Unsafe_Shutdown_Count": shutdowns,
        "Total_Bytes_Written": total_bytes_written,
        "Total_Bytes_Read": total_bytes_read,
        "Read_Error_Rate": read_error_rate,
        "Write_Error_Rate": write_error_rate,
    }

def classify_risk(prob):
    from config import HIGH_RISK, MEDIUM_RISK
    if prob > HIGH_RISK: return "HIGH"
    if prob > MEDIUM_RISK: return "MEDIUM"
    return "LOW"

# =========================================================
# HEADER
# =========================================================
st.title("💽 NVMe Predictive Maintenance Dashboard")
st.markdown("### **Enterprise Monitoring & Failure Analytics Engine**")
st.markdown("---")

# =========================================================
# SIDEBAR CONTROLS
# =========================================================
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/b/b8/Lenovo_logo_2015.svg", width=150)
    st.markdown("## 🔧 Drive Parameters")
    st.markdown("Use the sliders and inputs to simulate a single NVMe drive.")

    temperature = st.slider("Temperature (°C)", 20, 100, 50)
    life_used = st.slider("Percent Life Used", 0, 100, 50)
    power_hours = st.number_input("Power On Hours", 1, 100000, 5000)
    media_errors = st.number_input("Media Errors", 0, 1000, 0)
    crc_errors = st.number_input("CRC Errors", 0, 1000, 0)
    shutdowns = st.number_input("Unsafe Shutdowns", 0, 100, 0)
    total_bytes_written = st.number_input("Total Bytes Written (TB)", 0.0, 100000.0, 100.0)
    total_bytes_read = st.number_input("Total Bytes Read (TB)", 0.0, 100000.0, 100.0)
    read_error_rate = st.slider("Read Error Rate", 0.0, 0.1, 0.01)
    write_error_rate = st.slider("Write Error Rate", 0.0, 0.1, 0.01)
    st.markdown("---")

    auto_refresh = st.checkbox("Auto-refresh fleet every 10 sec", value=False)
    st.markdown("---")
    st.markdown("**Architecture note:** Inference and SHAP computations are executed asynchronously on the FastAPI backend microservice.")

payload = build_payload(
    temperature, life_used, power_hours, media_errors, crc_errors,
    shutdowns, total_bytes_written, total_bytes_read, read_error_rate, write_error_rate
)

# =========================================================
# LIVE PREDICTION ENGINE
# =========================================================
if st.sidebar.button("🚀 Analyze Drive Health"):
    try:
        result = get_prediction_from_api(payload, explain=True)
    except Exception as e:
        st.error(f"⚠️ API unavailable. Ensure FastAPI is running on {PREDICTION_BACKEND_URL}.")
        st.error(f"Error details: {e}")
        result = None

    if result is not None:
        st.markdown("---")
        st.subheader("💡 Detailed Live Diagnostics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.subheader("Status Metrics")
            m1, m2 = st.columns(2)
            m1.metric("Current Status", "FAILURE PENDING" if result["failure_prediction"] else "HEALTHY")
            m2.metric("Failure Probability", f"{result['failure_probability']*100:.1f}%")
            st.metric("Detected Risk Level", result["risk_level"])

        with col2:
            st.subheader("Risk Assessment")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["failure_probability"] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "rgba(0,0,0,0)"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': "rgba(46, 204, 113, 0.8)"},
                        {'range': [30, 70], 'color': "rgba(241, 196, 15, 0.8)"},
                        {'range': [70, 100], 'color': "rgba(226, 35, 26, 0.9)"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': result["failure_probability"] * 100
                    }
                }
            ))
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col3:
            st.subheader("SHAP Explainability")
            shap_impact = result.get("shap_values", [])
            if shap_impact:
                shap_df = pd.DataFrame(shap_impact)
                shap_df["abs"] = shap_df["impact"].abs()
                shap_df = shap_df.sort_values("abs", ascending=True).tail(5)

                fig_shap = px.bar(shap_df, x="impact", y="feature", orientation='h',
                                  color="impact", color_continuous_scale=["#2ECC71", "#E2231A"])
                fig_shap.update_layout(height=280, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.info("SHAP metrics not available for this prediction.")

        with col4:
            st.subheader("Top Failure Patterns")
            if result.get("failure_patterns"):
                for pattern in result["failure_patterns"]:
                    st.write(f"• {pattern} detected")
                
                st.markdown("---")
                top_pattern = result.get('top_pattern', 'None')
                st.success(f"Primary Failure Cause: {top_pattern}")
            else:
                st.success("✅ Nominal: No Failure Patterns detected.")
            
            # Draw Pattern Scores Chart
            scores_dict = result.get("pattern_scores", {})
            if scores_dict:
                # Sort descending
                sorted_scores = sorted(scores_dict.items(), key=lambda item: item[1], reverse=True)[:5]
                pattern_df = pd.DataFrame(sorted_scores, columns=["Pattern", "Score"])
                
                fig_patterns = px.bar(
                    pattern_df,
                    x="Score",
                    y="Pattern",
                    orientation="h",
                    color="Score",
                    color_continuous_scale=["#2ECC71", "#E2231A"],
                    range_x=[0, 1.0]
                )
                fig_patterns.update_layout(height=280, showlegend=False, margin=dict(l=0, r=0, t=20, b=0), yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig_patterns, use_container_width=True)

st.markdown("---")

# =========================================================
# MULTI-DRIVE FLEET SIMULATION
# =========================================================
st.subheader("🌐 Global Fleet Analytics: Live Multi-Drive Simulation")

multi_col1, multi_col2 = st.columns([2, 1])

with multi_col1:
    sample_df = df.sample(min(10, len(df)), random_state=np.random.randint(0, 1000))
    batch_df = sample_df.copy()

    try:
        probs = []
        fmodes = []
        for _, row in batch_df.iterrows():
            r_payload = {
                "Temperature": row["Temperature"],
                "Percent_Life_Used": row["Percent_Life_Used"],
                "Power_On_Hours": row["Power_On_Hours"],
                "Media_Errors": row["Media_Errors"],
                "CRC_Errors": row["CRC_Errors"],
                "Unsafe_Shutdown_Count": row["Unsafe_Shutdown_Count"],
                "Total_Bytes_Written": row["Total_Bytes_Written"],
                "Total_Bytes_Read": row["Total_Bytes_Read"],
                "Read_Error_Rate": row["Read_Error_Rate"],
                "Write_Error_Rate": row["Write_Error_Rate"],
            }
            res = get_prediction_from_api(r_payload)
            probs.append(res["failure_probability"])
            fmodes.append(res.get("top_pattern", "None"))

        sample_df = sample_df.reset_index(drop=True)
        sample_df["Risk Probability"] = np.round(probs, 2)
        sample_df["Risk Level"] = sample_df["Risk Probability"].apply(classify_risk)
        sample_df["Failure Mode"] = fmodes

        multi_df = sample_df[["Drive_ID", "Vendor", "Model", "Temperature", "Percent_Life_Used", "Risk Probability", "Risk Level", "Failure Mode"]].copy()
        multi_df = multi_df.rename(columns={
            "Temperature": "Temp (°C)",
            "Percent_Life_Used": "Life (%)"
        })
        multi_df = multi_df.sort_values("Risk Probability", ascending=False)

        high_risk = multi_df[multi_df["Risk Level"] == "HIGH"]
        if not high_risk.empty:
            st.error(f"🚨 {len(high_risk)} drives at HIGH RISK! Review the top devices immediately.")

        st.dataframe(multi_df, use_container_width=True)
    except Exception as e:
        st.error("Batch fleet prediction failed. Ensure FastAPI backend is running.")

with multi_col2:
    if 'multi_df' in locals() and not multi_df.empty:
        risk_counts = multi_df["Risk Level"].value_counts().reset_index()
        risk_counts.columns = ['Risk Level', 'Count']
        fig_pie = px.pie(risk_counts, values='Count', names='Risk Level', hole=0.4,
                         color='Risk Level',
                         color_discrete_map={'HIGH':'#E2231A', 'MEDIUM':'#F1C40F', 'LOW':'#2ECC71'})
        fig_pie.update_layout(title_text="Fleet Health Distribution", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Fleet distribution unavailable until simulation completes.")

# =========================================================
# EXPLORATORY ANALYTICS
# =========================================================
st.markdown("---")
st.subheader("🔍 Advanced Trend Analytics")

col_a, col_b = st.columns(2)

with col_a:
    fig_scatter = px.scatter(df.sample(min(500, len(df)), random_state=np.random.randint(0, 1000)), 
                             x="Percent_Life_Used", y="Temperature", 
                             color="Failure_Flag", opacity=0.7,
                             labels={"Failure_Flag": "Failure Status (1=Fail)"},
                             color_continuous_scale=["#2ECC71", "#E2231A"],
                             title="Thermal Wear vs Device Lifetime")
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_b:
    errors = df.groupby(["Vendor", "Failure_Flag"])["Media_Errors"].mean().reset_index()
    fig_bar = px.bar(errors, x="Vendor", y="Media_Errors", color="Failure_Flag", 
                     barmode="group",
                     title="Average Media Errors Leading to Failure By Vendor",
                     color_continuous_scale=["#2ECC71", "#E2231A"])
    st.plotly_chart(fig_bar, use_container_width=True)

# Auto refresh handler pushed to bottom to avoid thread blocking the rest of the stream
if auto_refresh:
    time.sleep(10)
    st.rerun()