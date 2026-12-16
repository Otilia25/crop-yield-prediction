
import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path
from io import BytesIO

BASE_DIR = Path(__file__).parent

with open(BASE_DIR / "crop_benchmarks.json") as f:
    BENCHMARKS = json.load(f)

SUPPORTED_CROPS = ["Soy Bean", "Groundnut"]

st.set_page_config(
    page_title="Crop Yield Prediction System",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Crop Yield Prediction System")
st.caption("Smallholder Farm Yield Estimation | 2025/2026")

st.info(
    "Current version uses crop-specific historical median "
    "yield benchmarks. It is a preliminary estimation tool, "
    "not yet a validated satellite-based machine-learning model."
)

# Sidebar
st.sidebar.header("Application Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload farm dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
else:
    df = pd.read_csv(BASE_DIR / "app_farms.csv")
    st.sidebar.success("Using saved demonstration dataset")

# Validate required fields
if "area_new" in df.columns and "total_area_ha" not in df.columns:
    df = df.rename(columns={"area_new": "total_area_ha"})

required = ["id", "crop_cla_2", "total_area_ha"]
missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Clean data
df["id"] = df["id"].astype(str).str.strip()
df["crop_cla_2"] = df["crop_cla_2"].astype(str).str.strip()
df["total_area_ha"] = pd.to_numeric(
    df["total_area_ha"], errors="coerce"
)

df = df[
    df["crop_cla_2"].isin(SUPPORTED_CROPS)
].copy()

df = df.dropna(
    subset=["id", "crop_cla_2", "total_area_ha"]
)

df = df[df["total_area_ha"] > 0]

if df.empty:
    st.warning("No valid Soy Bean or Groundnut records found.")
    st.stop()

# Crop filter
crop_options = ["All crops"] + SUPPORTED_CROPS

selected_crop = st.sidebar.selectbox(
    "Select crop",
    crop_options
)

if selected_crop != "All crops":
    df = df[df["crop_cla_2"] == selected_crop].copy()

if df.empty:
    st.warning("No farms available for this selection.")
    st.stop()

# Yield estimation
df["Estimated_Yield_t_ha"] = (
    df["crop_cla_2"].map(BENCHMARKS)
)

df["Expected_Harvest_tonnes"] = (
    df["Estimated_Yield_t_ha"] * df["total_area_ha"]
)

df["Expected_Harvest_kg"] = (
    df["Expected_Harvest_tonnes"] * 1000
)

df["Estimation_Method"] = "Crop-specific median baseline"

# Dashboard metrics
st.subheader("Farm Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total farms", f"{len(df):,}")
col2.metric("Total area (ha)", f"{df['total_area_ha'].sum():,.2f}")
col3.metric(
    "Expected harvest (kg)",
    f"{df['Expected_Harvest_kg'].sum():,.0f}"
)
col4.metric(
    "Expected harvest (tonnes)",
    f"{df['Expected_Harvest_tonnes'].sum():,.2f}"
)

# Crop summaries
st.subheader("Crop-Level Estimates")

summary = df.groupby("crop_cla_2").agg(
    Farms=("id", "nunique"),
    Total_Area_ha=("total_area_ha", "sum"),
    Benchmark_Yield_t_ha=("Estimated_Yield_t_ha", "first"),
    Expected_Harvest_tonnes=("Expected_Harvest_tonnes", "sum"),
    Expected_Harvest_kg=("Expected_Harvest_kg", "sum")
).reset_index()

st.dataframe(summary, use_container_width=True)

# Farm-level estimates
st.subheader("Farm-Level Yield Estimates")

display_columns = [
    "id",
    "crop_cla_2",
    "total_area_ha",
    "Estimated_Yield_t_ha",
    "Expected_Harvest_tonnes",
    "Expected_Harvest_kg"
]

st.dataframe(
    df[display_columns].round(4),
    use_container_width=True,
    hide_index=True
)

# Charts
st.subheader("Expected Harvest by Crop")

chart_data = summary.set_index("crop_cla_2")[
    "Expected_Harvest_tonnes"
]

st.bar_chart(chart_data)

st.subheader("Farm Area Distribution")
st.bar_chart(
    df.set_index("id")["total_area_ha"]
)

# Download CSV
csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download farm predictions (CSV)",
    data=csv_data,
    file_name="crop_yield_predictions.csv",
    mime="text/csv"
)

# Download Excel
excel_buffer = BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:
    df.to_excel(
        writer,
        sheet_name="Farm Predictions",
        index=False
    )
    summary.to_excel(
        writer,
        sheet_name="Crop Summary",
        index=False
    )

st.download_button(
    "Download prediction report (Excel)",
    data=excel_buffer.getvalue(),
    file_name="crop_yield_prediction_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.divider()

st.caption(
    "Model status: Preliminary baseline. "
    "Predictions use historical crop-specific median yields. "
    "Satellite and climate variables are retained for future model development."
)
