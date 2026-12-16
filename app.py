
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from io import BytesIO

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Crop Yield Prediction System",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Crop Yield Prediction & Monitoring System")
st.caption("Soy Bean and Groundnut | 2025/2026 Agricultural Season")

# --------------------------------------------------
# CROP-SPECIFIC BENCHMARKS
# --------------------------------------------------

BENCHMARKS = {
    "Soy Bean": 0.024154589371980676,
    "Groundnut": 0.013047227026820709
}

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    required = [
        "id",
        "crop_cla_2",
        "total_area_ha",
        "NDVI_mean",
        "EVI_mean",
        "Rainfall_mm_sum"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["id"] = df["id"].astype(str)
    df["total_area_ha"] = pd.to_numeric(
        df["total_area_ha"], errors="coerce"
    )

    df["crop_cla_2"] = df["crop_cla_2"].replace({
        "Soybean": "Soy Bean",
        "Groundnuts": "Groundnut"
    })

    df = df[df["crop_cla_2"].isin(BENCHMARKS)].copy()

    return df


# Find the packaged dataset automatically
possible_files = [
    Path("application_dataset.csv"),
    Path("app_data.csv"),
    Path("crop_yield_application_data.csv"),
    Path("Crop_Yield_Application_Data.csv")
]

data_file = next(
    (p for p in possible_files if p.exists()),
    None
)

if data_file:
    try:
        df = load_data(data_file)
    except Exception as e:
        st.error(f"Dataset error: {e}")
        st.stop()
else:
    uploaded = st.sidebar.file_uploader(
        "Upload application dataset (CSV)",
        type=["csv"]
    )

    if uploaded is None:
        st.info(
            "Upload your application dataset to begin."
        )
        st.stop()

    try:
        df = load_data(uploaded)
    except Exception as e:
        st.error(f"Dataset error: {e}")
        st.stop()


# --------------------------------------------------
# YIELD ESTIMATION
# --------------------------------------------------

df["Benchmark_Yield_t_ha"] = (
    df["crop_cla_2"].map(BENCHMARKS)
)

df["Estimated_Production_t"] = (
    df["total_area_ha"] *
    df["Benchmark_Yield_t_ha"]
)

# --------------------------------------------------
# HARVEST MONITORING
# --------------------------------------------------

if "harvest_records" not in st.session_state:
    st.session_state.harvest_records = {}

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select section",
    [
        "Dashboard",
        "Farm Search",
        "Yield Estimation",
        "Harvest Monitoring",
        "Reports",
        "About the Model"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Agricultural Overview")

    total_farms = len(df)
    total_area = df["total_area_ha"].sum()
    total_production = df["Estimated_Production_t"].sum()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Farms", f"{total_farms:,}")
    c2.metric("Total Planted Area", f"{total_area:,.2f} ha")
    c3.metric(
        "Estimated Production",
        f"{total_production:,.3f} tonnes"
    )

    st.divider()

    st.subheader("Crop Distribution")

    crop_summary = df.groupby("crop_cla_2").agg(
        Farms=("id", "count"),
        Area_Ha=("total_area_ha", "sum"),
        Estimated_Production_t=(
            "Estimated_Production_t", "sum"
        )
    ).reset_index()

    left, right = st.columns(2)

    with left:
        st.dataframe(
            crop_summary,
            use_container_width=True,
            hide_index=True
        )

    with right:
        st.bar_chart(
            crop_summary.set_index("crop_cla_2")["Farms"]
        )

    st.subheader("Estimated Production by Crop")

    st.bar_chart(
        crop_summary.set_index("crop_cla_2")[
            "Estimated_Production_t"
        ]
    )

    st.subheader("Farm-level Overview")

    st.dataframe(
        df[
            [
                "id",
                "crop_cla_2",
                "total_area_ha",
                "Benchmark_Yield_t_ha",
                "Estimated_Production_t"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# FARM SEARCH
# --------------------------------------------------

elif page == "Farm Search":

    st.header("Individual Farm Profiles")

    farm_id = st.text_input("Enter Farm ID")

    if farm_id:

        farm = df[df["id"] == farm_id]

        if farm.empty:
            st.warning("Farm ID not found.")
        else:

            farm = farm.iloc[0]

            st.subheader(f"Farm ID: {farm_id}")

            c1, c2, c3 = st.columns(3)

            c1.metric("Crop", farm["crop_cla_2"])
            c2.metric(
                "Area",
                f"{farm['total_area_ha']:.2f} ha"
            )
            c3.metric(
                "Estimated Production",
                f"{farm['Estimated_Production_t']:.4f} tonnes"
            )

            st.subheader("Vegetation and Climate Indicators")

            indicators = [
                "NDVI_mean",
                "NDVI_max",
                "EVI_mean",
                "EVI_max",
                "NDRE_mean",
                "NDRE_max",
                "NDMI_mean",
                "SAVI_mean",
                "Rainfall_mm_sum",
                "Mean_Temp_C_mean",
                "Mean_Daily_Max_Temp_C_mean",
                "Mean_Daily_Min_Temp_C_mean"
            ]

            available = [
                c for c in indicators if c in df.columns
            ]

            profile = pd.DataFrame({
                "Indicator": available,
                "Value": [farm[c] for c in available]
            })

            st.dataframe(
                profile,
                use_container_width=True,
                hide_index=True
            )

            metadata = [
                "planting_date",
                "observation_months",
                "first_observation",
                "last_observation"
            ]

            for col in metadata:
                if col in df.columns:
                    st.write(f"**{col}:** {farm[col]}")


# --------------------------------------------------
# YIELD ESTIMATION
# --------------------------------------------------

elif page == "Yield Estimation":

    st.header("Crop Yield Estimation")

    selected_crop = st.selectbox(
        "Select crop",
        list(BENCHMARKS.keys())
    )

    crop_df = df[
        df["crop_cla_2"] == selected_crop
    ].copy()

    benchmark = BENCHMARKS[selected_crop]

    st.info(
        f"Current crop-specific median benchmark: "
        f"{benchmark:.5f} tonnes/ha"
    )

    st.subheader("Estimate an Individual Farm")

    farm_options = crop_df["id"].tolist()

    selected_farm = st.selectbox(
        "Select Farm ID",
        farm_options
    )

    farm = crop_df[
        crop_df["id"] == selected_farm
    ].iloc[0]

    area = float(farm["total_area_ha"])

    estimated_yield = benchmark
    estimated_production = area * estimated_yield

    a, b, c = st.columns(3)

    a.metric("Farm Area", f"{area:.2f} ha")
    b.metric(
        "Estimated Yield",
        f"{estimated_yield:.5f} t/ha"
    )
    c.metric(
        "Estimated Production",
        f"{estimated_production:.4f} tonnes"
    )

    st.subheader("All Farms in Selected Crop")

    st.dataframe(
        crop_df[
            [
                "id",
                "total_area_ha",
                "Benchmark_Yield_t_ha",
                "Estimated_Production_t"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# HARVEST MONITORING
# --------------------------------------------------

elif page == "Harvest Monitoring":

    st.header("Actual Harvest Recording")

    st.write(
        "Record actual harvested quantities and compare "
        "them with estimated production."
    )

    selected_farm = st.selectbox(
        "Select Farm ID",
        df["id"].tolist(),
        key="harvest_farm"
    )

    farm = df[df["id"] == selected_farm].iloc[0]

    st.write(f"**Crop:** {farm['crop_cla_2']}")
    st.write(
        f"**Planted area:** {farm['total_area_ha']:.2f} ha"
    )
    st.write(
        f"**Estimated production:** "
        f"{farm['Estimated_Production_t']:.4f} tonnes"
    )

    actual_kg = st.number_input(
        "Enter actual harvested quantity (kg)",
        min_value=0.0,
        step=10.0,
        key=f"harvest_{selected_farm}"
    )

    if st.button("Save Harvest Record"):

        if actual_kg <= 0:
            st.warning("Enter a harvest quantity greater than zero.")
        else:
            st.session_state.harvest_records[
                selected_farm
            ] = actual_kg

            st.success("Harvest record saved for this session.")

    if selected_farm in st.session_state.harvest_records:

        actual_kg = st.session_state.harvest_records[
            selected_farm
        ]

        actual_tonnes = actual_kg / 1000

        actual_yield = (
            actual_tonnes / farm["total_area_ha"]
        )

        difference = (
            actual_tonnes -
            farm["Estimated_Production_t"]
        )

        st.divider()

        st.subheader("Harvest Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Actual Harvest",
            f"{actual_tonnes:.4f} tonnes"
        )

        c2.metric(
            "Actual Yield",
            f"{actual_yield:.5f} t/ha"
        )

        c3.metric(
            "Difference",
            f"{difference:+.4f} tonnes"
        )

        if difference >= 0:
            st.success("Actual harvest met or exceeded the estimate.")
        else:
            st.warning("Actual harvest was below the estimate.")

    if st.session_state.harvest_records:

        st.subheader("Recorded Harvests")

        records = []

        for farm_id, kg in st.session_state.harvest_records.items():

            f = df[df["id"] == farm_id].iloc[0]

            actual_t = kg / 1000

            records.append({
                "Farm_ID": farm_id,
                "Crop": f["crop_cla_2"],
                "Area_ha": f["total_area_ha"],
                "Estimated_Production_t": f["Estimated_Production_t"],
                "Actual_Harvest_kg": kg,
                "Actual_Production_t": actual_t,
                "Actual_Yield_t_ha": (
                    actual_t / f["total_area_ha"]
                ),
                "Difference_t": (
                    actual_t - f["Estimated_Production_t"]
                )
            })

        harvest_df = pd.DataFrame(records)

        st.dataframe(
            harvest_df,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# REPORTS
# --------------------------------------------------

elif page == "Reports":

    st.header("Reports and Data Exports")

    st.subheader("Farm-level Estimates")

    report = df.copy()

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        report.to_excel(
            writer,
            sheet_name="Farm Estimates",
            index=False
        )

        summary = report.groupby("crop_cla_2").agg(
            Farms=("id", "count"),
            Total_Area_ha=("total_area_ha", "sum"),
            Estimated_Production_t=(
                "Estimated_Production_t", "sum"
            )
        ).reset_index()

        summary.to_excel(
            writer,
            sheet_name="Crop Summary",
            index=False
        )

        if st.session_state.harvest_records:

            harvest_records = []

            for farm_id, kg in st.session_state.harvest_records.items():

                f = df[df["id"] == farm_id].iloc[0]

                actual_t = kg / 1000

                harvest_records.append({
                    "Farm_ID": farm_id,
                    "Crop": f["crop_cla_2"],
                    "Area_ha": f["total_area_ha"],
                    "Actual_Harvest_kg": kg,
                    "Actual_Yield_t_ha": (
                        actual_t / f["total_area_ha"]
                    ),
                    "Estimated_Production_t": (
                        f["Estimated_Production_t"]
                    )
                })

            pd.DataFrame(harvest_records).to_excel(
                writer,
                sheet_name="Harvest Monitoring",
                index=False
            )

    st.download_button(
        label="📥 Download Excel Report",
        data=output.getvalue(),
        file_name="Crop_Yield_Report_2025_2026.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.download_button(
        label="📥 Download Farm Estimates CSV",
        data=report.to_csv(index=False),
        file_name="Farm_Yield_Estimates.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# ABOUT THE MODEL
# --------------------------------------------------

elif page == "About the Model":

    st.header("About the Crop Yield Estimation System")

    st.markdown("""
    ### Data sources and methodology

    The application uses farm-level agricultural data
    integrated with satellite-derived vegetation indicators
    and climate information.

    **Vegetation indicators**
    - NDVI
    - EVI
    - NDRE
    - NDMI
    - SAVI

    **Climate indicators**
    - Accumulated rainfall
    - Mean temperature
    - Mean daily maximum temperature
    - Mean daily minimum temperature

    ### Estimation approach

    The current application uses crop-specific historical
    median yield benchmarks:

    - Soy Bean: 0.02415 tonnes/ha
    - Groundnut: 0.01305 tonnes/ha

    Estimated production is calculated as:

    Estimated Production (tonnes) =
    Planted Area (ha) × Benchmark Yield (tonnes/ha)

    ### Important limitations

    These estimates are baseline planning estimates.
    They are not validated machine-learning forecasts.

    The current dataset contains 17 Soy Bean farms and
    8 Groundnut farms.

    Additional seasons and verified harvest observations
    are required to develop and validate more reliable
    predictive models.
    """)

st.sidebar.divider()
st.sidebar.caption("Crop Yield Prediction System | 2025/2026")
