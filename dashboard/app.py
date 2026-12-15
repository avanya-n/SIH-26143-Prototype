
import os
import pandas as pd
import streamlit as st
import folium
import plotly.express as px
from streamlit_folium import st_folium

# ==========================================
# TERRAWATCH AI - PROFESSIONAL DASHBOARD
# ==========================================

st.set_page_config(
    page_title="TerraWatch AI",
    page_icon="🌊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GEO_DIR = os.path.join(BASE_DIR, "results", "geospatial")

SPILL_FILE = os.path.join(
    GEO_DIR, "IMG_07_TILE_001_spill_coordinates.csv"
)

AIS_FILE = os.path.join(
    BASE_DIR, "data", "ais", "sample_ais.csv"
)

CORRELATION_FILE = os.path.join(
    GEO_DIR, "ais_correlation_results.csv"
)

# ==========================================
# PROFESSIONAL OCEAN THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071426, #0b1f35);
    color: #eaf4ff;
}

[data-testid="stHeader"] {
    background: rgba(7, 20, 38, 0.95);
}

[data-testid="stSidebar"] {
    background-color: #0d2038;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #eaf4ff !important;
}

p, label, span {
    color: #d2e3f5;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #102b49, #143858);
    border: 1px solid #245477;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.22);
}

[data-testid="stMetricLabel"] {
    color: #9fc8e8 !important;
}

[data-testid="stMetricValue"] {
    color: #48c6ef !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #245477;
    border-radius: 10px;
}

hr {
    border-color: #245477;
}

.info-card {
    background: linear-gradient(145deg, #102b49, #143858);
    border: 1px solid #245477;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.hero-card {
    background: linear-gradient(110deg, #0d2b49, #075985);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #247ba0;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #ffffff;
}

.hero-subtitle {
    font-size: 16px;
    color: #c7eaff;
}

.small-note {
    color: #9fc8e8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD PROJECT DATA
# ==========================================

@st.cache_data
def load_data():
    spills = pd.read_csv(SPILL_FILE)
    vessels = pd.read_csv(AIS_FILE)
    correlations = pd.read_csv(CORRELATION_FILE)

    return spills, vessels, correlations


try:
    spills, vessels, correlations = load_data()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Could not load project data: {error}")
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero-card">
    <div class="hero-title">🌊 TERRAWATCH AI</div>
    <div class="hero-subtitle">
        AI-Powered Ocean Oil Spill Detection and Vessel Monitoring
    </div>
    <br>
    <div class="small-note">
        Satellite Image Analysis | U-Net Segmentation |
        Geospatial Mapping | AIS Correlation
    </div>
</div>
""", unsafe_allow_html=True)

st.warning(
    "DEMO MODE: AIS vessel records are SIMULATED. "
    "Candidate rankings demonstrate the correlation workflow "
    "and do not establish real vessel responsibility."
)

# ==========================================
# MONITORING OVERVIEW
# ==========================================

st.markdown("## 📊 Monitoring Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Detected Spill Regions",
        len(spills)
    )

with col2:
    st.metric(
        "Simulated Vessels",
        len(vessels)
    )

with col3:
    st.metric(
        "Candidate Matches",
        len(correlations)
    )

with col4:
    top_score = (
        correlations["Correlation_Score"].max()
        if not correlations.empty else 0
    )

    st.metric(
        "Top Correlation Score",
        f"{top_score:.2f}"
    )

st.divider()
# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.divider()

st.markdown("### 📊 Model Performance")

st.caption("Final test dataset evaluation - 22 images")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Dice Score", "0.7858")

with col2:
    st.metric("IoU Score", "0.6472")

with col3:
    st.metric("Precision", "0.8366")

with col4:
    st.metric("Recall", "0.7408")
# ==========================================
# IMPROVED INTERACTIVE MAP
# ==========================================

st.markdown("## 🗺️ Geospatial Monitoring Map")

st.caption(
    "Detected spill regions and simulated vessel positions "
    "are displayed separately."
)

map_center = [
    spills["Latitude"].mean(),
    spills["Longitude"].mean()
]

m = folium.Map(
    location=map_center,
    zoom_start=11,
    tiles="OpenStreetMap",
    control_scale=True
)

# Spill regions - red circular markers
for _, spill in spills.iterrows():

    region = int(spill["Region"])

    popup_html = f"""
    <div style="width:220px;font-family:Arial;">
        <h4 style="color:#dc2626;">Oil Spill Region {region}</h4>
        <b>Detected area:</b> {int(spill['Area_pixels'])} pixels<br>
        <b>Latitude:</b> {spill['Latitude']:.6f}<br>
        <b>Longitude:</b> {spill['Longitude']:.6f}<br>
        <b>Source:</b> U-Net prediction
    </div>
    """

    folium.CircleMarker(
        location=[
            spill["Latitude"],
            spill["Longitude"]
        ],
        radius=10,
        color="#991b1b",
        weight=3,
        fill=True,
        fill_color="#ef4444",
        fill_opacity=0.9,
        popup=folium.Popup(popup_html, max_width=300),
        tooltip=f"🔴 Spill Region {region}"
    ).add_to(m)

# Simulated vessel markers - blue ship icons
for _, vessel in vessels.iterrows():

    popup_html = f"""
    <div style="width:220px;font-family:Arial;">
        <h4 style="color:#0284c7;">{vessel['Vessel_Name']}</h4>
        <b>MMSI:</b> {vessel['MMSI']}<br>
        <b>Latitude:</b> {vessel['Latitude']:.5f}<br>
        <b>Longitude:</b> {vessel['Longitude']:.5f}<br>
        <b>Speed:</b> {vessel['Speed_knots']} knots<br>
        <b>Course:</b> {vessel['Course_degrees']}°<br>
        <b style="color:#dc2626;">SIMULATED AIS DATA</b>
    </div>
    """

    folium.Marker(
        location=[
            vessel["Latitude"],
            vessel["Longitude"]
        ],
        popup=folium.Popup(popup_html, max_width=300),
        tooltip=f"🚢 {vessel['Vessel_Name']} (SIMULATED)",
        icon=folium.Icon(
            color="blue",
            icon="ship",
            prefix="fa"
        )
    ).add_to(m)

# Map legend
legend_html = """
<div style="
position: fixed;
bottom: 35px;
left: 35px;
z-index: 9999;
background-color: white;
padding: 12px 16px;
border: 2px solid #64748b;
border-radius: 10px;
font-size: 13px;
color: #1e293b;
">
<b>MAP LEGEND</b><br>
<span style="color:#ef4444;">●</span>
Detected spill region<br>
<span style="color:#0284c7;">🚢</span>
Simulated vessel
</div>
"""

m.get_root().html.add_child(
    folium.Element(legend_html)
)

# Automatically fit map around all markers
all_points = []

for _, row in spills.iterrows():
    all_points.append([
        row["Latitude"],
        row["Longitude"]
    ])

for _, row in vessels.iterrows():
    all_points.append([
        row["Latitude"],
        row["Longitude"]
    ])

if all_points:
    m.fit_bounds(all_points)

folium.LayerControl().add_to(m)

st_folium(
    m,
    width=None,
    height=600,
    returned_objects=[]
)

st.caption(
    "🔴 Red circles = U-Net detected spill regions | "
    "🚢 Blue ships = simulated AIS vessel positions"
)

st.divider()

# ==========================================
# DETECTED SPILL COORDINATES
# ==========================================

st.markdown("## 📍 Detected Spill Coordinates")

st.dataframe(
    spills,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# SATELLITE IMAGE ANALYSIS
# ==========================================

st.divider()

st.markdown("## 🛰️ Satellite Image Analysis")

st.caption(
    "Visual inspection of satellite imagery and oil-spill "
    "regions identified by the U-Net model."
)

overlay_path = os.path.join(
    GEO_DIR, "IMG_07_TILE_001_overlay.png"
)

comparison_path = os.path.join(
    GEO_DIR, "IMG_07_TILE_001_comparison.png"
)

rgb_comparison_path = os.path.join(
    GEO_DIR, "IMG_07_TILE_001_rgb_tiff_comparison.png"
)

# Three-column professional dashboard layout
visual_col, analysis_col = st.columns([2, 1])

with visual_col:

    st.markdown("### 🔴 AI Detection Overlay")

    if os.path.exists(overlay_path):
        st.image(
            overlay_path,
            caption="U-Net predicted spill regions highlighted in red",
            use_container_width=True
        )
    else:
        st.info(
            "Prediction overlay is currently unavailable. "
            "Run the geospatial prediction pipeline to regenerate it."
        )

    st.markdown("### Ground Truth vs Prediction")

    if os.path.exists(comparison_path):
        st.image(
            comparison_path,
            caption="Ground truth compared with U-Net prediction",
            use_container_width=True
        )
    else:
        st.info(
            "The original comparison image is unavailable. "
            "The ground-truth comparison has not been regenerated."
        )

with analysis_col:

    st.markdown("### 🧠 Model Performance")

    st.caption("Final test dataset evaluation")

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric("Dice Score", "0.7858")
        st.metric("Precision", "0.8366")

    with metric2:
        st.metric("IoU Score", "0.6472")
        st.metric("Recall", "0.7408")

    st.markdown("""
    <div class="info-card">
        <b>MODEL INFORMATION</b><br><br>
        Model: best_unet_old.pth<br>
        Architecture: U-Net<br>
        Threshold: 0.75<br>
        Test images: 22<br>
        Evaluation: Test dataset
    </div>
    """, unsafe_allow_html=True)

st.markdown("### RGB and GeoTIFF Comparison")

if os.path.exists(rgb_comparison_path):
    st.image(
        rgb_comparison_path,
        caption="RGB image and corresponding GeoTIFF comparison",
        use_container_width=True
    )
else:
    st.info(
        "RGB and GeoTIFF comparison is unavailable. "
        "The original comparison output needs to be regenerated."
    )

st.caption(
    "Model metrics represent the held-out test dataset. "
    "They are not live performance measurements of every uploaded scene."
)


# ==========================================
# AIS VESSEL CORRELATION
# ==========================================

st.markdown("## 🚢 AIS Vessel Correlation Analysis")

st.info(
    "The following vessel candidates use simulated AIS records. "
    "Correlation scores are demonstration outputs, not real attribution."
)

if correlations.empty:
    st.warning("No vessel correlation candidates available.")
    st.stop()

selected_region = st.selectbox(
    "Select Spill Region",
    sorted(correlations["Spill_Region"].unique()),
    format_func=lambda value: f"Spill Region {int(value)}"
)

filtered = correlations[
    correlations["Spill_Region"] == selected_region
].sort_values("Candidate_Rank")

st.markdown("### Ranked Vessel Candidates")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# CORRELATION SCORE CHART
# ==========================================

st.markdown("### 📊 Vessel Correlation Scores")

fig = px.bar(
    filtered.sort_values(
        "Correlation_Score",
        ascending=False
    ),
    x="Vessel_Name",
    y="Correlation_Score",
    color="Correlation_Score",
    text="Correlation_Score",
    hover_data=[
        "Distance_km",
        "Time_Difference_hours",
        "Candidate_Rank"
    ],
    title=f"Candidate Scores - Spill Region {int(selected_region)}",
    color_continuous_scale="Blues"
)

fig.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b1f35",
    plot_bgcolor="#0b1f35",
    font_color="#eaf4ff",
    xaxis_title="Simulated Vessel",
    yaxis_title="Correlation Score",
    yaxis_range=[0, 110]
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# DOWNLOAD PROJECT RESULTS
# ==========================================

st.divider()

st.markdown("### 📥 Download Analysis Results")

download_col1, download_col2 = st.columns(2)

with download_col1:
    spill_csv = spills.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Spill Coordinates",
        data=spill_csv,
        file_name="terrawatch_spill_coordinates.csv",
        mime="text/csv"
    )

with download_col2:
    correlation_csv = correlations.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Vessel Correlation Results",
        data=correlation_csv,
        file_name="terrawatch_vessel_correlations_SIMULATED.csv",
        mime="text/csv"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="info-card" style="text-align:center;">
    <h3>🌊 TerraWatch AI</h3>
    <b>Minor Project | AI-Based Ocean Oil Spill Monitoring</b>
    <p>
        Satellite Image Segmentation | Geospatial Analysis |
        Simulated AIS Vessel Correlation
    </p>
    <span class="small-note">
        Research prototype. Simulated vessel candidates do not
        establish responsibility for an oil spill.
    </span>
</div>
""", unsafe_allow_html=True)
