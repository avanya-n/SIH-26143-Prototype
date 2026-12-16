"""
TerraWatch AI — Marine Intelligence & Oil Spill Monitoring Platform.

Main Streamlit application entry point (`streamlit run dashboard/app.py`).
Integrates:
- Copernicus Data Space Ecosystem (CDSE) Sentinel-1 STAC discovery
- Open live AIS (Digitraffic Marine / optional BarentsWatch) + CSV / Simulated fallback
- Existing PyTorch U-Net oil spill segmentation & geospatial extraction
- Interactive satellite mapping and AIS proximity correlation
"""

from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.header import render_top_header
from dashboard.styles.theme import apply_theme
from dashboard.views.geospatial_analysis import render_geospatial_analysis
from dashboard.views.historical_reports import render_historical_reports
from dashboard.views.live_monitoring import render_live_monitoring
from dashboard.views.model_performance import render_model_performance
from dashboard.views.overview import render_overview
from dashboard.views.oil_spill_detection import render_oil_spill_detection
from dashboard.views.settings import render_settings
from dashboard.views.vessel_tracking import render_vessel_tracking
from services.ais_service import load_sample_ais
from services.sentinel_service import check_cdse_connection
from utils.data_loader import (
    DatasetLoadResult,
    load_correlation_results,
    load_spill_coordinates,
    load_spill_polygons_geojson,
)

st.set_page_config(
    page_title="TerraWatch AI | Marine Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

NAV_ITEMS = [
    ("🧭 Overview", "Overview", "Executive marine surveillance summary, KPIs, and analytics"),
    ("📡 Live Monitoring", "Live Monitoring", "Copernicus Sentinel-1 STAC discovery and live AIS feeds"),
    ("🛢️ Oil Spill Detection", "Oil Spill Detection", "U-Net segmentation, GeoTIFF extraction, and Sentinel-1 dual-pol processing"),
    ("🚢 Vessel Tracking", "Vessel Tracking", "Open live AIS telemetry, CSV upload, and vessel inspection"),
    ("🗺️ Geospatial Analysis", "Geospatial Analysis", "Interactive satellite map, spatial layers, and AIS correlation"),
    ("📑 Historical Reports", "Historical Reports", "Processed detections archive and downloadable geospatial reports"),
    ("🧠 Model Performance", "Model Performance", "Saved U-Net checkpoints and verified evaluation metrics"),
    ("⚙️ Settings", "Settings", "Map defaults, model thresholds, and secure API setup"),
]


@st.cache_data(ttl=120, show_spinner=False)
def _cached_cdse_health():
    return check_cdse_connection(timeout=6)


def _init_session_state() -> None:
    if "ais_result" not in st.session_state:
        st.session_state["ais_result"] = load_sample_ais()
    if "sentinel_scenes" not in st.session_state:
        st.session_state["sentinel_scenes"] = []
    if "satellite_status" not in st.session_state:
        sat_status, _ = _cached_cdse_health()
        st.session_state["satellite_status"] = sat_status
    if "last_updated" not in st.session_state:
        st.session_state["last_updated"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    if "basemap" not in st.session_state:
        st.session_state["basemap"] = "Satellite Imagery (Sentinel-2 Cloudless)"


def main() -> None:
    _init_session_state()

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 6px 4px 14px 4px; border-bottom: 1px solid #1F486B; margin-bottom: 14px;">
                <div style="font-size: 1.25rem; font-weight: 800; color: #F4F8FC; letter-spacing: -0.02em;">
                    🌊 TERRAWATCH <span style="color:#00D6C9;">AI</span>
                </div>
                <div style="font-size: 0.76rem; color: #91A8BA; margin-top: 2px;">
                    Marine Oil Spill & AIS Intelligence
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [item[0] for item in NAV_ITEMS]
        selected_label = st.radio("Navigation", labels, label_visibility="collapsed")
        page_idx = labels.index(selected_label)
        _, page_key, page_sub = NAV_ITEMS[page_idx]

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="tw-panel" style="padding:12px 14px; font-size:0.78rem;">
                <div style="color:#00D6C9; font-weight:700; margin-bottom:4px;">ZERO-COST STACK</div>
                <div style="color:#91A8BA; line-height:1.45;">
                    • Copernicus CDSE STAC<br>
                    • Digitraffic Marine AIS<br>
                    • PyTorch U-Net Pipeline<br>
                    • EOX Sentinel-2 & NASA GIBS
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Load disk datasets gracefully (never crashes on missing files)
    spills_res = load_spill_coordinates()
    if "live_spills_override" in st.session_state:
        override_df = st.session_state["live_spills_override"]
        spills_res = DatasetLoadResult(
            data=override_df,
            status="available",
            source_path="Active Session U-Net Inference",
            message=f"Active session inference ({len(override_df)} regions).",
        )

    corr_res = load_correlation_results()
    if "computed_correlations" in st.session_state:
        comp_df = st.session_state["computed_correlations"]
        corr_res = DatasetLoadResult(
            data=comp_df,
            status="available" if not comp_df.empty else "empty",
            source_path="Session Correlation Engine",
            message=f"Computed {len(comp_df)} correlation match(es).",
        )

    spill_geojson = st.session_state.get("live_geojson_override") or load_spill_polygons_geojson()
    ais_res = st.session_state["ais_result"]
    scenes = st.session_state.get("sentinel_scenes", [])
    sat_status = st.session_state.get("satellite_status", "Unverified")

    monitoring_status = (
        "Operational"
        if not spills_res.data.empty or ais_res.is_live or scenes
        else "Standby (Missing Local Outputs)"
    )

    refresh_clicked = render_top_header(
        page_title=page_key,
        page_subtitle=page_sub,
        monitoring_status=monitoring_status,
        satellite_status=sat_status,
        ais_status=ais_res.status,
        last_updated=st.session_state["last_updated"],
    )

    if refresh_clicked:
        st.cache_data.clear()
        sat_status, _ = check_cdse_connection(timeout=6)
        st.session_state["satellite_status"] = sat_status
        st.session_state["last_updated"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        st.rerun()

    # Route to selected page
    if page_key == "Overview":
        render_overview(spills_res, ais_res, corr_res, scenes, spill_geojson)
    elif page_key == "Live Monitoring":
        render_live_monitoring(spills_res, ais_res, corr_res)
    elif page_key == "Oil Spill Detection":
        render_oil_spill_detection()
    elif page_key == "Vessel Tracking":
        render_vessel_tracking(ais_res)
    elif page_key == "Geospatial Analysis":
        render_geospatial_analysis(spills_res, ais_res, corr_res, scenes, spill_geojson)
    elif page_key == "Historical Reports":
        render_historical_reports(spills_res, ais_res, corr_res, spill_geojson)
    elif page_key == "Model Performance":
        render_model_performance()
    elif page_key == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
