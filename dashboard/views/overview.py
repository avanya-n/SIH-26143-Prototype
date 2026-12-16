"""Overview Dashboard View for TerraWatch AI."""

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from dashboard.components.charts import (
    render_ais_correlation_chart,
    render_confidence_distribution_chart,
    render_satellite_history_chart,
    render_severity_distribution_chart,
    render_spill_trends_chart,
    render_vessel_activity_chart,
)
from dashboard.styles.theme import render_empty_state, render_kpi_card
from utils.map_utils import build_surveillance_map, resolve_basemap_name


def render_overview(
    spills_res,
    ais_res,
    corr_res,
    scenes,
    spill_geojson,
) -> None:
    """Render the executive marine surveillance overview page."""
    spills_df = spills_res.data
    vessels_df = ais_res.df
    corr_df = corr_res.data

    # 1. Six KPI Cards derived strictly from actual data
    total_spills = str(len(spills_df)) if not spills_df.empty else "Unavailable"

    if not spills_df.empty and "Severity" in spills_df.columns:
        active_alerts = str(int(spills_df["Severity"].isin(["High", "Medium"]).sum()))
        high_risk = str(int((spills_df["Severity"] == "High").sum()))
    elif not spills_df.empty:
        active_alerts = str(len(spills_df))
        high_risk = "Unclassified"
    else:
        active_alerts = "Unavailable"
        high_risk = "Unavailable"

    if not vessels_df.empty:
        vessels_val = str(len(vessels_df))
        vessels_sub = "Live AIS feed" if ais_res.is_live else ais_res.status
    else:
        vessels_val = "Unavailable"
        vessels_sub = ais_res.status

    if scenes:
        latest_acq = str(scenes[0].get("acquisition_time", "Unavailable"))[:19].replace("T", " ") + " UTC"
        acq_sub = f"{scenes[0].get('platform', 'S1')} ({scenes[0].get('polarizations', '')})"
    else:
        latest_acq = "Not queried"
        acq_sub = "Use Live Monitoring to fetch CDSE"

    if not spills_df.empty and "Confidence" in spills_df.columns and spills_df["Confidence"].notna().any():
        avg_conf = f"{spills_df['Confidence'].mean() * 100:.1f}%"
        conf_sub = "Mean U-Net sigmoid probability"
    else:
        avg_conf = "Unavailable"
        conf_sub = "Run U-Net inference to compute"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card(
            "Detected Spill Events",
            total_spills,
            "From generated results" if not spills_df.empty else "No spill CSV loaded",
        )
    with c2:
        render_kpi_card(
            "Active Spill Alerts",
            active_alerts,
            "High / Medium severity" if active_alerts not in ("Unavailable",) else "Awaiting detections",
        )
    with c3:
        render_kpi_card("Vessels Tracked", vessels_val, vessels_sub)
    with c4:
        render_kpi_card("High-Risk Locations", high_risk, "Area / confidence tier")
    with c5:
        render_kpi_card("Latest Sentinel-1 Pass", latest_acq, acq_sub, accent=False)
    with c6:
        render_kpi_card("Avg Detection Confidence", avg_conf, conf_sub)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Clear data provenance notice when sample AIS or missing spill outputs apply
    if not ais_res.is_live and not vessels_df.empty:
        st.warning(
            f"AIS Notice: Currently displaying **{ais_res.status}** ({ais_res.source_name}). "
            "Switch to Digitraffic Marine in Vessel Tracking or Live Monitoring for free live AIS."
        )
    if spills_df.empty:
        st.info(
            "No generated spill coordinate CSV was found in `results/geospatial/` or `results/uploads/`. "
            "The dashboard remains active — upload imagery in **Oil Spill Detection** or query Sentinel-1 in **Live Monitoring**."
        )

    # 2. Interactive Satellite Map Preview
    st.markdown("### Interactive Marine Surveillance Map")
    active_basemap = resolve_basemap_name(st.session_state.get("basemap"))
    surveillance_map = build_surveillance_map(
        spills_df=spills_df,
        vessels_df=vessels_df,
        correlations_df=corr_df,
        spill_polygons_geojson=spill_geojson,
        satellite_scenes=scenes,
        default_basemap=active_basemap,
    )
    st_folium(
        surveillance_map,
        width=None,
        height=500,
        returned_objects=[],
        key=f"overview_map_{active_basemap}_{len(spills_df)}_{len(vessels_df)}_{len(corr_df)}_{len(scenes)}",
    )

    st.divider()

    # 3. Interactive Analytical Charts (2-column layout)
    st.markdown("### Environmental & Maritime Intelligence Analytics")
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        render_spill_trends_chart(spills_df)
    with r1_c2:
        render_vessel_activity_chart(vessels_df)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        render_severity_distribution_chart(spills_df)
    with r2_c2:
        render_confidence_distribution_chart(spills_df)

    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        render_ais_correlation_chart(corr_df)
    with r3_c2:
        render_satellite_history_chart(scenes)
