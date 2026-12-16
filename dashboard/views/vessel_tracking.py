"""Vessel Tracking View — Live Open AIS, Historical CSV Upload & Simulated Sample."""

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from dashboard.styles.theme import render_empty_state, render_kpi_card, style_plotly_figure
from services.ais_service import (
    fetch_barentswatch_live_ais,
    fetch_digitraffic_live_ais,
    load_sample_ais,
    parse_uploaded_ais_csv,
)
from utils.config import PRESET_AOIS
from utils.map_utils import build_surveillance_map, resolve_basemap_name
from utils.session_sync import sync_correlations_from_state


def _load_context_sample_ais():
    """Load simulated sample AIS anchored to the active spill/Sentinel-1 context."""
    spills_df = st.session_state.get("live_spills_override")
    if spills_df is None:
        spills_df = st.session_state.get("spills_df")
    spill_geojson = st.session_state.get("live_geojson_override") or st.session_state.get("spill_geojson")
    scenes = st.session_state.get("sentinel_scenes", [])
    return load_sample_ais(
        spills_df=spills_df,
        spill_geojson=spill_geojson,
        satellite_scenes=scenes,
    )


def render_vessel_tracking(ais_res) -> None:
    """Render AIS vessel tracking controls, live map, table, and track view."""
    c1, c2, c3 = st.columns([1.4, 1.2, 1])

    source_mode = c1.selectbox(
        "AIS Data Source",
        [
            "Digitraffic Marine (Free Live AIS — Baltic Sea)",
            "BarentsWatch (Free Registration — Norway)",
            "Upload Historical / Custom AIS CSV",
            "Simulated Sample (data/ais/sample_ais.csv)",
        ],
        key="ais_source_mode",
    )

    max_vessels = c2.slider("Max Vessels Displayed", 20, 500, 150, step=10)
    filter_aoi = c3.selectbox("Spatial Filter", ["None (All Returned)"] + list(PRESET_AOIS.keys()))
    bbox = PRESET_AOIS.get(filter_aoi) if filter_aoi != "None (All Returned)" else None

    if source_mode.startswith("Digitraffic"):
        if st.button("🚢 Connect & Fetch Live AIS (Digitraffic)", type="primary", key="vt_fetch_digitraffic_btn"):
            with st.spinner("Fetching live AIS positions from meri.digitraffic.fi..."):
                new_ais = fetch_digitraffic_live_ais(bbox=bbox, max_vessels=max_vessels)
            if new_ais.df.empty:
                st.warning(
                    f"{new_ais.message} — Falling back to simulated sample AIS anchored to active region."
                )
                new_ais = _load_context_sample_ais()
            st.session_state["ais_result"] = new_ais
            sync_correlations_from_state()
            ais_res = new_ais
    elif source_mode.startswith("BarentsWatch"):
        if st.button("🚢 Connect & Fetch Live AIS (BarentsWatch)", type="primary", key="vt_fetch_bw_btn"):
            with st.spinner("Fetching live AIS from BarentsWatch..."):
                new_ais = fetch_barentswatch_live_ais(bbox=bbox, max_vessels=max_vessels)
            if new_ais.df.empty:
                st.warning(
                    f"{new_ais.message} — Falling back to simulated sample AIS anchored to active region."
                )
                new_ais = _load_context_sample_ais()
            st.session_state["ais_result"] = new_ais
            sync_correlations_from_state()
            ais_res = new_ais
    elif source_mode.startswith("Upload"):
        uploaded = st.file_uploader("Upload AIS CSV (MMSI, Latitude, Longitude, Timestamp, Speed_knots, Course_degrees)", type=["csv"], key="vt_csv_uploader")
        if uploaded is not None:
            new_ais = parse_uploaded_ais_csv(uploaded.getvalue(), uploaded.name)
            st.session_state["ais_result"] = new_ais
            sync_correlations_from_state()
            ais_res = new_ais
    else:
        if st.button("Load Simulated Sample AIS", key="vt_load_sample_btn"):
            new_ais = _load_context_sample_ais()
            st.session_state["ais_result"] = new_ais
            sync_correlations_from_state()
            ais_res = new_ais

    # Status cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Connection Status", ais_res.status, ais_res.source_name, accent=ais_res.is_live)
    with k2:
        render_kpi_card("Vessels Loaded", str(len(ais_res.df)), "Real live telemetry" if ais_res.is_live else "Non-live dataset")
    with k3:
        avg_spd = (
            f"{ais_res.df['Speed_knots'].mean():.1f} kn"
            if not ais_res.df.empty and "Speed_knots" in ais_res.df.columns
            else "N/A"
        )
        render_kpi_card("Mean Speed", avg_spd, "Speed over ground")
    with k4:
        render_kpi_card("Last Retrieved", ais_res.retrieved_at[11:19] + " UTC", ais_res.retrieved_at[:10], accent=False)

    if ais_res.attribution:
        st.caption(f"Attribution / Provenance: {ais_res.attribution}")
    if ais_res.message:
        if ais_res.status == "Disconnected":
            st.error(ais_res.message)
        elif not ais_res.is_live:
            st.warning(ais_res.message)

    df = ais_res.df
    if df.empty:
        render_empty_state(
            "No AIS Vessel Records Loaded",
            "Select a live AIS provider above, upload a CSV file, or load the simulated sample dataset.",
        )
        return

    # Search / Filter Vessels
    search_q = st.text_input("Filter by Vessel Name or MMSI", placeholder="Type MMSI or vessel name...")
    filtered_df = df
    if search_q.strip():
        mask = (
            df["Vessel_Name"].astype(str).str.contains(search_q, case=False, na=False)
            | df["MMSI"].astype(str).str.contains(search_q, case=False, na=False)
        )
        filtered_df = df[mask]

    st.markdown("### Interactive Vessel Map")
    active_basemap = resolve_basemap_name(st.session_state.get("basemap"))
    v_map = build_surveillance_map(
        vessels_df=filtered_df,
        default_basemap=active_basemap,
        layer_visibility={"spills": False, "vessels": True, "polygons": False, "high_risk": False, "footprints": False},
    )
    st_folium(
        v_map,
        width=None,
        height=480,
        returned_objects=[],
        key=f"vessel_map_{active_basemap}_{len(filtered_df)}",
    )

    st.markdown("### Vessel Telemetry Table")
    st.dataframe(filtered_df, width="stretch", hide_index=True, alt="AIS vessel telemetry table")

    # Track visualization if multiple timestamps per MMSI exist
    if "MMSI" in filtered_df.columns and "Timestamp" in filtered_df.columns:
        counts = filtered_df["MMSI"].value_counts()
        multi_mmsis = counts[counts > 1].index.tolist()
        if multi_mmsis:
            st.markdown("### Historical Vessel Track")
            sel_mmsi = st.selectbox("Select Vessel MMSI with Multiple Track Points", multi_mmsis)
            track = filtered_df[filtered_df["MMSI"] == sel_mmsi].sort_values("Timestamp")
            fig = px.line(track, x="Longitude", y="Latitude", hover_data=["Timestamp", "Speed_knots"], title=f"Track for MMSI {sel_mmsi}", markers=True)
            st.plotly_chart(style_plotly_figure(fig), width="stretch", alt=f"Historical trajectory for MMSI {sel_mmsi}")
