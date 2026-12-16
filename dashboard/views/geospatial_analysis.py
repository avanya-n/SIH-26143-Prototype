"""Geospatial Analysis View — Full Interactive Satellite Map, Spatial Filtering & AIS Correlation."""

import json
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from dashboard.styles.theme import render_empty_state
from services.inference_service import run_ais_correlation
from utils.map_utils import BASEMAP_CONFIGS, build_surveillance_map, geocode_location


def render_geospatial_analysis(spills_res, ais_res, corr_res, scenes, spill_geojson) -> None:
    """Render the full geospatial intelligence map, layer toggles, and AIS correlation tool."""
    spills_df = spills_res.data
    vessels_df = ais_res.df
    corr_df = corr_res.data

    # Map Controls Bar
    ctrl1, ctrl2, ctrl3 = st.columns([1.6, 1.4, 0.8])
    with ctrl1:
        loc_query = st.text_input(
            "Search Geographical Location (OpenStreetMap Nominatim)",
            placeholder="e.g. Gulf of Finland, Strait of Malacca, Mumbai Coast...",
            key="geo_loc_search",
        )
    with ctrl2:
        basemap = st.selectbox(
            "Basemap Style",
            list(BASEMAP_CONFIGS.keys()),
            index=list(BASEMAP_CONFIGS.keys()).index(
                st.session_state.get("basemap", "Satellite Imagery (Sentinel-2 Cloudless)")
            ),
            key="geo_basemap_select",
        )
        st.session_state["basemap"] = basemap
    with ctrl3:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        search_clicked = st.button("📍 Locate", use_container_width=True)

    custom_center = st.session_state.get("geo_custom_center")
    custom_zoom = st.session_state.get("geo_custom_zoom", 6)

    if search_clicked and loc_query.strip():
        loc, err = geocode_location(loc_query)
        if err:
            st.warning(err)
        elif loc:
            custom_center = [loc["lat"], loc["lon"]]
            custom_zoom = 9
            st.session_state["geo_custom_center"] = custom_center
            st.session_state["geo_custom_zoom"] = custom_zoom
            st.success(f"Centered on: {loc['display_name']} ({loc['lat']:.4f}, {loc['lon']:.4f})")

    # Layer Visibility Controls
    with st.expander("Map Overlay Layer Controls", expanded=False):
        l1, l2, l3, l4, l5, l6 = st.columns(6)
        layer_vis = {
            "spills": l1.checkbox("Spill Points", value=True),
            "vessels": l2.checkbox("AIS Vessels", value=True),
            "polygons": l3.checkbox("Spill Polygons", value=True),
            "high_risk": l4.checkbox("High-Risk Zones", value=True),
            "footprints": l5.checkbox("S1 Footprints", value=True),
            "historical": l6.checkbox("Historical Spills", value=False),
        }
        if st.button("Reset Map Extent to Data"):
            st.session_state.pop("geo_custom_center", None)
            st.session_state.pop("geo_custom_zoom", None)
            custom_center = None

    # Spatial Filter by Severity / Area if available
    filtered_spills = spills_df.copy()
    if not filtered_spills.empty and "Severity" in filtered_spills.columns:
        sev_opts = sorted(filtered_spills["Severity"].dropna().unique().tolist())
        sel_sevs = st.multiselect("Filter Spill Severity", sev_opts, default=sev_opts)
        if sel_sevs:
            filtered_spills = filtered_spills[filtered_spills["Severity"].isin(sel_sevs)]

    # Render Large Interactive Satellite Map
    geo_map = build_surveillance_map(
        spills_df=filtered_spills,
        vessels_df=vessels_df,
        correlations_df=corr_df,
        spill_polygons_geojson=spill_geojson,
        satellite_scenes=scenes,
        historical_spills_df=spills_df,
        default_basemap=basemap,
        center=custom_center,
        zoom_start=custom_zoom,
        layer_visibility=layer_vis,
    )
    st_folium(geo_map, width=None, height=620, returned_objects=[])

    st.divider()

    # AIS Spatial & Temporal Proximity Correlation Engine
    st.markdown("### Spill–Vessel Proximity & Temporal Correlation")
    st.caption(
        "Spatial/temporal proximity indicates candidate vessels near a detected slick — "
        "it does NOT establish causation or vessel responsibility."
    )

    p1, p2, p3 = st.columns([1, 1, 1])
    max_dist = p1.slider("Max Proximity Radius (km)", 5.0, 100.0, 20.0, step=5.0)
    max_hrs = p2.slider("Max Time Window (hours)", 1.0, 72.0, 6.0, step=1.0)
    obs_override = p3.text_input(
        "Observation Timestamp (UTC ISO, optional)",
        value="2026-12-08T12:00:00Z" if not ais_res.is_live else "",
        help="Leave blank to use detection timestamp or enter satellite acquisition time.",
    )

    if st.button("🔗 Run AIS Correlation Analysis", type="primary"):
        if filtered_spills.empty:
            st.warning("No spill coordinates available. Run U-Net detection first.")
        elif vessels_df.empty:
            st.warning("No AIS vessel records available. Load live or sample AIS first.")
        else:
            computed = run_ais_correlation(
                spills_df=filtered_spills,
                vessels_df=vessels_df,
                observation_time_iso=obs_override.strip() or None,
                max_distance_km=max_dist,
                max_time_hours=max_hrs,
                is_live_ais=ais_res.is_live,
            )
            st.session_state["computed_correlations"] = computed
            corr_df = computed

    if not corr_df.empty:
        st.dataframe(corr_df, use_container_width=True, hide_index=True)
    else:
        render_empty_state(
            "No Correlation Matches Found or Computed",
            "Run correlation above when both spill coordinates and nearby AIS vessels exist within the configured radius and time window.",
        )

    # Geospatial Downloads
    st.markdown("### Export Geospatial Results")
    d1, d2, d3 = st.columns(3)
    with d1:
        if not filtered_spills.empty:
            st.download_button(
                "⬇️ Download Spill Coordinates (CSV)",
                data=filtered_spills.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_spill_coordinates.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("Spill CSV unavailable.")
    with d2:
        if spill_geojson and spill_geojson.get("features"):
            st.download_button(
                "⬇️ Download Spill Polygons (GeoJSON)",
                data=json.dumps(spill_geojson, indent=2).encode("utf-8"),
                file_name="terrawatch_spill_polygons.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
        else:
            st.caption("GeoJSON polygons unavailable.")
    with d3:
        if not corr_df.empty:
            st.download_button(
                "⬇️ Download AIS Correlations (CSV)",
                data=corr_df.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_ais_correlations.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("Correlation CSV unavailable.")
