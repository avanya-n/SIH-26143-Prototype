"""Geospatial Analysis View — Full Interactive Satellite Map, Spatial Filtering & AIS Correlation."""

import json
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from dashboard.styles.theme import render_empty_state
from services.ais_service import parse_utc_timestamp
from services.inference_service import run_ais_correlation
from utils.map_utils import BASEMAP_CONFIGS, build_surveillance_map, geocode_location, resolve_basemap_name
from utils.session_sync import sync_basemap_from


def _filter_geojson_by_regions(spill_geojson: dict | None, allowed_regions: set[int]) -> dict | None:
    """Filter GeoJSON polygon features to match the active spill Region IDs."""
    if not spill_geojson or not spill_geojson.get("features"):
        return spill_geojson
    kept = []
    for idx, feat in enumerate(spill_geojson.get("features", []), start=1):
        props = feat.get("properties") or {}
        try:
            reg_id = int(props.get("Region", idx))
        except (TypeError, ValueError):
            reg_id = idx
        if reg_id in allowed_regions:
            kept.append(feat)
    return {"type": "FeatureCollection", "features": kept}


def render_geospatial_analysis(spills_res, ais_res, corr_res, scenes, spill_geojson) -> None:
    """Render the full geospatial intelligence map, layer toggles, and AIS correlation tool."""
    spills_df = spills_res.data
    vessels_df = ais_res.df
    corr_df = st.session_state.get("computed_correlations", corr_res.data)

    # Map Controls Bar
    ctrl1, ctrl2, ctrl3 = st.columns([1.6, 1.4, 0.8])
    with ctrl1:
        loc_query = st.text_input(
            "Search Geographical Location (OpenStreetMap Nominatim)",
            placeholder="e.g. Gulf of Finland, Strait of Malacca, Mumbai Coast...",
            key="geo_loc_search",
        )
    with ctrl2:
        basemap_options = list(BASEMAP_CONFIGS.keys())
        current_basemap = resolve_basemap_name(st.session_state.get("basemap"))
        st.session_state["geo_basemap_select"] = current_basemap
        basemap = st.selectbox(
            "Basemap Style",
            basemap_options,
            key="geo_basemap_select",
            on_change=sync_basemap_from,
            args=("geo_basemap_select",),
        )
    with ctrl3:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        search_clicked = st.button("Locate", icon=":material/location_on:", width="stretch", key="geo_locate_btn")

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
    with st.expander("Map Overlay Layer Controls", expanded=True):
        l1, l2, l3, l4, l5, l6 = st.columns(6)
        layer_vis = {
            "spills": l1.checkbox("Spill Points", value=True, key="geo_vis_spills", persist_state="session"),
            "vessels": l2.checkbox("AIS Vessels", value=True, key="geo_vis_vessels", persist_state="session"),
            "polygons": l3.checkbox("Spill Polygons", value=True, key="geo_vis_polygons", persist_state="session"),
            "high_risk": l4.checkbox("High-Risk Zones", value=True, key="geo_vis_high_risk", persist_state="session"),
            "footprints": l5.checkbox("S1 Footprints", value=True, key="geo_vis_footprints", persist_state="session"),
            "historical": l6.checkbox("Historical Spills", value=False, key="geo_vis_historical", persist_state="session"),
        }
        if st.button("Reset Map Extent to Data", key="geo_reset_extent"):
            st.session_state.pop("geo_custom_center", None)
            st.session_state.pop("geo_custom_zoom", None)
            custom_center = None

    # Spatial Filter by Severity / Area if available
    filtered_spills = spills_df.copy()
    filtered_geojson = spill_geojson
    if not filtered_spills.empty and "Severity" in filtered_spills.columns:
        sev_opts = sorted(filtered_spills["Severity"].dropna().unique().tolist())
        sel_sevs = st.multiselect("Filter Spill Severity", sev_opts, default=sev_opts, key="geo_sev_filter")
        if sel_sevs:
            filtered_spills = filtered_spills[filtered_spills["Severity"].isin(sel_sevs)]
        else:
            filtered_spills = filtered_spills.iloc[0:0]
        if "Region" in filtered_spills.columns:
            allowed_regs = {int(r) for r in filtered_spills["Region"].dropna().tolist()}
            filtered_geojson = _filter_geojson_by_regions(spill_geojson, allowed_regs)

    # Render Large Interactive Satellite Map
    geo_map = build_surveillance_map(
        spills_df=filtered_spills,
        vessels_df=vessels_df,
        correlations_df=corr_df,
        spill_polygons_geojson=filtered_geojson,
        satellite_scenes=scenes,
        historical_spills_df=spills_df,
        default_basemap=basemap,
        center=custom_center,
        zoom_start=custom_zoom,
        layer_visibility=layer_vis,
    )
    vis_sig = "_".join(f"{k}:{int(v)}" for k, v in sorted(layer_vis.items()))
    center_sig = f"{custom_center[0]:.4f},{custom_center[1]:.4f}" if custom_center else "auto"
    corr_sig = len(corr_df) if corr_df is not None else 0
    map_key = (
        f"geo_map_{basemap}_{vis_sig}_{center_sig}_"
        f"{len(filtered_spills)}_{len(vessels_df)}_{len(scenes)}_{corr_sig}"
    )
    st_folium(geo_map, width=None, height=620, returned_objects=[], key=map_key)

    st.divider()

    # AIS Spatial & Temporal Proximity Correlation Engine
    st.markdown("### Spill–Vessel Proximity & Temporal Correlation")
    st.caption(
        "Spatial/temporal proximity indicates candidate vessels near a detected slick — "
        "it does NOT establish causation or vessel responsibility."
    )

    default_obs_ts = ""
    if not ais_res.is_live:
        if not filtered_spills.empty and "Detection_Time" in filtered_spills.columns:
            first_dt = filtered_spills["Detection_Time"].dropna()
            if not first_dt.empty:
                default_obs_ts = str(first_dt.iloc[0])
        if not default_obs_ts:
            default_obs_ts = "2026-12-08T12:00:00Z"

    if st.session_state.get("_corr_obs_default") != default_obs_ts:
        st.session_state["_corr_obs_default"] = default_obs_ts
        st.session_state["corr_obs_ts"] = default_obs_ts
    st.session_state.setdefault("corr_obs_ts", default_obs_ts)

    p1, p2, p3 = st.columns([1, 1, 1])
    max_dist = p1.slider("Max Proximity Radius (km)", 5.0, 100.0, 20.0, step=5.0, key="corr_max_dist")
    max_hrs = p2.slider("Max Time Window (hours)", 1.0, 72.0, 6.0, step=1.0, key="corr_max_hrs")
    obs_override = p3.text_input(
        "Observation Timestamp (UTC ISO, optional)",
        help="Leave blank to use detection timestamp or enter satellite acquisition time (e.g. 2026-12-08T12:00:00Z).",
        key="corr_obs_ts",
    )

    if st.button("Run AIS Correlation Analysis", icon=":material/link:", type="primary", key="run_corr_btn"):
        obs_text = obs_override.strip()
        if obs_text and pd.isna(parse_utc_timestamp(obs_text)):
            st.warning(
                f"Invalid Observation Timestamp '{obs_text}'. "
                "Use ISO-8601 UTC format such as `2026-12-08T12:00:00Z`."
            )
        elif filtered_spills.empty:
            st.warning("No spill coordinates available. Run U-Net detection first.")
        elif vessels_df.empty:
            st.warning("No AIS vessel records available. Load live or sample AIS first.")
        else:
            try:
                computed = run_ais_correlation(
                    spills_df=filtered_spills,
                    vessels_df=vessels_df,
                    observation_time_iso=obs_text or None,
                    max_distance_km=max_dist,
                    max_time_hours=max_hrs,
                    is_live_ais=ais_res.is_live,
                    spill_geojson=filtered_geojson,
                )
                st.session_state["computed_correlations"] = computed
                corr_df = computed
                if computed.empty:
                    st.warning(
                        f"No vessels fell within {max_dist:.0f} km and ±{max_hrs:.0f} hours. "
                        "Try increasing the proximity radius or time window, or switch to Simulated Sample AIS."
                    )
                else:
                    st.success(f"Computed {len(computed)} spill–vessel correlation match(es).")
            except Exception as exc:
                st.error(f"AIS correlation failed: {exc}")

    if corr_df is not None and not corr_df.empty:
        col_cfg = {
            "Candidate_Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Spill_Region": st.column_config.NumberColumn("Spill Region", format="#%d"),
            "Vessel_Name": st.column_config.TextColumn("Vessel Name"),
            "Vessel_MMSI": st.column_config.TextColumn("MMSI"),
            "Distance_km": st.column_config.NumberColumn("Distance to Slick (km)", format="%.3f km"),
            "Time_Difference_hours": st.column_config.NumberColumn("Time Delta (hours)", format="%.2f h"),
            "Speed_Heading": st.column_config.TextColumn("Speed / Heading"),
            "Correlation_Score": st.column_config.ProgressColumn(
                "Correlation Score (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
            "Speed_knots": None,
            "Course_degrees": None,
        }
        st.dataframe(
            corr_df,
            column_config=col_cfg,
            hide_index=True,
            width="stretch",
            alt="Ranked AIS vessel proximity and temporal correlation candidates",
        )
    else:
        render_empty_state(
            "No Correlation Matches Found or Computed",
            "Click 'Run AIS Correlation Analysis' above when spill coordinates and AIS vessels exist within the configured radius and time window.",
        )

    # Geospatial Downloads (persisted via st.session_state across reruns)
    st.markdown("### Export Geospatial Results")
    export_spills = filtered_spills if not filtered_spills.empty else st.session_state.get("spills_df", pd.DataFrame())
    active_geojson = filtered_geojson if (filtered_geojson and filtered_geojson.get("features")) else spill_geojson
    export_geojson_str = (
        json.dumps(active_geojson, indent=2)
        if active_geojson and active_geojson.get("features")
        else st.session_state.get("spill_geojson_str", "")
    )
    export_corr = st.session_state.get("computed_correlations", corr_df)

    d1, d2, d3 = st.columns(3)
    with d1:
        if export_spills is not None and not export_spills.empty:
            st.download_button(
                "Download Spill Coordinates (CSV)",
                icon=":material/download:",
                data=export_spills.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_spill_coordinates.csv",
                mime="text/csv",
                width="stretch",
                key="dl_geo_spills_csv",
            )
        else:
            st.info("Run detection to enable Spill CSV export.")
    with d2:
        if export_geojson_str:
            st.download_button(
                "Download Spill Polygons (GeoJSON)",
                icon=":material/download:",
                data=export_geojson_str.encode("utf-8"),
                file_name="terrawatch_spill_polygons.geojson",
                mime="application/geo+json",
                width="stretch",
                key="dl_geo_polygons_geojson",
            )
        else:
            st.info("Run georeferenced detection to enable GeoJSON export.")
    with d3:
        if export_corr is not None and not export_corr.empty:
            st.download_button(
                "Download AIS Correlations (CSV)",
                icon=":material/download:",
                data=export_corr.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_ais_correlations.csv",
                mime="text/csv",
                width="stretch",
                key="dl_geo_corr_csv",
            )
        else:
            st.info("Run AIS correlation with matches to enable Correlation CSV export.")
