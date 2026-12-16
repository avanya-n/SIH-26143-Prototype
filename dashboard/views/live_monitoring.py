"""Live Monitoring View — Copernicus Sentinel-1 Discovery & Live AIS Feed."""

from datetime import datetime, timedelta, timezone
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from dashboard.styles.theme import render_empty_state, render_kpi_card
from services.ais_service import fetch_digitraffic_live_ais, load_sample_ais
from services.sentinel_service import (
    download_cdse_product,
    extract_vv_vh_from_safe_zip,
    fetch_scene_thumbnail,
    get_fallback_sentinel_scenes,
    has_cdse_credentials,
    search_sentinel1_acquisitions,
)
from utils.config import PRESET_AOIS
from utils.map_utils import build_surveillance_map, resolve_basemap_name
from utils.session_sync import sync_correlations_from_state, sync_simulated_ais_if_active


def render_live_monitoring(spills_res, ais_res, corr_res) -> None:
    """Render live Sentinel-1 STAC discovery and AIS feed monitoring."""
    st.info(
        "Sentinel-1 is a polar-orbiting SAR satellite constellation (not continuous live video). "
        "Acquisition timestamps reflect the exact satellite overpass time, distinct from when metadata was retrieved."
    )

    col_left, col_right = st.columns([1.35, 1])

    # ---- LEFT: Sentinel-1 Acquisition Discovery ----
    with col_left:
        st.markdown("### Copernicus Sentinel-1 Acquisition Search")

        aoi_name = st.selectbox(
            "Area of Interest (AOI)",
            list(PRESET_AOIS.keys()) + ["Custom Bounding Box"],
            index=0,
            key="live_aoi_select",
        )
        if aoi_name == "Custom Bounding Box":
            b1, b2, b3, b4 = st.columns(4)
            min_lon = b1.number_input("Min Lon", value=-92.15, format="%.4f")
            min_lat = b2.number_input("Min Lat", value=19.63, format="%.4f")
            max_lon = b3.number_input("Max Lon", value=-92.00, format="%.4f")
            max_lat = b4.number_input("Max Lat", value=19.75, format="%.4f")
            bbox = [min_lon, min_lat, max_lon, max_lat]
        else:
            bbox = PRESET_AOIS[aoi_name]

        f1, f2, f3, f4 = st.columns(4)
        today = datetime.now(timezone.utc).date()
        start_d = f1.date_input("Start Date", value=today - timedelta(days=30), key="s1_start")
        end_d = f2.date_input("End Date", value=today, key="s1_end")
        pol_filter = f3.selectbox("Polarization", ["All", "VV+VH", "VV", "VH"], key="s1_pol")
        provider = f4.selectbox("STAC Provider", ["CDSE", "Element84"], key="s1_provider")

        if st.button("Search Sentinel-1 Acquisitions", icon=":material/satellite_alt:", type="primary", width="stretch", key="live_s1_search_btn"):
            with st.spinner(f"Querying {provider} STAC catalog..."):
                scenes, err, ret_time = search_sentinel1_acquisitions(
                    bbox=bbox,
                    start_date=start_d.isoformat(),
                    end_date=end_d.isoformat(),
                    polarization_filter=pol_filter,
                    limit=15,
                    provider=provider,
                )
            st.session_state["sentinel_retrieval_time"] = ret_time
            if err or not scenes:
                fallback_scenes = get_fallback_sentinel_scenes(bbox=bbox)
                st.session_state["sentinel_scenes"] = fallback_scenes
                st.session_state["sentinel_search_error"] = (
                    f"{err} — Loaded sample fallback Sentinel-1 footprint for the selected AOI."
                    if err
                    else f"{provider} STAC returned 0 scenes for {start_d} to {end_d}. Loaded sample fallback Sentinel-1 footprint."
                )
                st.session_state["satellite_status"] = "Sample Fallback" if err else "Connected (Sample Fallback)"
            else:
                st.session_state["sentinel_scenes"] = scenes
                st.session_state["sentinel_search_error"] = None
                st.session_state["satellite_status"] = f"Connected ({provider} STAC)"
            sync_simulated_ais_if_active()

        if st.session_state.get("sentinel_search_error"):
            st.warning(st.session_state["sentinel_search_error"])

        scenes = st.session_state.get("sentinel_scenes", [])
        if scenes:
            st.caption(
                f"Metadata retrieved at `{st.session_state.get('sentinel_retrieval_time', 'N/A')}` | "
                f"Showing {len(scenes)} acquisition(s)"
            )
            table_df = pd.DataFrame(
                [
                    {
                        "Scene ID": s["id"],
                        "Platform": s["platform"],
                        "Acquisition Time": s["acquisition_time"],
                        "Polarization": s["polarizations"],
                        "Mode": s["instrument_mode"],
                        "Type": s["product_type"],
                        "Orbit": s["orbit_state"],
                    }
                    for s in scenes
                ]
            )
            st.dataframe(table_df, width="stretch", hide_index=True, alt="Sentinel-1 satellite acquisitions metadata table")

            selected_id = st.selectbox(
                "Inspect Acquisition",
                [s["id"] for s in scenes],
                key="live_scene_inspect",
            )
            scene = next(s for s in scenes if s["id"] == selected_id)

            m1, m2, m3 = st.columns(3)
            m1.metric("Platform", scene["platform"])
            m2.metric("Polarizations", scene["polarizations"])
            m3.metric("Orbit State", scene["orbit_state"])

            st.caption(f"Availability: {scene['data_availability']}")

            act1, act2 = st.columns(2)
            with act1:
                if st.button("Load Quicklook Preview", icon=":material/image:", width="stretch", key="live_quicklook_btn"):
                    with st.spinner("Fetching public quicklook thumbnail..."):
                        img_bytes, thumb_err = fetch_scene_thumbnail(scene.get("thumbnail_url"))
                    if thumb_err:
                        st.warning(thumb_err)
                    else:
                        st.image(
                            img_bytes,
                            caption=f"SAR Quicklook — {scene['id']} (Acquired {scene['acquisition_time']})",
                            alt=f"Sentinel-1 SAR quicklook preview for {scene['id']}",
                            width="stretch",
                        )
            with act2:
                if has_cdse_credentials():
                    if st.button("Download Full SAFE Product", icon=":material/download:", width="stretch", key="live_safe_dl_btn"):
                        with st.spinner("Downloading Sentinel-1 SAFE archive from CDSE (may take several minutes)..."):
                            zip_path, dl_err = download_cdse_product(scene.get("product_download_url"), scene["id"])
                        if dl_err:
                            st.error(dl_err)
                        else:
                            vv_p, vh_p, ex_err = extract_vv_vh_from_safe_zip(zip_path)
                            if ex_err:
                                st.warning(f"Downloaded ZIP to {zip_path.name}, extraction note: {ex_err}")
                            else:
                                st.success(f"Extracted VV & VH bands to `{vv_p.parent}`! Open Oil Spill Detection -> Sentinel-1 Tab to run U-Net.")
                else:
                    st.info(
                        "Full Sentinel-1 product download requires free CDSE credentials (`CDSE_USERNAME`, `CDSE_PASSWORD`). "
                        "See Settings for setup."
                    )
        else:
            render_empty_state(
                "No Sentinel-1 Scenes Loaded Yet",
                "Click 'Search Sentinel-1 Acquisitions' to query real Copernicus Data Space Ecosystem metadata.",
            )

    # ---- RIGHT: Live AIS & Detections Status ----
    with col_right:
        st.markdown("### Live AIS & System Telemetry")
        k1, k2 = st.columns(2)
        with k1:
            render_kpi_card("AIS Status", ais_res.status, ais_res.source_name, accent=ais_res.is_live)
        with k2:
            render_kpi_card(
                "Active Vessels",
                str(len(ais_res.df)) if not ais_res.df.empty else "0",
                "Live feed" if ais_res.is_live else "Non-live / Sample",
            )

        if st.button("Fetch Live AIS (Digitraffic Baltic Sea)", icon=":material/directions_boat:", width="stretch", key="live_fetch_ais_btn"):
            with st.spinner("Connecting to Fintraffic Digitraffic Marine REST API..."):
                live_ais = fetch_digitraffic_live_ais(max_vessels=250)
            if live_ais.df.empty:
                st.session_state["live_ais_notice"] = (
                    f"{live_ais.message} — Falling back to simulated sample AIS anchored to active region."
                )
                live_ais = load_sample_ais(
                    spills_df=spills_res.data,
                    spill_geojson=st.session_state.get("spill_geojson"),
                    satellite_scenes=st.session_state.get("sentinel_scenes", []),
                )
            else:
                st.session_state.pop("live_ais_notice", None)
            st.session_state["ais_result"] = live_ais
            sync_correlations_from_state()
            st.rerun()

        if st.session_state.get("live_ais_notice"):
            st.warning(st.session_state.pop("live_ais_notice"))

        if not ais_res.df.empty:
            st.caption(f"AIS Retrieved: `{ais_res.retrieved_at}` | {ais_res.attribution}")
            preview_cols = [c for c in ["Vessel_Name", "MMSI", "Speed_knots", "Latitude", "Longitude", "Timestamp"] if c in ais_res.df.columns]
            st.dataframe(ais_res.df[preview_cols].head(12), width="stretch", hide_index=True, alt="Active AIS vessel telemetry preview")

        st.markdown("### Latest Processed Detections")
        if spills_res.data.empty:
            render_empty_state("No Processed Detections", spills_res.message)
        else:
            st.dataframe(spills_res.data.head(10), width="stretch", hide_index=True, alt="Latest detected oil spill regions")

    # Live Footprint + Vessel Map
    if scenes or not ais_res.df.empty:
        st.markdown("### Live Footprints & Vessel Positions")
        active_basemap = resolve_basemap_name(st.session_state.get("basemap"))
        live_map = build_surveillance_map(
            spills_df=spills_res.data,
            vessels_df=ais_res.df,
            correlations_df=corr_res.data,
            spill_polygons_geojson=st.session_state.get("spill_geojson"),
            satellite_scenes=scenes,
            default_basemap=active_basemap,
        )
        st_folium(
            live_map,
            width=None,
            height=440,
            returned_objects=[],
            key=f"live_map_{active_basemap}_{len(scenes)}_{len(ais_res.df)}_{len(spills_res.data)}",
        )
