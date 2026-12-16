"""
Shared Streamlit session_state synchronization helpers for TerraWatch AI.

Ensures spill detections, GeoJSON polygons, GeoDataFrame, AIS vessels,
Sentinel-1 footprints, correlation results, and basemap selection remain
synchronized across all 8 dashboard pages and Streamlit reruns.
"""

import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from services.ais_service import load_sample_ais
from services.inference_service import run_ais_correlation
from services.sentinel_service import check_cdse_connection, get_fallback_sentinel_scenes
from utils.config import DEFAULT_THRESHOLD
from utils.data_loader import (
    DatasetLoadResult,
    geojson_to_geodataframe,
    get_fallback_spills_and_geojson,
    load_correlation_results,
    load_spill_coordinates,
    load_spill_polygons_geojson,
)
from utils.map_utils import BASEMAP_CONFIGS, resolve_basemap_name


def _bbox_from_spills_or_geojson(
    spills_df: Optional[pd.DataFrame],
    spill_geojson: Optional[dict],
) -> Optional[List[float]]:
    """Derive a small [min_lon, min_lat, max_lon, max_lat] bounding box around active spills."""
    lats: List[float] = []
    lons: List[float] = []
    if spills_df is not None and not spills_df.empty:
        if "Latitude" in spills_df.columns and "Longitude" in spills_df.columns:
            valid = spills_df.dropna(subset=["Latitude", "Longitude"])
            lats = [float(x) for x in valid["Latitude"].tolist()]
            lons = [float(x) for x in valid["Longitude"].tolist()]
    if (not lats or not lons) and spill_geojson and spill_geojson.get("features"):
        for feat in spill_geojson.get("features", []):
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if geom.get("type") == "Polygon" and coords:
                for lon_v, lat_v in coords[0]:
                    lons.append(float(lon_v))
                    lats.append(float(lat_v))
    if not lats or not lons:
        return None
    pad = 0.08
    return [min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad]


def sync_basemap_from(widget_key: str) -> None:
    """Sync the global basemap session key when any basemap selector changes."""
    chosen = resolve_basemap_name(st.session_state.get(widget_key))
    st.session_state["basemap"] = chosen
    for key in ("sidebar_basemap", "geo_basemap_select", "settings_basemap_select"):
        if key != widget_key:
            st.session_state[key] = chosen


def sync_threshold_from(widget_key: str) -> None:
    """Sync the global U-Net probability threshold when any slider changes."""
    val = st.session_state.get(widget_key)
    if val is not None:
        st.session_state["unet_threshold"] = float(val)
        for key in ("detection_threshold_slider", "settings_threshold_slider"):
            if key != widget_key:
                st.session_state[key] = float(val)


def sync_correlations_from_state() -> pd.DataFrame:
    """Recompute AIS proximity & temporal correlations from current session state."""
    spills_df = st.session_state.get("live_spills_override")
    if spills_df is None:
        spills_df = st.session_state.get("spills_df", pd.DataFrame())
    spill_geojson = st.session_state.get("live_geojson_override") or st.session_state.get("spill_geojson")
    ais_res = st.session_state.get("ais_result")
    vessels_df = ais_res.df if ais_res is not None else pd.DataFrame()

    if spills_df is None or spills_df.empty or vessels_df is None or vessels_df.empty:
        corr_df = pd.DataFrame()
    else:
        corr_df = run_ais_correlation(
            spills_df=spills_df,
            vessels_df=vessels_df,
            is_live_ais=bool(ais_res.is_live) if ais_res is not None else False,
            spill_geojson=spill_geojson,
        )
    st.session_state["computed_correlations"] = corr_df
    return corr_df


def sync_simulated_ais_if_active(reference_time: Optional[str] = None) -> None:
    """
    If Simulated Sample AIS is active, regenerate vessels anchored to the active
    spill coordinates / polygons / Sentinel-1 footprints within +-6 hours.
    """
    ais_res = st.session_state.get("ais_result")
    if ais_res is not None and ais_res.is_live:
        sync_correlations_from_state()
        return
    if ais_res is not None and "Uploaded" in (ais_res.status or ""):
        sync_correlations_from_state()
        return

    spills_df = st.session_state.get("live_spills_override")
    if spills_df is None:
        spills_df = st.session_state.get("spills_df")
    spill_geojson = st.session_state.get("live_geojson_override") or st.session_state.get("spill_geojson")
    scenes = st.session_state.get("sentinel_scenes", [])
    st.session_state["ais_result"] = load_sample_ais(
        spills_df=spills_df,
        spill_geojson=spill_geojson,
        satellite_scenes=scenes,
        reference_time=reference_time,
    )
    sync_correlations_from_state()


def update_active_spills(
    spills_df: pd.DataFrame,
    spill_geojson: Optional[dict],
    source_label: str = "Active Session U-Net Inference",
) -> None:
    """Persist new spill records & polygons across session state and refresh AIS/correlations."""
    st.session_state["spills_df"] = spills_df.copy()
    st.session_state["spills_status"] = "available" if not spills_df.empty else "empty"
    st.session_state["spills_source"] = source_label
    st.session_state["spills_message"] = f"{source_label} ({len(spills_df)} region(s))."
    st.session_state["live_spills_override"] = spills_df.copy()

    if spill_geojson and spill_geojson.get("features"):
        st.session_state["spill_geojson"] = spill_geojson
        st.session_state["spill_geojson_str"] = json.dumps(spill_geojson, indent=2)
        st.session_state["spill_gdf"] = geojson_to_geodataframe(spill_geojson)
        st.session_state["live_geojson_override"] = spill_geojson
    else:
        st.session_state["spill_geojson"] = {"type": "FeatureCollection", "features": []}
        st.session_state["spill_geojson_str"] = ""
        st.session_state["spill_gdf"] = geojson_to_geodataframe(None)
        st.session_state.pop("live_geojson_override", None)

    scenes = st.session_state.get("sentinel_scenes", [])
    if not scenes or all(s.get("is_fallback") for s in scenes):
        bbox = _bbox_from_spills_or_geojson(spills_df, st.session_state.get("spill_geojson"))
        det_ref = "2026-12-08T12:00:00Z"
        if not spills_df.empty and "Detection_Time" in spills_df.columns:
            dt_vals = spills_df["Detection_Time"].dropna()
            if not dt_vals.empty:
                det_ref = str(dt_vals.iloc[0])
        st.session_state["sentinel_scenes"] = get_fallback_sentinel_scenes(
            bbox=bbox,
            reference_time=det_ref,
        )

    # Reset correlation timestamp auto-sync so Geospatial Analysis picks up the new Detection_Time
    st.session_state.pop("_corr_obs_default", None)
    st.session_state.pop("corr_obs_ts", None)

    sync_simulated_ais_if_active()


def init_session_state(cached_cdse_health_fn) -> None:
    """Initialize all shared TerraWatch AI session state keys cleanly on app load."""
    st.session_state["basemap"] = resolve_basemap_name(st.session_state.get("basemap"))
    st.session_state.setdefault("unet_threshold", DEFAULT_THRESHOLD)
    st.session_state.setdefault(
        "last_updated",
        datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
    )

    if "satellite_status" not in st.session_state:
        sat_status, _ = cached_cdse_health_fn()
        st.session_state["satellite_status"] = sat_status

    # 1. Spill coordinates & GeoJSON polygons (disk first, graceful sample fallback otherwise)
    if "spills_df" not in st.session_state or "spill_geojson" not in st.session_state:
        disk_spills = load_spill_coordinates()
        disk_geojson = load_spill_polygons_geojson()

        if not disk_spills.data.empty:
            spills_df = disk_spills.data
            spills_status = disk_spills.status
            spills_source = disk_spills.source_path or "Disk Geospatial CSV"
            spills_msg = disk_spills.message
            if disk_geojson and disk_geojson.get("features"):
                spill_geojson = disk_geojson
                spill_gdf = geojson_to_geodataframe(spill_geojson)
            else:
                _, fallback_gj, _ = get_fallback_spills_and_geojson()
                spill_geojson = fallback_gj
                spill_gdf = geojson_to_geodataframe(spill_geojson)
        else:
            spills_df, spill_geojson, spill_gdf = get_fallback_spills_and_geojson()
            spills_status = "available"
            spills_source = "Sample Fallback (Demo Detections)"
            spills_msg = f"Loaded {len(spills_df)} sample fallback spill regions (no local outputs on disk)."

        st.session_state["spills_df"] = spills_df
        st.session_state["spills_status"] = spills_status
        st.session_state["spills_source"] = spills_source
        st.session_state["spills_message"] = spills_msg
        st.session_state["spill_geojson"] = spill_geojson
        st.session_state["spill_geojson_str"] = json.dumps(spill_geojson, indent=2) if spill_geojson else ""
        st.session_state["spill_gdf"] = spill_gdf

    # 2. Sentinel-1 footprints (fallback sample footprint if none queried yet)
    if "sentinel_scenes" not in st.session_state or not st.session_state["sentinel_scenes"]:
        bbox = _bbox_from_spills_or_geojson(
            st.session_state.get("spills_df"),
            st.session_state.get("spill_geojson"),
        )
        st.session_state["sentinel_scenes"] = get_fallback_sentinel_scenes(bbox=bbox)

    # 3. AIS Vessels (dynamically anchored simulated AIS on load)
    if "ais_result" not in st.session_state:
        st.session_state["ais_result"] = load_sample_ais(
            spills_df=st.session_state.get("spills_df"),
            spill_geojson=st.session_state.get("spill_geojson"),
            satellite_scenes=st.session_state.get("sentinel_scenes"),
        )

    # 4. AIS Correlation Results DataFrame
    if "computed_correlations" not in st.session_state:
        disk_corr = load_correlation_results()
        if not disk_corr.data.empty:
            st.session_state["computed_correlations"] = disk_corr.data
        else:
            spills_df = st.session_state.get("spills_df", pd.DataFrame())
            ais_res = st.session_state.get("ais_result")
            vessels_df = ais_res.df if ais_res is not None else pd.DataFrame()
            if not spills_df.empty and not vessels_df.empty:
                st.session_state["computed_correlations"] = run_ais_correlation(
                    spills_df=spills_df,
                    vessels_df=vessels_df,
                    is_live_ais=ais_res.is_live,
                    spill_geojson=st.session_state.get("spill_geojson"),
                )
            else:
                st.session_state["computed_correlations"] = pd.DataFrame()


def get_active_datasets() -> tuple[DatasetLoadResult, DatasetLoadResult, Optional[dict]]:
    """Build synchronized DatasetLoadResult objects from st.session_state."""
    if "live_spills_override" in st.session_state:
        spills_df = st.session_state["live_spills_override"]
        spills_res = DatasetLoadResult(
            data=spills_df,
            status="available" if not spills_df.empty else "empty",
            source_path=st.session_state.get("spills_source", "Active Session U-Net Inference"),
            message=f"Active session inference ({len(spills_df)} region(s)).",
        )
    else:
        spills_df = st.session_state.get("spills_df", pd.DataFrame())
        spills_res = DatasetLoadResult(
            data=spills_df,
            status=st.session_state.get("spills_status", "available" if not spills_df.empty else "empty"),
            source_path=st.session_state.get("spills_source", "Session State"),
            message=st.session_state.get("spills_message", ""),
        )

    comp_df = st.session_state.get("computed_correlations", pd.DataFrame())
    corr_res = DatasetLoadResult(
        data=comp_df,
        status="available" if not comp_df.empty else "empty",
        source_path="Session Correlation Engine",
        message=f"Computed {len(comp_df)} correlation match(es)." if not comp_df.empty else "No correlation matches.",
    )

    spill_geojson = st.session_state.get("live_geojson_override") or st.session_state.get("spill_geojson")
    return spills_res, corr_res, spill_geojson
