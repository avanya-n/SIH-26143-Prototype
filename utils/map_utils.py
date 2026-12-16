"""
Interactive Satellite Map Builder & Free Location Search for TerraWatch AI.

Uses genuinely free, properly attributed open tile providers:
- EOX Sentinel-2 Cloudless (CC BY 4.0) — default satellite basemap
- NASA GIBS VIIRS Corrected Reflectance (NASA ESDIS attribution)
- CartoDB DarkMatter (dark nautical/geographical map with labels)
- OpenStreetMap (standard geographical map)
"""

from html import escape
from typing import Dict, List, Optional, Tuple
import folium
from folium.plugins import Fullscreen, MarkerCluster, MeasureControl, MousePosition
import pandas as pd
import requests

BASEMAP_CONFIGS = {
    "Satellite Imagery (Sentinel-2 Cloudless)": {
        "tiles": "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg",
        "attr": "Sentinel-2 cloudless (https://s2maps.eu) by EOX IT Services GmbH (Contains modified Copernicus Sentinel data)",
        "max_zoom": 15,
    },
    "NASA GIBS Satellite (VIIRS True Color)": {
        "tiles": (
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            "VIIRS_SNPP_CorrectedReflectance_TrueColor/default/2025-12-15/"
            "GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg"
        ),
        "attr": "Imagery provided by NASA GIBS / GSFC / ESDIS",
        "max_zoom": 9,
    },
    "Dark Geographical Map (CartoDB DarkMatter)": {
        "tiles": "https://basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        "attr": "&copy; OpenStreetMap contributors &copy; CARTO",
        "max_zoom": 18,
    },
    "Standard Geographical Map (OpenStreetMap)": {
        "tiles": "OpenStreetMap",
        "attr": "&copy; OpenStreetMap contributors",
        "max_zoom": 19,
    },
}

SEVERITY_COLORS = {
    "High": ("#991b1b", "#ef4444"),
    "Medium": ("#b45309", "#f59e0b"),
    "Low": ("#0f766e", "#14b8a6"),
}


def geocode_location(query: str, timeout: int = 10) -> Tuple[Optional[Dict], Optional[str]]:
    """Search for a maritime or coastal location using free OSM Nominatim."""
    if not query or not query.strip():
        return None, "Enter a location name to search."

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query.strip(), "format": "json", "limit": 1},
            headers={"User-Agent": "TerraWatch-AI/2.0 (Educational Marine Monitoring)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None, f"No geographical match found for '{query}'."
        item = results[0]
        bbox_raw = item.get("boundingbox")  # [south, north, west, east]
        bbox = None
        if bbox_raw and len(bbox_raw) == 4:
            bbox = [float(bbox_raw[2]), float(bbox_raw[0]), float(bbox_raw[3]), float(bbox_raw[1])]
        return {
            "display_name": item.get("display_name", query),
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
            "bbox": bbox,
        }, None
    except requests.RequestException as exc:
        return None, f"Location search failed: {exc}"


def build_surveillance_map(
    spills_df: Optional[pd.DataFrame] = None,
    vessels_df: Optional[pd.DataFrame] = None,
    correlations_df: Optional[pd.DataFrame] = None,
    spill_polygons_geojson: Optional[dict] = None,
    satellite_scenes: Optional[List[Dict]] = None,
    historical_spills_df: Optional[pd.DataFrame] = None,
    default_basemap: str = "Satellite Imagery (Sentinel-2 Cloudless)",
    center: Optional[List[float]] = None,
    zoom_start: int = 6,
    layer_visibility: Optional[Dict[str, bool]] = None,
) -> folium.Map:
    """
    Build an interactive Folium marine surveillance map with multiple free
    basemaps, 6 toggleable overlay layers, marker clustering, coordinate readout,
    and fullscreen support.
    """
    vis = {
        "spills": True,
        "vessels": True,
        "polygons": True,
        "high_risk": True,
        "footprints": True,
        "historical": False,
    }
    if layer_visibility:
        vis.update(layer_visibility)

    map_center = center or [19.69, -92.08]
    primary_cfg = BASEMAP_CONFIGS.get(default_basemap, BASEMAP_CONFIGS["Satellite Imagery (Sentinel-2 Cloudless)"])

    if primary_cfg["tiles"] == "OpenStreetMap":
        m = folium.Map(location=map_center, zoom_start=zoom_start, tiles="OpenStreetMap", control_scale=True)
    else:
        m = folium.Map(
            location=map_center,
            zoom_start=zoom_start,
            tiles=primary_cfg["tiles"],
            attr=primary_cfg["attr"],
            name=default_basemap,
            max_zoom=primary_cfg["max_zoom"],
            control_scale=True,
        )

    # Add remaining basemaps to LayerControl
    for name, cfg in BASEMAP_CONFIGS.items():
        if name == default_basemap:
            continue
        if cfg["tiles"] == "OpenStreetMap":
            folium.TileLayer("OpenStreetMap", name=name, overlay=False, control=True).add_to(m)
        else:
            folium.TileLayer(
                tiles=cfg["tiles"],
                attr=cfg["attr"],
                name=name,
                max_zoom=cfg["max_zoom"],
                overlay=False,
                control=True,
            ).add_to(m)

    # Add CartoDB reference labels overlay on top of satellite imagery for Google-Satellite-like clarity
    folium.TileLayer(
        tiles="https://basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Place & Maritime Labels",
        overlay=True,
        control=True,
        show=True,
    ).add_to(m)

    Fullscreen(position="topleft").add_to(m)
    MeasureControl(position="bottomleft", primary_length_unit="kilometers").add_to(m)
    MousePosition(
        position="bottomright",
        separator=" | Lon: ",
        prefix="Lat: ",
        num_digits=5,
        empty_string="Move cursor over map",
    ).add_to(m)

    # Index top associated vessel per spill region if actual correlation exists
    top_corr_by_region: Dict[int, Dict] = {}
    if correlations_df is not None and not correlations_df.empty and "Spill_Region" in correlations_df.columns:
        sorted_corr = correlations_df.sort_values("Correlation_Score", ascending=False)
        for _, row in sorted_corr.iterrows():
            reg = int(row["Spill_Region"])
            if reg not in top_corr_by_region:
                top_corr_by_region[reg] = row.to_dict()

    bounds_points: List[List[float]] = []

    # 1. Oil Spill Detection Points
    spills_group = folium.FeatureGroup(name="Oil Spill Detections", show=vis["spills"])
    high_risk_group = folium.FeatureGroup(name="High-Risk Zones (Derived)", show=vis["high_risk"])

    if spills_df is not None and not spills_df.empty:
        has_severity = "Severity" in spills_df.columns
        for _, row in spills_df.iterrows():
            lat = row.get("Latitude")
            lon = row.get("Longitude")
            if pd.isna(lat) or pd.isna(lon):
                continue
            lat, lon = float(lat), float(lon)
            bounds_points.append([lat, lon])

            region_id = int(row.get("Region", 0))
            sev = str(row.get("Severity")) if has_severity and pd.notna(row.get("Severity")) else None
            stroke_color, fill_color = SEVERITY_COLORS.get(sev, ("#991b1b", "#ef4444"))

            conf_val = row.get("Confidence")
            conf_str = f"{float(conf_val) * 100:.1f}%" if pd.notna(conf_val) else "Not recorded"
            area_km2 = row.get("Area_km2")
            area_px = row.get("Area_pixels")
            area_str = (
                f"{float(area_km2):.4f} km² ({int(area_px)} px)"
                if pd.notna(area_km2)
                else (f"{int(area_px)} pixels" if pd.notna(area_px) else "Unavailable")
            )
            det_time = row.get("Detection_Time") or "Timestamp unavailable"

            assoc = top_corr_by_region.get(region_id)
            assoc_html = (
                f"<b>Nearest Candidate:</b> {escape(str(assoc.get('Vessel_Name')))} "
                f"({assoc.get('Distance_km')} km, score {assoc.get('Correlation_Score')})<br>"
                if assoc
                else "<b>Associated Vessel:</b> None established<br>"
            )

            popup_html = f"""
            <div style="width:255px;font-family:Inter,Arial,sans-serif;font-size:12px;color:#0f172a;">
                <h4 style="margin:0 0 6px 0;color:{stroke_color};">Oil Spill ID #{region_id}</h4>
                <b>Latitude:</b> {lat:.5f}<br>
                <b>Longitude:</b> {lon:.5f}<br>
                <b>Detected:</b> {escape(str(det_time))}<br>
                <b>Confidence:</b> {conf_str}<br>
                <b>Est. Area:</b> {area_str}<br>
                <b>Severity:</b> {escape(sev) if sev else 'Unclassified'}<br>
                {assoc_html}
            </div>
            """
            folium.CircleMarker(
                location=[lat, lon],
                radius=9,
                color=stroke_color,
                weight=2.5,
                fill=True,
                fill_color=fill_color,
                fill_opacity=0.88,
                popup=folium.Popup(popup_html, max_width=290),
                tooltip=f"Spill #{region_id} ({sev or 'Detected'})",
            ).add_to(spills_group)

            if sev == "High" or (pd.notna(conf_val) and float(conf_val) >= 0.85):
                folium.Circle(
                    location=[lat, lon],
                    radius=3000,
                    color="#ef4444",
                    weight=1.5,
                    dash_array="6 4",
                    fill=True,
                    fill_color="#ef4444",
                    fill_opacity=0.14,
                    tooltip=f"High-Risk Zone around Spill #{region_id}",
                ).add_to(high_risk_group)

    spills_group.add_to(m)
    high_risk_group.add_to(m)

    # 2. Spill Boundary Polygons
    polygons_group = folium.FeatureGroup(name="Spill Boundary Polygons", show=vis["polygons"])
    if spill_polygons_geojson and spill_polygons_geojson.get("features"):
        folium.GeoJson(
            spill_polygons_geojson,
            name="Spill Polygons",
            style_function=lambda _: {
                "fillColor": "#ef4444",
                "color": "#fca5a5",
                "weight": 2,
                "fillOpacity": 0.45,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["Region", "Confidence", "Area_km2"],
                aliases=["Spill Region:", "Confidence:", "Area (km²):"],
                localize=True,
            ),
        ).add_to(polygons_group)
    polygons_group.add_to(m)

    # 3. Vessel / AIS Positions (clustered)
    vessels_group = folium.FeatureGroup(name="AIS Vessel Positions", show=vis["vessels"])
    if vessels_df is not None and not vessels_df.empty:
        cluster = MarkerCluster(name="Vessels").add_to(vessels_group)
        for _, v in vessels_df.iterrows():
            lat = v.get("Latitude")
            lon = v.get("Longitude")
            if pd.isna(lat) or pd.isna(lon):
                continue
            lat, lon = float(lat), float(lon)
            bounds_points.append([lat, lon])

            v_name = str(v.get("Vessel_Name", "Unknown Vessel"))
            mmsi = str(v.get("MMSI", "N/A"))
            speed = v.get("Speed_knots", "N/A")
            course = v.get("Course_degrees", "N/A")
            ts = str(v.get("Timestamp", "Unavailable"))
            src_label = str(v.get("Data_Source", "AIS"))
            is_live = bool(v.get("Is_Live", False))
            marker_color = "blue" if is_live else "cadetblue"

            popup_html = f"""
            <div style="width:245px;font-family:Inter,Arial,sans-serif;font-size:12px;color:#0f172a;">
                <h4 style="margin:0 0 6px 0;color:#0369a1;">{escape(v_name)}</h4>
                <b>MMSI:</b> {escape(mmsi)}<br>
                <b>Position:</b> {lat:.5f}, {lon:.5f}<br>
                <b>Speed:</b> {speed} kn<br>
                <b>Heading/Course:</b> {course}°<br>
                <b>Last Report:</b> {escape(ts)}<br>
                <b>Source:</b> <span style="color:{'#059669' if is_live else '#d97706'};font-weight:600;">{escape(src_label)}</span>
            </div>
            """
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"{v_name} ({mmsi})",
                icon=folium.Icon(color=marker_color, icon="ship", prefix="fa"),
            ).add_to(cluster)
    vessels_group.add_to(m)

    # 4. Satellite Acquisition Footprints
    footprints_group = folium.FeatureGroup(name="Satellite Acquisition Footprints", show=vis["footprints"])
    if satellite_scenes:
        for scene in satellite_scenes:
            geom = scene.get("geometry")
            if not geom:
                continue
            bbox = scene.get("bbox")
            if bbox and len(bbox) == 4:
                bounds_points.append([bbox[1], bbox[0]])
                bounds_points.append([bbox[3], bbox[2]])
            feature = {
                "type": "Feature",
                "properties": {
                    "Scene_ID": scene.get("id", ""),
                    "Platform": scene.get("platform", ""),
                    "Acquisition": scene.get("acquisition_time", ""),
                    "Polarizations": scene.get("polarizations", ""),
                },
                "geometry": geom,
            }
            folium.GeoJson(
                feature,
                style_function=lambda _: {
                    "fillColor": "#00D6C9",
                    "color": "#35BDF2",
                    "weight": 2,
                    "dashArray": "5 5",
                    "fillOpacity": 0.08,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["Scene_ID", "Platform", "Acquisition", "Polarizations"],
                    aliases=["Scene:", "Platform:", "Acquired:", "Polarizations:"],
                ),
            ).add_to(footprints_group)
    footprints_group.add_to(m)

    # 5. Historical Spill Locations
    hist_group = folium.FeatureGroup(name="Historical Spill Locations", show=vis["historical"])
    if historical_spills_df is not None and not historical_spills_df.empty:
        for _, h in historical_spills_df.iterrows():
            lat, lon = h.get("Latitude"), h.get("Longitude")
            if pd.isna(lat) or pd.isna(lon):
                continue
            folium.CircleMarker(
                location=[float(lat), float(lon)],
                radius=6,
                color="#a855f7",
                weight=2,
                fill=True,
                fill_color="#c084fc",
                fill_opacity=0.75,
                tooltip=f"Historical Region {h.get('Region', '')} ({h.get('Source_File', 'Archive')})",
            ).add_to(hist_group)
    hist_group.add_to(m)

    if bounds_points and center is None:
        m.fit_bounds(bounds_points, padding=(25, 25))

    folium.LayerControl(collapsed=False).add_to(m)
    return m
