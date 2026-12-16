"""
U-Net Oil Spill Detection, Geospatial Polygon Extraction, and AIS Correlation Service.

Preserves and reuses:
- models/unet.py (UNet architecture)
- checkpoints/best_unet_old.pth & checkpoints/best_unet.pth
- preprocessing/upload_predictor.py workflow
- preprocessing/create_sentinel1_composite.py dual-pol composite logic
- ais/correlation_engine.py (haversine & calculate_score)
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds, xy
from rasterio.warp import reproject, transform as reproject_coords
from shapely.geometry import Point, mapping, shape
from shapely.ops import nearest_points, unary_union
import torch

from ais.correlation_engine import (
    MAX_DISTANCE_KM,
    MAX_TIME_HOURS,
    calculate_score,
    haversine,
)
from models.unet import UNet
from services.ais_service import parse_utc_timestamp
from utils.config import (
    ALT_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    UPLOADS_DIR,
)


def load_unet_model(model_path: Optional[Path] = None) -> Tuple[Optional[UNet], Optional[str]]:
    """Load the preserved UNet architecture and weights on CPU."""
    target = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not target.exists():
        return None, f"Model checkpoint not found at {target}"

    try:
        device = torch.device("cpu")
        model = UNet().to(device)
        checkpoint = torch.load(target, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        model.load_state_dict(checkpoint)
        model.eval()
        return model, None
    except Exception as exc:
        return None, f"Failed to load U-Net weights from {target.name}: {exc}"


def _classify_severity(area_km2: Optional[float], area_pixels: int, confidence: float) -> str:
    """Derive deterministic severity tier from actual area and confidence."""
    if area_km2 is not None:
        if area_km2 >= 5.0 or (area_km2 >= 1.5 and confidence >= 0.85):
            return "High"
        if area_km2 >= 0.5:
            return "Medium"
        return "Low"
    if area_pixels >= 5000:
        return "High"
    if area_pixels >= 1000:
        return "Medium"
    return "Low"


def _build_overlay_image(rgb_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend predicted spill mask in crimson/red onto an RGB image."""
    overlay = rgb_image.copy()
    if np.any(mask > 0):
        red_layer = np.zeros_like(rgb_image)
        red_layer[:, :, 0] = 239
        red_layer[:, :, 1] = 68
        red_layer[:, :, 2] = 68
        idx = mask > 0
        overlay[idx] = (0.45 * rgb_image[idx] + 0.55 * red_layer[idx]).astype(np.uint8)
    return overlay


def _run_unet_array(
    rgb_image: np.ndarray,
    model: UNet,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the exact 256x256 U-Net preprocessing and sigmoid inference."""
    orig_h, orig_w = rgb_image.shape[:2]
    resized = cv2.resize(rgb_image, (256, 256), interpolation=cv2.INTER_AREA)
    resized_norm = resized.astype(np.float32) / 255.0

    input_tensor = torch.from_numpy(resized_norm.transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        prob_256 = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)

    prob_full = cv2.resize(prob_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask = (prob_full >= threshold).astype(np.uint8)
    return mask, prob_full


def _extract_geospatial_regions_and_polygons(
    mask: np.ndarray,
    prob_map: np.ndarray,
    transform,
    crs,
    scene_name: str,
    timestamp_iso: str,
) -> Tuple[pd.DataFrame, dict]:
    """Extract connected-component centroids and WGS84 GeoJSON polygons from a georeferenced mask."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    regions: List[Dict] = []
    orig_label_to_region: Dict[int, int] = {}
    for i in range(1, num_labels):
        area_px = int(stats[i, cv2.CC_STAT_AREA])
        if area_px < 4:
            continue
        reg_id = len(regions) + 1
        orig_label_to_region[i] = reg_id
        cx, cy = centroids[i]
        lon_src, lat_src = xy(transform, int(round(cy)), int(round(cx)))
        lon_wgs, lat_wgs = reproject_coords(crs, "EPSG:4326", [lon_src], [lat_src])

        region_probs = prob_map[labels == i]
        mean_conf = float(np.mean(region_probs)) if region_probs.size else 0.0
        regions.append(
            {
                "Region": reg_id,
                "Area_pixels": area_px,
                "Area_km2": None,
                "Confidence": round(mean_conf, 4),
                "Severity": _classify_severity(None, area_px, mean_conf),
                "Pixel_X": round(float(cx), 2),
                "Pixel_Y": round(float(cy), 2),
                "Longitude": float(lon_wgs[0]),
                "Latitude": float(lat_wgs[0]),
                "Detection_Time": timestamp_iso,
                "Source_Scene": scene_name,
            }
        )

    # Polygonize mask in source CRS, then project to WGS84 and World Cylindrical Equal Area (EPSG:6933)
    polygon_features = []
    poly_area_by_region: Dict[int, float] = {}

    if orig_label_to_region and np.any(mask > 0):
        valid_mask = np.isin(labels, list(orig_label_to_region.keys()))
        label_shapes = list(shapes(labels.astype(np.int32), mask=valid_mask, transform=transform))
        if label_shapes:
            geoms = []
            reg_ids = []
            for geom, val in label_shapes:
                mapped_id = orig_label_to_region.get(int(val))
                if mapped_id is None:
                    continue
                geoms.append(shape(geom))
                reg_ids.append(mapped_id)

            if geoms:
                gdf = gpd.GeoDataFrame({"region_label": reg_ids, "geometry": geoms}, crs=crs)
                gdf = gdf.dissolve(by="region_label", as_index=False)
                gdf_wgs84 = gdf.to_crs("EPSG:4326")
                try:
                    gdf_area = gdf.to_crs("EPSG:6933")
                    gdf_wgs84["area_km2"] = gdf_area.geometry.area / 1_000_000.0
                except Exception:
                    gdf_wgs84["area_km2"] = None

                region_by_id = {r["Region"]: r for r in regions}
                for _, row in gdf_wgs84.iterrows():
                    r_id = int(row["region_label"])
                    area_km2 = float(row["area_km2"]) if pd.notna(row["area_km2"]) else None
                    if area_km2 is not None:
                        poly_area_by_region[r_id] = area_km2
                    reg_rec = region_by_id.get(r_id)
                    conf = reg_rec["Confidence"] if reg_rec else 0.0
                    if reg_rec and area_km2 is not None:
                        reg_rec["Area_km2"] = round(area_km2, 4)
                        reg_rec["Severity"] = _classify_severity(
                            area_km2, reg_rec["Area_pixels"], conf
                        )
                    polygon_features.append(
                        {
                            "type": "Feature",
                            "properties": {
                                "Region": r_id,
                                "Scene": scene_name,
                                "Confidence": conf,
                                "Area_km2": round(area_km2, 4) if area_km2 is not None else None,
                                "Severity": reg_rec["Severity"] if reg_rec else "Low",
                                "Detected_UTC": timestamp_iso,
                            },
                            "geometry": mapping(row.geometry),
                        }
                    )

    df = pd.DataFrame(regions)
    geojson = {"type": "FeatureCollection", "features": polygon_features}
    return df, geojson


def run_geospatial_inference(
    rgb_bytes: bytes,
    geotiff_bytes: Optional[bytes],
    image_name: str,
    model_path: Optional[Path] = None,
    threshold: float = DEFAULT_THRESHOLD,
    save_outputs: bool = True,
) -> Dict:
    """
    Run U-Net oil spill segmentation on an uploaded image (and optional matching GeoTIFF).
    If geotiff_bytes is provided, extracts WGS84 spill coordinates, area_km2, and
    GeoJSON polygons. If not provided, still returns visual segmentation outputs
    and pixel-space regions without fabricating geographic coordinates.
    """
    model, err = load_unet_model(model_path)
    if err or model is None:
        raise RuntimeError(err or "Model unavailable.")

    img_arr = np.frombuffer(rgb_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the uploaded RGB image.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb.shape[:2]

    mask, prob_map = _run_unet_array(rgb, model, threshold)
    overlay = _build_overlay_image(rgb, mask)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(image_name).stem) or "uploaded_scene"

    geojson_data = None
    csv_path: Optional[Path] = None
    geojson_path: Optional[Path] = None
    overlay_path: Optional[Path] = None
    mask_tiff_path: Optional[Path] = None

    if geotiff_bytes:
        with MemoryFile(geotiff_bytes) as mem:
            with mem.open() as src:
                if src.crs is None:
                    raise ValueError("Uploaded GeoTIFF has no coordinate reference system (CRS).")
                if src.transform.is_identity:
                    raise ValueError("Uploaded GeoTIFF has no valid affine geotransform.")
                if (src.width, src.height) != (orig_w, orig_h):
                    raise ValueError(
                        f"Dimension mismatch: RGB is {orig_w}x{orig_h} while GeoTIFF is {src.width}x{src.height}."
                    )
                transform = src.transform
                crs = src.crs
                profile = src.profile.copy()

        df, geojson_data = _extract_geospatial_regions_and_polygons(
            mask=mask,
            prob_map=prob_map,
            transform=transform,
            crs=crs,
            scene_name=safe_name,
            timestamp_iso=now_iso,
        )

        if save_outputs:
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            profile.update(driver="GTiff", count=1, dtype="uint8", compress="lzw", nodata=0)
            mask_tiff_path = UPLOADS_DIR / f"{safe_name}_predicted_mask.tif"
            with rasterio.open(mask_tiff_path, "w", **profile) as dst:
                dst.write(mask, 1)

            csv_path = UPLOADS_DIR / f"{safe_name}_spill_coordinates.csv"
            df.to_csv(csv_path, index=False)

            geojson_path = UPLOADS_DIR / f"{safe_name}_spill_polygons.geojson"
            geojson_path.write_text(json.dumps(geojson_data, indent=2), encoding="utf-8")

            overlay_path = UPLOADS_DIR / f"{safe_name}_overlay.png"
            cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    else:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        rows = []
        for i in range(1, num_labels):
            area_px = int(stats[i, cv2.CC_STAT_AREA])
            if area_px < 4:
                continue
            cx, cy = centroids[i]
            region_probs = prob_map[labels == i]
            mean_conf = float(np.mean(region_probs)) if region_probs.size else 0.0
            rows.append(
                {
                    "Region": len(rows) + 1,
                    "Area_pixels": area_px,
                    "Confidence": round(mean_conf, 4),
                    "Severity": _classify_severity(None, area_px, mean_conf),
                    "Pixel_X": round(float(cx), 2),
                    "Pixel_Y": round(float(cy), 2),
                    "Detection_Time": now_iso,
                    "Georeferenced": False,
                }
            )
        df = pd.DataFrame(rows)

    return {
        "image": rgb,
        "mask": mask,
        "probability_map": prob_map,
        "overlay": overlay,
        "dataframe": df,
        "geojson": geojson_data,
        "spill_pixels": int(mask.sum()),
        "region_count": len(df),
        "mean_confidence": round(float(prob_map[mask > 0].mean()), 4) if np.any(mask > 0) else 0.0,
        "threshold": threshold,
        "model_name": (Path(model_path).name if model_path else DEFAULT_MODEL_PATH.name),
        "processing_time": now_iso,
        "georeferenced": bool(geotiff_bytes),
        "csv_path": str(csv_path) if csv_path else None,
        "geojson_path": str(geojson_path) if geojson_path else None,
        "overlay_path": str(overlay_path) if overlay_path else None,
        "mask_tiff_path": str(mask_tiff_path) if mask_tiff_path else None,
    }


def _stretch_sar_band(array: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Contrast-stretch a SAR intensity band identically to create_sentinel1_composite.py."""
    values = array[valid_mask]
    if values.size == 0:
        return np.zeros(array.shape, dtype=np.uint8)
    low, high = np.percentile(values, [2, 98])
    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)
    scaled = np.clip((array - np.float32(low)) / np.float32(high - low), 0, 1)
    result = (scaled * 255).astype(np.uint8)
    result[~valid_mask] = 0
    return result


def run_sentinel1_dualpol_inference(
    vv_path: Path,
    vh_path: Path,
    scene_name: str,
    model_path: Optional[Path] = None,
    threshold: float = DEFAULT_THRESHOLD,
    preview_size: Tuple[int, int] = (1024, 1024),
) -> Dict:
    """
    Build a 3-channel RGB composite (VV, VH, VV/VH ratio) from Sentinel-1
    GeoTIFF bands (preserving preprocessing/create_sentinel1_composite.py) and
    run U-Net segmentation with geospatial coordinate extraction.
    """
    out_h, out_w = preview_size
    with rasterio.open(vv_path) as vv_src:
        vv = vv_src.read(1, out_shape=(1, out_h, out_w), resampling=Resampling.average).astype(np.float32)
        crs = vv_src.crs
        transform = vv_src.transform
        gcps, gcp_crs = vv_src.gcps
        src_w, src_h = vv_src.width, vv_src.height

    with rasterio.open(vh_path) as vh_src:
        vh = vh_src.read(1, out_shape=(1, out_h, out_w), resampling=Resampling.average).astype(np.float32)

    valid = (vv > 0) & (vh > 0)
    red = _stretch_sar_band(vv, valid)
    green = _stretch_sar_band(vh, valid)
    ratio = np.zeros_like(vv, dtype=np.float32)
    ratio[valid] = vv[valid] / (vh[valid] + 1e-6)
    blue = _stretch_sar_band(ratio, valid)
    rgb = np.dstack((red, green, blue))

    # Build a georeferenced transform matching the resampled composite
    if crs is not None and not transform.is_identity:
        scaled_transform = transform * rasterio.Affine.scale(src_w / out_w, src_h / out_h)
        target_crs = crs
    elif gcps and gcp_crs is not None:
        min_lon = min(g.x for g in gcps)
        max_lon = max(g.x for g in gcps)
        min_lat = min(g.y for g in gcps)
        max_lat = max(g.y for g in gcps)
        scaled_transform = from_bounds(min_lon, min_lat, max_lon, max_lat, out_w, out_h)
        target_crs = gcp_crs
    else:
        raise ValueError("Sentinel-1 GeoTIFF lacks both CRS/transform and GCPs.")

    ok, png_buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode Sentinel-1 composite preview.")

    profile = {
        "driver": "GTiff",
        "height": out_h,
        "width": out_w,
        "count": 1,
        "dtype": "uint8",
        "crs": target_crs,
        "transform": scaled_transform,
    }
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(red, 1)
        geotiff_bytes = mem.read()

    return run_geospatial_inference(
        rgb_bytes=png_buf.tobytes(),
        geotiff_bytes=geotiff_bytes,
        image_name=scene_name,
        model_path=model_path,
        threshold=threshold,
        save_outputs=True,
    )


def _build_spill_polygon_lookup(spill_geojson: Optional[dict]) -> Dict[int, object]:
    """Index WGS84 Shapely geometries by spill Region ID when GeoJSON polygons exist."""
    poly_map: Dict[int, object] = {}
    if not spill_geojson or not spill_geojson.get("features"):
        return poly_map
    for idx, feat in enumerate(spill_geojson.get("features", []), start=1):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        try:
            geom = shape(geom_raw)
            if geom.is_empty:
                continue
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.is_empty:
                continue
        except Exception:
            continue
        props = feat.get("properties") or {}
        try:
            raw_reg = props.get("Region", idx)
            reg_id = int(raw_reg) if pd.notna(raw_reg) else idx
        except (TypeError, ValueError):
            reg_id = idx
        if reg_id in poly_map:
            try:
                poly_map[reg_id] = unary_union([poly_map[reg_id], geom])
            except Exception:
                pass
        else:
            poly_map[reg_id] = geom
    return poly_map


def _geodesic_distance_to_spill_km(
    s_lat: float,
    s_lon: float,
    v_lat: float,
    v_lon: float,
    spill_geom: Optional[object] = None,
) -> float:
    """
    Compute true WGS84 geodesic distance (km) from vessel to spill polygon edge
    (0.0 if inside the slick) or centroid if no polygon geometry is available.
    """
    if spill_geom is not None and not getattr(spill_geom, "is_empty", True):
        try:
            v_pt = Point(v_lon, v_lat)
            if spill_geom.contains(v_pt) or spill_geom.touches(v_pt):
                return 0.0
            nearest_on_spill, _ = nearest_points(spill_geom, v_pt)
            return haversine(float(nearest_on_spill.y), float(nearest_on_spill.x), v_lat, v_lon)
        except Exception:
            pass
    return haversine(s_lat, s_lon, v_lat, v_lon)


def run_ais_correlation(
    spills_df: pd.DataFrame,
    vessels_df: pd.DataFrame,
    observation_time_iso: Optional[str] = None,
    max_distance_km: float = MAX_DISTANCE_KM,
    max_time_hours: float = MAX_TIME_HOURS,
    is_live_ais: bool = False,
    spill_geojson: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Correlate detected spill regions/polygons with AIS vessel records using
    WGS84 geodesic Haversine distance (km), timezone-aware UTC timestamps,
    and normalized spatial-temporal proximity scoring (0-100%).
    """
    if spills_df is None or spills_df.empty or vessels_df is None or vessels_df.empty:
        return pd.DataFrame()
    if "Latitude" not in spills_df.columns or "Longitude" not in spills_df.columns:
        return pd.DataFrame()
    if "Latitude" not in vessels_df.columns or "Longitude" not in vessels_df.columns:
        return pd.DataFrame()

    spills = spills_df.copy()
    spills["Latitude"] = pd.to_numeric(spills["Latitude"], errors="coerce")
    spills["Longitude"] = pd.to_numeric(spills["Longitude"], errors="coerce")
    spills = spills.dropna(subset=["Latitude", "Longitude"])

    vessels = vessels_df.copy()
    vessels["Latitude"] = pd.to_numeric(vessels["Latitude"], errors="coerce")
    vessels["Longitude"] = pd.to_numeric(vessels["Longitude"], errors="coerce")
    vessels = vessels.dropna(subset=["Latitude", "Longitude"])

    if spills.empty or vessels.empty:
        return pd.DataFrame()

    vessels["Timestamp_parsed"] = (
        vessels["Timestamp"].apply(parse_utc_timestamp)
        if "Timestamp" in vessels.columns
        else pd.Series([pd.NaT] * len(vessels), index=vessels.index)
    )

    override_ts = parse_utc_timestamp(observation_time_iso) if observation_time_iso else pd.NaT
    default_det_ts = (
        parse_utc_timestamp(spills["Detection_Time"].iloc[0])
        if "Detection_Time" in spills.columns
        else pd.NaT
    )
    poly_lookup = _build_spill_polygon_lookup(spill_geojson)

    results: List[Dict] = []
    for row_num, (_, spill) in enumerate(spills.iterrows(), start=1):
        s_lat = float(spill["Latitude"])
        s_lon = float(spill["Longitude"])
        if not (-90.0 <= s_lat <= 90.0 and -180.0 <= s_lon <= 180.0):
            continue

        raw_reg = spill.get("Region")
        try:
            region_id = int(raw_reg) if pd.notna(raw_reg) else row_num
        except (TypeError, ValueError):
            region_id = row_num

        obs_ts = override_ts
        if pd.isna(obs_ts) and "Detection_Time" in spills.columns:
            obs_ts = parse_utc_timestamp(spill.get("Detection_Time"))
        if pd.isna(obs_ts):
            obs_ts = default_det_ts

        spill_geom = poly_lookup.get(region_id)

        for _, vessel in vessels.iterrows():
            v_lat = float(vessel["Latitude"])
            v_lon = float(vessel["Longitude"])
            if not (-90.0 <= v_lat <= 90.0 and -180.0 <= v_lon <= 180.0):
                continue

            distance = _geodesic_distance_to_spill_km(s_lat, s_lon, v_lat, v_lon, spill_geom=spill_geom)
            if distance > float(max_distance_km):
                continue

            v_ts = vessel.get("Timestamp_parsed")
            if pd.notna(obs_ts) and pd.notna(v_ts):
                time_diff = abs((v_ts - obs_ts).total_seconds()) / 3600.0
                if time_diff > float(max_time_hours):
                    continue
            else:
                time_diff = 0.0

            score = calculate_score(
                distance,
                time_diff,
                max_distance_km=max_distance_km,
                max_time_hours=max_time_hours,
            )

            spd = vessel.get("Speed_knots", 0.0)
            cog = vessel.get("Course_degrees", 0.0)
            spd_val = round(float(spd), 1) if pd.notna(spd) else 0.0
            cog_val = round(float(cog), 1) if pd.notna(cog) else 0.0

            results.append(
                {
                    "Spill_Region": region_id,
                    "Vessel_MMSI": str(vessel.get("MMSI", "Unknown")),
                    "Vessel_Name": str(vessel.get("Vessel_Name", "Unknown")),
                    "Distance_km": round(distance, 3),
                    "Time_Difference_hours": round(time_diff, 2),
                    "Speed_knots": spd_val,
                    "Course_degrees": cog_val,
                    "Speed_Heading": f"{spd_val:.1f} kn / {cog_val:.0f}°",
                    "Correlation_Score": score,
                    "Data_Type": "LIVE AIS" if is_live_ais else str(vessel.get("Data_Source", "Sample Data (Simulated)")),
                }
            )

    out_df = pd.DataFrame(results)
    if not out_df.empty:
        out_df = out_df.sort_values(
            ["Correlation_Score", "Distance_km"],
            ascending=[False, True],
        ).reset_index(drop=True)
        out_df["Candidate_Rank"] = (
            out_df.groupby("Spill_Region")["Correlation_Score"]
            .rank(method="first", ascending=False)
            .astype(int)
        )
        col_order = [
            "Candidate_Rank",
            "Spill_Region",
            "Vessel_Name",
            "Vessel_MMSI",
            "Distance_km",
            "Time_Difference_hours",
            "Speed_Heading",
            "Correlation_Score",
            "Speed_knots",
            "Course_degrees",
            "Data_Type",
        ]
        out_df = out_df[[c for c in col_order if c in out_df.columns]]
    return out_df
