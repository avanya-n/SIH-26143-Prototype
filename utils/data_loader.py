"""
Graceful project data loader for TerraWatch AI.

Loads spill coordinates, AIS correlation tables, generated preview images,
saved GeoJSON polygons, and checkpoint metadata without crashing if optional
files or generated outputs are missing.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

from utils.config import (
    ALT_MODEL_PATH,
    CHECKPOINTS_DIR,
    COMPARISON_IMAGE_PATH,
    DEFAULT_CORRELATION_FILE,
    DEFAULT_MODEL_PATH,
    DEFAULT_SPILL_FILE,
    GEO_DIR,
    OVERLAY_IMAGE_PATH,
    RGB_TIFF_COMPARISON_PATH,
    SATELLITE_DIR,
    UPLOADS_DIR,
)


@dataclass
class DatasetLoadResult:
    """Container for a dataset load attempt with explicit status metadata."""

    data: pd.DataFrame
    status: str  # "available", "missing", "empty", "error"
    source_path: Optional[str] = None
    message: str = ""


def _safe_read_csv(path: Path, missing_msg: str) -> DatasetLoadResult:
    if not path.exists():
        return DatasetLoadResult(
            data=pd.DataFrame(),
            status="missing",
            source_path=str(path),
            message=missing_msg,
        )
    try:
        df = pd.read_csv(path)
        if df.empty:
            return DatasetLoadResult(
                data=df,
                status="empty",
                source_path=str(path),
                message=f"File exists but contains no rows: {path.name}",
            )
        return DatasetLoadResult(
            data=df,
            status="available",
            source_path=str(path),
            message=f"Loaded {len(df)} records from {path.name}",
        )
    except Exception as exc:
        return DatasetLoadResult(
            data=pd.DataFrame(),
            status="error",
            source_path=str(path),
            message=f"Failed to read {path.name}: {exc}",
        )


def discover_spill_csvs() -> List[Path]:
    """Find any generated spill coordinate CSVs in results/geospatial or results/uploads."""
    candidates: List[Path] = []
    for folder in (GEO_DIR, UPLOADS_DIR):
        if folder.exists():
            candidates.extend(sorted(folder.glob("*_spill_coordinates.csv")))
    return candidates


def load_spill_coordinates() -> DatasetLoadResult:
    """
    Load spill coordinates from the default geospatial CSV or any newly
    generated upload/inference CSV. Never fabricates coordinates if missing.
    """
    if DEFAULT_SPILL_FILE.exists():
        return _safe_read_csv(
            DEFAULT_SPILL_FILE,
            "Spill coordinates file has not been generated yet.",
        )

    discovered = discover_spill_csvs()
    if discovered:
        frames = []
        for csv_path in discovered:
            try:
                part = pd.read_csv(csv_path)
                if not part.empty:
                    part["Source_File"] = csv_path.name
                    frames.append(part)
            except Exception:
                continue
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            return DatasetLoadResult(
                data=combined,
                status="available",
                source_path=str(discovered[0].parent),
                message=f"Loaded {len(combined)} spill regions from {len(frames)} generated file(s).",
            )

    return DatasetLoadResult(
        data=pd.DataFrame(),
        status="missing",
        source_path=str(DEFAULT_SPILL_FILE),
        message=(
            "No spill coordinate CSV found in results/geospatial/ or results/uploads/. "
            "Run U-Net inference on a compatible image or GeoTIFF to generate detections."
        ),
    )


def load_correlation_results() -> DatasetLoadResult:
    """Load AIS correlation CSV if available; otherwise return a missing status."""
    candidates = [DEFAULT_CORRELATION_FILE]
    if UPLOADS_DIR.exists():
        candidates.extend(sorted(UPLOADS_DIR.glob("*_ais_correlation.csv")))

    for path in candidates:
        if path.exists():
            return _safe_read_csv(
                path,
                "AIS correlation results have not been generated yet.",
            )

    return DatasetLoadResult(
        data=pd.DataFrame(),
        status="missing",
        source_path=str(DEFAULT_CORRELATION_FILE),
        message=(
            "AIS correlation results file is unavailable. "
            "Detect spill regions and run correlation against AIS vessel records to generate matches."
        ),
    )


def load_spill_polygons_geojson() -> Optional[dict]:
    """Load all saved GeoJSON spill boundary files into a single FeatureCollection."""
    features = []
    for folder in (GEO_DIR, UPLOADS_DIR):
        if not folder.exists():
            continue
        for gj_path in sorted(folder.glob("*_spill_polygons.geojson")):
            try:
                payload = json.loads(gj_path.read_text(encoding="utf-8"))
                if payload.get("type") == "FeatureCollection":
                    features.extend(payload.get("features", []))
                elif payload.get("type") == "Feature":
                    features.append(payload)
            except Exception:
                continue
    if not features:
        return None
    return {"type": "FeatureCollection", "features": features}


def geojson_to_geodataframe(geojson_dict: Optional[dict]) -> gpd.GeoDataFrame:
    """Convert a WGS84 GeoJSON FeatureCollection into a valid EPSG:4326 GeoDataFrame."""
    if not geojson_dict or not geojson_dict.get("features"):
        return gpd.GeoDataFrame(columns=["Region", "Scene", "Confidence", "Area_km2", "geometry"], crs="EPSG:4326")

    rows = []
    for idx, feat in enumerate(geojson_dict.get("features", []), start=1):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        try:
            geom = shape(geom_raw)
        except Exception:
            continue
        props = dict(feat.get("properties") or {})
        props.setdefault("Region", idx)
        props.setdefault("Scene", "Unknown")
        props.setdefault("Confidence", 0.0)
        props.setdefault("Area_km2", None)
        props["geometry"] = geom
        rows.append(props)

    if not rows:
        return gpd.GeoDataFrame(columns=["Region", "Scene", "Confidence", "Area_km2", "geometry"], crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def get_fallback_spills_and_geojson() -> Tuple[pd.DataFrame, dict, gpd.GeoDataFrame]:
    """
    Generate a clearly labeled fallback demonstration spill dataset & WGS84
    GeoJSON polygons when no local results/geospatial/ outputs exist yet.
    """
    det_time = "2026-12-08T12:00:00Z"
    scene_name = "Sample_Sentinel1_Gulf_Demo"

    sample_regions = [
        {
            "Region": 1,
            "Area_pixels": 6420,
            "Area_km2": 5.84,
            "Confidence": 0.914,
            "Severity": "High",
            "Pixel_X": 142.5,
            "Pixel_Y": 118.0,
            "Longitude": -92.0800,
            "Latitude": 19.6910,
            "Detection_Time": det_time,
            "Source_Scene": scene_name,
            "Data_Origin": "Sample Fallback (Simulated Demo)",
            "coords": [
                [-92.094, 19.683],
                [-92.075, 19.681],
                [-92.066, 19.694],
                [-92.078, 19.702],
                [-92.092, 19.697],
                [-92.094, 19.683],
            ],
        },
        {
            "Region": 2,
            "Area_pixels": 2180,
            "Area_km2": 1.62,
            "Confidence": 0.826,
            "Severity": "Medium",
            "Pixel_X": 188.0,
            "Pixel_Y": 96.4,
            "Longitude": -92.0320,
            "Latitude": 19.7260,
            "Detection_Time": det_time,
            "Source_Scene": scene_name,
            "Data_Origin": "Sample Fallback (Simulated Demo)",
            "coords": [
                [-92.040, 19.720],
                [-92.025, 19.719],
                [-92.023, 19.731],
                [-92.038, 19.733],
                [-92.040, 19.720],
            ],
        },
        {
            "Region": 3,
            "Area_pixels": 740,
            "Area_km2": 0.41,
            "Confidence": 0.772,
            "Severity": "Low",
            "Pixel_X": 110.2,
            "Pixel_Y": 154.8,
            "Longitude": -92.1180,
            "Latitude": 19.6580,
            "Detection_Time": det_time,
            "Source_Scene": scene_name,
            "Data_Origin": "Sample Fallback (Simulated Demo)",
            "coords": [
                [-92.124, 19.654],
                [-92.113, 19.653],
                [-92.112, 19.662],
                [-92.122, 19.663],
                [-92.124, 19.654],
            ],
        },
    ]

    df_rows = []
    features = []
    for item in sample_regions:
        coords = item["coords"]
        row = {k: v for k, v in item.items() if k != "coords"}
        df_rows.append(row)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "Region": item["Region"],
                    "Scene": scene_name,
                    "Confidence": item["Confidence"],
                    "Area_km2": item["Area_km2"],
                    "Severity": item["Severity"],
                    "Detected_UTC": det_time,
                },
                "geometry": {"type": "Polygon", "coordinates": [coords]},
            }
        )

    spills_df = pd.DataFrame(df_rows)
    geojson = {"type": "FeatureCollection", "features": features}
    gdf = geojson_to_geodataframe(geojson)
    return spills_df, geojson, gdf


def get_available_visual_outputs() -> Dict[str, Optional[Path]]:
    """Check which generated visualization PNGs actually exist on disk."""
    outputs: Dict[str, Optional[Path]] = {
        "overlay": OVERLAY_IMAGE_PATH if OVERLAY_IMAGE_PATH.exists() else None,
        "comparison": COMPARISON_IMAGE_PATH if COMPARISON_IMAGE_PATH.exists() else None,
        "rgb_tiff_comparison": RGB_TIFF_COMPARISON_PATH if RGB_TIFF_COMPARISON_PATH.exists() else None,
        "sentinel1_preview": (
            SATELLITE_DIR / "sentinel1_rgb_preview.png"
            if (SATELLITE_DIR / "sentinel1_rgb_preview.png").exists()
            else None
        ),
        "sentinel2_preview": (
            SATELLITE_DIR / "sentinel2_clear_preview.png"
            if (SATELLITE_DIR / "sentinel2_clear_preview.png").exists()
            else None
        ),
    }
    if UPLOADS_DIR.exists():
        overlays = sorted(UPLOADS_DIR.glob("*_overlay.png"))
        if overlays and outputs["overlay"] is None:
            outputs["overlay"] = overlays[-1]
    return outputs


def get_checkpoint_inventory() -> List[Dict[str, object]]:
    """Inspect physical U-Net checkpoint files in checkpoints/."""
    inventory = []
    if not CHECKPOINTS_DIR.exists():
        return inventory
    for pth in sorted(CHECKPOINTS_DIR.glob("*.pth")):
        size_mb = round(pth.stat().st_size / (1024 * 1024), 2)
        inventory.append(
            {
                "name": pth.name,
                "path": str(pth),
                "size_mb": size_mb,
                "is_default": pth.resolve() == DEFAULT_MODEL_PATH.resolve(),
                "is_alt": pth.resolve() == ALT_MODEL_PATH.resolve(),
            }
        )
    return inventory


def list_historical_artifacts() -> List[Dict[str, object]]:
    """List actual generated CSV/TIF/GeoJSON/PNG artifacts across results/."""
    records = []
    for folder in (GEO_DIR, UPLOADS_DIR, SATELLITE_DIR):
        if not folder.exists():
            continue
        for item in sorted(folder.rglob("*")):
            if item.is_file():
                records.append(
                    {
                        "Folder": folder.name,
                        "File": item.name,
                        "Type": item.suffix.lstrip(".").upper() or "FILE",
                        "Size_KB": round(item.stat().st_size / 1024, 2),
                        "Modified_UTC": pd.Timestamp(item.stat().st_mtime, unit="s", tz="UTC").strftime(
                            "%Y-%m-%d %H:%M:%S UTC"
                        ),
                        "Path": str(item),
                    }
                )
    return records
