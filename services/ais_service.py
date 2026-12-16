"""
AIS Vessel Tracking Service for TerraWatch AI.

Integrates genuinely free open government AIS feeds:
1. Digitraffic Marine (Fintraffic, Finland) — free unauthenticated REST GeoJSON
   API covering Finnish & Baltic Sea waters (CC BY 4.0 attribution).
2. Optional BarentsWatch / Kystverket (Norway) — free open AIS API with free
   registration credentials via secrets/env.
3. User-uploaded AIS CSV files.
4. Preserved local simulated sample dataset (data/ais/sample_ais.csv), always
   clearly labeled as SIMULATED / Sample Data.

Note: AISStream.io is NOT used because new account signups are disabled and
the service is scheduled for shutdown on December 31, 2026.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
import math
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from shapely.geometry import shape

from ais.correlation_engine import haversine
from utils.config import AIS_SAMPLE_FILE, get_secret

DIGITRAFFIC_LOCATIONS_URL = "https://meri.digitraffic.fi/api/ais/v1/locations"
DIGITRAFFIC_VESSELS_URL = "https://meri.digitraffic.fi/api/ais/v1/vessels"
DIGITRAFFIC_HEADERS = {
    "Accept-Encoding": "gzip",
    "Digitraffic-User": "TerraWatch-AI/2.0",
    "User-Agent": "TerraWatch-AI/2.0",
}

BARENTSWATCH_TOKEN_URL = "https://id.barentswatch.no/connect/token"
BARENTSWATCH_AIS_URL = "https://live.ais.barentswatch.no/v1/latest/combined"


@dataclass
class AISResult:
    """Standardized AIS load result with verified connection status."""

    df: pd.DataFrame
    status: str  # e.g. "Connected (Live - Digitraffic)", "Sample Data (Simulated)", "Uploaded CSV", "Disconnected", "Data Unavailable"
    is_live: bool
    source_name: str
    retrieved_at: str
    attribution: str = ""
    message: str = ""


def _standardize_ais_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common AIS CSV column variants into TerraWatch standard columns."""
    rename_map: Dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    aliases = {
        "MMSI": ["mmsi", "vessel_mmsi", "userid"],
        "Vessel_Name": ["vessel_name", "shipname", "name", "vessel"],
        "Latitude": ["latitude", "lat", "y"],
        "Longitude": ["longitude", "lon", "lng", "long", "x"],
        "Timestamp": ["timestamp", "base_date_time", "basedatetime", "time", "datetime", "utc_time"],
        "Speed_knots": ["speed_knots", "sog", "speed", "speed_over_ground"],
        "Course_degrees": ["course_degrees", "cog", "course", "heading", "true_heading"],
    }

    for target, candidates in aliases.items():
        if target in df.columns:
            continue
        for cand in candidates:
            if cand in lower_cols:
                rename_map[lower_cols[cand]] = target
                break

    out = df.rename(columns=rename_map).copy()
    if "Vessel_Name" not in out.columns:
        out["Vessel_Name"] = out.get("MMSI", "Unknown").astype(str)
    if "Speed_knots" not in out.columns:
        out["Speed_knots"] = 0.0
    if "Course_degrees" not in out.columns:
        out["Course_degrees"] = 0.0
    if "Timestamp" not in out.columns:
        out["Timestamp"] = "Unavailable"

    for num_col in ("Latitude", "Longitude", "Speed_knots", "Course_degrees"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    out = out.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)
    return out


def parse_utc_timestamp(value) -> pd.Timestamp:
    """
    Normalize any timestamp (ISO string with/without Z, naive datetime,
    tz-aware datetime, pd.Timestamp, or numeric epoch s/ms) to a
    timezone-aware UTC pd.Timestamp (or pd.NaT if invalid).
    """
    if value is None:
        return pd.NaT
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"unavailable", "n/a", "na", "none", "null", "nan"}:
            return pd.NaT
        val = text
    elif isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return pd.NaT
        num = float(value)
        unit = "ms" if abs(num) > 1e11 else "s"
        return pd.to_datetime(num, unit=unit, utc=True, errors="coerce")
    else:
        val = value

    try:
        ts = pd.to_datetime(val, utc=True, errors="coerce")
    except Exception:
        return pd.NaT

    if pd.isna(ts):
        return pd.NaT
    if isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    return pd.NaT


def _extract_anchors_from_context(
    spills_df: Optional[pd.DataFrame] = None,
    spill_geojson: Optional[dict] = None,
    satellite_scenes: Optional[List[Dict]] = None,
    reference_time: Optional[str] = None,
) -> Tuple[List[Tuple[float, float]], pd.Timestamp, str]:
    """
    Determine anchor coordinates [(lat, lon), ...] and UTC reference timestamp
    from active spill coordinates, GeoJSON polygons, or Sentinel-1 footprints.
    """
    anchors: List[Tuple[float, float]] = []
    ref_ts = parse_utc_timestamp(reference_time)

    if spills_df is not None and not spills_df.empty:
        if "Latitude" in spills_df.columns and "Longitude" in spills_df.columns:
            valid = spills_df.dropna(subset=["Latitude", "Longitude"])
            for _, row in valid.head(3).iterrows():
                try:
                    lat_v = float(row["Latitude"])
                    lon_v = float(row["Longitude"])
                    if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
                        anchors.append((lat_v, lon_v))
                except (TypeError, ValueError):
                    continue
        if pd.isna(ref_ts) and "Detection_Time" in spills_df.columns:
            for dt_val in spills_df["Detection_Time"].dropna():
                parsed = parse_utc_timestamp(dt_val)
                if pd.notna(parsed):
                    ref_ts = parsed
                    break

    if not anchors and spill_geojson and spill_geojson.get("features"):
        for feat in spill_geojson.get("features", [])[:3]:
            geom_raw = feat.get("geometry")
            if not geom_raw:
                continue
            try:
                c = shape(geom_raw).centroid
                anchors.append((float(c.y), float(c.x)))
            except Exception:
                continue
            if pd.isna(ref_ts):
                props = feat.get("properties") or {}
                ref_ts = parse_utc_timestamp(props.get("Detected_UTC"))

    if not anchors and satellite_scenes:
        for scene in satellite_scenes[:2]:
            bbox = scene.get("bbox")
            if bbox and len(bbox) == 4:
                c_lon = (float(bbox[0]) + float(bbox[2])) / 2.0
                c_lat = (float(bbox[1]) + float(bbox[3])) / 2.0
                anchors.append((c_lat, c_lon))
            elif scene.get("geometry"):
                try:
                    c = shape(scene["geometry"]).centroid
                    anchors.append((float(c.y), float(c.x)))
                except Exception:
                    pass
            if pd.isna(ref_ts):
                ref_ts = parse_utc_timestamp(scene.get("acquisition_time"))

    context_source = "active spill / Sentinel-1 footprint"
    if not anchors:
        anchors = [(19.6910, -92.0800)]
        context_source = "default project test region"

    if pd.isna(ref_ts):
        ref_ts = pd.Timestamp("2026-12-08T12:00:00Z")

    return anchors, ref_ts, context_source


def generate_simulated_ais(
    anchors: List[Tuple[float, float]],
    reference_time: Optional[pd.Timestamp] = None,
    context_label: str = "active spill / Sentinel-1 footprint",
) -> AISResult:
    """
    Generate realistic simulated AIS vessels positioned around the active spill
    coordinates / Sentinel-1 footprint and within the default +-6-hour window.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ref_ts = parse_utc_timestamp(reference_time)
    if pd.isna(ref_ts):
        ref_ts = pd.Timestamp("2026-12-08T12:00:00Z")

    if not anchors:
        anchors = [(19.6910, -92.0800)]

    # Deterministic vessel templates spanning close (<2 km) to medium (17 km) distances
    # and well inside +-6 hours around ref_ts.
    templates = [
        ("311000421", "MT Gulf Horizon", 0.9, 35.0, -0.25, 8.4, 128.0, "Oil Tanker", "Houston"),
        ("249812004", "MV Oceanic Trader", 2.4, 145.0, -0.80, 11.2, 185.0, "Cargo", "Veracruz"),
        ("538007192", "MT Coral Carrier", 4.6, 260.0, 1.45, 6.8, 242.0, "Chemical Tanker", "Coatzacoalcos"),
        ("636019885", "MV Meridian Star", 7.8, 315.0, -2.30, 10.5, 310.0, "Bulk Carrier", "Tampico"),
        ("352980114", "OSV Offshore Pioneer", 11.4, 80.0, 3.40, 5.2, 74.0, "Supply Vessel", "Offshore Platform"),
        ("477319002", "MT Pacific Voyager", 14.9, 205.0, -4.15, 13.1, 196.0, "Crude Tanker", "Port Arthur"),
        ("256410990", "MV Harbor Sentinel", 17.6, 115.0, 4.90, 7.6, 112.0, "Tanker", "Progreso"),
        ("371845220", "SV Marine Survey", 3.3, 10.0, -1.10, 9.1, 15.0, "Research/Survey", "Coastal Survey"),
    ]

    rows = []
    for idx, (mmsi, name, dist_km, bearing_deg, delta_hrs, sog, cog, ship_type, dest) in enumerate(templates):
        anchor_lat, anchor_lon = anchors[idx % len(anchors)]
        bearing_rad = math.radians(bearing_deg)
        d_lat = (dist_km * math.cos(bearing_rad)) / 111.32
        cos_lat = max(abs(math.cos(math.radians(anchor_lat))), 0.15)
        d_lon = (dist_km * math.sin(bearing_rad)) / (111.32 * cos_lat)

        v_lat = max(-89.9, min(89.9, anchor_lat + d_lat))
        v_lon = ((anchor_lon + d_lon + 180.0) % 360.0) - 180.0
        v_ts = (ref_ts + pd.Timedelta(hours=delta_hrs)).strftime("%Y-%m-%dT%H:%M:%SZ")

        rows.append(
            {
                "MMSI": mmsi,
                "Vessel_Name": name,
                "Latitude": round(v_lat, 6),
                "Longitude": round(v_lon, 6),
                "Timestamp": v_ts,
                "Speed_knots": sog,
                "Course_degrees": cog,
                "Ship_Type": ship_type,
                "Destination": dest,
                "Data_Source": "Sample Data (Simulated)",
                "Is_Live": False,
            }
        )

    df = pd.DataFrame(rows)
    center_lat, center_lon = anchors[0]
    return AISResult(
        df=df,
        status="Sample Data (Simulated)",
        is_live=False,
        source_name="Simulated AIS Generator",
        retrieved_at=now_iso,
        attribution=(
            f"Simulated demonstration AIS vessels anchored to {context_label} "
            f"({center_lat:.4f}, {center_lon:.4f})."
        ),
        message=(
            f"Generated {len(df)} simulated vessel records near "
            f"({center_lat:.4f}, {center_lon:.4f}) within ±6h of {ref_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}."
        ),
    )


def load_sample_ais(
    spills_df: Optional[pd.DataFrame] = None,
    spill_geojson: Optional[dict] = None,
    satellite_scenes: Optional[List[Dict]] = None,
    reference_time: Optional[str] = None,
) -> AISResult:
    """
    Load simulated sample AIS aligned with active spill coordinates / footprints.
    Uses data/ais/sample_ais.csv when it already covers the active anchor & time
    window; otherwise dynamically generates realistic simulated vessels centered
    on the active spill polygons / Sentinel-1 footprint within ±6 hours.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    anchors, ref_ts, context_label = _extract_anchors_from_context(
        spills_df=spills_df,
        spill_geojson=spill_geojson,
        satellite_scenes=satellite_scenes,
        reference_time=reference_time,
    )

    if AIS_SAMPLE_FILE.exists():
        try:
            df = pd.read_csv(AIS_SAMPLE_FILE)
            df = _standardize_ais_columns(df)
            if not df.empty:
                # Check if at least one vessel in sample_ais.csv is within 20 km and +-6h of active anchor
                a_lat, a_lon = anchors[0]
                has_spatial_match = any(
                    haversine(a_lat, a_lon, float(r["Latitude"]), float(r["Longitude"])) <= 20.0
                    for _, r in df.iterrows()
                )
                parsed_ts = df["Timestamp"].apply(parse_utc_timestamp)
                has_time_match = any(
                    pd.notna(ts) and abs((ts - ref_ts).total_seconds()) / 3600.0 <= 6.0
                    for ts in parsed_ts
                )
                if has_spatial_match and has_time_match:
                    df["Timestamp"] = parsed_ts.apply(
                        lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ") if pd.notna(t) else ref_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
                    )
                    df["Data_Source"] = "Simulated Sample (sample_ais.csv)"
                    df["Is_Live"] = False
                    return AISResult(
                        df=df,
                        status="Sample Data (Simulated)",
                        is_live=False,
                        source_name="data/ais/sample_ais.csv",
                        retrieved_at=now_iso,
                        attribution="Local demonstration dataset (simulated vessel records).",
                        message=f"Loaded {len(df)} simulated vessel records.",
                    )
        except Exception:
            pass

    return generate_simulated_ais(
        anchors=anchors,
        reference_time=ref_ts,
        context_label=context_label,
    )


def parse_uploaded_ais_csv(file_bytes: bytes, filename: str) -> AISResult:
    """Parse a user-uploaded historical or real AIS CSV file."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
        df = _standardize_ais_columns(raw_df)
        if df.empty or "Latitude" not in df.columns or "Longitude" not in df.columns:
            return AISResult(
                df=pd.DataFrame(),
                status="Data Unavailable",
                is_live=False,
                source_name=filename,
                retrieved_at=now_iso,
                message="Uploaded CSV must contain Latitude and Longitude columns.",
            )
        if "MMSI" not in df.columns:
            df["MMSI"] = [f"CSV_{i+1}" for i in range(len(df))]
        df["Data_Source"] = f"Uploaded CSV ({filename})"
        df["Is_Live"] = False
        return AISResult(
            df=df,
            status="Historical / Uploaded CSV",
            is_live=False,
            source_name=filename,
            retrieved_at=now_iso,
            attribution="User-supplied AIS dataset.",
            message=f"Loaded {len(df)} vessel records from {filename}.",
        )
    except Exception as exc:
        return AISResult(
            df=pd.DataFrame(),
            status="Data Unavailable",
            is_live=False,
            source_name=filename,
            retrieved_at=now_iso,
            message=f"Failed to parse {filename}: {exc}",
        )


def fetch_digitraffic_live_ais(
    bbox: Optional[List[float]] = None,
    max_vessels: int = 300,
    timeout: int = 20,
) -> AISResult:
    """
    Fetch genuine live AIS vessel positions from Digitraffic Marine (Finland).
    Free, open access, no API key required, CC BY 4.0 license.
    Coverage: Finnish territorial waters & Baltic Sea.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        loc_resp = requests.get(
            DIGITRAFFIC_LOCATIONS_URL,
            headers=DIGITRAFFIC_HEADERS,
            timeout=timeout,
        )
        loc_resp.raise_for_status()
        features = loc_resp.json().get("features", [])

        vessel_meta: Dict[int, Dict] = {}
        try:
            meta_resp = requests.get(
                DIGITRAFFIC_VESSELS_URL,
                headers=DIGITRAFFIC_HEADERS,
                timeout=timeout,
            )
            if meta_resp.ok:
                for entry in meta_resp.json():
                    mmsi = entry.get("mmsi")
                    if mmsi is not None:
                        vessel_meta[int(mmsi)] = entry
        except requests.RequestException:
            pass

        rows = []
        for feat in features:
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])

            if bbox and len(bbox) == 4:
                min_lon, min_lat, max_lon, max_lat = bbox
                if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                    continue

            props = feat.get("properties") or {}
            mmsi = props.get("mmsi") or feat.get("mmsi")
            meta = vessel_meta.get(int(mmsi), {}) if mmsi is not None else {}

            ext_ts = props.get("timestampExternal")
            ts_str = now_iso
            if ext_ts:
                try:
                    # Digitraffic timestampExternal is epoch milliseconds
                    ts_sec = float(ext_ts) / 1000.0
                    # Guard against invalid/future clock skew if needed, still report exact UTC conversion
                    ts_str = datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                except Exception:
                    ts_str = now_iso

            heading = props.get("heading")
            cog = props.get("cog")
            course = cog if cog is not None and cog <= 360 else (heading if heading is not None and heading <= 360 else 0.0)

            rows.append(
                {
                    "MMSI": str(mmsi),
                    "Vessel_Name": (meta.get("name") or f"MMSI {mmsi}").strip(),
                    "Latitude": round(lat, 6),
                    "Longitude": round(lon, 6),
                    "Timestamp": ts_str,
                    "Speed_knots": round(float(props.get("sog") or 0.0), 2),
                    "Course_degrees": round(float(course), 1),
                    "Ship_Type": meta.get("shipType", "Unknown"),
                    "Destination": (meta.get("destination") or "").strip() or "N/A",
                    "Data_Source": "Digitraffic Marine (Live)",
                    "Is_Live": True,
                }
            )

        df = pd.DataFrame(rows)
        if not df.empty and len(df) > max_vessels:
            df = df.head(max_vessels).copy()

        return AISResult(
            df=df,
            status="Connected (Live - Digitraffic)",
            is_live=True,
            source_name="Digitraffic Marine (meri.digitraffic.fi)",
            retrieved_at=now_iso,
            attribution="Data source: Fintraffic / Digitraffic Marine (CC BY 4.0) — Baltic Sea region.",
            message=f"Verified live AIS feed: {len(df)} vessels returned"
            + (" (filtered to AOI)." if bbox else "."),
        )
    except requests.RequestException as exc:
        return AISResult(
            df=pd.DataFrame(),
            status="Disconnected",
            is_live=False,
            source_name="Digitraffic Marine",
            retrieved_at=now_iso,
            message=f"Could not connect to Digitraffic live AIS: {exc}",
        )


def fetch_barentswatch_live_ais(
    bbox: Optional[List[float]] = None,
    max_vessels: int = 300,
    timeout: int = 20,
) -> AISResult:
    """
    Fetch open live AIS from Norwegian Coastal Administration (BarentsWatch)
    when free client credentials are configured.
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    client_id = get_secret("BARENTSWATCH_CLIENT_ID")
    client_secret = get_secret("BARENTSWATCH_CLIENT_SECRET")

    if not client_id or not client_secret:
        return AISResult(
            df=pd.DataFrame(),
            status="Data Unavailable",
            is_live=False,
            source_name="BarentsWatch (Norway)",
            retrieved_at=now_iso,
            message=(
                "BarentsWatch credentials (BARENTSWATCH_CLIENT_ID / BARENTSWATCH_CLIENT_SECRET) "
                "are not configured. Use Digitraffic Marine (no key required) or upload an AIS CSV."
            ),
        )

    try:
        tok_resp = requests.post(
            BARENTSWATCH_TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "scope": "ais",
                "grant_type": "client_credentials",
            },
            timeout=timeout,
        )
        tok_resp.raise_for_status()
        token = tok_resp.json().get("access_token")
        if not token:
            raise RuntimeError("No access_token returned.")

        ais_resp = requests.get(
            BARENTSWATCH_AIS_URL,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )
        ais_resp.raise_for_status()
        records = ais_resp.json()

        rows = []
        for rec in records:
            lat = rec.get("latitude")
            lon = rec.get("longitude")
            if lat is None or lon is None:
                continue
            lat, lon = float(lat), float(lon)
            if bbox and len(bbox) == 4:
                min_lon, min_lat, max_lon, max_lat = bbox
                if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                    continue
            ts_raw = rec.get("msgtime") or now_iso
            ts_parsed = parse_utc_timestamp(ts_raw)
            ts_norm = ts_parsed.strftime("%Y-%m-%dT%H:%M:%SZ") if pd.notna(ts_parsed) else now_iso
            rows.append(
                {
                    "MMSI": str(rec.get("mmsi", "")),
                    "Vessel_Name": (rec.get("name") or f"MMSI {rec.get('mmsi')}").strip(),
                    "Latitude": round(lat, 6),
                    "Longitude": round(lon, 6),
                    "Timestamp": ts_norm,
                    "Speed_knots": round(float(rec.get("speedOverGround") or 0.0), 2),
                    "Course_degrees": round(float(rec.get("courseOverGround") or 0.0), 1),
                    "Ship_Type": rec.get("shipType", "Unknown"),
                    "Destination": rec.get("destination") or "N/A",
                    "Data_Source": "BarentsWatch / Kystverket (Live)",
                    "Is_Live": True,
                }
            )
            if len(rows) >= max_vessels:
                break

        df = pd.DataFrame(rows)
        return AISResult(
            df=df,
            status="Connected (Live - BarentsWatch)",
            is_live=True,
            source_name="BarentsWatch / Kystverket (Norway)",
            retrieved_at=now_iso,
            attribution="Data source: Norwegian Coastal Administration / BarentsWatch Open AIS.",
            message=f"Verified live AIS feed: {len(df)} vessels returned.",
        )
    except Exception as exc:
        return AISResult(
            df=pd.DataFrame(),
            status="Disconnected",
            is_live=False,
            source_name="BarentsWatch (Norway)",
            retrieved_at=now_iso,
            message=f"BarentsWatch live AIS failed: {exc}",
        )
