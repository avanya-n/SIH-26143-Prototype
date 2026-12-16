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
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import io
import pandas as pd
import requests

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


def load_sample_ais() -> AISResult:
    """Load the repository's simulated sample AIS CSV cleanly."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not AIS_SAMPLE_FILE.exists():
        return AISResult(
            df=pd.DataFrame(),
            status="Data Unavailable",
            is_live=False,
            source_name="Sample AIS CSV",
            retrieved_at=now_iso,
            message=f"Sample AIS file not found at {AIS_SAMPLE_FILE}",
        )

    try:
        df = pd.read_csv(AIS_SAMPLE_FILE)
        df = _standardize_ais_columns(df)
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
    except Exception as exc:
        return AISResult(
            df=pd.DataFrame(),
            status="Data Unavailable",
            is_live=False,
            source_name="Sample AIS CSV",
            retrieved_at=now_iso,
            message=f"Could not read sample_ais.csv: {exc}",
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
            rows.append(
                {
                    "MMSI": str(rec.get("mmsi", "")),
                    "Vessel_Name": (rec.get("name") or f"MMSI {rec.get('mmsi')}").strip(),
                    "Latitude": round(lat, 6),
                    "Longitude": round(lon, 6),
                    "Timestamp": rec.get("msgtime") or now_iso,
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
