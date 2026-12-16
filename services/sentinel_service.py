"""
Sentinel-1 Satellite Discovery & Access Service for TerraWatch AI.

Uses the official Copernicus Data Space Ecosystem (CDSE) STAC API
(free, unauthenticated metadata search) and optional Element84 Earth Search
STAC fallback. Full product downloads from CDSE require a free Copernicus
Data Space account (OAuth2 token, no credit card required).
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import zipfile
import requests

from utils.config import SATELLITE_DIR, get_secret

CDSE_STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
CDSE_STAC_ROOT_URL = "https://stac.dataspace.copernicus.eu/v1"
CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
ELEMENT84_STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"

REQUEST_HEADERS = {"User-Agent": "TerraWatch-AI/2.0 (Environmental Monitoring)"}


def check_cdse_connection(timeout: int = 8) -> Tuple[str, str]:
    """
    Actively probe the CDSE STAC endpoint so the UI never displays a false
    'Connected' badge. Returns (status_label, detail_message).
    """
    try:
        resp = requests.get(CDSE_STAC_ROOT_URL, headers=REQUEST_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            return "Connected (CDSE STAC)", "Copernicus Data Space STAC API reachable"
        return "Disconnected", f"CDSE STAC returned HTTP {resp.status_code}"
    except requests.RequestException as exc:
        return "Disconnected", f"CDSE STAC unreachable: {exc}"


def search_sentinel1_acquisitions(
    bbox: List[float],
    start_date: str,
    end_date: str,
    polarization_filter: Optional[str] = None,
    limit: int = 15,
    provider: str = "CDSE",
) -> Tuple[List[Dict], Optional[str], str]:
    """
    Search for Sentinel-1 GRD acquisitions over a geographic bounding box.

    Args:
        bbox: [min_lon, min_lat, max_lon, max_lat] in WGS84.
        start_date: ISO date string (YYYY-MM-DD) or full ISO timestamp.
        end_date: ISO date string (YYYY-MM-DD) or full ISO timestamp.
        polarization_filter: Optional 'VV', 'VH', or 'VV+VH'.
        limit: Max STAC items to request.
        provider: 'CDSE' (official Copernicus) or 'Element84' (AWS Earth Search).

    Returns:
        (scenes_list, error_message_or_none, retrieval_timestamp_iso)
    """
    retrieval_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    start_iso = start_date if "T" in start_date else f"{start_date}T00:00:00Z"
    end_iso = end_date if "T" in end_date else f"{end_date}T23:59:59Z"

    api_url = CDSE_STAC_SEARCH_URL if provider == "CDSE" else ELEMENT84_STAC_SEARCH_URL
    payload = {
        "collections": ["sentinel-1-grd"],
        "bbox": [float(x) for x in bbox],
        "datetime": f"{start_iso}/{end_iso}",
        "limit": min(int(limit), 50),
    }

    try:
        response = requests.post(
            api_url,
            json=payload,
            headers=REQUEST_HEADERS,
            timeout=25,
        )
        response.raise_for_status()
        features = response.json().get("features", [])
    except requests.RequestException as exc:
        return [], f"{provider} STAC search failed: {exc}", retrieval_time

    scenes: List[Dict] = []
    for item in features:
        props = item.get("properties", {})
        assets = item.get("assets", {})
        pols = props.get("sar:polarizations") or []
        pol_str = ", ".join(pols) if isinstance(pols, list) else str(pols)

        if polarization_filter and polarization_filter != "All":
            if polarization_filter == "VV+VH":
                if not ("VV" in pols and "VH" in pols):
                    continue
            elif polarization_filter not in pols:
                continue

        thumb_asset = assets.get("thumbnail") or assets.get("rendered_preview") or {}
        product_asset = assets.get("Product") or {}
        vv_asset = assets.get("vv") or {}
        vh_asset = assets.get("vh") or {}

        scenes.append(
            {
                "id": item.get("id", "unknown"),
                "platform": (props.get("platform") or "sentinel-1").upper(),
                "acquisition_time": props.get("datetime", "Unavailable"),
                "retrieval_time": retrieval_time,
                "polarizations": pol_str or "Unknown",
                "polarization_list": pols,
                "instrument_mode": props.get("sar:instrument_mode", "IW"),
                "product_type": props.get("product:type") or props.get("sar:product_type") or "GRD",
                "orbit_state": props.get("sat:orbit_state", "Unknown"),
                "bbox": item.get("bbox"),
                "geometry": item.get("geometry"),
                "thumbnail_url": thumb_asset.get("href"),
                "product_download_url": product_asset.get("href"),
                "vv_href": vv_asset.get("href"),
                "vh_href": vh_asset.get("href"),
                "data_availability": (
                    "Metadata + Public Quicklook (Full product requires free CDSE account)"
                    if product_asset.get("href")
                    else "Metadata Only"
                ),
                "provider": provider,
                "raw_assets": list(assets.keys()),
            }
        )

    scenes.sort(key=lambda s: s.get("acquisition_time", ""), reverse=True)
    return scenes, None, retrieval_time


def get_fallback_sentinel_scenes(
    bbox: Optional[List[float]] = None,
    reference_time: str = "2026-12-08T12:00:00Z",
) -> List[Dict]:
    """
    Build a clearly labeled sample Sentinel-1 IW GRD footprint when live CDSE
    or Element84 STAC endpoints are unreachable or return zero scenes.
    """
    if bbox and len(bbox) == 4:
        min_lon, min_lat, max_lon, max_lat = [float(x) for x in bbox]
    else:
        # Matches Gulf of Mexico (Project Test Region) in utils/config.py
        min_lon, min_lat, max_lon, max_lat = -92.1512, 19.6374, -92.0073, 19.7453

    retrieval_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    polygon_coords = [[
        [min_lon, min_lat],
        [max_lon, min_lat],
        [max_lon, max_lat],
        [min_lon, max_lat],
        [min_lon, min_lat],
    ]]
    return [
        {
            "id": "S1A_IW_GRDH_1SDV_20261208T120000_SAMPLE_FALLBACK",
            "platform": "SENTINEL-1A (Sample Fallback)",
            "acquisition_time": reference_time,
            "retrieval_time": retrieval_time,
            "polarizations": "VV, VH",
            "polarization_list": ["VV", "VH"],
            "instrument_mode": "IW",
            "product_type": "GRD",
            "orbit_state": "DESCENDING",
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "geometry": {"type": "Polygon", "coordinates": polygon_coords},
            "thumbnail_url": None,
            "product_download_url": None,
            "vv_href": None,
            "vh_href": None,
            "data_availability": "Sample Fallback Footprint (CDSE STAC unavailable or empty)",
            "provider": "Sample Fallback",
            "raw_assets": [],
            "is_fallback": True,
        }
    ]


def fetch_scene_thumbnail(thumbnail_url: str, timeout: int = 20) -> Tuple[Optional[bytes], Optional[str]]:
    """Fetch a public quicklook thumbnail image (PNG/JPEG) without credentials."""
    if not thumbnail_url:
        return None, "No thumbnail URL is attached to this STAC item."
    try:
        resp = requests.get(thumbnail_url, headers=REQUEST_HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.content, None
    except requests.RequestException as exc:
        return None, f"Could not fetch quicklook thumbnail: {exc}"


def has_cdse_credentials() -> bool:
    """Check whether free CDSE credentials are configured in secrets or env."""
    return bool(get_secret("CDSE_USERNAME") and get_secret("CDSE_PASSWORD"))


def get_cdse_access_token() -> Tuple[Optional[str], Optional[str]]:
    """Obtain an OAuth2 access token using free CDSE account credentials."""
    username = get_secret("CDSE_USERNAME")
    password = get_secret("CDSE_PASSWORD")
    if not username or not password:
        return None, (
            "CDSE credentials (CDSE_USERNAME / CDSE_PASSWORD) are not configured. "
            "Metadata search and quicklook previews still work without credentials."
        )

    try:
        resp = requests.post(
            CDSE_TOKEN_URL,
            data={
                "client_id": "cdse-public",
                "username": username,
                "password": password,
                "grant_type": "password",
            },
            timeout=25,
        )
        resp.raise_for_status()
        token = resp.json().get("access_token")
        if not token:
            return None, "CDSE token endpoint did not return an access_token."
        return token, None
    except requests.RequestException as exc:
        return None, f"CDSE authentication failed: {exc}"


def download_cdse_product(
    product_url: str,
    scene_id: str,
    max_mb: int = 1500,
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Download an official Sentinel-1 product ZIP from CDSE using a free OAuth2
    token. Streams safely to disk with a size guard to protect laptop memory.
    """
    if not product_url:
        return None, "No CDSE Product download URL available for this scene."

    token, err = get_cdse_access_token()
    if err or not token:
        return None, err

    SATELLITE_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in scene_id)
    out_zip = SATELLITE_DIR / f"{safe_id}.zip"
    part_file = SATELLITE_DIR / f"{safe_id}.zip.part"

    headers = {**REQUEST_HEADERS, "Authorization": f"Bearer {token}"}
    try:
        with requests.get(product_url, headers=headers, stream=True, timeout=(30, 300)) as resp:
            resp.raise_for_status()
            content_len = int(resp.headers.get("Content-Length", 0))
            if content_len and content_len > max_mb * 1024 * 1024:
                return None, (
                    f"Product size ({content_len / (1024*1024):.0f} MB) exceeds the safety limit "
                    f"({max_mb} MB)."
                )
            downloaded = 0
            with open(part_file, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded > max_mb * 1024 * 1024:
                            raise RuntimeError(f"Download exceeded {max_mb} MB safety limit.")
        part_file.replace(out_zip)
        return out_zip, None
    except Exception as exc:
        if part_file.exists():
            part_file.unlink(missing_ok=True)
        return None, f"Sentinel-1 product download failed: {exc}"


def extract_vv_vh_from_safe_zip(zip_path: Path) -> Tuple[Optional[Path], Optional[Path], Optional[str]]:
    """Extract VV and VH measurement TIFFs from a downloaded Sentinel-1 SAFE zip."""
    if not zip_path.exists():
        return None, None, "SAFE archive not found."

    extract_dir = SATELLITE_DIR / zip_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    vv_path: Optional[Path] = None
    vh_path: Optional[Path] = None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                lower = member.lower()
                if "/measurement/" in lower and lower.endswith((".tiff", ".tif")):
                    if "-vv-" in lower or "iw-vv" in lower:
                        target = extract_dir / Path(member).name
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())
                        vv_path = target
                    elif "-vh-" in lower or "iw-vh" in lower:
                        target = extract_dir / Path(member).name
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())
                        vh_path = target
        if not vv_path and not vh_path:
            return None, None, "No VV or VH measurement TIFFs found inside the archive."
        return vv_path, vh_path, None
    except Exception as exc:
        return None, None, f"Failed to extract SAFE archive: {exc}"
