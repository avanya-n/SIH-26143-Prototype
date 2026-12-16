"""
Centralized configuration, paths, and secret lookup for TerraWatch AI.

Reads optional API credentials safely from Streamlit secrets or environment
variables without ever hardcoding credentials in source files.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
AIS_SAMPLE_FILE = DATA_DIR / "ais" / "sample_ais.csv"

CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
DEFAULT_MODEL_PATH = CHECKPOINTS_DIR / "best_unet_old.pth"
ALT_MODEL_PATH = CHECKPOINTS_DIR / "best_unet.pth"
DEFAULT_THRESHOLD = 0.75

RESULTS_DIR = BASE_DIR / "results"
GEO_DIR = RESULTS_DIR / "geospatial"
SATELLITE_DIR = RESULTS_DIR / "satellite"
UPLOADS_DIR = RESULTS_DIR / "uploads"

DEFAULT_SPILL_FILE = GEO_DIR / "IMG_07_TILE_001_spill_coordinates.csv"
DEFAULT_CORRELATION_FILE = GEO_DIR / "ais_correlation_results.csv"

OVERLAY_IMAGE_PATH = GEO_DIR / "IMG_07_TILE_001_overlay.png"
COMPARISON_IMAGE_PATH = GEO_DIR / "IMG_07_TILE_001_comparison.png"
RGB_TIFF_COMPARISON_PATH = GEO_DIR / "IMG_07_TILE_001_rgb_tiff_comparison.png"

# Predefined maritime Areas of Interest (AOI) as [min_lon, min_lat, max_lon, max_lat]
PRESET_AOIS = {
    "Gulf of Mexico (Project Test Region)": [-92.1512, 19.6374, -92.0073, 19.7453],
    "Baltic Sea / Gulf of Finland (Live Digitraffic AIS)": [19.0, 58.5, 28.5, 61.5],
    "North Sea (High Maritime Traffic)": [1.0, 51.0, 6.5, 56.0],
    "Arabian Sea / Mumbai Offshore": [70.5, 17.5, 73.2, 20.5],
    "Bay of Bengal / Chennai Coast": [79.8, 12.2, 82.0, 14.0],
    "English Channel": [-4.5, 49.0, 2.0, 51.2],
}

# Verified evaluation results from training/evaluate.py & README.md (held-out 22-image test split)
REPORTED_MODEL_BENCHMARK = {
    "source": "README.md (held-out test split, 22 images, best_unet_old.pth @ threshold 0.75)",
    "test_images": 22,
    "threshold": 0.75,
    "model_file": "best_unet_old.pth",
    "dice": 0.7858,
    "iou": 0.6472,
    "precision": 0.8366,
    "recall": 0.7408,
}


def get_secret(key: str, default: str = "") -> str:
    """Safely look up an optional secret from environment variables or st.secrets."""
    env_val = os.environ.get(key)
    if env_val:
        return env_val.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else default
    except Exception:
        pass

    return default
