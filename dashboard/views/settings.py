"""Settings View — API Configuration, Map Defaults & Zero-Cost Compliance."""

import streamlit as st

from services.sentinel_service import has_cdse_credentials
from utils.config import DEFAULT_THRESHOLD, get_secret
from utils.map_utils import BASEMAP_CONFIGS, resolve_basemap_name
from utils.session_sync import sync_basemap_from, sync_threshold_from


def render_settings() -> None:
    """Render system preferences and secure credential setup documentation."""
    st.markdown("### Application Preferences")

    c1, c2 = st.columns(2)
    with c1:
        current_basemap = resolve_basemap_name(st.session_state.get("basemap"))
        st.session_state["settings_basemap_select"] = current_basemap
        st.selectbox(
            "Default Satellite / Map Basemap",
            list(BASEMAP_CONFIGS.keys()),
            key="settings_basemap_select",
            on_change=sync_basemap_from,
            args=("settings_basemap_select",),
        )

    with c2:
        st.session_state["settings_threshold_slider"] = float(st.session_state.get("unet_threshold", DEFAULT_THRESHOLD))
        st.slider(
            "Default U-Net Probability Threshold",
            min_value=0.30,
            max_value=0.95,
            step=0.05,
            key="settings_threshold_slider",
            on_change=sync_threshold_from,
            args=("settings_threshold_slider",),
        )

    st.divider()
    st.markdown("### Free External Data Services & Credential Status")
    st.info("TerraWatch AI uses strictly zero-cost services. No paid API keys or billing accounts are required.")

    cdse_ok = has_cdse_credentials()
    bw_ok = bool(get_secret("BARENTSWATCH_CLIENT_ID") and get_secret("BARENTSWATCH_CLIENT_SECRET"))

    status_rows = [
        {
            "Service": "Copernicus Data Space Ecosystem (CDSE) STAC Search",
            "Cost": "100% Free",
            "Registration": "Not required for metadata search & thumbnails",
            "Configured": "Active (No key needed)",
        },
        {
            "Service": "CDSE Full Sentinel-1 SAFE Product Download",
            "Cost": "100% Free",
            "Registration": "Free CDSE account (no credit card)",
            "Configured": "Configured" if cdse_ok else "Not configured (optional)",
        },
        {
            "Service": "Digitraffic Marine AIS (Finland / Baltic Sea)",
            "Cost": "100% Free (CC BY 4.0)",
            "Registration": "Not required",
            "Configured": "Active (No key needed)",
        },
        {
            "Service": "BarentsWatch / Kystverket AIS (Norway)",
            "Cost": "100% Free",
            "Registration": "Free developer account",
            "Configured": "Configured" if bw_ok else "Not configured (optional)",
        },
        {
            "Service": "EOX Sentinel-2 Cloudless / NASA GIBS / Esri Dark Gray / OSM",
            "Cost": "100% Free",
            "Registration": "Not required (open attribution)",
            "Configured": "Active",
        },
    ]
    st.table(status_rows)

    st.markdown("### How to Configure Optional Credentials Securely")
    st.markdown(
        """
        Never commit passwords or tokens to GitHub. Configure optional free credentials using **one** of these methods:

        1. **Local `.streamlit/secrets.toml`** (excluded by `.gitignore`):
        ```toml
        CDSE_USERNAME = "your-free-copernicus-email"
        CDSE_PASSWORD = "your-free-copernicus-password"
        BARENTSWATCH_CLIENT_ID = "optional-client-id"
        BARENTSWATCH_CLIENT_SECRET = "optional-client-secret"
        ```
        2. **Environment variables**: set `CDSE_USERNAME` and `CDSE_PASSWORD` in your terminal before running `streamlit run dashboard/app.py`.
        3. **Streamlit Community Cloud**: paste the TOML block above under **App Settings → Secrets**.
        """
    )
