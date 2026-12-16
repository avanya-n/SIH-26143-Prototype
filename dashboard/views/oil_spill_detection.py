"""Oil Spill Detection View — U-Net Segmentation & Geospatial Extraction."""

from pathlib import Path
import tempfile
import streamlit as st

from dashboard.styles.theme import render_empty_state
from services.inference_service import (
    run_geospatial_inference,
    run_sentinel1_dualpol_inference,
)
from utils.config import DEFAULT_THRESHOLD, SATELLITE_DIR
from utils.data_loader import get_available_visual_outputs, get_checkpoint_inventory
from utils.session_sync import sync_threshold_from, update_active_spills


def render_oil_spill_detection() -> None:
    """Render the U-Net oil spill detection pipeline interface."""
    checkpoints = get_checkpoint_inventory()
    if not checkpoints:
        st.error(
            "No PyTorch U-Net checkpoints (*.pth) found in `checkpoints/`. "
            "Model inference cannot be performed until trained weights are available."
        )
        return

    with st.expander("Model & Threshold Configuration", expanded=True):
        c1, c2 = st.columns(2)
        ckpt_names = [c["name"] for c in checkpoints]
        default_idx = ckpt_names.index("best_unet_old.pth") if "best_unet_old.pth" in ckpt_names else 0
        selected_ckpt = c1.selectbox("U-Net Checkpoint", ckpt_names, index=default_idx)
        model_path = Path(next(c["path"] for c in checkpoints if c["name"] == selected_ckpt))
        st.session_state["detection_threshold_slider"] = float(st.session_state.get("unet_threshold", DEFAULT_THRESHOLD))
        threshold = c2.slider(
            "Segmentation Probability Threshold",
            min_value=0.30,
            max_value=0.95,
            step=0.05,
            key="detection_threshold_slider",
            on_change=sync_threshold_from,
            args=("detection_threshold_slider",),
        )
        st.caption(
            "Preserves `models/unet.py` (3-channel RGB -> 256x256 -> binary mask). "
            "Default project operating point is `best_unet_old.pth` at threshold `0.75`."
        )

    tab_upload, tab_s1, tab_saved = st.tabs(
        [
            "📤 Upload Imagery & Run U-Net",
            "🛰️ Sentinel-1 VV/VH Dual-Pol Inference",
            "🖼️ Saved Pipeline Visuals",
        ]
    )

    with tab_upload:
        st.markdown("Upload a satellite RGB image (`PNG`/`JPG`) and optionally its matching georeferenced `GeoTIFF` (`.tif`/`.tiff`) to extract real geographic spill coordinates and polygons.")
        u1, u2 = st.columns(2)
        rgb_file = u1.file_uploader("Satellite RGB Image (Required)", type=["png", "jpg", "jpeg"], key="unet_rgb_up")
        tif_file = u2.file_uploader("Matching GeoTIFF for Georeferencing (Optional)", type=["tif", "tiff"], key="unet_tif_up")

        if rgb_file is not None and st.button("🧠 Run U-Net Oil Spill Detection", type="primary", key="run_unet_upload_btn"):
            try:
                with st.spinner("Running PyTorch U-Net inference and geospatial extraction..."):
                    result = run_geospatial_inference(
                        rgb_bytes=rgb_file.getvalue(),
                        geotiff_bytes=tif_file.getvalue() if tif_file else None,
                        image_name=rgb_file.name,
                        model_path=model_path,
                        threshold=threshold,
                        save_outputs=True,
                    )
                st.session_state["last_inference_result"] = result
                if result["georeferenced"] and not result["dataframe"].empty:
                    update_active_spills(
                        result["dataframe"],
                        result["geojson"],
                        source_label=f"U-Net Inference ({rgb_file.name})",
                    )
                st.success(
                    f"Inference completed at {result['processing_time']} | "
                    f"Detected {result['region_count']} region(s) ({result['spill_pixels']} spill pixels)."
                )
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

        res = st.session_state.get("last_inference_result")
        if res:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Regions", res["region_count"])
            m2.metric("Spill Pixels", res["spill_pixels"])
            m3.metric("Mean Confidence", f"{res['mean_confidence'] * 100:.1f}%")
            m4.metric("Georeferenced", "Yes (EPSG:4326)" if res["georeferenced"] else "Pixel-Space Only")

            v1, v2, v3 = st.columns(3)
            v1.image(res["image"], caption="Original Input Image", alt="Original uploaded satellite input image", width="stretch")
            v2.image((res["mask"] * 255).astype("uint8"), caption=f"U-Net Binary Mask (thr={res['threshold']})", alt="Binary oil spill segmentation mask", width="stretch")
            v3.image(res["overlay"], caption="Spill Boundary Overlay (Red)", alt="Predicted oil spill boundary overlay", width="stretch")

            if not res["dataframe"].empty:
                st.markdown("#### Extracted Spill Regions")
                st.dataframe(res["dataframe"], width="stretch", hide_index=True, alt="Extracted oil spill regions and coordinates")
                if res.get("csv_path"):
                    st.caption(f"Saved coordinate CSV: `{res['csv_path']}` | GeoJSON: `{res['geojson_path']}`")
            else:
                st.info("No spill regions exceeded the selected probability threshold.")

    with tab_s1:
        st.markdown(
            "Constructs a 3-channel composite (`Red = VV`, `Green = VH`, `Blue = VV/VH` ratio) "
            "matching `preprocessing/create_sentinel1_composite.py` and runs the U-Net pipeline."
        )
        local_tifs = sorted(SATELLITE_DIR.rglob("*.tif*")) if SATELLITE_DIR.exists() else []
        if local_tifs:
            st.caption(f"Found {len(local_tifs)} local GeoTIFF(s) in `results/satellite/`.")
        s1_vv = st.file_uploader("Upload Sentinel-1 VV GeoTIFF", type=["tif", "tiff"], key="s1_vv_up")
        s1_vh = st.file_uploader("Upload Sentinel-1 VH GeoTIFF", type=["tif", "tiff"], key="s1_vh_up")
        if s1_vv and s1_vh and st.button("🛰️ Process Dual-Pol Sentinel-1 & Run U-Net", type="primary", key="run_unet_s1_btn"):
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    vv_p = Path(tmpdir) / s1_vv.name
                    vh_p = Path(tmpdir) / s1_vh.name
                    vv_p.write_bytes(s1_vv.getvalue())
                    vh_p.write_bytes(s1_vh.getvalue())
                    with st.spinner("Creating dual-pol SAR composite and running U-Net..."):
                        res_s1 = run_sentinel1_dualpol_inference(
                            vv_path=vv_p,
                            vh_path=vh_p,
                            scene_name=vv_p.stem,
                            model_path=model_path,
                            threshold=threshold,
                        )
                st.session_state["last_inference_result"] = res_s1
                if not res_s1["dataframe"].empty:
                    update_active_spills(
                        res_s1["dataframe"],
                        res_s1["geojson"],
                        source_label=f"Sentinel-1 Dual-Pol ({vv_p.stem})",
                    )
                st.success(f"Sentinel-1 U-Net inference completed ({res_s1['region_count']} region(s)).")
            except Exception as exc:
                st.error(f"Sentinel-1 inference failed: {exc}")

    with tab_saved:
        visuals = get_available_visual_outputs()
        any_found = False
        for key, label in [
            ("overlay", "AI Detection Overlay"),
            ("comparison", "Ground Truth vs U-Net Prediction"),
            ("rgb_tiff_comparison", "RGB vs GeoTIFF Comparison"),
            ("sentinel1_preview", "Sentinel-1 Dual-Pol RGB Preview"),
            ("sentinel2_preview", "Sentinel-2 Clear Preview"),
        ]:
            path = visuals.get(key)
            if path and path.exists():
                any_found = True
                st.image(str(path), caption=f"{label} ({path.name})", alt=f"{label} visualization", width="stretch")
        if not any_found:
            render_empty_state(
                "No Saved Visual Outputs Available",
                "Run U-Net inference in the Upload tab or run the offline preprocessing scripts to generate visual comparison PNGs.",
            )
