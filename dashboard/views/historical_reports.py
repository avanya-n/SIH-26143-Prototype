"""Historical Reports View — Saved Detections, Artifacts & Downloadable Reports."""

import json
import pandas as pd
import streamlit as st

from dashboard.styles.theme import render_empty_state
from utils.data_loader import list_historical_artifacts


def render_historical_reports(spills_res, ais_res, corr_res, spill_geojson) -> None:
    """Render searchable archive of processed detections, vessel records, and artifacts."""
    st.markdown("### Processed Detection Archive")
    spills_df = spills_res.data
    if spills_df.empty:
        render_empty_state(
            "No Historical Spill Coordinates Saved",
            spills_res.message,
        )
    else:
        q = st.text_input("Search Detection Records", placeholder="Filter by scene, region, or severity...")
        view_df = spills_df
        if q.strip():
            mask = spills_df.astype(str).apply(lambda col: col.str.contains(q, case=False, na=False)).any(axis=1)
            view_df = spills_df[mask]
        st.dataframe(view_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Filtered Spill Report (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="terrawatch_historical_spills.csv",
            mime="text/csv",
        )

    st.divider()
    st.markdown("### Generated Files Inventory (`results/`)")
    artifacts = list_historical_artifacts()
    if not artifacts:
        render_empty_state(
            "No Generated Artifacts in results/",
            "Generated GeoTIFF masks, coordinate CSVs, GeoJSON polygons, and overlay PNGs will appear here once created.",
        )
    else:
        art_df = pd.DataFrame(artifacts)
        st.dataframe(art_df.drop(columns=["Path"]), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Exportable Project Datasets")
    c1, c2, c3 = st.columns(3)
    with c1:
        if not ais_res.df.empty:
            st.download_button(
                "⬇️ Export Current AIS Table (CSV)",
                data=ais_res.df.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_ais_records.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("No AIS records loaded.")
    with c2:
        if not corr_res.data.empty:
            st.download_button(
                "⬇️ Export AIS Correlations (CSV)",
                data=corr_res.data.to_csv(index=False).encode("utf-8"),
                file_name="terrawatch_ais_correlations.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.caption("No correlation records available.")
    with c3:
        if spill_geojson and spill_geojson.get("features"):
            st.download_button(
                "⬇️ Export Spill Polygons (GeoJSON)",
                data=json.dumps(spill_geojson, indent=2).encode("utf-8"),
                file_name="terrawatch_spill_polygons.geojson",
                mime="application/geo+json",
                use_container_width=True,
            )
        else:
            st.caption("No spill polygons saved.")
