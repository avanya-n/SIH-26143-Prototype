"""
Plotly chart builders for TerraWatch AI.

All charts render strictly from real available data (spills, AIS vessels,
correlations, or STAC acquisitions) and never invent synthetic statistics.
"""

from typing import Dict, List
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.styles.theme import PALETTE, render_empty_state, style_plotly_figure


def render_spill_trends_chart(spills_df: pd.DataFrame) -> None:
    """Plot oil spill detection counts or area by region/date."""
    if spills_df.empty:
        render_empty_state(
            "Oil Spill Detection Trends Unavailable",
            "Run U-Net inference or load spill coordinate results to visualize detection trends.",
        )
        return

    df = spills_df.copy()
    if "Detection_Time" in df.columns and df["Detection_Time"].notna().any():
        df["Date"] = pd.to_datetime(df["Detection_Time"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
        grouped = df.groupby("Date", dropna=True).agg(
            Spill_Count=("Region", "count"),
            Total_Pixels=("Area_pixels", "sum") if "Area_pixels" in df.columns else ("Region", "count"),
        ).reset_index()
        fig = px.bar(
            grouped,
            x="Date",
            y="Spill_Count",
            hover_data=["Total_Pixels"],
            title="Detected Spill Events by Timestamp",
            color_discrete_sequence=[PALETTE["teal"]],
        )
    else:
        y_col = "Area_km2" if "Area_km2" in df.columns and df["Area_km2"].notna().any() else "Area_pixels"
        fig = px.bar(
            df,
            x="Region",
            y=y_col if y_col in df.columns else "Region",
            title="Detected Spill Regions by Area",
            color_discrete_sequence=[PALETTE["teal"]],
        )
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Oil spill detection events by timestamp or region")


def render_vessel_activity_chart(vessels_df: pd.DataFrame) -> None:
    """Plot speed distribution or vessel activity from actual AIS records."""
    if vessels_df.empty or "Speed_knots" not in vessels_df.columns:
        render_empty_state(
            "Vessel Activity Chart Unavailable",
            "Connect to a live AIS feed or load an AIS CSV dataset to inspect vessel speeds.",
        )
        return

    df = vessels_df.dropna(subset=["Speed_knots"]).copy()
    if df.empty:
        render_empty_state("No Speed Telemetry", "AIS records do not include valid speed values.")
        return

    fig = px.histogram(
        df,
        x="Speed_knots",
        nbins=15,
        title=f"AIS Vessel Speed Distribution ({len(df)} vessels)",
        labels={"Speed_knots": "Speed Over Ground (knots)"},
        color_discrete_sequence=[PALETTE["cyan"]],
    )
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Histogram of AIS vessel speeds over ground")


def render_severity_distribution_chart(spills_df: pd.DataFrame) -> None:
    """Plot spill severity distribution only when Severity data exists."""
    if spills_df.empty or "Severity" not in spills_df.columns:
        render_empty_state(
            "Spill Severity Distribution Unavailable",
            "Severity classification is populated when spill area and confidence are extracted.",
        )
        return

    counts = spills_df["Severity"].value_counts().reset_index()
    counts.columns = ["Severity", "Count"]
    color_map = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#00D6C9"}
    fig = px.pie(
        counts,
        names="Severity",
        values="Count",
        hole=0.52,
        title="Spill Severity Classification",
        color="Severity",
        color_discrete_map=color_map,
    )
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Oil spill severity classification breakdown")


def render_confidence_distribution_chart(spills_df: pd.DataFrame) -> None:
    """Plot actual U-Net confidence distribution when Confidence column exists."""
    if spills_df.empty or "Confidence" not in spills_df.columns:
        render_empty_state(
            "Detection Confidence Distribution Unavailable",
            "Confidence scores are recorded when U-Net sigmoid probability maps are generated.",
        )
        return

    df = spills_df.dropna(subset=["Confidence"]).copy()
    if df.empty:
        render_empty_state("No Confidence Scores", "No valid confidence values present.")
        return

    fig = px.bar(
        df,
        x=df["Region"].astype(str).apply(lambda r: f"Region {r}"),
        y=df["Confidence"] * 100.0,
        title="U-Net Mean Confidence per Detected Region (%)",
        labels={"x": "Spill Region", "y": "Mean Sigmoid Confidence (%)"},
        color=df["Confidence"] * 100.0,
        color_continuous_scale="Teal",
    )
    fig.update_layout(yaxis_range=[0, 105])
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Mean U-Net confidence score per detected spill region")


def render_ais_correlation_chart(correlations_df: pd.DataFrame) -> None:
    """Plot spatial-temporal AIS vessel correlation candidates."""
    if correlations_df.empty:
        render_empty_state(
            "AIS Correlation Chart Unavailable",
            "Run spill-vessel correlation after loading both spill coordinates and AIS vessels.",
        )
        return

    top = correlations_df.sort_values("Correlation_Score", ascending=False).head(15)
    fig = px.bar(
        top,
        x="Vessel_Name",
        y="Correlation_Score",
        color="Distance_km",
        hover_data=["Spill_Region", "Vessel_MMSI", "Time_Difference_hours", "Candidate_Rank"],
        title="AIS Candidate Proximity & Temporal Correlation",
        color_continuous_scale="Tealgrn",
    )
    fig.update_layout(yaxis_range=[0, 105])
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Top AIS vessel candidates ranked by spatial-temporal correlation score")


def render_satellite_history_chart(scenes: List[Dict]) -> None:
    """Plot retrieved Sentinel-1 acquisitions over time."""
    if not scenes:
        render_empty_state(
            "Satellite Acquisition History Unavailable",
            "Query Copernicus Data Space Ecosystem (CDSE) STAC to load Sentinel-1 pass history.",
        )
        return

    df = pd.DataFrame(scenes)
    df["Date"] = pd.to_datetime(df["acquisition_time"], errors="coerce").dt.strftime("%Y-%m-%d")
    grouped = df.groupby(["Date", "platform"], dropna=True).size().reset_index(name="Acquisitions")
    fig = px.bar(
        grouped,
        x="Date",
        y="Acquisitions",
        color="platform",
        title="Retrieved Sentinel-1 Acquisition History",
        color_discrete_sequence=[PALETTE["teal"], PALETTE["cyan"], "#60A5FA"],
    )
    st.plotly_chart(style_plotly_figure(fig), width="stretch", alt="Sentinel-1 satellite acquisitions over time")
