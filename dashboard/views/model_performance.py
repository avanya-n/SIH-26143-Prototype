"""Model Performance View — Actual Checkpoints & Verified Evaluation Results."""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.styles.theme import render_empty_state, render_kpi_card, style_plotly_figure
from utils.config import BASE_DIR, REPORTED_MODEL_BENCHMARK
from utils.data_loader import get_checkpoint_inventory


def render_model_performance() -> None:
    """Display only genuine checkpoint metadata and actual evaluation results."""
    st.markdown("### Saved U-Net Checkpoints (`checkpoints/`)")
    checkpoints = get_checkpoint_inventory()
    if not checkpoints:
        render_empty_state("No Model Checkpoints Found", "No `.pth` weight files exist in `checkpoints/`.")
    else:
        st.dataframe(pd.DataFrame(checkpoints), width="stretch", hide_index=True, alt="Saved PyTorch U-Net checkpoint inventory")

    st.divider()
    st.markdown("### Documented Held-Out Test Set Evaluation")
    st.caption(
        f"Source: `{REPORTED_MODEL_BENCHMARK['source']}` — "
        "These figures come from the repository's documented evaluation on 22 held-out test images, "
        "not live inference scores on arbitrary scenes."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dice Score", f"{REPORTED_MODEL_BENCHMARK['dice'] * 100:.2f}%", "Test split (n=22)")
    with k2:
        render_kpi_card("IoU (Jaccard)", f"{REPORTED_MODEL_BENCHMARK['iou'] * 100:.2f}%", "Intersection over Union")
    with k3:
        render_kpi_card("Precision", f"{REPORTED_MODEL_BENCHMARK['precision'] * 100:.2f}%", "Positive predictive value")
    with k4:
        render_kpi_card("Recall", f"{REPORTED_MODEL_BENCHMARK['recall'] * 100:.2f}%", "True positive rate")

    metrics_df = pd.DataFrame(
        [
            {"Metric": "Dice Score", "Score": REPORTED_MODEL_BENCHMARK["dice"] * 100},
            {"Metric": "IoU", "Score": REPORTED_MODEL_BENCHMARK["iou"] * 100},
            {"Metric": "Precision", "Score": REPORTED_MODEL_BENCHMARK["precision"] * 100},
            {"Metric": "Recall", "Score": REPORTED_MODEL_BENCHMARK["recall"] * 100},
        ]
    )
    fig = px.bar(
        metrics_df,
        x="Metric",
        y="Score",
        text="Score",
        title="Held-Out Test Dataset Performance (%)",
        color="Metric",
        color_discrete_sequence=["#00D6C9", "#35BDF2", "#38BDF8", "#0EA5E9"],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(yaxis_range=[0, 105], showlegend=False)
    st.plotly_chart(style_plotly_figure(fig, height=340), width="stretch", alt="Held-out test dataset evaluation metrics showing 78.58% Dice and 64.72% IoU")

    st.divider()
    st.markdown("### Confusion Matrix & Training/Validation Loss Curves")
    test_images_dir = BASE_DIR / "data" / "processed" / "test" / "images"
    eval_log_path = BASE_DIR / "results" / "training_history.csv"

    if not test_images_dir.exists():
        render_empty_state(
            "Local Test Dataset Not Present — Confusion Matrix Unavailable",
            "The processed test dataset (`data/processed/test/images/`) is excluded from GitHub via `.gitignore`. "
            "Run `preprocessing/process_dataset.py` and `training/evaluate.py` locally with the raw dataset to compute live confusion matrix counts.",
        )
    else:
        st.info(f"Local test dataset detected at `{test_images_dir}`. Run `python -m training.evaluate` to inspect pixel-level TP/FP/FN/TN counts.")

    if eval_log_path.exists():
        hist_df = pd.read_csv(eval_log_path)
        st.dataframe(hist_df, width="stretch", hide_index=True, alt="Training and validation loss history")
    else:
        render_empty_state(
            "Training & Validation Loss Log Unavailable",
            "`training/train.py` prints epoch losses to stdout rather than saving a CSV log, so epoch-by-epoch curves are not recorded in the repository.",
        )
