"""
TerraWatch AI — Dark Marine Intelligence Theme & Styling Helpers.

Provides the custom CSS design system using the deep navy / teal / cyan
palette and reusable HTML component builders for headers, status badges,
metric cards, and empty-state panels.
"""

from html import escape
import streamlit as st

PALETTE = {
    "bg_deep": "#071426",
    "bg_dark": "#0B1F35",
    "bg_panel": "#102A43",
    "bg_panel_alt": "#143452",
    "border": "#1F486B",
    "border_bright": "#2B6494",
    "teal": "#00D6C9",
    "cyan": "#35BDF2",
    "white": "#F4F8FC",
    "muted": "#91A8BA",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}


def apply_theme() -> None:
    """Inject the TerraWatch AI dark maritime CSS into the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 10%, #0d2742 0%, #071426 55%, #050e1b 100%);
            color: #F4F8FC;
        }

        [data-testid="stHeader"] {
            background: rgba(7, 20, 38, 0.85);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(31, 72, 107, 0.45);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #09182C 0%, #071426 100%);
            border-right: 1px solid #1B3B59;
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1560px;
        }

        h1, h2, h3, h4 {
            color: #F4F8FC !important;
            letter-spacing: -0.015em;
        }

        p, label, span, li {
            color: #D6E4F0;
        }

        /* Sidebar Navigation Radio Styling */
        div[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 6px;
        }

        div[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: rgba(16, 42, 67, 0.45);
            border: 1px solid rgba(31, 72, 107, 0.5);
            border-radius: 10px;
            padding: 10px 14px;
            margin: 0;
            transition: all 0.18s ease;
            cursor: pointer;
        }

        div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(20, 56, 88, 0.85);
            border-color: #35BDF2;
        }

        div[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(0, 214, 201, 0.18), rgba(53, 189, 242, 0.12));
            border-color: #00D6C9;
            box-shadow: inset 3px 0 0 #00D6C9;
        }

        /* Metric Cards */
        [data-testid="stMetric"] {
            background: linear-gradient(155deg, #102A43 0%, #0B1F35 100%);
            border: 1px solid #1F486B;
            padding: 16px 18px;
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        }

        [data-testid="stMetricLabel"] {
            color: #91A8BA !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        [data-testid="stMetricValue"] {
            color: #00D6C9 !important;
            font-weight: 700 !important;
            font-size: 1.65rem !important;
        }

        /* Custom KPI Card */
        .tw-kpi-card {
            background: linear-gradient(155deg, #102A43 0%, #0B1F35 100%);
            border: 1px solid #1F486B;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.24);
            height: 100%;
        }
        .tw-kpi-label {
            color: #91A8BA;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
        }
        .tw-kpi-value {
            color: #F4F8FC;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
            font-family: 'Inter', sans-serif;
        }
        .tw-kpi-value.accent {
            color: #00D6C9;
        }
        .tw-kpi-sub {
            color: #91A8BA;
            font-size: 0.76rem;
            margin-top: 6px;
        }

        /* Top Command Header */
        .tw-topbar {
            background: linear-gradient(110deg, #0B1F35 0%, #102A43 60%, #0E3454 100%);
            border: 1px solid #224E75;
            border-radius: 16px;
            padding: 18px 24px;
            margin-bottom: 18px;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3);
        }
        .tw-topbar-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
        }
        .tw-brand {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .tw-brand-badge {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            background: linear-gradient(135deg, #00D6C9 0%, #35BDF2 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            color: #071426;
            font-weight: 800;
            box-shadow: 0 4px 14px rgba(0, 214, 201, 0.25);
        }
        .tw-page-title {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F4F8FC;
            margin: 0;
            line-height: 1.2;
        }
        .tw-page-sub {
            font-size: 0.82rem;
            color: #91A8BA;
            margin-top: 2px;
        }

        /* Status Pills */
        .tw-status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }
        .tw-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 11px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid transparent;
            white-space: nowrap;
        }
        .tw-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .tw-pill-connected {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
        }
        .tw-pill-connected .tw-dot { background: #10B981; }

        .tw-pill-warning {
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(245, 158, 11, 0.45);
            color: #FCD34D;
        }
        .tw-pill-warning .tw-dot { background: #F59E0B; }

        .tw-pill-info {
            background: rgba(53, 189, 242, 0.14);
            border-color: rgba(53, 189, 242, 0.45);
            color: #7DD3FC;
        }
        .tw-pill-info .tw-dot { background: #35BDF2; }

        .tw-pill-muted {
            background: rgba(145, 168, 186, 0.12);
            border-color: rgba(145, 168, 186, 0.35);
            color: #CBD5E1;
        }
        .tw-pill-muted .tw-dot { background: #91A8BA; }

        .tw-pill-danger {
            background: rgba(239, 68, 68, 0.14);
            border-color: rgba(239, 68, 68, 0.45);
            color: #FCA5A5;
        }
        .tw-pill-danger .tw-dot { background: #EF4444; }

        /* Panels & Empty States */
        .tw-panel {
            background: linear-gradient(160deg, #102A43 0%, #0B1F35 100%);
            border: 1px solid #1F486B;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .tw-panel-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #F4F8FC;
            margin-bottom: 6px;
        }
        .tw-empty {
            background: rgba(16, 42, 67, 0.55);
            border: 1px dashed #2B6494;
            border-radius: 14px;
            padding: 22px;
            text-align: center;
            color: #91A8BA;
            margin: 8px 0;
        }
        .tw-empty strong {
            color: #F4F8FC;
            display: block;
            margin-bottom: 6px;
            font-size: 0.96rem;
        }

        /* Dataframes, Buttons, Tabs */
        [data-testid="stDataFrame"] {
            border: 1px solid #1F486B;
            border-radius: 12px;
            overflow: hidden;
        }

        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(135deg, #0F3556 0%, #14456E 100%);
            color: #F4F8FC;
            border: 1px solid #2B6494;
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.16s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #00D6C9;
            color: #00D6C9;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #00B4AA 0%, #0284C7 100%);
            color: #04101E;
            border-color: #00D6C9;
        }
        .stButton > button[kind="primary"]:hover {
            color: #FFFFFF;
            box-shadow: 0 4px 16px rgba(0, 214, 201, 0.28);
        }

        hr {
            border-color: rgba(31, 72, 107, 0.65);
        }

        .tw-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85em;
            color: #35BDF2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_pill_html(label: str, state: str) -> str:
    """Return an HTML status pill with semantic colour."""
    normalized = (state or "").lower()
    if any(k in normalized for k in ("connected", "live", "operational", "ready")):
        css = "tw-pill-connected"
    elif any(k in normalized for k in ("sample", "historical", "updating", "cached")):
        css = "tw-pill-warning"
    elif any(k in normalized for k in ("error", "disconnected", "failed")):
        css = "tw-pill-danger"
    elif any(k in normalized for k in ("unverified", "metadata")):
        css = "tw-pill-info"
    else:
        css = "tw-pill-muted"

    return (
        f'<span class="tw-pill {css}">'
        f'<span class="tw-dot"></span>'
        f'{escape(label)}: {escape(state)}'
        f"</span>"
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: bool = True) -> None:
    """Render a styled dark-navy KPI card."""
    val_cls = "tw-kpi-value accent" if accent else "tw-kpi-value"
    sub_html = f'<div class="tw-kpi-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="tw-kpi-card">
            <div class="tw-kpi-label">{escape(label)}</div>
            <div class="{val_cls}">{escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean dashed empty-state notice without crashing the UI."""
    st.markdown(
        f"""
        <div class="tw-empty">
            <strong>{escape(title)}</strong>
            <div>{escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig, height: int = 360):
    """Apply consistent dark navy / teal styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1F35",
        plot_bgcolor="#0B1F35",
        font=dict(family="Inter, sans-serif", color="#F4F8FC", size=12),
        title_font=dict(size=15, color="#F4F8FC"),
        height=height,
        margin=dict(l=36, r=24, t=48, b=36),
        legend=dict(
            bgcolor="rgba(16, 42, 67, 0.65)",
            bordercolor="#1F486B",
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="rgba(31, 72, 107, 0.45)", zerolinecolor="#1F486B"),
        yaxis=dict(gridcolor="rgba(31, 72, 107, 0.45)", zerolinecolor="#1F486B"),
    )
    return fig
