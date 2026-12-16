"""Top Command Header Bar for TerraWatch AI."""

from html import escape
import streamlit as st

from dashboard.styles.theme import status_pill_html


def render_top_header(
    page_title: str,
    page_subtitle: str,
    monitoring_status: str,
    satellite_status: str,
    ais_status: str,
    last_updated: str,
) -> bool:
    """
    Render the TerraWatch AI command bar with verified connection pills
    and a live refresh trigger button. Returns True if Refresh was clicked.
    """
    col_header, col_btn = st.columns([6, 1])

    with col_header:
        pills_html = (
            status_pill_html("System", monitoring_status)
            + status_pill_html("Sentinel-1", satellite_status)
            + status_pill_html("AIS", ais_status)
            + status_pill_html("Updated", last_updated)
        )
        st.markdown(
            f"""
            <div class="tw-topbar">
                <div class="tw-topbar-row">
                    <div class="tw-brand">
                        <div class="tw-brand-badge">TW</div>
                        <div>
                            <div class="tw-page-title">{escape(page_title)}</div>
                            <div class="tw-page-sub">{escape(page_subtitle)}</div>
                        </div>
                    </div>
                    <div class="tw-status-strip">
                        {pills_html}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_btn:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        return st.button("Refresh", icon=":material/refresh:", width="stretch", key=f"refresh_btn_{page_title}")
