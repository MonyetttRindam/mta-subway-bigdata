"""Dashboard Subway NYC: tampilan bersih latar putih dengan peta siluet khusus NYC,
animasi hover halus, kartu sejajar, kurva spline interaktif, dan tipografi lega.

Membaca langsung dari PostgreSQL dengan akun read-only (variabel libpq PGHOST, PGUSER, ...).
Run: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import datetime as dt
import html
import io
import json
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st
import streamlit.components.v1 as components
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.cluster import KMeans

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
from smooth_charts import cluster_hybrid_card_html, smooth_log_scatter_html, smooth_spline_html

st.set_page_config(
    page_title="Dashboard Subway NYC",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NY_TZ = ZoneInfo("America/New_York")
GEOJSON_PATH = Path(__file__).with_name("nyc_boroughs.geojson")

DAY_NAMES = {1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis", 5: "Jumat", 6: "Sabtu", 7: "Minggu"}
DIRECTION_NAMES = {"N": "Arah Utara", "S": "Arah Selatan"}

ACCENT_CORAL = "#E11D48"
ACCENT_TEAL = "#0D9488"
ACCENT_BLUE = "#2563EB"
ACCENT_AMBER = "#D97706"
ACCENT_SLATE = "#64748B"
GRID_COLOR = "rgba(15, 23, 42, 0.07)"

RAW_CLUSTER_NAMES = {0: "Commercial core", 1: "Mixed and transfer hubs", 2: "Residential"}
CLUSTER_LABELS = {
    "Commercial core": "Kawasan Perkantoran",
    "Mixed and transfer hubs": "Pusat Transit",
    "Residential": "Kawasan Permukiman",
}
CLUSTER_DESC = {
    "Kawasan Perkantoran": "Ramai jam masuk & pulang kerja, sepi di akhir pekan.",
    "Pusat Transit": "Stabil ramai sepanjang hari sebagai titik pindah jalur.",
    "Kawasan Permukiman": "Puncak di pagi hari saat warga mulai beraktivitas.",
}
CLUSTER_ORDER = ["Kawasan Perkantoran", "Pusat Transit", "Kawasan Permukiman"]
CLUSTER_COLORS = {
    "Kawasan Perkantoran": ACCENT_BLUE,
    "Pusat Transit": ACCENT_AMBER,
    "Kawasan Permukiman": ACCENT_TEAL,
    "Lainnya": ACCENT_SLATE,
}
CLUSTER_TINTS = {
    "Kawasan Perkantoran": "rgba(37, 99, 235, 0.10)",
    "Pusat Transit": "rgba(217, 119, 6, 0.11)",
    "Kawasan Permukiman": "rgba(13, 148, 136, 0.10)",
    "Lainnya": "rgba(100, 116, 139, 0.10)",
}
DIRECTION_COLORS = {"Arah Utara": ACCENT_BLUE, "Arah Selatan": ACCENT_CORAL}

SOURCES = {
    "public": {
        "label": "Pipeline Harian (Otomatis)",
        "about": "pipeline ELT harian (CronJob mta-batch-elt)",
        "runs": "days_fetched, rows_fetched, coalesce(message, months_built) AS keterangan",
        "rule": "tag",
    },
    "etl": {
        "label": "Tugas Minggu 10 · ETL",
        "about": "notebook ETL Tugas Minggu 10",
        "runs": "stage, days_extracted, rows_extracted, coalesce(message, months_loaded) AS keterangan",
        "rule": "rule",
    },
    "elt": {
        "label": "Tugas Minggu 11 · ELT",
        "about": "notebook ELT Tugas Minggu 11",
        "runs": "stage, days_extracted, rows_extracted, files_loaded, "
                "coalesce(message, months_transformed) AS keterangan",
        "rule": "rule",
    },
}
REQUIRED = {"dim_station", "fact_ridership_daily_station", "fact_ridership_hourly", "pipeline_run", "quality_month"}
GTFS_REQUIRED = {"gtfs_delay_minute", "gtfs_delay_hourly"}


# ---------------------------------------------------------------------------
# STYLING, MICRO-INTERACTIONS & CHART HELPERS
# ---------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
        @keyframes fadeUpSoft {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2.5rem;
            max-width: 1460px;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0;
            line-height: 1.25;
        }
        .hero-sub {
            color: #64748B;
            font-size: 0.96rem;
            margin: 0.25rem 0 1.1rem 0;
            line-height: 1.5;
        }

        /* Kartu KPI sejajar + hover lift halus */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.85rem;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            min-height: 106px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.22s ease;
            animation: fadeUpSoft 0.35s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 24px -10px rgba(15, 23, 42, 0.14);
            border-color: #CBD5E1;
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin: 0.25rem 0;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748B;
            line-height: 1.35;
        }
        .kpi-sub.up { color: #0D9488; font-weight: 600; }
        .kpi-sub.down { color: #E11D48; font-weight: 600; }
        .kpi-sub.warn { color: #D97706; font-weight: 600; }

        /* Hybrid Cluster Card: Gabungan Mini Sparkline + 24h Equalizer */
        .hyb-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.95rem;
            padding: 1.05rem 1.15rem 0.9rem 1.15rem;
            min-height: 222px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.55rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.24s ease;
            animation: fadeUpSoft 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .hyb-card:hover {
            transform: translateY(-4px);
            border-color: var(--accent, #CBD5E1);
            box-shadow: 0 14px 28px -12px rgba(15, 23, 42, 0.16);
        }
        .hyb-top {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.5rem;
        }
        .hyb-head {
            display: flex;
            align-items: center;
            gap: 0.42rem;
        }
        .hyb-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            flex-shrink: 0;
        }
        .hyb-name {
            font-size: 0.88rem;
            font-weight: 700;
            color: #0F172A;
        }
        .hyb-metric {
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            margin-top: 0.25rem;
            line-height: 1.15;
        }
        .hyb-unit {
            font-size: 0.78rem;
            font-weight: 500;
            color: #64748B;
        }
        .hyb-badge {
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .hyb-viz {
            position: relative;
            height: 58px;
            width: 100%;
            margin: 0.1rem 0;
        }
        .hyb-eq {
            position: absolute;
            inset: 4px 0 0 0;
            display: flex;
            align-items: flex-end;
            gap: 2.5px;
        }
        .hyb-eq-bar {
            flex: 1;
            border-radius: 2px 2px 0 0;
            opacity: 0.20;
            transform-origin: bottom;
            transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.22s ease;
        }
        .hyb-card:hover .hyb-eq-bar {
            opacity: 0.36;
            transform: scaleY(1.10);
        }
        .hyb-spark {
            position: relative;
            width: 100%;
            height: 100%;
            overflow: visible;
        }
        .hyb-line {
            transition: stroke-width 0.2s ease, filter 0.2s ease;
        }
        .hyb-card:hover .hyb-line {
            stroke-width: 2.8;
            filter: drop-shadow(0 2px 4px rgba(15, 23, 42, 0.16));
        }
        .hyb-foot {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
        }
        .hyb-desc {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.4;
            min-height: 2.35rem;
        }
        .hyb-axis {
            display: flex;
            justify-content: space-between;
            font-size: 0.7rem;
            color: #94A3B8;
            font-variant-numeric: tabular-nums;
            padding-top: 0.3rem;
            border-top: 1px solid #F1F5F9;
        }

        /* Wrapper grafik Plotly & tabel: halus terangkat saat diarahkan kursor */
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.9rem;
            padding: 0.25rem;
            overflow: hidden;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.24s ease;
            animation: fadeUpSoft 0.4s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        div[data-testid="stPlotlyChart"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.14);
            border-color: #CBD5E1;
        }

        div[data-testid="stDataFrame"] {
            border-radius: 0.85rem;
            overflow: hidden;
            transition: box-shadow 0.22s ease, transform 0.22s ease;
            animation: fadeUpSoft 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        div[data-testid="stDataFrame"]:hover {
            box-shadow: 0 8px 22px -10px rgba(15, 23, 42, 0.12);
        }

        .cockpit-pill {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3.5px solid #2563EB;
            border-radius: 0.65rem;
            padding: 0.72rem 1.05rem;
            font-size: 0.92rem;
            color: #1E293B;
            margin: 0.2rem 0 1rem 0;
            line-height: 1.5;
            animation: fadeUpSoft 0.32s ease both;
        }
        .cockpit-pill.ok {
            background: #F0FDFA;
            border-color: #CCFBF1;
            border-left-color: #0D9488;
        }
        .cockpit-pill.warn {
            background: #FFF1F2;
            border-color: #FFE4E6;
            border-left-color: #E11D48;
        }

        /* Kartu Split Highlight (Pengganti banner panjang template) */
        .split-card {
            border: 1px solid #E2E8F0;
            border-radius: 0.9rem;
            padding: 0.95rem 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            min-height: 82px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.22s ease;
            animation: fadeUpSoft 0.35s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .split-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 24px -10px rgba(15, 23, 42, 0.14);
            border-color: #CBD5E1;
        }
        .split-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }
        .split-main {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .split-right {
            text-align: right;
            flex-shrink: 0;
        }
        .split-num {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .split-unit {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.15rem;
        }

        .section-kicker {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748B;
            margin: 0.25rem 0 0.6rem 0;
        }

        /* Vercel Soft-Bar Ranking List */
        .vbar-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.9rem;
            padding: 0.85rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.24s ease;
            animation: fadeUpSoft 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .vbar-panel:hover {
            transform: translateY(-3px);
            box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.14);
            border-color: #CBD5E1;
        }
        .vbar-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.6rem;
        }
        .vbar-list {
            display: flex;
            flex-direction: column;
            gap: 0.36rem;
        }
        .vbar-row {
            position: relative;
            overflow: hidden;
            border-radius: 0.55rem;
            border: 1px solid transparent;
            padding: 0.44rem 0.68rem;
            transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.18s ease,
                        background-color 0.18s ease;
        }
        .vbar-row:hover {
            transform: translateX(4px);
            border-color: #E2E8F0;
        }
        .vbar-row.active {
            border-color: #E11D48;
        }
        .vbar-fill {
            position: absolute;
            top: 0;
            bottom: 0;
            left: 0;
            border-radius: 0.55rem;
            pointer-events: none;
            transition: width 0.45s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .vbar-content {
            position: relative;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
        }
        .vbar-left {
            display: flex;
            align-items: baseline;
            gap: 0.4rem;
            min-width: 0;
        }
        .vbar-name {
            font-size: 0.84rem;
            font-weight: 600;
            color: #0F172A;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .vbar-sub {
            font-size: 0.75rem;
            color: #64748B;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .vbar-val {
            font-size: 0.82rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: #0F172A;
            white-space: nowrap;
            flex-shrink: 0;
        }

        /* Pill Chips & Popover Controls (Option 1 — bersih tanpa kotak abu-abu) */
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"],
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_control"] {
            border-radius: 999px !important;
            border: 1px solid #E2E8F0 !important;
            background: #FFFFFF !important;
            color: #475569 !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            padding: 0.3rem 0.82rem !important;
            transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.16s ease,
                        background-color 0.16s ease,
                        color 0.16s ease,
                        box-shadow 0.16s ease !important;
        }
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"]:hover,
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_control"]:hover {
            transform: translateY(-1px);
            border-color: #94A3B8 !important;
            color: #0F172A !important;
            box-shadow: 0 4px 12px -6px rgba(15, 23, 42, 0.16);
        }
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"],
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"],
        div[data-testid="stButtonGroup"] button[aria-pressed="true"],
        div[data-testid="stButtonGroup"] button[aria-checked="true"] {
            border-radius: 999px !important;
            background: #0F172A !important;
            color: #FFFFFF !important;
            border: 1px solid #0F172A !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            padding: 0.3rem 0.82rem !important;
            box-shadow: 0 4px 12px -6px rgba(15, 23, 42, 0.32);
        }
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] p,
        div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stPopover"] button[data-testid="stBaseButton-secondary"],
        div[data-testid="stPopover"] button[data-testid="stBaseButton-tertiary"],
        div[data-testid="stPopover"] button {
            border-radius: 999px !important;
            border: 1px solid #E2E8F0 !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            padding: 0.34rem 0.95rem !important;
            min-height: 2.15rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.16s ease,
                        background-color 0.16s ease,
                        box-shadow 0.16s ease !important;
        }
        div[data-testid="stPopover"] button:hover {
            transform: translateY(-1px);
            border-color: #94A3B8 !important;
            background: #FFFFFF !important;
            box-shadow: 0 6px 16px -8px rgba(15, 23, 42, 0.18);
        }
        /* Item menu bersih di dalam Popover (tanpa dropdown berlapis / radio bullet) */
        div[data-testid="stPopoverBody"] {
            border-radius: 0.9rem !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: 0 16px 36px -12px rgba(15, 23, 42, 0.18) !important;
            padding: 0.5rem !important;
        }
        div[data-testid="stPopoverBody"] button {
            border-radius: 0.55rem !important;
            border: none !important;
            background: transparent !important;
            color: #334155 !important;
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.42rem 0.7rem !important;
            min-height: 2rem !important;
            box-shadow: none !important;
            transform: none !important;
        }
        div[data-testid="stPopoverBody"] button:hover {
            background: #F1F5F9 !important;
            color: #0F172A !important;
        }
        div[data-testid="stPopoverBody"] button[data-testid="stBaseButton-primary"] {
            background: #0F172A !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        div[data-testid="stPopoverBody"] button[data-testid="stBaseButton-primary"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stPopoverBody"] input {
            background: #F8FAFC !important;
            border-radius: 0.55rem !important;
            font-size: 0.83rem !important;
        }

        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.94rem;
            padding: 0.55rem 1.05rem;
            transition: color 0.18s ease;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "", tone: str = "") -> None:
    sub_html = f'<div class="kpi-sub {tone}">{sub}</div>' if sub else '<div class="kpi-sub">&nbsp;</div>'
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def pill(html_text: str, tone: str = "info") -> None:
    cls = "cockpit-pill" if tone == "info" else f"cockpit-pill {tone}"
    st.markdown(f'<div class="{cls}">{html_text}</div>', unsafe_allow_html=True)


PLOT_CFG = {"displayModeBar": False, "responsive": True}


def clean_station_name(raw: str, max_len: int = 28) -> str:
    """Hapus kode jalur dalam kurung yang terlalu panjang agar nama stasiun bersih."""
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", str(raw)).strip()
    cleaned = re.sub(r"\s*/\s*", " / ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def popover_menu(
    *,
    button_label: str,
    options: list[tuple[str, str]],
    current_value: str,
    state_key: str,
    searchable: bool = False,
    search_placeholder: str = "Cari nama stasiun…",
    max_visible: int = 25,
) -> str:
    """Popover tunggal konsisten: tombol pill -> daftar item sekali klik (tanpa nested dropdown)."""
    if state_key not in st.session_state or st.session_state[state_key] not in {v for v, _ in options}:
        st.session_state[state_key] = current_value
    active_val = st.session_state[state_key]

    with st.popover(button_label, width="stretch"):
        shown = options
        if searchable:
            q = st.text_input(
                "Cari",
                placeholder=search_placeholder,
                label_visibility="collapsed",
                key=f"{state_key}_search",
            ).strip().lower()
            if q:
                shown = [(v, lbl) for v, lbl in options if q in lbl.lower()]
        if not shown:
            st.caption("Tidak ada yang cocok.")
        else:
            clipped = shown[:max_visible]
            box = st.container(height=250, border=False) if len(clipped) > 7 else st.container(border=False)
            with box:
                for idx, (val, lbl) in enumerate(clipped):
                    btn_type = "primary" if val == active_val else "tertiary"
                    if st.button(lbl, key=f"{state_key}_opt_{idx}", type=btn_type, width="stretch"):
                        st.session_state[state_key] = val
                        st.rerun()
            if len(shown) > max_visible:
                st.caption(f"Menampilkan {max_visible} dari {len(shown)} pilihan — ketik di atas untuk menyaring.")
    return st.session_state[state_key]


def render_smooth_spline(**kwargs) -> None:
    """Render komponen grafik spline SVG interaktif super halus via st.components.v1.html."""
    h = int(kwargs.get("height", 340))
    components.html(smooth_spline_html(**kwargs), height=h, scrolling=False)


def render_smooth_log_scatter(**kwargs) -> None:
    """Render scatter interaktif skala logaritmik via st.components.v1.html."""
    h = int(kwargs.get("height", 415))
    components.html(smooth_log_scatter_html(**kwargs), height=h, scrolling=False)


def split_highlight_card(kicker: str, main_text: str, num_text: str, unit_text: str, *, color: str, tint: str) -> None:
    st.markdown(
        f'<div class="split-card" style="background:linear-gradient(135deg,{tint} 0%,#FFFFFF 62%);">'
        f'  <div>'
        f'    <div class="split-kicker" style="color:{color};">{html.escape(kicker)}</div>'
        f'    <div class="split-main">{html.escape(main_text)}</div>'
        f'  </div>'
        f'  <div class="split-right">'
        f'    <div class="split-num">{html.escape(num_text)}</div>'
        f'    <div class="split-unit">{html.escape(unit_text)}</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_vercel_bars(
    rows: list[dict],
    *,
    title: str | None = None,
    accent_rgb: str = "37, 99, 235",
    active_rgb: str = "225, 29, 72",
) -> None:
    """Render daftar ranking bergaya Vercel Soft-Bar (tanpa checkbox & tanpa garis Excel)."""
    if not rows:
        return
    max_v = max((float(r["value"]) for r in rows), default=1.0) or 1.0
    items_html = []
    for r in rows:
        pct = max(4.0, min(100.0, float(r["value"]) / max_v * 100.0))
        is_active = bool(r.get("active"))
        bg = f"rgba({active_rgb}, 0.16)" if is_active else f"rgba({accent_rgb}, 0.10)"
        cls = "vbar-row active" if is_active else "vbar-row"
        name_esc = html.escape(str(r["label"]))
        sub = r.get("sub")
        sub_html = f'<span class="vbar-sub">· {html.escape(str(sub))}</span>' if sub else ""
        val_esc = html.escape(str(r["display"]))
        items_html.append(
            f'<div class="{cls}">'
            f'  <div class="vbar-fill" style="width:{pct:.1f}%;background:{bg};"></div>'
            f'  <div class="vbar-content">'
            f'    <div class="vbar-left"><span class="vbar-name">{name_esc}</span>{sub_html}</div>'
            f'    <span class="vbar-val">{val_esc}</span>'
            f'  </div>'
            f'</div>'
        )
    title_html = f'<div class="vbar-title">{html.escape(title)}</div>' if title else ""
    st.markdown(
        f'<div class="vbar-panel">{title_html}<div class="vbar-list">{"".join(items_html)}</div></div>',
        unsafe_allow_html=True,
    )


def style_light(
    fig,
    *,
    title: str | None = None,
    height: int = 340,
    legend_top: bool = True,
    margin_t: int | None = None,
    spikes: bool = True,
):
    top = margin_t if margin_t is not None else (64 if (title and legend_top) else (44 if title else 18))
    layout: dict = dict(
        template="plotly_white",
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#1E293B", size=12),
        height=height,
        margin=dict(l=14, r=36, t=top, b=20),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font_color="#0F172A", font_size=12),
        transition=dict(duration=320, easing="cubic-in-out"),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=14.5, color="#0F172A"), x=0.0, y=0.97, yanchor="top")
    if legend_top:
        layout["legend"] = dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0,
            title_text="", bgcolor="rgba(0,0,0,0)", font=dict(size=11.5, color="#334155"),
        )
    else:
        layout["showlegend"] = False
    fig.update_layout(**layout)

    x_opts: dict = dict(showgrid=False, zeroline=False, linecolor="#CBD5E1", tickfont=dict(color="#475569"))
    if spikes:
        x_opts.update(
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikecolor="#94A3B8",
            spikedash="dot",
        )
    fig.update_xaxes(**x_opts)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(color="#475569"))
    return fig


def style_hour_axis(fig) -> None:
    fig.update_xaxes(
        range=[-0.3, 23.3],
        tickmode="array",
        tickvals=list(range(0, 24, 3)),
        ticktext=[f"{h:02d}.00" for h in range(0, 24, 3)],
    )


def donut_ring(pct: float, subtitle: str, color: str, *, height: int = 190) -> go.Figure:
    val = float(np.clip(pct, 0.0, 100.0))
    rem = max(0.0, 100.0 - val)
    fig = go.Figure(
        go.Pie(
            values=[val, rem],
            labels=[subtitle, "Lainnya"],
            hole=0.74,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[color, "#E2E8F0"], line=dict(width=0)),
            textinfo="none",
            pull=[0.02, 0],
            hovertemplate=f"<b>{subtitle}</b>: {val:.1f}%<extra></extra>".replace(".", ","),
        )
    )
    pct_str = f"{val:.1f}%".replace(".", ",") if val < 99.95 else f"{val:.0f}%"
    fig.add_annotation(
        text=f"<b>{pct_str}</b><br><span style='font-size:11.5px;color:#64748B'>{subtitle}</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=22, color="#0F172A"),
    )
    fig.update_layout(
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font_color="#0F172A"),
    )
    return fig


def crowd_gauge(pred: float, threshold: float, hour: int, height: int = 240) -> go.Figure:
    max_axis = max(threshold * 1.6, pred * 1.2, 10.0)
    is_peak = pred >= threshold
    bar_color = ACCENT_CORAL if is_peak else ACCENT_TEAL
    status_txt = "JAM PADAT" if is_peak else "NORMAL"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pred,
            title=dict(
                text=f"<b>{status_txt}</b> · Pukul {hour:02d}.00",
                font=dict(size=13, color=bar_color),
            ),
            number=dict(valueformat=",.0f", font=dict(size=30, color="#0F172A")),
            delta=dict(
                reference=threshold,
                relative=True,
                valueformat=".0%",
                increasing=dict(color=ACCENT_CORAL),
                decreasing=dict(color=ACCENT_TEAL),
                suffix=" vs batas sibuk",
                font=dict(size=12.5),
            ),
            gauge=dict(
                axis=dict(range=[0, max_axis], tickcolor="#94A3B8", tickfont=dict(size=10, color="#64748B")),
                bar=dict(color=bar_color, thickness=0.36),
                bgcolor="#F1F5F9",
                borderwidth=0,
                steps=[
                    dict(range=[0, threshold * 0.7], color="rgba(13, 148, 136, 0.14)"),
                    dict(range=[threshold * 0.7, threshold], color="rgba(217, 119, 6, 0.16)"),
                    dict(range=[threshold, max_axis], color="rgba(225, 29, 72, 0.16)"),
                ],
                threshold=dict(line=dict(color=ACCENT_AMBER, width=3), thickness=0.82, value=threshold),
            ),
        )
    )
    fig.update_layout(
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=40, r=44, t=34, b=12),
        font=dict(color="#0F172A"),
    )
    return fig


@st.cache_data(show_spinner=False)
def load_nyc_geojson() -> dict | None:
    if not GEOJSON_PATH.exists():
        return None
    return json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))


def build_nyc_silhouette_map(
    map_df: pd.DataFrame,
    *,
    mode: str,
    has_clusters: bool,
    selected_sid: str | None = None,
    borough_filter: str = "Semua Wilayah",
) -> go.Figure:
    """Peta siluet khusus 5 wilayah NYC saja (mengambang bersih di latar putih, tanpa peta dunia)."""
    gj = load_nyc_geojson()
    fig = go.Figure()

    boro_agg = (
        map_df.groupby("borough", as_index=False)
        .agg(total_harian=("rata_harian", "sum"), n_stasiun=("station_complex_id", "count"))
    )

    if gj is not None and not boro_agg.empty:
        gj_use = (
            {"type": "FeatureCollection", "features": [f for f in gj["features"] if f["id"] == borough_filter]}
            if borough_filter != "Semua Wilayah"
            else gj
        )

        if mode == "Kepadatan":
            fig.add_trace(
                go.Choropleth(
                    geojson=gj_use,
                    locations=boro_agg["borough"],
                    z=boro_agg["total_harian"],
                    featureidkey="id",
                    colorscale="YlGnBu",
                    showscale=(len(boro_agg) > 1),
                    marker_line_color="#FFFFFF",
                    marker_line_width=2.0,
                    customdata=np.stack([boro_agg["n_stasiun"], boro_agg["total_harian"].map(fmt)], axis=-1),
                    hovertemplate=(
                        "<b>%{location}</b><br>"
                        "Total wilayah: <b>%{customdata[1]}</b> penumpang/hari<br>"
                        "Stasiun: %{customdata[0]}<extra></extra>"
                    ),
                    colorbar=dict(
                        title=dict(text="", font=dict(size=10, color="#475569")),
                        thickness=10,
                        len=0.72,
                        tickfont=dict(size=10, color="#475569"),
                    ),
                )
            )
        else:
            all_boros = [f["id"] for f in gj_use["features"]]
            fig.add_trace(
                go.Choropleth(
                    geojson=gj_use,
                    locations=all_boros,
                    z=[1] * len(all_boros),
                    featureidkey="id",
                    colorscale=[[0, "#EEF2F7"], [1, "#EEF2F7"]],
                    showscale=False,
                    marker_line_color="#FFFFFF",
                    marker_line_width=2.0,
                    hovertemplate="<b>%{location}</b><extra></extra>",
                )
            )

    max_r = max(float(map_df["rata_harian"].max()), 1.0)
    sizes = 5.5 + 15.5 * np.sqrt(map_df["rata_harian"].clip(lower=0) / max_r)

    if has_clusters and mode == "Tipe Kawasan":
        for cname in CLUSTER_ORDER:
            sub = map_df[map_df["tipe_kawasan"] == cname]
            if sub.empty:
                continue
            sub_sizes = 5.5 + 15.5 * np.sqrt(sub["rata_harian"].clip(lower=0) / max_r)
            fig.add_trace(
                go.Scattergeo(
                    lat=sub["latitude"],
                    lon=sub["longitude"],
                    name=cname,
                    mode="markers",
                    marker=dict(size=sub_sizes, color=CLUSTER_COLORS[cname], opacity=0.9, line=dict(color="#FFFFFF", width=0.8)),
                    customdata=np.stack([sub["station_complex"], sub["borough"], sub["rata_harian"].map(fmt)], axis=-1),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                        f"{cname} · <b>%{{customdata[2]}}</b>/hari<extra></extra>"
                    ),
                )
            )
    else:
        fig.add_trace(
            go.Scattergeo(
                lat=map_df["latitude"],
                lon=map_df["longitude"],
                name="Stasiun",
                mode="markers",
                showlegend=False,
                marker=dict(size=sizes, color="#0F172A", opacity=0.68, line=dict(color="#FFFFFF", width=0.8)),
                customdata=np.stack(
                    [map_df["station_complex"], map_df["borough"], map_df["rata_harian"].map(fmt), map_df["tipe_kawasan"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    "<b>%{customdata[2]}</b>/hari · %{customdata[3]}<extra></extra>"
                ),
            )
        )

    if selected_sid and selected_sid in set(map_df["station_complex_id"]):
        hit = map_df.loc[map_df["station_complex_id"] == selected_sid]
        fig.add_trace(
            go.Scattergeo(
                lat=hit["latitude"],
                lon=hit["longitude"],
                mode="markers+text",
                text=hit["station_complex"].map(lambda t: t.split("/")[0][:24]),
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                marker=dict(size=18, color=ACCENT_CORAL, line=dict(color="#FFFFFF", width=2.2)),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_geos(visible=False, fitbounds="locations", projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    show_leg = has_clusters and mode == "Tipe Kawasan"
    style_light(fig, height=355, legend_top=show_leg, margin_t=36 if show_leg else 6, spikes=False)
    fig.update_layout(margin=dict(l=4, r=4, t=36 if show_leg else 6, b=4))
    return fig


# ---------------------------------------------------------------------------
# DATA LAYER
# ---------------------------------------------------------------------------
@st.cache_resource
def connection() -> psycopg.Connection:
    return psycopg.connect(application_name="mta-app", autocommit=True)


@st.cache_data(ttl=600, show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with connection().cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


@st.cache_resource(ttl=3600, show_spinner=False)
def current_model() -> dict | None:
    rows = query("SELECT artifact FROM public.ml_model WHERE is_current ORDER BY trained_at DESC LIMIT 1")
    return joblib.load(io.BytesIO(bytes(rows.iloc[0, 0]))) if len(rows) else None


def schema_tables() -> dict[str, set[str]]:
    rows = query(
        "SELECT schemaname::text, array_agg(tablename::text) FROM pg_tables "
        "WHERE schemaname = ANY(%s) AND has_schema_privilege(schemaname, 'USAGE') "
        "AND has_table_privilege(quote_ident(schemaname) || '.' || quote_ident(tablename), 'SELECT') "
        "GROUP BY 1",
        (list(SOURCES),),
    )
    return {schema: set(tables) for schema, tables in rows.itertuples(index=False)}


def fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def fmt_compact(n: float) -> str:
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.2f} jt".replace(".", ",")
    if abs(n) >= 10_000:
        return f"{n / 1_000:.1f} rb".replace(".", ",")
    return fmt(n)


def fmt_delay_min(seconds: float) -> str:
    if pd.isna(seconds):
        return "–"
    if abs(seconds) < 60:
        return f"{seconds:+.0f} dtk"
    return f"{seconds / 60.0:+.1f} mnt".replace(".", ",")


def to_cluster_label(raw: str | None) -> str:
    if not raw or pd.isna(raw):
        return "Lainnya"
    return CLUSTER_LABELS.get(str(raw), str(raw))


def format_hour_ranges(hours: list[int]) -> str:
    if not hours:
        return "–"
    hrs = sorted(set(hours))
    ranges: list[tuple[int, int]] = []
    start = prev = hrs[0]
    for h in hrs[1:]:
        if h == prev + 1:
            prev = h
        else:
            ranges.append((start, prev))
            start = prev = h
    ranges.append((start, prev))
    return ", ".join(f"{a:02d}.00" if a == b else f"{a:02d}.00–{b:02d}.00" for a, b in ranges)


def interpret_corr(r: float) -> str:
    if pd.isna(r):
        return "Belum cukup data."
    ar = abs(r)
    if ar < 0.2:
        return "Hampir tidak berkaitan — stasiun ramai belum tentu lebih sering telat."
    direction = "lebih sering terlambat" if r > 0 else "cenderung lebih tepat waktu"
    strength = "cukup terasa" if ar >= 0.4 else "lemah"
    return f"Kecenderungan {strength}: stasiun ramai {direction}."


@st.cache_data(ttl=3600, show_spinner=False)
def _clusters_from_profile() -> pd.DataFrame:
    prof = query("SELECT station_complex_id, day_type, hour_of_day, mean_ridership FROM public.mart_station_hour_profile")
    if prof.empty:
        return pd.DataFrame()
    piv = prof.pivot_table(index="station_complex_id", columns=["day_type", "hour_of_day"], values="mean_ridership", fill_value=0.0)
    cols = pd.MultiIndex.from_product([["weekday", "weekend"], range(24)], names=["day_type", "hour_of_day"])
    piv = piv.reindex(columns=cols, fill_value=0.0)
    wd, we = piv["weekday"], piv["weekend"]
    wd_sum = wd.sum(axis=1).replace(0, np.nan)
    we_sum = we.sum(axis=1).replace(0, np.nan)
    wd_share = wd.div(wd_sum, axis=0).fillna(0.0)
    we_share = we.div(we_sum, axis=0).fillna(0.0)
    x = np.hstack([wd_share.to_numpy(), we_share.to_numpy()])
    k = min(len(RAW_CLUSTER_NAMES), len(piv))
    raw = np.zeros(len(piv), dtype=int) if k < 2 else KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(x)
    morning = 100.0 * wd_share[[6, 7, 8, 9]].sum(axis=1)
    evening = 100.0 * wd_share[[16, 17, 18, 19]].sum(axis=1)
    weekend_ratio = (100.0 * we.sum(axis=1) / wd_sum).fillna(0.0)
    order = pd.Series(morning.to_numpy()).groupby(raw).mean().sort_values().index
    remap = {int(r): i for i, r in enumerate(order)}
    cids = [remap[int(lbl)] for lbl in raw]
    return pd.DataFrame({
        "station_complex_id": piv.index,
        "cluster_id": cids,
        "cluster_name": [RAW_CLUSTER_NAMES.get(c, f"Cluster {c}") for c in cids],
        "morning_share": morning.to_numpy(),
        "evening_share": evening.to_numpy(),
        "weekend_ratio": weekend_ratio.to_numpy(),
        "peak_threshold": np.nan,
    })


def load_station_clusters(all_tables: dict[str, set[str]]) -> tuple[pd.DataFrame, str]:
    pub = all_tables.get("public", set())
    if "mart_station_cluster" in pub:
        df = query(
            "SELECT station_complex_id, cluster_id, cluster_name, morning_share, evening_share, "
            "weekend_ratio, peak_threshold FROM public.mart_station_cluster"
        )
        if not df.empty:
            return df, "mart_station_cluster"
    if "mart_station_hour_profile" in pub:
        df = _clusters_from_profile()
        if not df.empty:
            return df, "K-Means dari mart_station_hour_profile"
    return pd.DataFrame(), ""


def load_station_summary(s: str, all_tables: dict[str, set[str]]) -> tuple[pd.DataFrame, bool, str]:
    data = query(
        "SELECT s.station_complex_id, s.station_complex, s.borough, s.latitude, s.longitude, "
        f"avg(d.ridership)::double precision AS rata_harian FROM {s}.dim_station s "
        f"JOIN {s}.fact_ridership_daily_station d USING (station_complex_id) "
        f"WHERE d.day > (SELECT max(day) - 30 FROM {s}.fact_ridership_daily_station) "
        "GROUP BY s.station_complex_id, s.station_complex, s.borough, s.latitude, s.longitude "
        "ORDER BY rata_harian DESC"
    )
    clusters, src = load_station_clusters(all_tables)
    has_clusters = not clusters.empty and not data.empty
    if has_clusters:
        data = data.merge(clusters, on="station_complex_id", how="left")
        data["tipe_kawasan"] = data["cluster_name"].map(to_cluster_label)
    elif not data.empty:
        data["tipe_kawasan"] = "Lainnya"
    return data, has_clusters, src


def resolve_gtfs_schema(s: str, all_tables: dict[str, set[str]]) -> str | None:
    if GTFS_REQUIRED <= all_tables.get(s, set()):
        return s
    for cand in ("public", "elt", "etl"):
        if GTFS_REQUIRED <= all_tables.get(cand, set()):
            return cand
    return None


def has_gtfs_bridge(all_tables: dict[str, set[str]]) -> bool:
    if "dim_gtfs_stop" not in all_tables.get("public", set()):
        return False
    return int(query("SELECT count(*) AS n FROM public.dim_gtfs_stop").iloc[0, 0]) > 0


# ---------------------------------------------------------------------------
# TAB 1: RINGKASAN
# ---------------------------------------------------------------------------
def cockpit_overview(s: str, all_tables: dict[str, set[str]]) -> None:
    daily = query(
        "SELECT day, sum(ridership)::bigint AS total, sum(omny_ridership)::bigint AS omny "
        f"FROM {s}.fact_ridership_daily_station GROUP BY day ORDER BY day"
    )
    stations_df, has_clusters, _ = load_station_summary(s, all_tables)
    if daily.empty:
        st.info("Belum ada data penumpang harian.")
        return

    daily["day"] = pd.to_datetime(daily["day"])
    last = daily["day"].max()
    first = daily["day"].min()
    recent_7 = daily[daily["day"] > last - pd.Timedelta(days=7)]
    prev_7 = daily[(daily["day"] <= last - pd.Timedelta(days=7)) & (daily["day"] > last - pd.Timedelta(days=14))]
    week_sum = float(recent_7["total"].sum())
    prev_sum = float(prev_7["total"].sum())
    tail_n = min(30, len(daily))
    recent_w = daily.tail(tail_n)
    avg_daily = float(recent_w["total"].mean())
    omny_pct = float(recent_w["omny"].sum() / recent_w["total"].sum() * 100.0) if recent_w["total"].sum() else 0.0
    busiest_day_row = recent_w.loc[recent_w["total"].idxmax()]
    busiest_day_label = f"{DAY_NAMES[busiest_day_row['day'].isoweekday()]}, {busiest_day_row['day']:%d %b}"

    col_l, col_m, col_r = st.columns([1.05, 2.55, 1.55], gap="large")

    with col_l:
        if prev_sum > 0:
            chg = (week_sum / prev_sum - 1.0) * 100.0
            sub_txt = f"{'▲' if chg >= 0 else '▼'} {abs(chg):.1f}% vs minggu lalu".replace(".", ",")
            sub_tone = "up" if chg >= 0 else "down"
        else:
            sub_txt = f"{first:%d %b} – {last:%d %b %Y}"
            sub_tone = ""
        kpi_card(f"Total ({len(recent_7)} Hari)", fmt_compact(week_sum), sub_txt, sub_tone)
        kpi_card("Rata-rata Harian", fmt_compact(avg_daily), f"{len(stations_df)} stasiun aktif")
        kpi_card("Puncak Harian", fmt_compact(float(busiest_day_row["total"])), busiest_day_label, "warn")
        st.plotly_chart(donut_ring(omny_pct, "Tap OMNY", ACCENT_TEAL, height=205), width="stretch", config=PLOT_CFG)

    with col_r:
        selected_sid: str | None = None
        if not stations_df.empty:
            top_tbl = stations_df.head(12)[["station_complex_id", "station_complex", "borough", "rata_harian", "tipe_kawasan"]].copy()
            top_tbl["short_name"] = top_tbl["station_complex"].map(lambda t: clean_station_name(t, 26))
            spot_key = f"spot_pick_{s}"
            spot_options = [("__none__", "Tampilkan semua (tanpa sorotan)")] + [
                (str(row["station_complex_id"]), f"{row['short_name']} · {row['borough']}")
                for _, row in top_tbl.iterrows()
            ]
            cur_spot = st.session_state.get(spot_key, "__none__")
            cur_map = dict(spot_options)
            if cur_spot not in cur_map:
                cur_spot = "__none__"
            pop_label = (
                f"Sorot: {top_tbl.loc[top_tbl['station_complex_id'] == cur_spot, 'short_name'].iloc[0]}"
                if cur_spot != "__none__"
                else "Sorot stasiun di peta"
            )
            picked_sid = popover_menu(
                button_label=pop_label,
                options=spot_options,
                current_value=cur_spot,
                state_key=spot_key,
                searchable=False,
            )
            if picked_sid != "__none__":
                selected_sid = picked_sid
                st.session_state["spotlight_sid"] = selected_sid

            vbar_items = [
                {
                    "label": row["short_name"],
                    "sub": row["borough"],
                    "value": float(row["rata_harian"]),
                    "display": fmt_compact(float(row["rata_harian"])),
                    "active": (selected_sid == str(row["station_complex_id"])),
                }
                for _, row in top_tbl.iterrows()
            ]
            render_vercel_bars(vbar_items, title="12 Stasiun Tersibuk (Harian)", accent_rgb="37, 99, 235")

    with col_m:
        mode_opts = ["Kepadatan", "Tipe Kawasan"] if has_clusters else ["Kepadatan"]
        boroughs = ["Semua"] + sorted(stations_df["borough"].dropna().unique().tolist()) if not stations_df.empty else ["Semua"]
        map_mode = st.pills(
            "Mode peta",
            mode_opts,
            default=mode_opts[0],
            required=True,
            label_visibility="collapsed",
            key=f"cockpit_map_mode_{s}",
        ) or mode_opts[0]
        boro_pick = st.pills(
            "Wilayah",
            boroughs,
            default="Semua",
            required=True,
            wrap=True,
            label_visibility="collapsed",
            key=f"cockpit_boro_{s}",
        ) or "Semua"
        boro = "Semua Wilayah" if boro_pick == "Semua" else boro_pick

        map_df = stations_df.copy()
        if boro != "Semua Wilayah":
            map_df = map_df[map_df["borough"] == boro]

        if not map_df.empty:
            fig_map = build_nyc_silhouette_map(
                map_df,
                mode=map_mode,
                has_clusters=has_clusters,
                selected_sid=selected_sid,
                borough_filter=boro,
            )
            st.plotly_chart(fig_map, width="stretch", config=PLOT_CFG)

        view_d = daily.tail(90).copy()
        x_lbls = [f"{d:%d %b}" for d in view_d["day"]]
        extra_h = [
            f"{DAY_NAMES[d.isoweekday()]}, {d:%d %b %Y} · Tap OMNY {pct:.1f}%".replace(".", ",")
            for d, pct in zip(view_d["day"], (view_d["omny"] / view_d["total"].replace(0, np.nan) * 100).fillna(0))
        ]
        render_smooth_spline(
            title="Tren Penumpang Harian",
            x_labels=x_lbls,
            series=[{"name": "Penumpang", "color": ACCENT_TEAL, "values": view_d["total"].astype(float).tolist()}],
            height=242,
            value_suffix=" penumpang",
            x_tick_step=max(1, len(x_lbls) // 6),
            extra_hover_rows=extra_h,
        )


# ---------------------------------------------------------------------------
# TAB 2: KAWASAN & STASIUN
# ---------------------------------------------------------------------------
def stations_explorer(s: str, tables: set[str], all_tables: dict[str, set[str]]) -> None:
    data, has_clusters, cluster_src = load_station_summary(s, all_tables)
    if data.empty:
        st.info("Data stasiun belum tersedia.")
        return

    summary = pd.DataFrame()
    if has_clusters:
        summary = (
            data[data["tipe_kawasan"].isin(CLUSTER_ORDER)]
            .groupby(["cluster_id", "tipe_kawasan"], as_index=False)
            .agg(
                stasiun=("station_complex_id", "count"),
                rata_harian=("rata_harian", "mean"),
                porsi_pagi=("morning_share", "mean"),
                porsi_sore=("evening_share", "mean"),
                rasio_akhir_pekan=("weekend_ratio", "mean"),
            )
            .sort_values("cluster_id")
        )
        curve_map: dict[str, list[float]] = {}
        if "mart_station_hour_profile" in tables:
            prof_all = query(
                f"SELECT station_complex_id, hour_of_day, mean_ridership FROM {s}.mart_station_hour_profile "
                "WHERE day_type = 'weekday'"
            )
            if not prof_all.empty:
                m = prof_all.merge(data[["station_complex_id", "tipe_kawasan"]], on="station_complex_id", how="inner")
                tot = m.groupby("station_complex_id")["mean_ridership"].transform("sum").replace(0, np.nan)
                m["share_pct"] = (m["mean_ridership"] / tot) * 100.0
                curve = m.groupby(["tipe_kawasan", "hour_of_day"], as_index=False)["share_pct"].mean()
                for cname in CLUSTER_ORDER:
                    sub = curve[curve["tipe_kawasan"] == cname].set_index("hour_of_day")["share_pct"]
                    if not sub.empty:
                        curve_map[cname] = [float(sub.get(h, 0.0)) for h in range(24)]

        if not summary.empty:
            cols = st.columns(len(summary), gap="medium")
            for col, (_, row) in zip(cols, summary.iterrows()):
                lbl = row["tipe_kawasan"]
                col.markdown(
                    cluster_hybrid_card_html(
                        name=lbl,
                        desc=CLUSTER_DESC.get(lbl, ""),
                        station_count=int(row["stasiun"]),
                        avg_compact=fmt_compact(float(row["rata_harian"])),
                        color=CLUSTER_COLORS.get(lbl, ACCENT_BLUE),
                        tint=CLUSTER_TINTS.get(lbl, "rgba(37, 99, 235, 0.10)"),
                        curve_24h=curve_map.get(lbl, [1.0] * 24),
                    ),
                    unsafe_allow_html=True,
                )

        if curve_map:
            series_c = [
                {"name": cname, "color": CLUSTER_COLORS[cname], "values": curve_map[cname], "fillOpacity": 0.08}
                for cname in CLUSTER_ORDER
                if cname in curve_map
            ]
            render_smooth_spline(
                title="Ritme Hari Kerja Antar Kawasan (% Penumpang/Jam)",
                x_labels=[f"{h:02d}.00" for h in range(24)],
                series=series_c,
                height=330,
                y_suffix="%",
                y_decimals=1,
                vzones=[
                    {"start": 6.5, "end": 9.5, "label": "Berangkat", "color": "rgba(15, 23, 42, 0.035)"},
                    {"start": 16, "end": 19, "label": "Pulang", "color": "rgba(15, 23, 42, 0.035)"},
                ],
                x_tick_step=3,
            )

    st.divider()
    kawasan_opts = ["Semua"] + [c for c in CLUSTER_ORDER if c in set(data["tipe_kawasan"])]
    f1, f2 = st.columns([2.1, 1.6], gap="medium")
    with f1:
        pick_kawasan = st.pills(
            "Filter kawasan",
            kawasan_opts,
            default="Semua",
            required=True,
            label_visibility="collapsed",
            key=f"st_filter_kaw_{s}",
        ) or "Semua"
    filtered = data[data["tipe_kawasan"] == pick_kawasan] if pick_kawasan != "Semua" else data

    st_options = [
        (str(row["station_complex_id"]), f"{clean_station_name(row['station_complex'], 32)} · {row['borough']}")
        for _, row in filtered.iterrows()
    ]
    sids_list = [v for v, _ in st_options]
    default_sid = st.session_state["spotlight_sid"] if st.session_state.get("spotlight_sid") in sids_list else sids_list[0]
    pick_key = f"st_pick_{s}"
    cur_sid = st.session_state.get(pick_key, default_sid)
    if cur_sid not in sids_list:
        cur_sid = default_sid
    cur_row = filtered.loc[filtered["station_complex_id"] == cur_sid].iloc[0]
    short_cur = clean_station_name(cur_row["station_complex"], 30)

    with f2:
        sid = popover_menu(
            button_label=f"Stasiun: {short_cur}",
            options=st_options,
            current_value=cur_sid,
            state_key=pick_key,
            searchable=len(st_options) > 8,
            search_placeholder="Cari nama stasiun atau wilayah…",
        )
    chosen = filtered.loc[filtered["station_complex_id"] == sid].iloc[0]

    if "mart_station_hour_profile" in tables:
        profile = query(
            f"SELECT day_type, hour_of_day, mean_ridership FROM {s}.mart_station_hour_profile "
            "WHERE station_complex_id = %s ORDER BY hour_of_day",
            (sid,),
        )
        wd = profile[profile["day_type"] == "weekday"].sort_values("hour_of_day")
        we = profile[profile["day_type"] == "weekend"].sort_values("hour_of_day")
        peak_h = int(wd.loc[wd["mean_ridership"].idxmax(), "hour_of_day"]) if not wd.empty else 8

        # 3 kartu metrik stasiun yang sejajar persis
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            kpi_card("Rata-rata Harian", fmt(chosen["rata_harian"]), str(chosen["borough"]))
        with k2:
            kpi_card("Tipe Kawasan", str(chosen["tipe_kawasan"]), "Segmentasi 48 jam")
        with k3:
            kpi_card("Puncak Hari Kerja", f"Pukul {peak_h:02d}.00", "Jam paling padat")

        col_line, col_daily = st.columns([1.45, 1.15], gap="large")
        with col_line:
            wd_map = wd.set_index("hour_of_day")["mean_ridership"] if not wd.empty else pd.Series(dtype=float)
            we_map = we.set_index("hour_of_day")["mean_ridership"] if not we.empty else pd.Series(dtype=float)
            st_series = []
            if not wd.empty:
                st_series.append({"name": "Hari Kerja", "color": ACCENT_BLUE, "values": [float(wd_map.get(h, 0.0)) for h in range(24)]})
            if not we.empty:
                st_series.append({"name": "Akhir Pekan", "color": ACCENT_CORAL, "values": [float(we_map.get(h, 0.0)) for h in range(24)], "fillOpacity": 0.09})
            render_smooth_spline(
                title="Hari Kerja vs Akhir Pekan",
                x_labels=[f"{h:02d}.00" for h in range(24)],
                series=st_series,
                height=345,
                value_suffix=" penumpang",
                x_tick_step=3,
            )

        with col_daily:
            st_series_d = query(
                f"SELECT day, ridership FROM {s}.fact_ridership_daily_station WHERE station_complex_id = %s ORDER BY day",
                (sid,),
            )
            if not st_series_d.empty:
                st_series_d["day"] = pd.to_datetime(st_series_d["day"])
                st_tail = st_series_d.tail(60)
                render_smooth_spline(
                    title="Tren Penumpang Harian Stasiun Ini",
                    x_labels=[f"{d:%d %b}" for d in st_tail["day"]],
                    series=[{"name": "Penumpang", "color": ACCENT_TEAL, "values": st_tail["ridership"].astype(float).tolist()}],
                    height=345,
                    value_suffix=" penumpang",
                    x_tick_step=max(1, len(st_tail) // 5),
                    extra_hover_rows=[f"{DAY_NAMES[d.isoweekday()]}, {d:%d %b %Y}" for d in st_tail["day"]],
                )
    else:
        series = query(
            f"SELECT day, ridership FROM {s}.fact_ridership_daily_station WHERE station_complex_id = %s ORDER BY day",
            (sid,),
        )
        fig_d = go.Figure(
            go.Scatter(
                x=series["day"], y=series["ridership"], mode="lines+markers",
                line=dict(color=ACCENT_BLUE, width=3, shape="spline"), fill="tozeroy",
                fillcolor="rgba(37,99,235,0.10)",
            )
        )
        style_light(fig_d, title="Tren Penumpang Harian", height=320, legend_top=False)
        st.plotly_chart(fig_d, width="stretch", config=PLOT_CFG)

    if has_clusters and not summary.empty:
        with st.expander("Detail teknis klastering (K-Means, k = 3)"):
            disp = summary[["tipe_kawasan", "stasiun", "rata_harian", "porsi_pagi", "porsi_sore", "rasio_akhir_pekan"]].copy()
            disp.columns = ["Tipe Kawasan", "Stasiun", "Rata-rata/Hari", "Pagi 06–09", "Sore 16–19", "Rasio Akhir Pekan"]
            disp["Rata-rata/Hari"] = disp["Rata-rata/Hari"].map(fmt)
            for col_name in ("Pagi 06–09", "Sore 16–19", "Rasio Akhir Pekan"):
                disp[col_name] = disp[col_name].map(lambda v: f"{v:.1f}%".replace(".", ","))
            st.dataframe(disp, hide_index=True, width="stretch")
            st.caption(f"Sumber: `{cluster_src}` · 48 fitur proporsi jam (hari kerja & akhir pekan).")


# ---------------------------------------------------------------------------
# TAB 3: POLA JAM
# ---------------------------------------------------------------------------
def hourly_patterns(s: str) -> None:
    span = query(f"SELECT count(DISTINCT hour::date)::int AS days FROM {s}.fact_ridership_hourly")
    total_days = int(span.iloc[0, 0]) if not span.empty else 0
    if total_days == 0:
        st.info("Data per jam belum tersedia.")
        return

    if total_days >= 28:
        weeks = st.pills(
            "Periode",
            options=[4, 8, 13, 26, 52],
            default=8,
            required=True,
            format_func=lambda w: f"{w} minggu",
            label_visibility="collapsed",
            key=f"hourly_weeks_{s}",
        ) or 8
        where_sql = f"WHERE hour > (SELECT max(hour) FROM {s}.fact_ridership_hourly) - make_interval(weeks => {int(weeks)})"
    else:
        where_sql = ""

    raw = query(
        f"WITH h AS (SELECT hour, sum(ridership) AS r FROM {s}.fact_ridership_hourly {where_sql} GROUP BY hour) "
        "SELECT extract(isodow FROM hour)::int AS dow, extract(hour FROM hour)::int AS jam, "
        "avg(r)::double precision AS r FROM h GROUP BY 1, 2 ORDER BY 1, 2"
    )
    if raw.empty:
        st.info("Data per jam belum mencukupi.")
        return

    raw["jenis_hari"] = np.where(raw["dow"] >= 6, "Akhir Pekan", "Hari Kerja")
    busiest = raw.loc[raw["r"].idxmax()]
    quietest = raw.loc[raw["r"].idxmin()]

    s_a, s_b = st.columns(2, gap="medium")
    with s_a:
        split_highlight_card(
            "Jam Tersibuk",
            f"{DAY_NAMES[int(busiest['dow'])]}, {int(busiest['jam']):02d}.00",
            fmt_compact(float(busiest["r"])),
            "penumpang/jam",
            color=ACCENT_CORAL,
            tint="rgba(225, 29, 72, 0.08)",
        )
    with s_b:
        split_highlight_card(
            "Jam Terlengang",
            f"{DAY_NAMES[int(quietest['dow'])]}, {int(quietest['jam']):02d}.00",
            fmt_compact(float(quietest["r"])),
            "penumpang/jam",
            color=ACCENT_TEAL,
            tint="rgba(13, 148, 136, 0.08)",
        )

    st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)

    c_main, c_side = st.columns([2.15, 1.15], gap="large")
    with c_main:
        by_type = raw.groupby(["jenis_hari", "jam"], as_index=False)["r"].mean()
        hr_series = []
        for label, color, fop in [("Hari Kerja", ACCENT_BLUE, 0.13), ("Akhir Pekan", ACCENT_CORAL, 0.09)]:
            sub = by_type[by_type["jenis_hari"] == label].set_index("jam")["r"]
            if not sub.empty:
                hr_series.append({"name": label, "color": color, "values": [float(sub.get(h, 0.0)) for h in range(24)], "fillOpacity": fop})
        render_smooth_spline(
            title="Hari Kerja vs Akhir Pekan",
            x_labels=[f"{h:02d}.00" for h in range(24)],
            series=hr_series,
            height=345,
            value_suffix=" penumpang",
            vzones=[
                {"start": 6.5, "end": 9.5, "label": "Pagi", "color": "rgba(217, 119, 6, 0.07)", "textColor": ACCENT_AMBER},
                {"start": 16, "end": 19, "label": "Sore", "color": "rgba(225, 29, 72, 0.06)", "textColor": ACCENT_CORAL},
            ],
            x_tick_step=3,
        )

    with c_side:
        def _zone(h: int) -> str:
            if 6 <= h <= 9:
                return "Pagi (06–09)"
            if 10 <= h <= 15:
                return "Siang (10–15)"
            if 16 <= h <= 19:
                return "Sore (16–19)"
            return "Malam (20–05)"

        by_hr = raw.groupby("jam", as_index=False)["r"].mean()
        by_hr["zona"] = by_hr["jam"].map(_zone)
        zone_df = by_hr.groupby("zona", as_index=False)["r"].sum()
        zone_df["porsi"] = zone_df["r"] / zone_df["r"].sum() * 100.0
        zone_order = ["Pagi (06–09)", "Siang (10–15)", "Sore (16–19)", "Malam (20–05)"]
        zone_df["zona"] = pd.Categorical(zone_df["zona"], categories=zone_order, ordered=True)
        zone_df = zone_df.sort_values("zona")

        zone_rows = [
            {
                "label": str(row["zona"]),
                "value": float(row["porsi"]),
                "display": f"{row['porsi']:.1f}%".replace(".", ","),
            }
            for _, row in zone_df.iterrows()
        ]
        render_vercel_bars(zone_rows, title="Porsi per Zona Waktu", accent_rgb="217, 119, 6")

        wd_total = float(by_type[by_type["jenis_hari"] == "Hari Kerja"]["r"].sum())
        we_total = float(by_type[by_type["jenis_hari"] == "Akhir Pekan"]["r"].sum())
        if wd_total > 0 and we_total > 0:
            ratio_pct = (wd_total / we_total - 1.0) * 100.0
            st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
            kpi_card(
                "Beda Hari Kerja vs Akhir Pekan",
                f"+{ratio_pct:.0f}%" if ratio_pct >= 0 else f"{ratio_pct:.0f}%",
                "Hari kerja lebih ramai dari akhir pekan" if ratio_pct >= 0 else "Akhir pekan lebih ramai",
                "up" if ratio_pct >= 0 else "warn",
            )

    grid = raw.pivot(index="dow", columns="jam", values="r").sort_index(ascending=False)
    y_labels = [DAY_NAMES[int(d)] for d in grid.index]
    x_labels = [f"{int(h):02d}.00" for h in grid.columns]
    z_vals = grid.to_numpy()
    custom_fmt = np.vectorize(lambda v: fmt(v) if pd.notna(v) else "–")(z_vals)

    fig_hm = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            customdata=custom_fmt,
            colorscale="YlGnBu",
            xgap=3,
            ygap=3,
            colorbar=dict(title="", thickness=10, tickfont=dict(size=10, color="#475569")),
            hovertemplate="<b>%{y} · %{x}</b><br><b>%{customdata}</b> penumpang<extra></extra>",
        )
    )
    style_light(fig_hm, title="Matriks Hari × Jam", height=max(240, len(y_labels) * 38 + 90), legend_top=False, spikes=False)
    fig_hm.update_xaxes(dtick=2, tickangle=0)
    st.plotly_chart(fig_hm, width="stretch", config=PLOT_CFG)


# ---------------------------------------------------------------------------
# TAB 4: KETERLAMBATAN
# ---------------------------------------------------------------------------
def delays(s: str, all_tables: dict[str, set[str]]) -> None:
    gtfs_s = resolve_gtfs_schema(s, all_tables)
    if gtfs_s is None:
        st.info("Data keterlambatan kereta belum tersedia.")
        return

    bounds = query(f"SELECT min(minute) AS first_m, max(minute) AS last_m, count(*) AS n FROM {gtfs_s}.gtfs_delay_minute")
    if bounds.empty or pd.isna(bounds.iloc[0]["last_m"]):
        st.info("Belum ada catatan keterlambatan kereta.")
        return

    last_m = pd.Timestamp(bounds.iloc[0]["last_m"])
    last_ny = last_m.tz_convert(NY_TZ)

    c_win, c_route = st.columns([1.9, 1.8], gap="medium")
    with c_win:
        window_hours = st.pills(
            "Rentang",
            options=[1, 6, 24, 72, 168],
            default=24,
            required=True,
            format_func=lambda h: f"{h} jam" if h < 48 else f"{h // 24} hari",
            label_visibility="collapsed",
            key=f"delay_win_{s}",
        ) or 24
    route_rows = query(
        f"SELECT DISTINCT route_id FROM {gtfs_s}.gtfs_delay_minute "
        f"WHERE minute > (SELECT max(minute) FROM {gtfs_s}.gtfs_delay_minute) - make_interval(hours => %s) "
        "ORDER BY route_id",
        (window_hours,),
    )
    route_opts = ["Semua jalur"] + route_rows["route_id"].tolist()
    route_key = f"delay_route_{s}"
    cur_route = st.session_state.get(route_key, "Semua jalur")
    if cur_route not in route_opts:
        cur_route = "Semua jalur"
    with c_route:
        if len(route_opts) <= 8:
            route_choice = st.pills(
                "Jalur",
                route_opts,
                default=cur_route,
                required=True,
                format_func=lambda r: "Semua jalur" if r == "Semua jalur" else f"Jalur {r}",
                label_visibility="collapsed",
                key=route_key,
            ) or "Semua jalur"
        else:
            pop_r_lbl = "Jalur: Semua" if cur_route == "Semua jalur" else f"Jalur: {cur_route}"
            route_menu_opts = [(r, "Semua jalur" if r == "Semua jalur" else f"Jalur {r}") for r in route_opts]
            route_choice = popover_menu(
                button_label=pop_r_lbl,
                options=route_menu_opts,
                current_value=cur_route,
                state_key=route_key,
                searchable=True,
                search_placeholder="Cari jalur…",
            )

    is_filtered = route_choice != "Semua jalur"
    route_where = " AND route_id = %s" if is_filtered else ""
    params = (window_hours, route_choice) if is_filtered else (window_hours,)

    summary = query(
        f"SELECT sum(observations)::bigint AS obs, sum(delay_observations)::bigint AS d_obs, "
        f"sum(late_observations)::bigint AS late_obs, sum(sum_delay_s)::double precision AS sum_d "
        f"FROM {gtfs_s}.gtfs_delay_minute "
        f"WHERE minute > (SELECT max(minute) FROM {gtfs_s}.gtfs_delay_minute) - make_interval(hours => %s){route_where}",
        params,
    ).iloc[0]
    by_route = query(
        f"SELECT route_id, sum(observations)::bigint AS obs, sum(delay_observations)::bigint AS d_obs, "
        f"sum(late_observations)::bigint AS late_obs, "
        f"CASE WHEN sum(delay_observations) > 0 THEN sum(sum_delay_s) / sum(delay_observations) END AS avg_delay_s, "
        f"max(max_delay_s)::double precision AS max_delay_s "
        f"FROM {gtfs_s}.gtfs_delay_minute "
        f"WHERE minute > (SELECT max(minute) FROM {gtfs_s}.gtfs_delay_minute) - make_interval(hours => %s) "
        "GROUP BY route_id HAVING sum(delay_observations) > 0 ORDER BY avg_delay_s DESC",
        (window_hours,),
    )

    avg_delay = (summary["sum_d"] / summary["d_obs"]) if summary["d_obs"] else np.nan
    late_pct = (100.0 * summary["late_obs"] / summary["d_obs"]) if summary["d_obs"] else 0.0
    ontime_pct = max(0.0, 100.0 - late_pct)

    col_l, col_m, col_r = st.columns([1.05, 2.25, 1.3], gap="large")

    with col_l:
        ring_color = ACCENT_TEAL if ontime_pct >= 85 else (ACCENT_AMBER if ontime_pct >= 70 else ACCENT_CORAL)
        st.plotly_chart(donut_ring(ontime_pct, "Tepat Waktu", ring_color, height=185), width="stretch", config=PLOT_CFG)
        kpi_card("Rata-rata Telat", fmt_delay_min(avg_delay), f"{late_pct:.1f}% telat > 5 mnt".replace(".", ","),
                 "down" if (pd.notna(avg_delay) and avg_delay >= 180) else "")
        kpi_card("Update Terakhir", f"{last_ny:%d %b %H.%M}", "Waktu New York")

    with col_m:
        bucket_sql = (
            "date_trunc('minute', minute)" if window_hours <= 6
            else "date_trunc('hour', minute) + floor(extract(minute FROM minute) / 15) * interval '15 minutes'" if window_hours <= 24
            else "date_trunc('hour', minute)"
        )
        trend = query(
            f"SELECT {bucket_sql} AS waktu, direction, sum(delay_observations)::bigint AS d_obs, "
            f"CASE WHEN sum(delay_observations) > 0 THEN sum(sum_delay_s) / sum(delay_observations) END AS avg_delay_s "
            f"FROM {gtfs_s}.gtfs_delay_minute "
            f"WHERE minute > (SELECT max(minute) FROM {gtfs_s}.gtfs_delay_minute) - make_interval(hours => %s){route_where} "
            "GROUP BY 1, 2 HAVING sum(delay_observations) > 0 ORDER BY 1, 2",
            params,
        )
        if not trend.empty:
            trend["waktu_ny"] = pd.to_datetime(trend["waktu"], utc=True).dt.tz_convert(NY_TZ)
            trend["Arah"] = trend["direction"].map(lambda d: DIRECTION_NAMES.get(d, d))
            trend["avg_delay_min"] = trend["avg_delay_s"] / 60.0
            piv_t = trend.pivot_table(index="waktu_ny", columns="Arah", values="avg_delay_min").sort_index()
            x_fmt = "%H.%M" if window_hours <= 24 else "%d %b %H.%M"
            t_labels = [ts.strftime(x_fmt) for ts in piv_t.index]
            t_series = []
            for arah, color in DIRECTION_COLORS.items():
                if arah in piv_t.columns:
                    vals = [None if pd.isna(v) else round(float(v), 2) for v in piv_t[arah]]
                    t_series.append({"name": arah, "color": color, "values": vals, "fillOpacity": 0.08})
            hline_cfg = (
                {"y": 5.0, "label": "Batas 5 mnt", "color": ACCENT_CORAL}
                if float(trend["avg_delay_min"].max()) >= 3.2
                else None
            )
            render_smooth_spline(
                title=f"Tren Keterlambatan ({route_choice})",
                x_labels=t_labels,
                series=t_series,
                height=420,
                y_suffix=" mnt",
                y_decimals=1,
                y_min_zero=False,
                hline=hline_cfg,
                x_tick_step=max(1, len(t_labels) // 6),
            )

    with col_r:
        if not by_route.empty:
            r_tbl = by_route.head(10).copy()
            r_tbl["telat_mnt"] = r_tbl["avg_delay_s"] / 60.0
            r_tbl["pct_late"] = 100.0 * r_tbl["late_obs"] / r_tbl["d_obs"]
            route_bars = [
                {
                    "label": f"Jalur {row['route_id']}",
                    "sub": f"{row['pct_late']:.1f}% >5 mnt".replace(".", ","),
                    "value": max(0.0, float(row["telat_mnt"])),
                    "display": f"+{row['telat_mnt']:.1f} mnt".replace(".", ","),
                    "active": (idx == 0),
                }
                for idx, (_, row) in enumerate(r_tbl.iterrows())
            ]
            render_vercel_bars(route_bars, title="Jalur Paling Terlambat", accent_rgb="225, 29, 72")

    st.divider()

    bridge = has_gtfs_bridge(all_tables)
    pearson_val: float | None = None
    corr_count = 0

    left, right = st.columns([1.15, 1.55], gap="large")
    with left:
        if bridge:
            stops = query(
                f"SELECT coalesce(m.stop_name, h.stop_id) AS stasiun, "
                f"sum(h.delay_observations)::bigint AS d_obs, "
                f"sum(h.sum_delay_s) / sum(h.delay_observations) AS avg_delay_s "
                f"FROM {gtfs_s}.gtfs_delay_hourly h "
                "LEFT JOIN public.dim_gtfs_stop m ON m.stop_id = h.stop_id "
                f"WHERE h.hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                "GROUP BY 1 HAVING sum(h.delay_observations) >= 5 ORDER BY avg_delay_s DESC LIMIT 10",
                params,
            )
        else:
            stops = query(
                f"SELECT stop_id AS stasiun, sum(delay_observations)::bigint AS d_obs, "
                f"sum(sum_delay_s) / sum(delay_observations) AS avg_delay_s "
                f"FROM {gtfs_s}.gtfs_delay_hourly "
                f"WHERE hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                "GROUP BY 1 HAVING sum(delay_observations) >= 5 ORDER BY avg_delay_s DESC LIMIT 10",
                params,
            )
        if not stops.empty:
            stops["telat_mnt"] = stops["avg_delay_s"] / 60.0
            stop_bars = [
                {
                    "label": clean_station_name(row["stasiun"], 26),
                    "value": max(0.0, float(row["telat_mnt"])),
                    "display": f"+{row['telat_mnt']:.1f} mnt".replace(".", ","),
                    "active": (idx == 0),
                }
                for idx, (_, row) in enumerate(stops.iterrows())
            ]
            render_vercel_bars(stop_bars, title="10 Stasiun Paling Terlambat", accent_rgb="225, 29, 72")
        else:
            st.info("Belum cukup catatan per stasiun.")

    with right:
        if bridge:
            corr = query(
                "WITH d AS ("
                "  SELECT m.station_complex_id, sum(h.delay_observations)::bigint AS d_obs, "
                "  sum(h.sum_delay_s) / sum(h.delay_observations) AS avg_delay_s "
                f"  FROM {gtfs_s}.gtfs_delay_hourly h "
                "  JOIN public.dim_gtfs_stop m ON m.stop_id = h.stop_id "
                f"  WHERE h.hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                "  GROUP BY 1 HAVING sum(h.delay_observations) >= 5"
                "), r AS ("
                "  SELECT station_complex_id, avg(ridership)::double precision AS rata_harian "
                f"  FROM {s}.fact_ridership_daily_station "
                f"  WHERE day > (SELECT max(day) - 30 FROM {s}.fact_ridership_daily_station) "
                "  GROUP BY 1"
                ") "
                "SELECT st.station_complex, st.borough, r.rata_harian, d.avg_delay_s, d.d_obs "
                f"FROM d JOIN r USING (station_complex_id) JOIN {s}.dim_station st USING (station_complex_id)",
                params,
            )
            if len(corr) >= 3:
                corr["avg_delay_min"] = corr["avg_delay_s"] / 60.0
                pearson_val = float(corr["rata_harian"].corr(corr["avg_delay_s"]))
                corr_count = len(corr)
                boro_palette = {
                    "Manhattan": ACCENT_BLUE,
                    "Bronx": ACCENT_CORAL,
                    "Brooklyn": ACCENT_TEAL,
                    "Queens": ACCENT_AMBER,
                    "Staten Island": "#7C3AED",
                }
                sc_points = [
                    {
                        "label": clean_station_name(row["station_complex"], 34),
                        "short": clean_station_name(row["station_complex"], 18),
                        "group": str(row["borough"]),
                        "color": boro_palette.get(str(row["borough"]), ACCENT_BLUE),
                        "x": float(row["rata_harian"]),
                        "y": round(float(row["avg_delay_min"]), 2),
                    }
                    for _, row in corr.iterrows()
                ]
                render_smooth_log_scatter(
                    title="Apakah Stasiun Ramai Lebih Sering Telat?",
                    subtitle=interpret_corr(pearson_val),
                    points=sc_points,
                    height=430,
                )
            else:
                st.info("Data belum mencukupi untuk perbandingan.")

    with st.expander("Detail teknis data keterlambatan (GTFS-RT)"):
        st.markdown(
            f"- **Skema:** `{gtfs_s}` · **Observasi cocok jadwal:** {fmt(summary['d_obs'] or 0)} · "
            f"**Jembatan stasiun:** `public.dim_gtfs_stop` ({'aktif' if bridge else 'kosong'})"
        )
        if pearson_val is not None:
            st.markdown(f"- **Korelasi Pearson:** `r = {pearson_val:+.3f}` ({corr_count} stasiun).")


# ---------------------------------------------------------------------------
# TAB 5: PREDIKSI
# ---------------------------------------------------------------------------
def _station_peak_threshold(art: dict, sid: str, cluster_df: pd.DataFrame) -> float | None:
    if "peak_threshold" in art and sid in art["peak_threshold"]:
        return float(art["peak_threshold"][sid])
    if not cluster_df.empty and sid in set(cluster_df["station_complex_id"]):
        val = cluster_df.loc[cluster_df["station_complex_id"] == sid, "peak_threshold"].iloc[0]
        if pd.notna(val):
            return float(val)
    vals = [art["profile"].get((sid, dt_name, h), np.nan) for dt_name in ("weekday", "weekend") for h in range(24)]
    vals = [v for v in vals if pd.notna(v)]
    return float(np.percentile(vals, 80)) if vals else None


def prediction(s: str, all_tables: dict[str, set[str]]) -> None:
    art = current_model()
    if art is None:
        st.info("Model prediksi belum tersedia.")
        return

    names = art["station_names"]
    options = sorted(art["station_mean"].index, key=lambda sid: names.get(sid, sid))
    default_sid = st.session_state["spotlight_sid"] if st.session_state.get("spotlight_sid") in options else options[0]
    pred_sid_key = f"pred_sid_{s}"
    cur_sid = st.session_state.get(pred_sid_key, default_sid)
    if cur_sid not in options:
        cur_sid = default_sid
    pred_day_key = f"pred_day_{s}"
    default_day = art["data_end"].date() + dt.timedelta(days=1)
    if pred_day_key not in st.session_state:
        st.session_state[pred_day_key] = default_day
    cur_day = st.session_state[pred_day_key]

    def _pred_station_label(raw_name: str) -> str:
        m = re.search(r"\(([^)]+)\)", str(raw_name))
        base = clean_station_name(raw_name, 28)
        if m:
            short_lines = ",".join(m.group(1).split(",")[:3])
            return f"{base} · {short_lines}"
        return base

    pred_st_opts = [(opt_id, _pred_station_label(names.get(opt_id, opt_id))) for opt_id in options]

    c1, c2, c3 = st.columns([2.2, 1.3, 2.0], gap="medium")
    with c1:
        sid = popover_menu(
            button_label=f"Stasiun: {clean_station_name(names.get(cur_sid, cur_sid), 30)}",
            options=pred_st_opts,
            current_value=cur_sid,
            state_key=pred_sid_key,
            searchable=True,
            search_placeholder="Cari nama stasiun…",
        )
    with c2:
        with st.popover(f"Tanggal: {cur_day:%d %b %Y}", width="stretch"):
            quick_days = [
                ("Besok", default_day),
                ("+2 hari", default_day + dt.timedelta(days=1)),
                ("+3 hari", default_day + dt.timedelta(days=2)),
                ("+7 hari", default_day + dt.timedelta(days=6)),
            ]
            for q_idx, (q_lbl, q_d) in enumerate(quick_days):
                if st.button(
                    f"{q_lbl} ({DAY_NAMES[q_d.isoweekday()]}, {q_d:%d %b})",
                    key=f"{pred_day_key}_q_{q_idx}",
                    type="primary" if cur_day == q_d else "tertiary",
                    width="stretch",
                ):
                    st.session_state[pred_day_key] = q_d
                    st.rerun()
            st.divider()
            picked_d = st.date_input("Atau pilih tanggal lain", value=cur_day, key=f"{pred_day_key}_cal")
            if picked_d != cur_day:
                st.session_state[pred_day_key] = picked_d
                st.rerun()
        day = st.session_state[pred_day_key]
    with c3:
        hour = st.slider("Jam", 0, 23, 8, format="%02d.00", label_visibility="collapsed")

    hours = pd.DataFrame({"hour": range(24)})
    holidays = USFederalHolidayCalendar().holidays(pd.Timestamp(day), pd.Timestamp(day))
    dow = pd.Timestamp(day).isoweekday()
    day_type = "weekend" if dow >= 6 else "weekday"
    x = pd.DataFrame({
        "station_mean": art["station_mean"][sid],
        "profile_mean": [art["profile"].get((sid, day_type, h), np.nan) for h in hours["hour"]],
        "hour": hours["hour"], "dow": dow, "month": day.month, "is_holiday": int(len(holidays) > 0),
    })[art["features"]]
    hours["Perkiraan"] = np.clip(art["model"].predict(x), 0, None)
    hours["Rata-rata Biasa"] = x["profile_mean"]

    cluster_df, _ = load_station_clusters(all_tables)
    threshold = _station_peak_threshold(art, sid, cluster_df)
    pred_hour = float(hours.loc[hour, "Perkiraan"])
    raw_cluster = art.get("station_cluster", {}).get(sid)
    if not raw_cluster and not cluster_df.empty and sid in set(cluster_df["station_complex_id"]):
        raw_cluster = str(cluster_df.loc[cluster_df["station_complex_id"] == sid, "cluster_name"].iloc[0])
    cluster_label = to_cluster_label(raw_cluster)
    day_label = f"{DAY_NAMES[dow]}{' · Libur AS' if len(holidays) else ''}"

    col_g, col_ch = st.columns([1.15, 2.25], gap="large")
    with col_g:
        if threshold is not None and threshold > 0:
            st.plotly_chart(crowd_gauge(pred_hour, threshold, hour, height=245), width="stretch", config=PLOT_CFG)
            peak_hrs = hours.loc[hours["Perkiraan"] >= threshold, "hour"].tolist()
            kpi_card("Jam Padat Hari Ini", format_hour_ranges(peak_hrs), f"Batas sibuk: {fmt(threshold)}/jam",
                     "warn" if peak_hrs else "up")
        else:
            kpi_card(f"Perkiraan {hour:02d}.00", fmt(pred_hour))
        kpi_card("Perkiraan Sehari", fmt(hours["Perkiraan"].sum()), f"{day_label} · {cluster_label}")

    with col_ch:
        pred_series = [
            {"name": "Perkiraan", "color": ACCENT_CORAL, "values": [round(float(v), 1) for v in hours["Perkiraan"]], "fillOpacity": 0.11},
            {
                "name": "Rata-rata Biasa",
                "color": "#94A3B8",
                "values": [None if pd.isna(v) else round(float(v), 1) for v in hours["Rata-rata Biasa"]],
                "dashed": True,
                "fill": False,
                "width": 2.0,
            },
        ]
        hline_p = {"y": float(threshold), "label": f"Batas sibuk ({fmt(threshold)})", "color": ACCENT_AMBER} if (threshold is not None and threshold > 0) else None
        danger_p = {"y": float(threshold), "label": "Zona Padat", "color": "rgba(225, 29, 72, 0.055)"} if (threshold is not None and threshold > 0) else None
        render_smooth_spline(
            title=f"Perkiraan 24 Jam — {clean_station_name(names.get(sid, sid), 30)} ({day:%d %b %Y})",
            x_labels=[f"{h:02d}.00" for h in range(24)],
            series=pred_series,
            height=485,
            value_suffix=" penumpang",
            hline=hline_p,
            danger_above=danger_p,
            pin_index=int(hour),
            pin_series_idx=0,
            x_tick_step=3,
        )

    m = art["metrics"]
    with st.expander("Detail teknis model prediksi & akurasi"):
        st.markdown(
            f"- **Model:** `HistGradientBoostingRegressor` (loss Poisson) · **Data latih:** {art['data_start']:%d %b %Y} – {art['data_end']:%d %b %Y}\n"
            f"- **Evaluasi ({m['holdout_days']} hari holdout):** MAE **{m['mae']:.1f}** (baseline {m['baseline_profile_mae']:.1f}), "
            f"R² = **{m['r2']:.3f}**"
            + (f", F1 jam padat (P80) = **{m['peak_f1']:.3f}**" if "peak_f1" in m else "")
        )


# ---------------------------------------------------------------------------
# TAB 6: STATUS SISTEM
# ---------------------------------------------------------------------------
def pipeline_status(s: str) -> None:
    runs = query(
        f"SELECT status, started_at, finished_at, {SOURCES[s]['runs']} FROM {s}.pipeline_run "
        "ORDER BY started_at DESC LIMIT 10"
    )
    rule = SOURCES[s]["rule"]
    quality = query(
        f"SELECT to_char(month, 'YYYY-MM') AS bulan, {rule} AS tag, rows FROM {s}.quality_month "
        f"WHERE rows > 0 ORDER BY month, {rule}"
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    if not runs.empty:
        latest = runs.iloc[0]
        ts = pd.Timestamp(latest["started_at"]).tz_convert(NY_TZ) if pd.notna(latest["started_at"]) else None
        with c1:
            kpi_card("Status Terakhir", str(latest["status"]).upper(), "Pipeline aktif", "up")
        with c2:
            kpi_card("Waktu Update", f"{ts:%d %b %H.%M}" if ts is not None else "–", "Waktu New York")
    else:
        with c1:
            kpi_card("Status Terakhir", "–")
        with c2:
            kpi_card("Waktu Update", "–")
    with c3:
        kpi_card("Kualitas Data", "Bersih (0)" if quality.empty else f"{len(quality)} temuan",
                 "Pemeriksaan bulanan", "up" if quality.empty else "warn")

    st.markdown('<div class="section-kicker" style="margin-top:0.6rem;">Riwayat Pembaruan</div>', unsafe_allow_html=True)
    st.dataframe(runs, hide_index=True, width="stretch")

    st.markdown('<div class="section-kicker" style="margin-top:0.9rem;">Kualitas Data per Bulan</div>', unsafe_allow_html=True)
    if quality.empty:
        pill("Tidak ada pelanggaran kualitas data.", tone="ok")
    else:
        st.dataframe(quality.pivot(index="bulan", columns="tag", values="rows").fillna(0).astype(int), width="stretch")

    with st.expander("Penjelasan aturan kualitas data"):
        st.markdown(
            "- `negative_transfers` & `station_mode_mismatch`: diperbaiki otomatis.\n"
            "- `dst_transition_hour`: ditandai saja (perubahan jam musim panas AS).\n"
            "- Pelanggaran berat menghentikan run agar dashboard tetap memakai data valid terakhir."
        )


# ---------------------------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------------------------
inject_css()

tables = schema_tables()
available = [s for s in SOURCES if REQUIRED <= tables.get(s, set())]
if not available:
    st.error("Tidak ada sumber data yang dapat dibaca dari PostgreSQL.")
    st.stop()

wanted = st.query_params.get("sumber", "public")
default_idx = available.index(wanted) if wanted in available else 0

with st.sidebar:
    st.header("Pengaturan")
    if len(available) > 1:
        source = st.radio(
            "Sumber data",
            available,
            index=default_idx,
            format_func=lambda s: SOURCES[s]["label"],
        )
    else:
        source = available[0]
        st.caption(f"Sumber aktif: **{SOURCES[source]['label']}**")
    st.query_params["sumber"] = source

    last_run = query(f"SELECT max(started_at) FROM {source}.pipeline_run WHERE status = 'success'").iloc[0, 0]
    if pd.notna(last_run):
        st.caption(f"Update terakhir: {pd.Timestamp(last_run).tz_convert('UTC'):%d %b %Y, %H.%M} UTC")
    st.divider()
    st.caption("MTA NYC Open Data & GTFS-RT\nKelompok Smile · Big Data TK47G06")

st.markdown(
    '<div class="hero-title">Dashboard Subway NYC</div>'
    '<div class="hero-sub">Pantauan penumpang, keterlambatan, dan perkiraan jam sibuk Subway New York City.</div>',
    unsafe_allow_html=True,
)

TAB_NAMES = ["Ringkasan", "Kawasan & Stasiun", "Pola Jam", "Keterlambatan", "Prediksi", "Status Sistem"]
active_tab = st.pills(
    "Navigasi",
    TAB_NAMES,
    default=TAB_NAMES[0],
    required=True,
    label_visibility="collapsed",
    key="main_nav_tab",
) or TAB_NAMES[0]

st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)

if active_tab == "Ringkasan":
    cockpit_overview(source, tables)
elif active_tab == "Kawasan & Stasiun":
    stations_explorer(source, tables[source], tables)
elif active_tab == "Pola Jam":
    hourly_patterns(source)
elif active_tab == "Keterlambatan":
    delays(source, tables)
elif active_tab == "Prediksi":
    prediction(source, tables)
else:
    pipeline_status(source)
