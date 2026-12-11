"""Dashboard Subway NYC: ridership patterns, stations, hourly patterns, real-time GTFS delays,
ridership prediction with peak-hour status, and pipeline status.

Reads only from PostgreSQL with a read-only account (libpq environment variables PGHOST, PGUSER, ...).
The viewer picks the data source: the daily pipeline (schema public), the Week 10 ETL notebook (schema etl),
or the Week 11 ELT notebook (schema elt). The read-only account needs USAGE and SELECT on each schema.
Run: streamlit run streamlit_app.py
"""
from __future__ import annotations

import datetime as dt
import io
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.cluster import KMeans

st.set_page_config(page_title="Dashboard Subway NYC", page_icon="🚇", layout="wide")
NY_TZ = ZoneInfo("America/New_York")
DAY_NAMES = {1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis", 5: "Jumat", 6: "Sabtu", 7: "Minggu"}
DIRECTION_NAMES = {"N": "Utara (N)", "S": "Selatan (S)"}
COLORS = {"OMNY": "#1EA185", "MetroCard": "#F29B26", "weekday": "#445469", "weekend": "#BD392F"}
CLUSTER_NAMES = {0: "Commercial core", 1: "Mixed and transfer hubs", 2: "Residential"}
CLUSTER_COLORS = {
    "Commercial core": "#2B6CB0",
    "Mixed and transfer hubs": "#F29B26",
    "Residential": "#1EA185",
}
DIRECTION_COLORS = {"Utara (N)": "#445469", "Selatan (S)": "#BD392F"}

# Data sources, keyed by schema. Schema names are only ever taken from these keys, never from user input.
# The run log and quality tables use slightly different column names in each pipeline.
SOURCES = {
    "public": {"label": "Pipeline harian (ELT)", "about": "pipeline ELT harian kelompok (CronJob mta-batch-elt)",
               "runs": "days_fetched, rows_fetched, coalesce(message, months_built) AS keterangan", "rule": "tag"},
    "etl": {"label": "Tugas Minggu 10 · ETL", "about": "notebook ETL Tugas Minggu 10",
            "runs": "stage, days_extracted, rows_extracted, coalesce(message, months_loaded) AS keterangan", "rule": "rule"},
    "elt": {"label": "Tugas Minggu 11 · ELT", "about": "notebook ELT Tugas Minggu 11",
            "runs": "stage, days_extracted, rows_extracted, files_loaded, "
                    "coalesce(message, months_transformed) AS keterangan", "rule": "rule"},
}
REQUIRED = {"dim_station", "fact_ridership_daily_station", "fact_ridership_hourly", "pipeline_run", "quality_month"}
GTFS_REQUIRED = {"gtfs_delay_minute", "gtfs_delay_hourly"}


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
    """Readable tables of each source schema for the current database account."""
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


def fmt_delay(seconds: float) -> str:
    if pd.isna(seconds):
        return "–"
    if abs(seconds) >= 120:
        return f"{seconds / 60:+.1f} mnt".replace(".", ",")
    return f"{seconds:+.0f} dtk"


@st.cache_data(ttl=3600, show_spinner=False)
def _clusters_from_profile() -> pd.DataFrame:
    """Fallback K-Means (k=3) from public.mart_station_hour_profile when mart_station_cluster is empty."""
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
    k = min(len(CLUSTER_NAMES), len(piv))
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
        "cluster_name": [CLUSTER_NAMES.get(c, f"Cluster {c}") for c in cids],
        "morning_share": morning.to_numpy(),
        "evening_share": evening.to_numpy(),
        "weekend_ratio": weekend_ratio.to_numpy(),
        "peak_threshold": np.nan,
    })


def load_station_clusters(all_tables: dict[str, set[str]]) -> tuple[pd.DataFrame, str]:
    """Load station clusters from public.mart_station_cluster, falling back to mart_station_hour_profile."""
    pub = all_tables.get("public", set())
    if "mart_station_cluster" in pub:
        df = query(
            "SELECT station_complex_id, cluster_id, cluster_name, morning_share, evening_share, "
            "weekend_ratio, peak_threshold FROM public.mart_station_cluster"
        )
        if not df.empty:
            return df, "mart_station_cluster (job pelatihan mingguan)"
    if "mart_station_hour_profile" in pub:
        df = _clusters_from_profile()
        if not df.empty:
            return df, "K-Means langsung dari mart_station_hour_profile"
    return pd.DataFrame(), ""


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


def overview(s: str) -> None:
    daily = query("SELECT day, sum(ridership)::bigint AS total, sum(omny_ridership)::bigint AS omny "
                  f"FROM {s}.fact_ridership_daily_station GROUP BY day ORDER BY day")
    daily["day"] = pd.to_datetime(daily["day"])
    last = daily["day"].max()
    week = daily[daily["day"] > last - pd.Timedelta(days=7)]["total"].sum()
    prev = daily[(daily["day"] <= last - pd.Timedelta(days=7)) & (daily["day"] > last - pd.Timedelta(days=14))]["total"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data terakhir", f"{last:%d %b %Y}")
    c2.metric("Penumpang 7 hari terakhir", fmt(week), f"{(week / prev - 1) * 100:+.1f}% dari minggu sebelumnya" if prev else None)
    c3.metric("Rata-rata per hari (30 hari)", fmt(daily.tail(30)["total"].mean()))
    c4.metric("Pangsa OMNY (30 hari)", f"{daily.tail(30)['omny'].sum() / daily.tail(30)['total'].sum() * 100:.1f}%")

    start, end = st.slider("Rentang tanggal", min_value=daily["day"].min().date(), max_value=last.date(),
                           value=(max(daily["day"].min().date(), last.date() - dt.timedelta(days=180)), last.date()),
                           format="DD MMM YYYY", key=f"range_{s}")
    view = daily[(daily["day"].dt.date >= start) & (daily["day"].dt.date <= end)].copy()
    view["MetroCard"] = view["total"] - view["omny"]
    long = view.rename(columns={"omny": "OMNY"}).melt("day", ["OMNY", "MetroCard"], var_name="Metode", value_name="Penumpang")
    fig = px.area(long, x="day", y="Penumpang", color="Metode", color_discrete_map=COLORS,
                  labels={"day": "Tanggal"}, title="Penumpang harian menurut metode pembayaran")
    fig.update_layout(hovermode="x unified", legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def stations(s: str, tables: set[str], all_tables: dict[str, set[str]]) -> None:
    data = query(
        "SELECT s.station_complex_id, s.station_complex, s.borough, s.latitude, s.longitude, "
        f"avg(d.ridership)::double precision AS rata_harian FROM {s}.dim_station s JOIN {s}.fact_ridership_daily_station d "
        f"USING (station_complex_id) WHERE d.day > (SELECT max(day) - 30 FROM {s}.fact_ridership_daily_station) "
        "GROUP BY s.station_complex_id, s.station_complex, s.borough, s.latitude, s.longitude "
        "ORDER BY rata_harian DESC")
    clusters, cluster_src = load_station_clusters(all_tables)
    has_clusters = not clusters.empty
    if has_clusters:
        data = data.merge(clusters, on="station_complex_id", how="left")
        data["cluster_name"] = data["cluster_name"].fillna("Lainnya")
        c_mode, c_filter = st.columns([2, 3])
        color_mode = c_mode.radio(
            "Warna peta menurut", ["Rata-rata penumpang", "Klaster profil (K-Means)"],
            horizontal=True, key=f"map_color_{s}",
        )
        cluster_opts = [name for name in CLUSTER_NAMES.values() if name in set(data["cluster_name"])]
        picked = c_filter.multiselect("Filter klaster stasiun", cluster_opts, default=cluster_opts, key=f"cluster_filter_{s}")
        view = data[data["cluster_name"].isin(picked)] if picked else data
    else:
        color_mode = "Rata-rata penumpang"
        view = data

    left, right = st.columns([3, 2])
    with left:
        if has_clusters and color_mode == "Klaster profil (K-Means)":
            fig = px.scatter_map(
                view, lat="latitude", lon="longitude", size="rata_harian", color="cluster_name",
                color_discrete_map=CLUSTER_COLORS, hover_name="station_complex",
                hover_data={"borough": True, "rata_harian": ":,.0f", "cluster_name": True,
                            "latitude": False, "longitude": False},
                size_max=28, zoom=9.6, height=560,
                center={"lat": float(view["latitude"].mean()), "lon": float(view["longitude"].mean())},
                map_style="carto-positron", title="Segmentasi klaster profil stasiun (K-Means, k = 3)",
            )
            fig.update_layout(legend_title_text="Klaster")
        else:
            fig = px.scatter_map(
                view, lat="latitude", lon="longitude", size="rata_harian", color="rata_harian",
                hover_name="station_complex", hover_data={"borough": True, "rata_harian": ":,.0f",
                                                          "latitude": False, "longitude": False},
                color_continuous_scale="OrRd", size_max=28, zoom=9.6, height=560,
                center={"lat": float(view["latitude"].mean()), "lon": float(view["longitude"].mean())},
                map_style="carto-positron", title="Rata-rata penumpang harian per kompleks stasiun (30 hari)",
            )
            fig.update_layout(coloraxis_colorbar_title="Penumpang")
        st.plotly_chart(fig, width="stretch")
    with right:
        top = view.head(15).iloc[::-1]
        if has_clusters and color_mode == "Klaster profil (K-Means)":
            fig = px.bar(top, x="rata_harian", y="station_complex", color="cluster_name",
                         color_discrete_map=CLUSTER_COLORS, orientation="h", title="15 stasiun tersibuk",
                         labels={"rata_harian": "Rata-rata harian", "station_complex": "", "cluster_name": "Klaster"})
        else:
            fig = px.bar(top, x="rata_harian", y="station_complex", orientation="h", title="15 stasiun tersibuk",
                         labels={"rata_harian": "Rata-rata harian", "station_complex": ""}, color_discrete_sequence=["#BD392F"])
        st.plotly_chart(fig, width="stretch")

    if has_clusters:
        summary = (
            data[data["cluster_name"].isin(CLUSTER_NAMES.values())]
            .groupby(["cluster_id", "cluster_name"], as_index=False)
            .agg(
                stasiun=("station_complex_id", "count"),
                rata_harian=("rata_harian", "mean"),
                porsi_pagi=("morning_share", "mean"),
                porsi_sore=("evening_share", "mean"),
                rasio_akhir_pekan=("weekend_ratio", "mean"),
            )
            .sort_values("cluster_id")
        )
        with st.expander("Ringkasan 3 klaster profil stasiun (K-Means)", expanded=False):
            disp = summary[["cluster_name", "stasiun", "rata_harian", "porsi_pagi", "porsi_sore", "rasio_akhir_pekan"]].copy()
            disp.columns = ["Klaster", "Jumlah stasiun", "Rata-rata/hari", "Porsi pagi 06–09 (%)", "Porsi sore 16–19 (%)", "Rasio akhir pekan (%)"]
            disp["Rata-rata/hari"] = disp["Rata-rata/hari"].map(fmt)
            for col in ("Porsi pagi 06–09 (%)", "Porsi sore 16–19 (%)", "Rasio akhir pekan (%)"):
                disp[col] = disp[col].map(lambda v: f"{v:.1f}%")
            st.dataframe(disp, hide_index=True, width="stretch")
            st.caption(f"Sumber klaster: {cluster_src}. Dikelompokkan dari porsi 48 jam (hari kerja & akhir pekan).")

    choice = st.selectbox("Pilih stasiun", view["station_complex"] + " · " + view["borough"], index=0, key=f"station_{s}")
    chosen = view.loc[(view["station_complex"] + " · " + view["borough"]) == choice].iloc[0]
    sid = chosen["station_complex_id"]
    if has_clusters and chosen["cluster_name"] in CLUSTER_NAMES.values():
        st.caption(
            f"Klaster stasiun: **{chosen['cluster_name']}** · porsi pagi (06–09) {chosen['morning_share']:.1f}% · "
            f"porsi sore (16–19) {chosen['evening_share']:.1f}% · rasio akhir pekan {chosen['weekend_ratio']:.1f}%."
        )
    a, b = st.columns(2)
    if "mart_station_hour_profile" in tables:
        profile = query(f"SELECT day_type, hour_of_day, mean_ridership FROM {s}.mart_station_hour_profile "
                        "WHERE station_complex_id = %s ORDER BY hour_of_day", (sid,))
        fig = px.line(profile, x="hour_of_day", y="mean_ridership", color="day_type", markers=True,
                      color_discrete_map=COLORS, title="Profil per jam (rata-rata seluruh data)",
                      labels={"hour_of_day": "Jam", "mean_ridership": "Rata-rata penumpang", "day_type": ""})
        a.plotly_chart(fig, width="stretch")
    else:
        # The notebook pipelines keep hourly facts for the whole network only, so the station profile is per weekday.
        profile = query("SELECT extract(isodow FROM day)::int AS dow, avg(ridership)::double precision AS mean_ridership "
                        f"FROM {s}.fact_ridership_daily_station WHERE station_complex_id = %s GROUP BY 1 ORDER BY 1", (sid,))
        profile["hari"] = profile["dow"].map(DAY_NAMES)
        fig = px.bar(profile, x="hari", y="mean_ridership", title="Profil per hari (rata-rata seluruh data)",
                     labels={"hari": "", "mean_ridership": "Rata-rata penumpang"}, color_discrete_sequence=["#445469"])
        a.plotly_chart(fig, width="stretch")
        a.caption("Profil per jam tiap stasiun hanya disimpan pipeline harian; sumber ini menyimpan fakta per jam "
                  "untuk seluruh jaringan (tab Pola jam).")
    series = query(f"SELECT day, ridership FROM {s}.fact_ridership_daily_station WHERE station_complex_id = %s ORDER BY day",
                   (sid,))
    fig = px.line(series, x="day", y="ridership", title="Penumpang harian", labels={"day": "Tanggal", "ridership": "Penumpang"},
                  color_discrete_sequence=["#445469"])
    b.plotly_chart(fig, width="stretch")


def hourly_patterns(s: str) -> None:
    weeks = st.select_slider("Periode", options=[4, 8, 13, 26, 52], value=8, format_func=lambda w: f"{w} minggu terakhir")
    heat = query(
        f"WITH h AS (SELECT hour, sum(ridership) AS r FROM {s}.fact_ridership_hourly "
        f"WHERE hour > (SELECT max(hour) FROM {s}.fact_ridership_hourly) - make_interval(weeks => %s) GROUP BY hour) "
        "SELECT extract(isodow FROM hour)::int AS dow, extract(hour FROM hour)::int AS jam, avg(r)::double precision AS r "
        "FROM h GROUP BY 1, 2 ORDER BY 1, 2", (weeks,))
    grid = heat.pivot(index="dow", columns="jam", values="r").rename(index=DAY_NAMES)
    fig = px.imshow(grid, aspect="auto", color_continuous_scale="OrRd", labels={"x": "Jam", "y": "", "color": "Penumpang"},
                    title="Rata-rata penumpang seluruh jaringan per jam dan hari")
    st.plotly_chart(fig, width="stretch")
    st.caption("Jam sibuk pagi dan sore di hari kerja terlihat jelas; akhir pekan lebih landai dan bergeser ke siang.")


def delays(s: str, all_tables: dict[str, set[str]]) -> None:
    gtfs_s = resolve_gtfs_schema(s, all_tables)
    if gtfs_s is None:
        st.info("Data keterlambatan kereta (GTFS-RT) belum tersedia di PostgreSQL "
                "(membutuhkan tabel `gtfs_delay_minute` dan `gtfs_delay_hourly`).")
        return

    bounds = query(f"SELECT min(minute) AS first_m, max(minute) AS last_m, count(*) AS n FROM {gtfs_s}.gtfs_delay_minute")
    if bounds.empty or pd.isna(bounds.iloc[0]["last_m"]):
        st.info(f"Tabel `{gtfs_s}.gtfs_delay_minute` masih kosong.")
        return

    last_m = pd.Timestamp(bounds.iloc[0]["last_m"])
    if gtfs_s != s:
        st.caption(f"Skema `{s}` hanya memuat data batch ridership; data streaming GTFS-RT di bawah dibaca dari skema `{gtfs_s}`.")

    c_win, c_route = st.columns([2, 2])
    window_hours = c_win.select_slider(
        "Rentang waktu (dari data terakhir)", options=[1, 6, 24, 72, 168], value=24,
        format_func=lambda h: f"{h} jam terakhir" if h < 48 else f"{h // 24} hari terakhir",
        key=f"delay_win_{s}",
    )
    route_rows = query(
        f"SELECT DISTINCT route_id FROM {gtfs_s}.gtfs_delay_minute "
        f"WHERE minute > (SELECT max(minute) FROM {gtfs_s}.gtfs_delay_minute) - make_interval(hours => %s) "
        "ORDER BY route_id",
        (window_hours,),
    )
    route_choice = c_route.selectbox(
        "Filter rute", ["Semua rute"] + route_rows["route_id"].tolist(), index=0, key=f"delay_route_{s}",
    )

    route_where = " AND route_id = %s" if route_choice != "Semua rute" else ""
    params = (window_hours, route_choice) if route_choice != "Semua rute" else (window_hours,)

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
    worst = by_route[by_route["d_obs"] >= 10].head(1) if len(by_route[by_route["d_obs"] >= 10]) else by_route.head(1)

    m1, m2, m3, m4 = st.columns(4)
    last_ny = last_m.tz_convert(NY_TZ)
    m1.metric("Data terakhir (NY)", f"{last_ny:%d %b %H.%M}", f"Tahun {last_ny:%Y}")
    m2.metric("Rata-rata keterlambatan", fmt_delay(avg_delay))
    m3.metric("Kereta terlambat (> 5 mnt)", f"{late_pct:.1f}%", f"{fmt(summary['d_obs'] or 0)} observasi cocok jadwal")
    if not worst.empty:
        m4.metric("Rute paling terlambat", f"Rute {worst.iloc[0]['route_id']}", fmt_delay(worst.iloc[0]["avg_delay_s"]))
    else:
        m4.metric("Rute paling terlambat", "–")

    # Bucket granularity adapts to window length so the trend chart stays legible.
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
        fig = px.line(
            trend, x="waktu_ny", y="avg_delay_s", color="Arah", color_discrete_map=DIRECTION_COLORS,
            labels={"waktu_ny": "Waktu (New York)", "avg_delay_s": "Rata-rata keterlambatan (detik)"},
            title=f"Tren keterlambatan kereta ({route_choice})",
        )
        fig.add_hline(y=0, line_dash="dot", line_color="#8D98A9")
        if trend["avg_delay_s"].max() >= 200:
            fig.add_hline(y=300, line_dash="dash", line_color="#BD392F", annotation_text="Batas terlambat (5 mnt)")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    if not by_route.empty:
        by_route["pct_late"] = 100.0 * by_route["late_obs"] / by_route["d_obs"]
        fig = px.bar(
            by_route.iloc[::-1], x="avg_delay_s", y="route_id", color="pct_late",
            color_continuous_scale="OrRd", orientation="h", height=max(360, min(680, len(by_route) * 28)),
            hover_data={"d_obs": ":,", "pct_late": ":.1f", "max_delay_s": ":.0f"},
            labels={"avg_delay_s": "Rata-rata keterlambatan (detik)", "route_id": "Rute", "pct_late": "% telat >5 mnt"},
            title="Perbandingan rata-rata keterlambatan per rute",
        )
        fig.update_yaxes(type="category")
        st.plotly_chart(fig, width="stretch")

    bridge = has_gtfs_bridge(all_tables)
    left, right = st.columns(2)
    with left:
        if bridge:
            stops = query(
                f"SELECT coalesce(m.stop_name, h.stop_id) AS stasiun, "
                f"coalesce(m.display_name, h.stop_id) AS nama_lengkap, "
                f"sum(h.delay_observations)::bigint AS d_obs, "
                f"sum(h.sum_delay_s) / sum(h.delay_observations) AS avg_delay_s "
                f"FROM {gtfs_s}.gtfs_delay_hourly h "
                "LEFT JOIN public.dim_gtfs_stop m ON m.stop_id = h.stop_id "
                f"WHERE h.hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                "GROUP BY 1, 2 HAVING sum(h.delay_observations) >= 5 ORDER BY avg_delay_s DESC LIMIT 15",
                params,
            )
        else:
            stops = query(
                f"SELECT stop_id AS stasiun, stop_id AS nama_lengkap, sum(delay_observations)::bigint AS d_obs, "
                f"sum(sum_delay_s) / sum(delay_observations) AS avg_delay_s "
                f"FROM {gtfs_s}.gtfs_delay_hourly "
                f"WHERE hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                "GROUP BY 1, 2 HAVING sum(delay_observations) >= 5 ORDER BY avg_delay_s DESC LIMIT 15",
                params,
            )
        if not stops.empty:
            stops["label"] = stops["stasiun"].map(lambda t: t if len(t) <= 30 else t[:29] + "…")
            fig = px.bar(
                stops.iloc[::-1], x="avg_delay_s", y="label", orientation="h",
                hover_name="nama_lengkap", hover_data={"label": False, "d_obs": ":,", "avg_delay_s": ":.1f"},
                color_discrete_sequence=["#BD392F"],
                labels={"avg_delay_s": "Rata-rata keterlambatan (detik)", "label": ""},
                title="15 stasiun dengan rata-rata keterlambatan tertinggi",
            )
            fig.update_yaxes(type="category")
            fig.update_layout(margin=dict(r=20))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Belum cukup observasi per stasiun pada rentang waktu yang dipilih.")

    with right:
        if bridge:
            corr = query(
                f"WITH d AS ("
                f"  SELECT m.station_complex_id, sum(h.delay_observations)::bigint AS d_obs, "
                f"  sum(h.sum_delay_s) / sum(h.delay_observations) AS avg_delay_s "
                f"  FROM {gtfs_s}.gtfs_delay_hourly h "
                f"  JOIN public.dim_gtfs_stop m ON m.stop_id = h.stop_id "
                f"  WHERE h.hour > (SELECT max(hour) FROM {gtfs_s}.gtfs_delay_hourly) - make_interval(hours => %s){route_where} "
                f"  GROUP BY 1 HAVING sum(h.delay_observations) >= 5"
                f"), r AS ("
                f"  SELECT station_complex_id, avg(ridership)::double precision AS rata_harian "
                f"  FROM {s}.fact_ridership_daily_station "
                f"  WHERE day > (SELECT max(day) - 30 FROM {s}.fact_ridership_daily_station) "
                f"  GROUP BY 1"
                f") "
                f"SELECT st.station_complex, st.borough, r.rata_harian, d.avg_delay_s, d.d_obs "
                f"FROM d JOIN r USING (station_complex_id) JOIN {s}.dim_station st USING (station_complex_id)",
                params,
            )
            if len(corr) >= 3:
                pearson = corr["rata_harian"].corr(corr["avg_delay_s"])
                fig = px.scatter(
                    corr, x="rata_harian", y="avg_delay_s", color="borough", size="d_obs",
                    hover_name="station_complex",
                    hover_data={"rata_harian": ":,.0f", "avg_delay_s": ":.1f", "d_obs": ":,"},
                    labels={"rata_harian": "Rata-rata penumpang/hari (30 hari)",
                            "avg_delay_s": "Rata-rata keterlambatan (detik)", "borough": "Borough"},
                    title="Korelasi kepadatan penumpang vs keterlambatan kereta",
                )
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    f"Digabung melalui jembatan `public.dim_gtfs_stop` ({len(corr)} kompleks stasiun cocok; "
                    f"korelasi Pearson r = {pearson:+.3f}). Nilai positif berarti stasiun lebih ramai cenderung lebih terlambat."
                )
            else:
                st.info("Data stasiun yang cocok antara keterlambatan GTFS-RT dan penumpang belum mencukupi untuk korelasi.")
        else:
            st.info(
                "Tabel jembatan `public.dim_gtfs_stop` (pemetaan GTFS `stop_id` ↔ `station_complex_id`) belum terisi. "
                "Jalankan pipeline harian (`mta-batch-elt`) sekali untuk menampilkan nama stasiun asli dan grafik korelasi "
                "kepadatan penumpang vs keterlambatan kereta."
            )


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
        st.info("Model belum tersedia. Model dilatih mingguan dari data silver oleh job pelatihan.")
        return
    if s != "public":
        st.caption("Model prediksi dilatih mingguan dari data silver pipeline harian, sehingga sama untuk semua sumber data.")
    names = art["station_names"]
    options = sorted(art["station_mean"].index, key=lambda sid: names.get(sid, sid))
    c1, c2, c3 = st.columns([3, 2, 2])
    sid = c1.selectbox("Stasiun", options, format_func=lambda sid: names.get(sid, sid))
    day = c2.date_input("Tanggal", value=art["data_end"].date() + dt.timedelta(days=1))
    hour = c3.slider("Jam", 0, 23, 8)

    hours = pd.DataFrame({"hour": range(24)})
    holidays = USFederalHolidayCalendar().holidays(pd.Timestamp(day), pd.Timestamp(day))
    dow = pd.Timestamp(day).isoweekday()
    day_type = "weekend" if dow >= 6 else "weekday"
    x = pd.DataFrame({
        "station_mean": art["station_mean"][sid],
        "profile_mean": [art["profile"].get((sid, day_type, h), np.nan) for h in hours["hour"]],
        "hour": hours["hour"], "dow": dow, "month": day.month, "is_holiday": int(len(holidays) > 0),
    })[art["features"]]
    hours["Prediksi model"] = np.clip(art["model"].predict(x), 0, None)
    hours["Rata-rata profil"] = x["profile_mean"]

    cluster_df, _ = load_station_clusters(all_tables)
    threshold = _station_peak_threshold(art, sid, cluster_df)
    pred_hour = float(hours.loc[hour, "Prediksi model"])
    cluster_name = art.get("station_cluster", {}).get(sid)
    if not cluster_name and not cluster_df.empty and sid in set(cluster_df["station_complex_id"]):
        cluster_name = str(cluster_df.loc[cluster_df["station_complex_id"] == sid, "cluster_name"].iloc[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Prediksi pukul {hour:02d}.00", fmt(pred_hour) + " penumpang")
    if threshold is not None and threshold > 0:
        is_peak = pred_hour >= threshold
        diff_pct = (pred_hour / threshold - 1.0) * 100.0
        m2.metric(
            "Status kepadatan",
            "Jam Padat" if is_peak else "Normal",
            f"{diff_pct:+.0f}% dari ambang P80 ({fmt(threshold)})",
            delta_color="inverse" if is_peak else "normal",
        )
    else:
        m2.metric("Status kepadatan", "–")
    m3.metric("Total prediksi sehari", fmt(hours["Prediksi model"].sum()))
    day_label = f"{DAY_NAMES[dow]}{' (libur AS)' if len(holidays) else ''}"
    m4.metric("Hari", day_label, cluster_name if cluster_name else None)

    long = hours.melt("hour", ["Prediksi model", "Rata-rata profil"], var_name="Seri", value_name="Penumpang")
    fig = px.line(long, x="hour", y="Penumpang", color="Seri", markers=True, labels={"hour": "Jam"},
                  color_discrete_sequence=["#BD392F", "#8D98A9"], title=f"Prediksi per jam, {names.get(sid, sid)}, {day:%d %b %Y}")
    fig.add_vline(x=hour, line_dash="dot", line_color="#445469")
    if threshold is not None and threshold > 0:
        fig.add_hline(y=threshold, line_dash="dash", line_color="#F29B26",
                      annotation_text=f"Ambang jam padat P80 ({fmt(threshold)})")
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, width="stretch")

    if threshold is not None and threshold > 0:
        peak_hrs = hours.loc[hours["Prediksi model"] >= threshold, "hour"].tolist()
        if peak_hrs:
            st.caption("Jam diperkirakan padat pada tanggal ini: " + ", ".join(f"{h:02d}.00" for h in peak_hrs) + ".")
        else:
            st.caption("Tidak ada jam yang melewati ambang jam padat (P80) pada tanggal ini.")

    m = art["metrics"]
    peak_note = f", F1 jam padat {m['peak_f1']:.3f}" if "peak_f1" in m else ""
    st.caption(f"Model: HistGradientBoosting (loss Poisson) dari data silver {art['data_start']:%d %b %Y} sampai "
               f"{art['data_end']:%d %b %Y}. Uji pada {m['holdout_days']} hari terakhir: MAE {m['mae']:.1f} penumpang per jam "
               f"per stasiun (rata-rata profil saja: {m['baseline_profile_mae']:.1f}), R² {m['r2']:.3f}{peak_note}.")


def pipeline_status(s: str) -> None:
    runs = query(f"SELECT status, started_at, finished_at, {SOURCES[s]['runs']} FROM {s}.pipeline_run "
                 "ORDER BY started_at DESC LIMIT 10")
    st.subheader("Run terakhir")
    st.dataframe(runs, hide_index=True, width="stretch")
    rule = SOURCES[s]["rule"]
    quality = query(f"SELECT to_char(month, 'YYYY-MM') AS bulan, {rule} AS tag, rows FROM {s}.quality_month "
                    f"WHERE rows > 0 ORDER BY month, {rule}")
    st.subheader("Temuan kualitas data per bulan")
    if quality.empty:
        st.info("Tidak ada temuan kualitas data pada sumber ini.")
    else:
        st.dataframe(quality.pivot(index="bulan", columns="tag", values="rows").fillna(0).astype(int), width="stretch")
    st.caption("negative_transfers dan station_mode_mismatch diperbaiki otomatis; dst_transition_hour hanya ditandai. "
               "Aturan lain menghentikan run bila dilanggar sehingga dashboard tetap memakai data terakhir yang valid.")


st.title("Dashboard Subway NYC")
tables = schema_tables()
available = [s for s in SOURCES if REQUIRED <= tables.get(s, set())]
if not available:
    st.error("Tidak ada sumber data yang dapat dibaca.")
    st.stop()
wanted = st.query_params.get("sumber", "public")
source = st.radio("Sumber data", available, index=available.index(wanted) if wanted in available else 0,
                  format_func=lambda s: SOURCES[s]["label"], horizontal=True)
st.query_params["sumber"] = source
last_run = query(f"SELECT max(started_at) FROM {source}.pipeline_run WHERE status = 'success'").iloc[0, 0]
note = "" if source == "public" or pd.isna(last_run) else (
    f" Skema `{source}` berisi hasil run terakhir notebook ({pd.Timestamp(last_run).tz_convert('UTC'):%d %b %Y %H.%M} UTC) "
    "dan tidak diperbarui otomatis.")
st.caption(f"Data MTA Subway Hourly Ridership (data.ny.gov) & GTFS-Realtime, diolah {SOURCES[source]['about']} · kelompok Smile · "
           f"Big Data TK47G06.{note}")
tabs = st.tabs(["Ringkasan", "Stasiun", "Pola jam", "Keterlambatan (Real-Time)", "Prediksi", "Pipeline"])
with tabs[0]:
    overview(source)
with tabs[1]:
    stations(source, tables[source], tables)
with tabs[2]:
    hourly_patterns(source)
with tabs[3]:
    delays(source, tables)
with tabs[4]:
    prediction(source, tables)
with tabs[5]:
    pipeline_status(source)
