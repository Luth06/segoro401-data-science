"""
app.py
Dasbor Analitik & Smart Stock Advisor — Aplikasi Kasir Pintar Warung Kopi Segoro 401
Tim A26-CS253 (SBY ON TOP) | Data Science (Dian Faradis & Muhammad Zulham Nur Zacky)
"""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dasbor Analitik — Warkop Segoro 401 (Simulasi)",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)


def fmt_rp(val: float) -> str:
    return f"Rp{val:,.0f}".replace(",", ".")


def resolve_file(folder: str, filename: str) -> Path | None:
    for candidate in [Path(folder) / filename, Path(filename)]:
        if candidate.exists():
            return candidate
    return None


# ==============================================================================
# 2. LOAD DATA BERSIH (CACHE AGAR RINGAN DI STREAMLIT CLOUD)
# ==============================================================================
@st.cache_data
def load_datasets():
    p_trx = resolve_file("data", "simulasi_transaksi_warkop_segoro401.csv")
    p_menu = resolve_file("data", "simulasi_master_menu_warkop_segoro401.csv")
    p_daily = resolve_file("data", "simulasi_agregasi_harian_ae_warkop_segoro401.csv")

    missing = [
        name for name, p in [
            ("simulasi_transaksi_warkop_segoro401.csv", p_trx),
            ("simulasi_master_menu_warkop_segoro401.csv", p_menu),
            ("simulasi_agregasi_harian_ae_warkop_segoro401.csv", p_daily),
        ] if p is None
    ]
    if missing:
        st.error(
            "File dataset CSV belum ditemukan di folder `data/`: "
            + ", ".join(missing)
            + ". Pastikan 3 file CSV hasil notebook v7 sudah dipindahkan ke folder `data/`."
        )
        st.stop()

    df_trx = pd.read_csv(p_trx, parse_dates=["datetime"])
    df_trx["order_date_dt"] = pd.to_datetime(df_trx["order_date"])

    df_menu = pd.read_csv(p_menu)

    df_daily = pd.read_csv(p_daily)
    df_daily["date_dt"] = pd.to_datetime(df_daily["date"])

    return df_trx, df_menu, df_daily


def build_inline_mock_ae(df_menu: pd.DataFrame, df_daily: pd.DataFrame) -> dict:
    """Bangun mock prediksi 3 hari secara lokal bila mock_ae_response.json belum dibuat."""
    last_date = df_daily["date_dt"].max()
    horizon_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 4)]
    recent_7d = (
        df_daily[df_daily["date_dt"] > (last_date - pd.Timedelta(days=7))]
        .groupby("menu_id", as_index=False)["daily_qty"]
        .mean()
        .rename(columns={"daily_qty": "avg7"})
    )
    merged = df_menu.merge(recent_7d, on="menu_id", how="left").sort_values("menu_id").reset_index(drop=True)
    multipliers = [0.25, 0.55, 1.0]
    recs = []
    for idx, row in merged.iterrows():
        avg_h = max(0.0, float(row["avg7"]))
        pred_d = round(avg_h, 1)
        pred_3d = round(pred_d * 3, 1)
        safe = int(row["safety_stock"])
        curr = max(0, int(round(int(row["initial_stock"]) * multipliers[idx % 3])))
        restock = int(max(0, math.ceil(pred_3d + safe - curr)))
        if curr <= safe or curr < pred_3d:
            risk = "KRITIS"
        elif curr < (pred_3d + safe):
            risk = "WASPADA"
        else:
            risk = "AMAN"
        recs.append({
            "menu_id": row["menu_id"],
            "menu_name": row["menu_name"],
            "category": row["category"],
            "unit": row["unit"],
            "unit_price": int(row["unit_price"]),
            "current_stock": curr,
            "safety_stock": safe,
            "predicted_3d_qty": pred_3d,
            "daily_forecast": [{"date": d, "predicted_qty": pred_d} for d in horizon_dates],
            "recommended_restock": restock,
            "risk_status": risk,
            "calculation_basis": f"max(0, ceil({pred_3d} + {safe} - {curr})) = {restock} {row['unit']}",
            "data_label": "simulasi",
        })
    return {
        "status": "success",
        "source_mode": "inline_fallback_baseline_ds",
        "data_label": "simulasi",
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "horizon_days": 3,
        "horizon_dates": horizon_dates,
        "recommendations": recs,
    }


def load_ae_payload(df_menu: pd.DataFrame, df_daily: pd.DataFrame, api_url: str) -> tuple[dict, str]:
    """Coba ambil prediksi dari FastAPI AE; bila kosong/gagal, jatuh ke mock lokal."""
    if api_url.strip():
        try:
            resp = requests.get(api_url.strip(), timeout=5)
            resp.raise_for_status()
            data = resp.json()
            if "recommendations" in data and isinstance(data["recommendations"], list):
                return data, f"Terhubung ke Live FastAPI AE ({api_url.strip()})"
            return build_inline_mock_ae(df_menu, df_daily), (
                "Respons API AE tidak memiliki field `recommendations`. Beralih ke mode fallback simulasi."
            )
        except Exception as err:
            p_mock = resolve_file("contracts", "mock_ae_response.json")
            fallback = json.loads(p_mock.read_text(encoding="utf-8")) if p_mock else build_inline_mock_ae(df_menu, df_daily)
            return fallback, f"Layanan API AE belum tersedia/timeout ({err}). Menampilkan mode fallback simulasi."

    p_mock = resolve_file("contracts", "mock_ae_response.json")
    if p_mock is not None:
        return json.loads(p_mock.read_text(encoding="utf-8")), "Mode Pra-Integrasi (contracts/mock_ae_response.json)"
    return build_inline_mock_ae(df_menu, df_daily), "Mode Fallback Baseline DS (Lokal)"


def buat_narasi_fallback(omzet: int, rata_omzet: float, porsi: int, ae_payload: dict) -> str:
    recs = ae_payload.get("recommendations", [])
    perlu = sorted(
        [r for r in recs if r.get("recommended_restock", 0) > 0],
        key=lambda x: (-x["recommended_restock"], x["menu_id"]),
    )
    kritis = sum(1 for r in recs if r.get("risk_status") == "KRITIS")
    waspada = sum(1 for r in recs if r.get("risk_status") == "WASPADA")

    baris = [
        f"- **{r['menu_name']} ({r['menu_id']})**: saran restok **{r['recommended_restock']} {r['unit']}** "
        f"(estimasi 3 hari: {r['predicted_3d_qty']}, stok aman: {r['safety_stock']}, stok saat ini: {r['current_stock']})"
        for r in perlu[:5]
    ]
    daftar_str = "\n".join(baris) if baris else "- Seluruh stok menu berada pada status AMAN."

    return (
        f"**[Mode Narasi Deterministik — Data Simulasi]**\n\n"
        f"1. **Kinerja Periode Terpilih:** Total omzet tercatat **{fmt_rp(omzet)}** "
        f"(rata-rata **{fmt_rp(rata_omzet)}/hari aktif**) dengan volume **{porsi:,} porsi/gelas**.\n"
        f"2. **Status Persediaan 3 Hari Ke Depan:** Dari {len(recs)} menu aktif, terdapat "
        f"**{kritis} menu KRITIS** dan **{waspada} menu WASPADA** ({len(perlu)} menu perlu restok).\n"
        f"3. **5 Prioritas Restok Teratas:**\n{daftar_str}\n\n"
        f"> *Catatan Keterbatasan:* Seluruh angka berasal dari data simulasi (jam operasional dataset publik "
        f"07.00–20.59) dan belum merepresentasikan transaksi riil Warung Kopi Segoro 401."
    )


# ==============================================================================
# 3. HEADER & BANNER PENANDA DATA SIMULASI (WAJIB PROJECT PLAN)
# ==============================================================================
df_trx, df_menu, df_daily = load_datasets()

st.title("☕ Dasbor Analitik — Warung Kopi Segoro 401")
st.caption("Capstone Project Asah 2026 · Tim A26-CS253 (SBY ON TOP) · Modul Data Science & Integrasi Analitik")

st.warning(
    "**MODE DATA SIMULASI (`data_label = 'simulasi'`):** Seluruh angka, grafik, dan estimasi stok pada dasbor ini "
    "berasal dari adaptasi *Coffee Shop Sales Dataset* (Kaggle) ke 30 menu riil Warung Kopi Segoro 401. "
    "Pola jam transaksi (07.00–20.59) bukan jam operasional malam aktual warkop dan **belum boleh dijadikan dasar "
    "pembelian stok riil** sebelum divalidasi dengan data transaksi asli UMKM."
)

# ==============================================================================
# 4. SIDEBAR FILTER INTERAKTIF & KONEKSI API AE
# ==============================================================================
with st.sidebar:
    st.header("Filter Analitik")
    min_date = df_trx["order_date_dt"].min().date()
    max_date = df_trx["order_date_dt"].max().date()

    date_range = st.date_input(
        "Rentang Tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d = end_d = date_range[0] if isinstance(date_range, tuple) else date_range

    kategori_opsi = ["Semua Kategori"] + sorted(df_trx["category"].unique().tolist())
    selected_cat = st.selectbox("Kategori Menu", kategori_opsi)

    if selected_cat == "Semua Kategori":
        menu_opsi = sorted(df_menu["menu_name"].unique().tolist())
    else:
        menu_opsi = sorted(df_menu.loc[df_menu["category"] == selected_cat, "menu_name"].unique().tolist())

    selected_menus = st.multiselect(
        "Filter Menu Spesifik (opsional)",
        options=menu_opsi,
        default=[],
        placeholder="Semua menu dalam kategori",
    )

    st.divider()
    st.subheader("Koneksi API Tim AE (Opsional)")
    api_url_input = st.text_input(
        "Endpoint FastAPI Smart Stock Advisor",
        value="",
        placeholder="https://api-ae-anda.onrender.com/api/v1/restock",
        help="Kosongkan selama API AE belum deploy; dasbor otomatis memakai kontrak mock simulasi.",
    )

# Terapkan filter pada transaksi & agregasi harian
mask_trx = (df_trx["order_date_dt"].dt.date >= start_d) & (df_trx["order_date_dt"].dt.date <= end_d)
mask_daily = (df_daily["date_dt"].dt.date >= start_d) & (df_daily["date_dt"].dt.date <= end_d)

if selected_cat != "Semua Kategori":
    mask_trx &= df_trx["category"] == selected_cat
    mask_daily &= df_daily["category"] == selected_cat

if selected_menus:
    mask_trx &= df_trx["menu_name"].isin(selected_menus)
    mask_daily &= df_daily["menu_name"].isin(selected_menus)

df_trx_f = df_trx[mask_trx].copy()
df_daily_f = df_daily[mask_daily].copy()

if df_trx_f.empty:
    st.info("Tidak ada data transaksi untuk kombinasi filter tanggal, kategori, dan menu yang dipilih.")
    st.stop()

# Hitung KPI utama hasil filter
total_omzet = int(df_trx_f["total_price"].sum())
total_porsi = int(df_trx_f["quantity"].sum())
total_trx = int(len(df_trx_f))
hari_aktif = int(df_trx_f["order_date"].nunique())
rata_omzet_hari = total_omzet / hari_aktif if hari_aktif > 0 else 0.0
rata_porsi_hari = total_porsi / hari_aktif if hari_aktif > 0 else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Omzet (Simulasi)", fmt_rp(total_omzet), f"{hari_aktif} hari aktif")
c2.metric("Rata-rata Omzet / Hari", fmt_rp(rata_omzet_hari))
c3.metric("Total Volume Terjual", f"{total_porsi:,}", f"{rata_porsi_hari:.1f} unit/hari")
c4.metric("Jumlah Baris Transaksi", f"{total_trx:,}")

# ==============================================================================
# 5. TAB ANALITIK & SMART STOCK ADVISOR
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Performa Menu & Kategori",
    "2. Tren Waktu & Jam Sibuk",
    "3. Stabilitas Permintaan (CV) & Stok",
    "4. Prediksi AI 3 Hari & Smart Stock Advisor",
])

# ------------------------------------------------------------------------------
# TAB 1: PERFORMA MENU & KATEGORI (Sub-bab 6.1 & 6.2)
# ------------------------------------------------------------------------------
with tab1:
    col_l, col_r = st.columns([1.2, 1])

    kpi_kat = (
        df_trx_f.groupby("category", as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
        .sort_values("total_omzet", ascending=False)
    )
    kpi_kat["pangsa_pct"] = (kpi_kat["total_omzet"] / total_omzet * 100).round(1)

    with col_l:
        fig_kat = px.bar(
            kpi_kat,
            x="total_omzet",
            y="category",
            orientation="h",
            color="category",
            text=kpi_kat.apply(lambda r: f"{fmt_rp(r['total_omzet'])} ({r['pangsa_pct']}%)", axis=1),
            title="Total Omzet per Kategori Menu (Historis Simulasi)",
            labels={"total_omzet": "Total Omzet (IDR)", "category": ""},
        )
        fig_kat.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
        fig_kat.update_traces(textposition="outside")
        st.plotly_chart(fig_kat, use_container_width=True)

    with col_r:
        pay_df = df_trx_f["payment_method"].value_counts().reset_index()
        pay_df.columns = ["payment_method", "jumlah"]
        fig_pay = px.pie(
            pay_df,
            values="jumlah",
            names="payment_method",
            hole=0.48,
            title="Distribusi Metode Pembayaran (Simulasi)",
        )
        st.plotly_chart(fig_pay, use_container_width=True)

    st.subheader("Top 10 Menu Berdasarkan Omzet & Volume")
    perf_menu = (
        df_trx_f.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
    )
    m_l, m_r = st.columns(2)
    with m_l:
        top_o = perf_menu.sort_values("total_omzet", ascending=False).head(10)
        fig_to = px.bar(
            top_o,
            x="total_omzet",
            y="menu_name",
            color="category",
            orientation="h",
            title="Top 10 Menu — Total Omzet (IDR)",
            labels={"total_omzet": "Omzet (IDR)", "menu_name": ""},
        )
        fig_to.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_to, use_container_width=True)

    with m_r:
        top_p = perf_menu.sort_values("total_porsi", ascending=False).head(10)
        fig_tp = px.bar(
            top_p,
            x="total_porsi",
            y="menu_name",
            color="category",
            orientation="h",
            title="Top 10 Menu — Volume Terjual (Porsi/Gelas)",
            labels={"total_porsi": "Total Unit", "menu_name": ""},
        )
        fig_tp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_tp, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: TREN WAKTU, WEEKDAY VS WEEKEND, & JAM SIBUK (Sub-bab 6.3 - 6.5)
# ------------------------------------------------------------------------------
with tab2:
    tren = (
        df_daily_f.groupby(["date", "date_dt", "month", "day_of_week", "is_weekend"], as_index=False)
        .agg(omzet=("daily_revenue", "sum"), porsi=("daily_qty", "sum"))
        .sort_values("date_dt")
    )
    tren["ma7"] = tren["omzet"].rolling(7, min_periods=1).mean()

    fig_tren = go.Figure()
    fig_tren.add_trace(go.Scatter(
        x=tren["date_dt"], y=tren["omzet"],
        mode="lines", name="Omzet Harian (Historis Simulasi)",
        line=dict(color="#90CAF9", width=1.5),
    ))
    fig_tren.add_trace(go.Scatter(
        x=tren["date_dt"], y=tren["ma7"],
        mode="lines", name="Rata-rata Bergerak 7 Hari (MA-7)",
        line=dict(color="#0D47A1", width=2.8),
    ))
    fig_tren.update_layout(
        title="Tren Omzet Harian & MA-7 (Data Historis Simulasi)",
        xaxis_title="Tanggal",
        yaxis_title="Omzet Harian (IDR)",
        hovermode="x unified",
    )
    st.plotly_chart(fig_tren, use_container_width=True)

    t_l, t_r = st.columns(2)
    with t_l:
        hari_map = {0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis", 4: "Jumat", 5: "Sabtu", 6: "Minggu"}
        per_hari = (
            tren.groupby(["day_of_week", "is_weekend"], as_index=False)["omzet"]
            .mean()
            .sort_values("day_of_week")
        )
        per_hari["nama_hari"] = per_hari["day_of_week"].map(hari_map)
        per_hari["tipe"] = np.where(per_hari["is_weekend"] == 1, "Weekend", "Weekday")

        fig_day = px.bar(
            per_hari,
            x="nama_hari",
            y="omzet",
            color="tipe",
            color_discrete_map={"Weekday": "#42A5F5", "Weekend": "#FF7043"},
            title="Rata-rata Omzet per Hari (Weekday vs Weekend)",
            labels={"nama_hari": "", "omzet": "Rata-rata Omzet (IDR)", "tipe": "Tipe Hari"},
        )
        st.plotly_chart(fig_day, use_container_width=True)

    with t_r:
        jam_df = (
            df_trx_f.assign(jam=df_trx_f["datetime"].dt.hour)
            .groupby("jam", as_index=False)
            .agg(transaksi=("transaction_id", "count"), porsi=("quantity", "sum"))
            .sort_values("jam")
        )
        jam_df["label_jam"] = jam_df["jam"].apply(lambda j: f"{j:02d}:00")
        fig_jam = px.bar(
            jam_df,
            x="label_jam",
            y="transaksi",
            title="Distribusi Jam Sibuk (Data Simulasi 07.00–20.59)",
            labels={"label_jam": "Jam Operasional (Simulasi)", "transaksi": "Jumlah Transaksi"},
            color="transaksi",
            color_continuous_scale="OrRd",
        )
        fig_jam.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_jam, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: STABILITAS PERMINTAAN (CV) & MASTER STOK (Sub-bab 6.6)
# ------------------------------------------------------------------------------
with tab3:
    cv_df = (
        df_daily_f.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(mean_qty=("daily_qty", "mean"), std_qty=("daily_qty", "std"))
    )
    cv_df["cv"] = np.where(cv_df["mean_qty"] > 0, (cv_df["std_qty"] / cv_df["mean_qty"]).round(3), 0.0)
    cv_df = cv_df.merge(
        df_menu[["menu_id", "unit", "unit_price", "safety_stock", "initial_stock"]],
        on="menu_id",
        how="left",
    ).sort_values("cv", ascending=False)

    fig_cv = px.scatter(
        cv_df,
        x="mean_qty",
        y="cv",
        size="safety_stock",
        color="category",
        hover_name="menu_name",
        hover_data={"mean_qty": ":.2f", "cv": ":.3f", "safety_stock": True, "initial_stock": True},
        title="Peta Permintaan Harian vs Volatilitas (Coefficient of Variation / CV)",
        labels={"mean_qty": "Rata-rata Permintaan Harian (unit/hari)", "cv": "Volatilitas (CV = std / mean)"},
    )
    st.plotly_chart(fig_cv, use_container_width=True)

    st.subheader("Tabel Master Menu & Parameter Stok Awal (Simulasi)")
    st.dataframe(
        cv_df[["menu_id", "menu_name", "category", "unit", "unit_price", "mean_qty", "cv", "safety_stock", "initial_stock"]]
        .rename(columns={
            "menu_id": "ID",
            "menu_name": "Menu",
            "category": "Kategori",
            "unit": "Satuan",
            "unit_price": "Harga (Rp)",
            "mean_qty": "Rata-rata/Hari",
            "cv": "CV",
            "safety_stock": "Safety Stock",
            "initial_stock": "Stok Awal",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------------------------------------------
# TAB 4: PREDIKSI 3 HARI (HISTORIS VS AI) & SMART STOCK ADVISOR
# ------------------------------------------------------------------------------
with tab4:
    ae_payload, status_sumber = load_ae_payload(df_menu, df_daily, api_url_input)
    st.info(f"**Sumber Data Prediksi:** {status_sumber} · **Label Data:** `{ae_payload.get('data_label', 'simulasi')}`")

    recs_df = pd.DataFrame(ae_payload.get("recommendations", []))
    if selected_cat != "Semua Kategori":
        recs_df = recs_df[recs_df["category"] == selected_cat]
    if selected_menus:
        recs_df = recs_df[recs_df["menu_name"].isin(selected_menus)]

    if recs_df.empty:
        st.warning("Tidak ada rekomendasi stok untuk filter menu yang dipilih.")
    else:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Menu KRITIS", int((recs_df["risk_status"] == "KRITIS").sum()))
        s2.metric("Menu WASPADA", int((recs_df["risk_status"] == "WASPADA").sum()))
        s3.metric("Menu AMAN", int((recs_df["risk_status"] == "AMAN").sum()))
        s4.metric("Total Saran Restok (Unit)", int(recs_df["recommended_restock"].sum()))

        # Grafik Pemisahan Jelas: Data Historis (Solid) vs Prediksi AI 3 Hari (Putus-putus)
        st.subheader("Perbandingan Data Historis (Simulasi) vs Prediksi AI 3 Hari")
        menu_pilih = st.selectbox(
            "Pilih Menu untuk Melihat Grafik Historis vs Prediksi H+1 s.d. H+3",
            options=recs_df["menu_name"].tolist(),
        )
        row_pred = recs_df[recs_df["menu_name"] == menu_pilih].iloc[0]
        hist_menu = (
            df_daily[df_daily["menu_id"] == row_pred["menu_id"]]
            .sort_values("date_dt")
            .tail(21)
        )
        fc_list = row_pred.get("daily_forecast", [])
        fc_df = pd.DataFrame(fc_list)

        fig_split = go.Figure()
        fig_split.add_trace(go.Scatter(
            x=hist_menu["date"],
            y=hist_menu["daily_qty"],
            mode="lines+markers",
            name="Data Historis (Simulasi — 21 Hari Terakhir)",
            line=dict(color="#1565C0", width=2.5),
        ))
        if not fc_df.empty:
            # Sambungkan titik terakhir historis ke titik prediksi H+1 agar transisi terlihat jelas
            bridge_x = [hist_menu["date"].iloc[-1]] + fc_df["date"].tolist()
            bridge_y = [float(hist_menu["daily_qty"].iloc[-1])] + fc_df["predicted_qty"].tolist()
            fig_split.add_trace(go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name="Prediksi AI (Horizon 3 Hari — Simulasi)",
                line=dict(color="#E65100", width=2.8, dash="dash"),
                marker=dict(symbol="diamond", size=9),
            ))
        fig_split.update_layout(
            title=f"Historis vs Prediksi Permintaan 3 Hari — {menu_pilih} ({row_pred['menu_id']})",
            xaxis_title="Tanggal",
            yaxis_title=f"Kuantitas ({row_pred['unit']})",
            hovermode="x unified",
        )
        st.plotly_chart(fig_split, use_container_width=True)

        # Tabel Smart Stock Advisor
        st.subheader("Tabel Rekomendasi Restok (Smart Stock Advisor)")
        tampil_cols = [
            "menu_id", "menu_name", "category", "risk_status",
            "current_stock", "safety_stock", "predicted_3d_qty",
            "recommended_restock", "unit", "calculation_basis",
        ]
        tampil_cols = [c for c in tampil_cols if c in recs_df.columns]
        st.dataframe(
            recs_df[tampil_cols].sort_values(["recommended_restock", "menu_id"], ascending=[False, True]),
            use_container_width=True,
            hide_index=True,
        )

        # Ringkasan Narasi Deterministik (Fallback GenAI Business Insight)
        st.subheader("Business Insight & Ringkasan Rekomendasi")
        st.markdown(buat_narasi_fallback(total_omzet, rata_omzet_hari, total_porsi, ae_payload))