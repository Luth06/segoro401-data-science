"""
app.py
Dasbor Analitik & Smart Stock Advisor — Aplikasi Kasir Pintar Warung Kopi Segoro 401
Tim A26-CS253 (SBY ON TOP) | Data Science (Dian Faradis & Muhammad Zulham Nur Zacky)
"""

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration_kit.ae_client import (
    AEClientError,
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_HISTORY_DAYS,
    DEFAULT_INSIGHT_TIMEOUT,
    DEFAULT_RECOMMEND_TIMEOUT,
    REQUIRED_REC_FIELDS,
    VALID_RISK_STATUSES,
    build_kpi_summary,
    build_recommend_payload,
    fetch_health,
    fs_bearer_headers,
    key_fingerprint,
    login_fs_backend,
    normalize_ae_base_url,
    parse_fs_stock_items,
    post_insight,
    post_recommend,
    prepare_recommendation_for_insight,
    recompute_summary,
    resolve_fs_menus_url,
    validate_recommend_response,
)

BULAN_MAP = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
    7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

st.set_page_config(
    page_title="Dasbor Analitik — Warkop Segoro 401 (Simulasi)",
    # page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)


def fmt_desimal(val: float, digit: int = 1) -> str:
    """Format desimal gaya Indonesia, mis. 59.2 -> '59,2'."""
    teks = f"{val:,.{digit}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_bulat(val: float) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik."""
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_rp(val: float) -> str:
    return "Rp" + fmt_bulat(val)


def fmt_juta(val: float) -> str:
    """Format rupiah ke satuan juta, mis. 253059000 -> '253,1 jt'."""
    return fmt_desimal(val / 1_000_000, 1) + " jt"


def fmt_jt(val_juta: float) -> str:
    """Format angka yang sudah bersatuan juta, mis. 253.1 -> '253,1 jt'."""
    return fmt_desimal(val_juta, 1) + " jt"


# ==============================================================================
# PALET & HELPER VISUALISASI
# Prinsip yang dipakai: (1) sorotan memakai warna kontras tunggal agar langsung
# tertangkap mata (pre-attentive), (2) sisanya abu-abu sebagai konteks,
# (3) pelabelan langsung + garis rata-rata, (4) grid halus & chartjunk minimum,
# (5) simbol "★" sebagai penanda ganda agar tidak bergantung pada warna saja.
# ==============================================================================
WARNA_AKSEN = "#E65100"        # oranye tua: nilai tertinggi / fokus perhatian
WARNA_NETRAL = "#B0BEC5"       # abu-abu biru: batang pembanding
WARNA_GRID = "rgba(120,144,156,0.18)"
WARNA_RISIKO = {
    "KRITIS": "#C62828",
    "WASPADA": "#EF6C00",
    "AMAN": "#2E7D32",
    "DATA_TIDAK_LENGKAP": "#607D8B",
}
WARNA_RISIKO_BG = {
    "KRITIS": ("#FFEBEE", "#B71C1C"),
    "WASPADA": ("#FFF3E0", "#E65100"),
    "AMAN": ("#E8F5E9", "#1B5E20"),
    "DATA_TIDAK_LENGKAP": ("#ECEFF1", "#37474F"),
}
WARNA_KATEGORI = {
    "Minuman Dingin": "#1E88E5",
    "Minuman Panas": "#8E24AA",
    "Mie Instan": "#FB8C00",
    "Nasi Segoro": "#43A047",
}
CAPTION_SOROTAN = (
    "🟧 **Oranye/★ = nilai tertinggi** · ⬜ abu-abu = pembanding · "
    "garis putus-titik = rata-rata (jika ada)"
)


def gaya_grafik(
    fig: go.Figure,
    grid_axis: str = "y",
    showlegend: bool = False,
    margin_r: int = 30,
    tinggi: int | None = None,
) -> go.Figure:
    """Samakan gaya visual seluruh grafik agar mudah dibandingkan."""
    margin_t = 90 if showlegend else 64
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", size=13, color="#37474F"),
        title=dict(
            font=dict(size=15 if showlegend else 16, color="#263238"),
            x=0.01,
            xanchor="left",
            y=0.97 if showlegend else 0.95,
            yanchor="top",
        ),
        separators=".,",
        showlegend=showlegend,
        margin=dict(l=16, r=margin_r, t=margin_t, b=16),
        hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=12),
        ),
    )
    if tinggi is not None:
        fig.update_layout(height=tinggi)
    fig.update_xaxes(
        showgrid=(grid_axis == "x"), gridcolor=WARNA_GRID, zeroline=False,
        linecolor="rgba(120,144,156,0.35)",
    )
    fig.update_yaxes(
        showgrid=(grid_axis == "y"), gridcolor=WARNA_GRID, zeroline=False,
        linecolor="rgba(120,144,156,0.35)",
    )
    return fig


def sorot_bar_tertinggi(
    fig: go.Figure,
    nilai,
    teks,
    grid_axis: str = "y",
    showlegend: bool = False,
    margin_r: int = 30,
    rata_rata: bool = True,
    label_semua: bool = True,
    tinggi: int | None = None,
) -> go.Figure:
    """Sorot batang tertinggi; batang lain diredupkan sebagai konteks."""
    nilai = np.asarray(list(nilai), dtype=float)
    teks = [str(t) for t in teks]
    if nilai.size == 0 or not np.isfinite(nilai).any():
        return gaya_grafik(
            fig, grid_axis=grid_axis, showlegend=showlegend,
            margin_r=margin_r, tinggi=tinggi,
        )

    idx = int(np.nanargmax(nilai))
    teks_max = teks[idx] if idx < len(teks) else ""
    if not label_semua:
        teks = [""] * nilai.size
    warna = [WARNA_AKSEN if i == idx else WARNA_NETRAL for i in range(nilai.size)]
    teks[idx] = f"★ {teks_max}"
    fig.update_traces(
        marker=dict(color=warna, line=dict(width=0)),
        text=teks,
        textposition="outside",
        textfont=dict(size=11, color="#263238"),
        cliponaxis=False,
    )

    if rata_rata and nilai.size > 1:
        rata = float(np.nanmean(nilai))
        if grid_axis == "x":
            fig.add_vline(
                x=rata, line=dict(color="#78909C", dash="dot", width=1.2),
                layer="below",
                annotation_text="rata-rata", annotation_position="top",
                annotation_font=dict(size=10, color="#607D8B"),
            )
        else:
            pos_ann = "top left" if idx >= (nilai.size / 2) else "top right"
            fig.add_hline(
                y=rata, line=dict(color="#78909C", dash="dot", width=1.2),
                layer="below",
                annotation_text="rata-rata", annotation_position=pos_ann,
                annotation_font=dict(size=10, color="#607D8B"),
            )
    return gaya_grafik(
        fig, grid_axis=grid_axis, showlegend=showlegend,
        margin_r=margin_r, tinggi=tinggi,
    )


def sorot_bar_berkelompok(
    fig: go.Figure,
    df: pd.DataFrame,
    kolom_label: str,
    kolom_nilai: str,
    teks,
    sumbu_label: str = "x",
    label_semua: bool = True,
) -> go.Figure:
    """Sorot batang tertinggi pada bar berkelompok (mis. weekday vs weekend)."""
    nilai = np.asarray(df[kolom_nilai], dtype=float)
    if nilai.size == 0 or not np.isfinite(nilai).any():
        return fig
    idx = int(np.nanargmax(nilai))
    label_max = df[kolom_label].iloc[idx]
    teks = [str(t) for t in teks]
    teks_max = teks[idx] if idx < len(teks) else ""
    teks_map = {label: (t if label_semua else "") for label, t in zip(df[kolom_label], teks)}
    teks_map[label_max] = f"★ {teks_max}"

    # Plotly Express memecah batang per grup warna, jadi teks & garis tepi
    # harus dipetakan ulang per trace agar tidak salah posisi.
    for tr in fig.data:
        labels = list(getattr(tr, sumbu_label))
        tr.text = [teks_map.get(lbl, "") for lbl in labels]
        tr.textposition = "outside"
        tr.textfont = dict(size=11, color="#263238")
        tr.cliponaxis = False
        tr.marker.line = dict(
            color=[WARNA_AKSEN if lbl == label_max else "rgba(0,0,0,0)" for lbl in labels],
            width=[3 if lbl == label_max else 0 for lbl in labels],
        )
    return fig


def tandai_puncak(
    fig: go.Figure,
    x,
    y,
    format_teks,
    label: str = "Puncak",
    textposition: str | None = None,
) -> go.Figure:
    """Beri penanda dan anotasi pada titik tertinggi suatu garis waktu."""
    x_list = list(x)
    y_arr = np.asarray(list(y), dtype=float)
    if y_arr.size == 0 or not np.isfinite(y_arr).any():
        return fig
    idx = int(np.nanargmax(y_arr))
    nilai = float(y_arr[idx])
    if textposition is None:
        if y_arr.size > 1 and idx == 0:
            textposition = "top right"
        elif y_arr.size > 1 and idx == y_arr.size - 1:
            textposition = "top left"
        else:
            textposition = "top center"
    fig.add_trace(go.Scatter(
        x=[x_list[idx]], y=[nilai], mode="markers+text", showlegend=False,
        marker=dict(size=12, color=WARNA_AKSEN, line=dict(color="white", width=2)),
        text=[f"{label}: {format_teks(nilai)}"],
        textposition=textposition,
        textfont=dict(color=WARNA_AKSEN, size=11),
        cliponaxis=False,
        hoverinfo="skip",
    ))
    return fig


def tandai_titik_ekstrem(fig: go.Figure, df: pd.DataFrame, x_col: str, y_col: str, teks_col: str, label: str) -> go.Figure:
    """Sorot titik ekstrem pada scatter (mis. menu dengan CV tertinggi)."""
    if df.empty or y_col not in df.columns:
        return fig
    row = df.loc[df[y_col].idxmax()]
    x_min, x_max = float(df[x_col].min()), float(df[x_col].max())
    x_span = x_max - x_min
    rel_x = (float(row[x_col]) - x_min) / x_span if x_span > 0 else 0.5
    if rel_x < 0.28:
        pos = "top right"
    elif rel_x > 0.72:
        pos = "top left"
    else:
        pos = "top center"
    fig.add_trace(go.Scatter(
        x=[row[x_col]], y=[row[y_col]], mode="markers+text", showlegend=False,
        marker=dict(size=16, symbol="star", color=WARNA_AKSEN, line=dict(color="white", width=1)),
        text=[f"{label}: {row[teks_col]}"],
        textposition=pos,
        textfont=dict(color=WARNA_AKSEN, size=11),
        cliponaxis=False,
        hoverinfo="skip",
    ))
    return fig


def gaya_tabel_restock(
    df: pd.DataFrame,
    kolom_restok: str = "recommended_restock",
    kolom_status: str = "risk_status",
):
    """Berikan warna status risiko dan sorot baris saran restok terbesar."""
    styled = df.style
    if kolom_restok in df.columns and not df.empty:
        num_restok = pd.to_numeric(df[kolom_restok], errors="coerce")
        if num_restok.notna().any():
            maks = float(num_restok.max())
            if maks > 0:
                styled = styled.apply(
                    lambda row: [
                        "background-color: #FFF8E1; font-weight: 700;"
                    ] * len(row)
                    if pd.notna(row[kolom_restok]) and float(row[kolom_restok]) == maks
                    else [""] * len(row),
                    axis=1,
                )
    if kolom_status in df.columns:
        # Warna lembut agar tabel tetap nyaman dibaca pemilik UMKM.
        styled = styled.map(
            lambda v: (
                f"background-color: {WARNA_RISIKO_BG[v][0]}; "
                f"color: {WARNA_RISIKO_BG[v][1]}; font-weight: 700;"
            ) if v in WARNA_RISIKO_BG else "",
            subset=[kolom_status],
        )
    return styled


def tampilkan_kpi_utama(
    total_omzet: float,
    rata_omzet_hari: float,
    total_porsi: int,
    total_trx: int,
    hari_aktif: int,
    rata_porsi_hari: float,
) -> None:
    """Tampilkan empat KPI utama sebagai kartu besar agar mudah dibaca."""
    st.markdown(
        """
        <style>
        .kpi-segoro-wrap {
            container-type: inline-size;
            width: 100%;
        }
        .kpi-segoro-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin: 0.2rem 0 0.75rem 0;
        }
        .kpi-segoro-card {
            box-sizing: border-box;
            min-width: 0;
            overflow: hidden;
            border: 1px solid #E3E8EC;
            border-radius: 14px;
            background: #FFFFFF;
            padding: 12px 12px 11px 12px;
            box-shadow: 0 1px 2px rgba(38, 50, 56, 0.05);
        }
        .kpi-segoro-card.utama {
            border-color: #FFCC80;
            background: linear-gradient(180deg, #FFF8F0 0%, #FFFFFF 72%);
        }
        .kpi-segoro-label {
            font-size: 0.86rem;
            font-weight: 700;
            color: #607D8B;
            line-height: 1.25;
            margin-bottom: 6px;
        }
        .kpi-segoro-value {
            font-size: clamp(1.1rem, 2.4cqi, 2.25rem);
            font-weight: 800;
            color: #263238;
            line-height: 1.1;
            letter-spacing: -0.03em;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }
        .kpi-segoro-card.utama .kpi-segoro-value {
            font-size: clamp(1.12rem, 2.45cqi, 2.35rem);
            color: #E65100;
        }
        .kpi-segoro-note {
            font-size: 0.75rem;
            color: #78909C;
            line-height: 1.25;
            margin-top: 6px;
        }
        @container (max-width: 740px) {
            .kpi-segoro-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .kpi-segoro-value,
            .kpi-segoro-card.utama .kpi-segoro-value {
                font-size: clamp(1.25rem, 4.4cqi, 2.1rem);
            }
        }
        @container (max-width: 440px) {
            .kpi-segoro-grid { grid-template-columns: 1fr; }
            .kpi-segoro-value,
            .kpi-segoro-card.utama .kpi-segoro-value {
                font-size: clamp(1.45rem, 7.2cqi, 2.15rem);
            }
        }
        @media (max-width: 980px) {
            .kpi-segoro-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 560px) {
            .kpi-segoro-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="kpi-segoro-wrap">
        <div class="kpi-segoro-grid">
          <div class="kpi-segoro-card utama" title="Total omzet dari {hari_aktif} hari berjualan pada rentang filter.">
            <div class="kpi-segoro-label">Total Omzet</div>
            <div class="kpi-segoro-value">{fmt_rp(total_omzet)}</div>
            <div class="kpi-segoro-note">dari {hari_aktif} hari berjualan</div>
          </div>
          <div class="kpi-segoro-card" title="Total omzet dibagi jumlah hari berjualan.">
            <div class="kpi-segoro-label">Rata-rata Omzet/Hari</div>
            <div class="kpi-segoro-value">{fmt_rp(rata_omzet_hari)}</div>
            <div class="kpi-segoro-note">per hari berjualan</div>
          </div>
          <div class="kpi-segoro-card" title="Rata-rata {fmt_desimal(rata_porsi_hari, 1)} porsi/gelas per hari.">
            <div class="kpi-segoro-label">Jumlah Terjual</div>
            <div class="kpi-segoro-value">{fmt_bulat(total_porsi)}</div>
            <div class="kpi-segoro-note">porsi/gelas terjual</div>
          </div>
          <div class="kpi-segoro-card" title="Jumlah baris transaksi item pada rentang filter.">
            <div class="kpi-segoro-label">Jumlah Transaksi</div>
            <div class="kpi-segoro-value">{fmt_bulat(total_trx)}</div>
            <div class="kpi-segoro-note">transaksi tercatat</div>
          </div>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tampilkan_kpi_stok(
    kritis: int,
    waspada: int,
    aman: int,
    total_restok: int,
) -> None:
    """Tampilkan ringkasan status stok dengan gaya kartu KPI utama."""
    # Gaya .kpi-segoro-* sudah dipasang oleh tampilkan_kpi_utama().
    kelas_kritis = " utama" if kritis > 0 else ""
    st.markdown(
        f"""
        <div class="kpi-segoro-wrap">
        <div class="kpi-segoro-grid">
          <div class="kpi-segoro-card{kelas_kritis}" title="Jumlah menu dengan stok di bawah batas aman.">
            <div class="kpi-segoro-label">Perlu Segera Dibeli</div>
            <div class="kpi-segoro-value">{fmt_bulat(kritis)} menu</div>
            <div class="kpi-segoro-note">stok di bawah batas aman</div>
          </div>
          <div class="kpi-segoro-card" title="Jumlah menu yang stoknya mendekati batas aman.">
            <div class="kpi-segoro-label">Perlu Dipantau</div>
            <div class="kpi-segoro-value">{fmt_bulat(waspada)} menu</div>
            <div class="kpi-segoro-note">mendekati batas aman</div>
          </div>
          <div class="kpi-segoro-card" title="Jumlah menu yang stoknya masih aman.">
            <div class="kpi-segoro-label">Stok Aman</div>
            <div class="kpi-segoro-value">{fmt_bulat(aman)} menu</div>
            <div class="kpi-segoro-note">stok di atas batas aman</div>
          </div>
          <div class="kpi-segoro-card" title="Akumulasi saran belanja seluruh menu.">
            <div class="kpi-segoro-label">Total Saran Belanja</div>
            <div class="kpi-segoro-value">{fmt_bulat(total_restok)} unit</div>
            <div class="kpi-segoro-note">akumulasi semua menu</div>
          </div>
        </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def resolve_file(folder: str, filename: str) -> Path | None:
    for candidate in [ROOT / folder / filename, ROOT / filename]:
        if candidate.exists():
            return candidate
    return None


def hitung_restock_baku(predicted_3d: float, safety_stock: int, current_stock: int) -> int:
    return int(max(0, math.ceil(predicted_3d) + int(safety_stock) - int(current_stock)))


def klasifikasi_risiko(current_stock: int, predicted_3d: float, safety_stock: int) -> str:
    if current_stock <= safety_stock or current_stock < predicted_3d:
        return "KRITIS"
    if current_stock < (math.ceil(predicted_3d) + safety_stock):
        return "WASPADA"
    return "AMAN"


def _safe_daily_forecast(val) -> list[dict]:
    """Ekstrak daftar `daily_forecast` valid; aman terhadap None/NaN/item rusak."""
    if not isinstance(val, list):
        return []
    hasil = []
    for item in val:
        if not isinstance(item, dict) or "date" not in item or "predicted_qty" not in item:
            continue
        raw_qty = item["predicted_qty"]
        if isinstance(raw_qty, bool):
            continue
        try:
            qty = float(raw_qty)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(qty) or qty < 0:
            continue
        hasil.append({"date": str(item["date"]), "predicted_qty": qty})
    return hasil


def validasi_schema_ae(payload: dict) -> tuple[bool, str]:
    return validate_recommend_response(payload)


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
        st.error("File CSV belum ditemukan di folder `data/`: " + ", ".join(missing))
        st.stop()

    df_trx = pd.read_csv(p_trx, parse_dates=["datetime"])
    df_trx["order_date_dt"] = pd.to_datetime(df_trx["order_date"])
    df_menu = pd.read_csv(p_menu)
    df_daily = pd.read_csv(p_daily)
    df_daily["date_dt"] = pd.to_datetime(df_daily["date"])
    return df_trx, df_menu, df_daily


def get_config_value(key: str, default: str = "") -> str:
    """Baca konfigurasi dari `st.secrets` (bila ada) lalu fallback ke environment variable."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            return "" if val is None else str(val).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


@st.cache_data
def load_full_kpi_json() -> dict | None:
    p_kpi = resolve_file("contracts", "ringkasan_insight_visualisasi_warkop_segoro401.json")
    if p_kpi is None:
        return None
    try:
        return json.loads(p_kpi.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_json_cached(
    url: str,
    method: str = "GET",
    payload_json: str = "",
    auth_hash: str = "no_key",
    _bearer_token: str = "",
) -> dict:
    _ = auth_hash
    headers = fs_bearer_headers(_bearer_token)
    if method == "POST":
        body = json.loads(payload_json) if payload_json else {}
        resp = requests.post(url, json=body, headers=headers, timeout=15)
    else:
        resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fs_login_token_cached(
    fs_url: str,
    username: str,
    pass_hash: str,
    _password: str = "",
) -> str:
    """Cache sementara token JWT hasil login `POST /api/auth/login` (password tidak masuk cache key)."""
    _ = pass_hash
    return login_fs_backend(fs_url, username=username, password=_password, timeout=15)


@st.cache_data(ttl=120, show_spinner=False)
def fetch_ae_recommend_cached(
    base_url: str,
    payload_json: str,
    api_key_hash: str,
    _api_key: str = "",
) -> dict:
    """Panggil `POST /api/v1/recommend` dengan cache; `_api_key` tidak masuk kunci cache."""
    _ = api_key_hash
    body = json.loads(payload_json)
    return post_recommend(
        base_url,
        body,
        api_key=_api_key,
        timeout=DEFAULT_RECOMMEND_TIMEOUT,
    )


def ambil_stok_live_fs(
    fs_stock_url: str,
    df_menu: pd.DataFrame,
    fs_token: str = "",
    fs_username: str = "",
    fs_password: str = "",
) -> tuple[dict[str, int], dict[str, int], str]:
    """Ambil stok & stok aman live dari `backend-segoro401` (`GET /api/menus`) atau kontrak DS."""
    menus_url = resolve_fs_menus_url(fs_stock_url)
    if not menus_url:
        return {}, {}, ""

    token = (fs_token or "").strip()
    if not token and fs_username.strip() and fs_password:
        try:
            token = fetch_fs_login_token_cached(
                menus_url,
                fs_username.strip(),
                key_fingerprint(fs_password),
                _password=fs_password,
            )
        except AEClientError as err:
            return {}, {}, f"{err} Memakai stok default."

    try:
        raw = fetch_json_cached(
            menus_url,
            "GET",
            auth_hash=key_fingerprint(token),
            _bearer_token=token,
        )
        stock_map, safety_map, unmapped = parse_fs_stock_items(raw, df_menu)
        if stock_map:
            extra = f" ({unmapped} item tidak cocok katalog DS)" if unmapped > 0 else ""
            safe_info = f", {len(safety_map)} stok aman" if safety_map else ""
            return (
                stock_map,
                safety_map,
                f"Stok tersinkron live dari FS ({len(stock_map)} menu{safe_info}) via `{menus_url}`{extra}.",
            )
        return (
            {},
            {},
            "Respons endpoint stok FS tidak memuat item yang cocok dengan katalog 30 menu (`id`/`nama`/`stok` atau `menu_id`/`current_stock`); memakai stok default.",
        )
    except requests.HTTPError as err:
        code = err.response.status_code if err.response is not None else "?"
        if code == 401:
            return (
                {},
                {},
                f"Endpoint stok FS (`{menus_url}`) memerlukan login JWT (HTTP 401). "
                "Isi JWT Token atau Username/Password FS di sidebar; sementara memakai stok default.",
            )
        return {}, {}, f"Endpoint stok FS mengembalikan HTTP {code}; memakai stok default."
    except Exception as err:
        return {}, {}, f"Endpoint stok FS tidak dapat diakses ({type(err).__name__}); memakai stok default."


def build_inline_mock_ae(df_menu: pd.DataFrame, df_daily: pd.DataFrame) -> dict:
    last_date = df_daily["date_dt"].max()
    horizon_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 4)]
    recent_7d = (
        df_daily[df_daily["date_dt"] > (last_date - pd.Timedelta(days=7))]
        .groupby("menu_id", as_index=False)["daily_qty"]
        .mean()
        .rename(columns={"daily_qty": "avg7"})
    )
    merged = df_menu.merge(recent_7d, on="menu_id", how="left").sort_values("menu_id").reset_index(drop=True)
    recs = []
    for idx, row in merged.iterrows():
        avg_h = max(0.0, float(row["avg7"]))
        pred_d = round(avg_h, 1)
        pred_3d = round(pred_d * 3, 1)
        safe = int(row["safety_stock"])
        kebutuhan = math.ceil(pred_3d) + safe

        skenario = idx % 3
        if skenario == 0:
            curr = max(0, int(round(safe * 0.6)))
        elif skenario == 1:
            batas_bawah = max(math.ceil(pred_3d), safe) + 1
            batas_atas = max(batas_bawah, kebutuhan - 1)
            curr = min(batas_atas, max(batas_bawah, int(round((batas_bawah + batas_atas) / 2))))
        else:
            curr = int(kebutuhan + max(5, int(round(avg_h * 2))))

        restock = hitung_restock_baku(pred_3d, safe, curr)
        risk = klasifikasi_risiko(curr, pred_3d, safe)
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
            "calculation_basis": f"max(0, ceil({pred_3d}) + {safe} - {curr}) = {restock} {row['unit']}",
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


def terapkan_stok_live_ke_payload(
    payload: dict,
    live_stock_map: dict[str, int | None],
    live_safety_map: dict[str, int] | None = None,
) -> dict:
    if not live_stock_map and not live_safety_map:
        return payload
    updated = json.loads(json.dumps(payload))
    recs = updated.get("recommendations", [])
    safe_overrides = live_safety_map or {}
    for r in recs:
        mid = str(r["menu_id"])
        has_stock_upd = mid in live_stock_map
        has_safe_upd = mid in safe_overrides
        if has_stock_upd or has_safe_upd:
            curr = live_stock_map[mid] if has_stock_upd else r.get("current_stock")
            pred_3d = float(r["predicted_3d_qty"])
            safe = max(0, int(safe_overrides[mid])) if has_safe_upd else int(r["safety_stock"])
            r["safety_stock"] = safe
            if curr is None:
                r["current_stock"] = None
                r["recommended_restock"] = None
                r["risk_status"] = "DATA_TIDAK_LENGKAP"
                if "below_forecast_demand" in r:
                    r["below_forecast_demand"] = None
                r["calculation_basis"] = (
                    f"Stok saat ini tidak dikirim, jumlah restok tidak dihitung. "
                    f"Estimasi kebutuhan 3 hari: {pred_3d} {r['unit']}; stok aman: {safe} {r['unit']}."
                )
            else:
                curr_int = max(0, int(curr))
                restock = hitung_restock_baku(pred_3d, safe, curr_int)
                r["current_stock"] = curr_int
                r["recommended_restock"] = restock
                r["risk_status"] = klasifikasi_risiko(curr_int, pred_3d, safe)
                if "below_forecast_demand" in r:
                    r["below_forecast_demand"] = curr_int < pred_3d
                r["calculation_basis"] = f"max(0, ceil({pred_3d}) + {safe} - {curr_int}) = {restock} {r['unit']}"
    updated["summary"] = recompute_summary(recs)
    return updated


def load_ae_payload(
    df_menu: pd.DataFrame,
    df_daily: pd.DataFrame,
    api_url: str,
    api_key: str,
    live_stock_map: dict[str, int],
    live_safety_map: dict[str, int] | None = None,
    stock_source_mode: str = "demo",
) -> tuple[dict, str, bool]:
    """Ambil rekomendasi dari FastAPI AE (`POST /api/v1/recommend`) atau fallback aman.

    Selalu mengirim riwayat 14 hari terakhir untuk SEMUA 30 menu agar model Tier-1 aktif.
    """
    p_mock = resolve_file("contracts", "mock_ae_response.json")
    base_mock = (
        json.loads(p_mock.read_text(encoding="utf-8"))
        if p_mock is not None
        else build_inline_mock_ae(df_menu, df_daily)
    )

    if stock_source_mode == "master":
        default_stock_map: dict[str, int | None] = {
            str(r["menu_id"]): int(r["initial_stock"])
            for _, r in df_menu.iterrows()
        }
    else:
        default_stock_map = {
            str(r["menu_id"]): (None if r.get("current_stock") is None else int(r["current_stock"]))
            for r in base_mock.get("recommendations", [])
        }
        for _, r in df_menu.iterrows():
            default_stock_map.setdefault(str(r["menu_id"]), int(r["initial_stock"]))

    effective_stock_map: dict[str, int | None] = {**default_stock_map, **live_stock_map}
    fallback_data = terapkan_stok_live_ke_payload(base_mock, effective_stock_map, live_safety_map)

    base_url = normalize_ae_base_url(api_url)
    if base_url:
        as_of_str = str(
            base_mock.get("as_of_date") or df_daily["date_dt"].max().strftime("%Y-%m-%d")
        )
        try:
            req_body = build_recommend_payload(
                df_menu=df_menu,
                df_daily=df_daily,
                as_of_date=as_of_str,
                stock_map=effective_stock_map,
                safety_map=live_safety_map,
                history_days=DEFAULT_HISTORY_DAYS,
                data_label="simulasi",
                include_safety_stock=True,
            )
            payload_str = json.dumps(req_body, sort_keys=True)
            with st.spinner("Mengambil prediksi 3 hari dari layanan AI..."):
                data = fetch_ae_recommend_cached(
                    base_url,
                    payload_str,
                    key_fingerprint(api_key),
                    _api_key=api_key,
                )
            ok_schema, reason = validasi_schema_ae(data)
            if ok_schema:
                st.session_state["last_valid_ae"] = {
                    "base_url": base_url,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "payload": data,
                }
                return data, f"Terhubung ke Live FastAPI AE (POST {base_url}/api/v1/recommend)", True
            err_msg = f"Skema respons API AE tidak valid ({reason})."
        except AEClientError as err:
            err_msg = f"Layanan API AE belum tersedia ({err})."
        except Exception as err:
            err_msg = f"Gagal memproses respons API AE ({type(err).__name__}: {err})."

        cached_last = st.session_state.get("last_valid_ae")
        if isinstance(cached_last, dict) and cached_last.get("base_url") == base_url:
            ts = cached_last.get("timestamp", "-")
            stale_payload = terapkan_stok_live_ke_payload(
                cached_last["payload"], effective_stock_map, live_safety_map
            )
            return (
                stale_payload,
                f"{err_msg} Menampilkan hasil valid terakhir (pukul {ts}).",
                False,
            )
        return fallback_data, f"{err_msg} Beralih ke mode fallback simulasi.", False

    if p_mock is not None:
        return fallback_data, "Mode Pra-Integrasi (contracts/mock_ae_response.json)", False
    return fallback_data, "Mode Fallback Baseline DS (Lokal)", False


def buat_narasi_fallback(omzet: int, rata_omzet: float, porsi: int, ae_payload: dict) -> str:
    recs = ae_payload.get("recommendations", [])
    perlu = sorted(
        [
            r for r in recs
            if r.get("recommended_restock") is not None
            and pd.notna(r.get("recommended_restock"))
            and int(r["recommended_restock"]) > 0
        ],
        key=lambda x: (-int(x["recommended_restock"]), str(x["menu_id"])),
    )
    kritis = sum(1 for r in recs if r.get("risk_status") == "KRITIS")
    waspada = sum(1 for r in recs if r.get("risk_status") == "WASPADA")
    aman = sum(1 for r in recs if r.get("risk_status") == "AMAN")
    tidak_lengkap = sum(1 for r in recs if r.get("risk_status") == "DATA_TIDAK_LENGKAP")
    api_label = ae_payload.get("data_label", "tidak_dicantumkan")

    baris = [
        f"- **{r['menu_name']} ({r['menu_id']})**: saran restok **{int(r['recommended_restock'])} {r['unit']}** "
        f"(estimasi 3 hari: {fmt_desimal(float(r['predicted_3d_qty']), 1)}, stok aman: {int(r['safety_stock'])}, "
        f"stok saat ini: {int(r['current_stock'])})"
        for r in perlu[:5]
    ]
    daftar_str = "\n".join(baris) if baris else "- Seluruh stok menu dengan data lengkap berada pada status AMAN."
    info_kurang = f", dan **{tidak_lengkap} menu belum diisi stoknya**" if tidak_lengkap > 0 else ""

    return (
        f"**[Mode Narasi Deterministik Lokal — Label Sumber Prediksi: `{api_label}`]**\n\n"
        f"1. **Kinerja Periode Terpilih (Historis Simulasi):** Total omzet tercatat **{fmt_rp(omzet)}** "
        f"(rata-rata **{fmt_rp(rata_omzet)}/hari aktif**) dengan volume **{fmt_bulat(porsi)} porsi/gelas**.\n"
        f"2. **Status Persediaan 3 Hari Ke Depan (Menu Terfilter):** Dari {len(recs)} menu ditampilkan, terdapat "
        f"**{kritis} menu KRITIS**, **{waspada} menu WASPADA**, **{aman} menu AMAN**{info_kurang} "
        f"({len(perlu)} menu disarankan restok).\n"
        f"3. **Prioritas Restok Teratas:**\n{daftar_str}\n\n"
        f"> *Catatan Keterbatasan:* Data penjualan historis berasal dari data simulasi (jam operasional dataset publik "
        f"06.00–20.59) dan belum merepresentasikan transaksi riil Warung Kopi Segoro 401."
    )


# ==============================================================================
# HEADER & BANNER PENANDA DATA SIMULASI
# ==============================================================================
df_trx, df_menu, df_daily = load_datasets()

st.title("Dasbor Warkop Segoro 401")
st.caption("Capstone Project Asah 2026 · Tim A26-CS253 · Modul Data Science & Integrasi Analitik")

st.warning(
    "**MODE SIMULASI** — Data bukan transaksi riil. "
    "**Belum untuk keputusan stok riil.**"
)
with st.expander("Penjelasan lengkap data simulasi"):
    st.markdown(
        "Data transaksi historis pada dasbor ini berasal dari adaptasi *Coffee Shop Sales Dataset* (Kaggle) "
        "ke 30 menu riil Warung Kopi Segoro 401. Pola jam transaksi (06.00–20.59) bukan jam operasional "
        "malam aktual warkop. Seluruh angka analitik dan prediksi AI hanya untuk demonstrasi MVP dan "
        "**belum boleh dijadikan dasar pembelian stok riil** sebelum divalidasi dengan data transaksi asli "
        "UMKM minimal 2–4 minggu operasional."
    )

# ==============================================================================
# SIDEBAR FILTER & KONEKSI LIVE FS/AE
# ==============================================================================
with st.sidebar:
    st.header("Filter")
    min_date = df_trx["order_date_dt"].min().date()
    max_date = df_trx["order_date_dt"].max().date()

    date_range = st.date_input(
        "Pilih rentang tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    elif isinstance(date_range, tuple) and len(date_range) == 1:
        start_d = end_d = date_range[0]
    elif isinstance(date_range, tuple) and len(date_range) == 0:
        start_d, end_d = min_date, max_date
    else:
        start_d = end_d = date_range

    kategori_opsi = ["Semua kategori"] + sorted(df_trx["category"].unique().tolist())
    selected_cat = st.selectbox("Jenis menu", kategori_opsi)

    if selected_cat == "Semua kategori":
        menu_opsi = sorted(df_menu["menu_name"].unique().tolist())
    else:
        menu_opsi = sorted(df_menu.loc[df_menu["category"] == selected_cat, "menu_name"].unique().tolist())

    selected_menus = st.multiselect(
        "Pilih menu tertentu (boleh kosong)",
        options=menu_opsi,
        default=[],
        placeholder="Semua menu",
    )

    st.divider()
    default_fs_url = get_config_value("FS_STOCK_URL", "")
    default_fs_token = get_config_value("FS_JWT_TOKEN", "")
    default_fs_user = get_config_value("FS_USERNAME", "")
    default_fs_pass = get_config_value("FS_PASSWORD", "")
    default_ae_url = get_config_value("AE_BASE_URL", "")
    default_ae_key = get_config_value("AE_API_KEY", "")
    with st.expander("Koneksi live (opsional)"):
        st.caption("**Backend FS (`backend-segoro401`)**")
        fs_stock_url_input = st.text_input(
            "URL stok live FS (base URL / `/api/menus`)",
            value=default_fs_url,
            placeholder="http://localhost:3000/api/menus",
            help=(
                "Cocok dengan `backend-segoro401` (`GET /api/menus` / `/api/produk`, format `{id, nama, stok, stok_aman}`) "
                "maupun format kontrak DS (`{menu_id, current_stock}`). Boleh isi base URL saja."
            ),
        )
        fs_token_input = st.text_input(
            "JWT Token FS (opsional)",
            value=default_fs_token,
            type="password",
            placeholder="Kosongkan jika login pakai username/password",
            help="Token Bearer hasil `POST /api/auth/login` (jika diisi, langsung dipakai tanpa login ulang).",
        )
        col_fsu, col_fsp = st.columns(2)
        with col_fsu:
            fs_user_input = st.text_input(
                "Username FS",
                value=default_fs_user,
                placeholder="pemilik",
            )
        with col_fsp:
            fs_pass_input = st.text_input(
                "Password FS",
                value=default_fs_pass,
                type="password",
                placeholder="••••••",
            )

        st.divider()
        st.caption("**Layanan AI (`warkop-segoro401-ai`)**")
        api_url_input = st.text_input(
            "Base URL Layanan AI (FastAPI AE)",
            value=default_ae_url,
            placeholder="http://127.0.0.1:8000",
            help=(
                "Cukup isi base URL (mis. http://127.0.0.1:8000 atau URL Render). "
                "Dasbor otomatis memanggil POST /api/v1/recommend (30 menu × 14 hari) "
                "dan POST /api/v1/insight."
            ),
        )
        api_key_input = st.text_input(
            "API Key AE (X-API-Key)",
            value=default_ae_key,
            type="password",
            placeholder="Kosongkan bila lokal tanpa kunci",
            help="Isi sama dengan SERVICE_API_KEY di server AE (atau simpan di .streamlit/secrets.toml).",
        )
        stok_mode_label = st.radio(
            "Sumber stok default (bila FS kosong)",
            ["Skenario demo (10/10/10)", "Stok awal master"],
            help="Dipakai hanya ketika endpoint stok live FS belum diisi.",
        )
        stock_source_mode = "master" if stok_mode_label == "Stok awal master" else "demo"

        col_btn_h, col_btn_r = st.columns(2)
        with col_btn_h:
            cek_health_clicked = st.button("Cek API AI", width="stretch")
        with col_btn_r:
            reload_clicked = st.button("Muat ulang", width="stretch")

        if cek_health_clicked:
            base_check = normalize_ae_base_url(api_url_input)
            if not base_check:
                st.session_state["ae_health_msg"] = ("warn", "Isi Base URL Layanan AI terlebih dahulu.")
            else:
                try:
                    with st.spinner("Mengecek /health (hosting gratis bisa perlu ±30–60 dtk)..."):
                        hdata = fetch_health(base_check, timeout=DEFAULT_HEALTH_TIMEOUT)
                    llm_info = hdata.get("llm") or {}
                    auth_txt = "aktif" if hdata.get("auth_required") else "nonaktif"
                    st.session_state["ae_health_msg"] = (
                        "ok",
                        f"Online · model v{hdata.get('model_version', '?')} · "
                        f"LLM `{llm_info.get('provider', 'none')}` "
                        f"(circuit: `{llm_info.get('circuit', '?')}`) · auth {auth_txt}",
                    )
                except AEClientError as err:
                    st.session_state["ae_health_msg"] = ("err", str(err))

        health_msg = st.session_state.get("ae_health_msg")
        if isinstance(health_msg, tuple) and len(health_msg) == 2:
            lvl, txt = health_msg
            if lvl == "ok":
                st.success(txt)
            elif lvl == "warn":
                st.warning(txt)
            else:
                st.error(txt)

        if reload_clicked:
            fetch_json_cached.clear()
            fetch_fs_login_token_cached.clear()
            fetch_ae_recommend_cached.clear()
            st.session_state.pop("ae_insight_cache", None)
            st.session_state.pop("ae_health_msg", None)
            st.rerun()

mask_trx = (df_trx["order_date_dt"].dt.date >= start_d) & (df_trx["order_date_dt"].dt.date <= end_d)
mask_daily = (df_daily["date_dt"].dt.date >= start_d) & (df_daily["date_dt"].dt.date <= end_d)

if selected_cat != "Semua kategori":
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

total_omzet = int(df_trx_f["total_price"].sum())
total_porsi = int(df_trx_f["quantity"].sum())
total_trx = int(len(df_trx_f))
hari_aktif = int(df_trx_f["order_date"].nunique())
rata_omzet_hari = total_omzet / hari_aktif if hari_aktif > 0 else 0.0
rata_porsi_hari = total_porsi / hari_aktif if hari_aktif > 0 else 0.0

tampilkan_kpi_utama(
    total_omzet, rata_omzet_hari, total_porsi, total_trx,
    hari_aktif, rata_porsi_hari,
)

st.caption(CAPTION_SOROTAN)

tab_ringkasan, tab_tren, tab_stok = st.tabs([
    "Ringkasan",
    "Tren & Jam Sibuk",
    "Stok & Perkiraan",
])

# ==============================================================================
# TAB 1 — RINGKASAN
# ==============================================================================
with tab_ringkasan:
    kpi_kat = (
        df_trx_f.groupby("category", as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
        .sort_values("total_omzet", ascending=False)
    )
    kpi_kat["omzet_jt"] = kpi_kat["total_omzet"] / 1_000_000
    kpi_kat["pangsa_pct"] = np.where(
        total_omzet > 0,
        (kpi_kat["total_omzet"] / total_omzet * 100).round(1),
        0.0,
    )
    kat_top = kpi_kat.iloc[0]
    teks_kat = kpi_kat.apply(
        lambda r: f"{fmt_juta(r['total_omzet'])} ({fmt_desimal(r['pangsa_pct'], 1)}%)", axis=1
    ).tolist()

    perf_menu = (
        df_trx_f.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
    )
    pay_df = df_trx_f["payment_method"].value_counts().reset_index()
    pay_df.columns = ["payment_method", "jumlah"]
    pay_df["pangsa"] = pay_df["jumlah"] / pay_df["jumlah"].sum() * 100
    metode_top = pay_df.iloc[0]

    col_kiri, col_kanan = st.columns([1.65, 1])
    with col_kiri:
        fig_kat = px.bar(
            kpi_kat, x="omzet_jt", y="category", orientation="h", text=teks_kat,
            title=f"{kat_top['category']} menyumbang {fmt_desimal(kat_top['pangsa_pct'], 1)}% omzet",
            labels={"omzet_jt": "Omzet (juta Rp)", "category": ""},
        )
        fig_kat.update_yaxes(categoryorder="total ascending")
        sorot_bar_tertinggi(
            fig_kat, kpi_kat["omzet_jt"], teks_kat,
            grid_axis="x", margin_r=180, tinggi=380,
        )
        st.plotly_chart(fig_kat, width="stretch")
        st.caption("Semakin panjang batang, semakin besar omzet kategori tersebut.")

    with col_kanan:
        teks_pay = pay_df.apply(
            lambda r: f"{r['payment_method']}<br>{fmt_desimal(r['pangsa'], 0)}%", axis=1
        ).tolist()
        warna_pay = [
            WARNA_AKSEN if i == 0 else WARNA_NETRAL for i in range(len(pay_df))
        ]
        fig_pay = px.pie(
            pay_df, names="payment_method", values="jumlah",
            title=(
                f"{metode_top['payment_method']} paling banyak "
                f"({fmt_desimal(metode_top['pangsa'], 0)}%)"
            ),
            color="payment_method",
            color_discrete_sequence=warna_pay,
            hole=0.0,
        )
        fig_pay.update_traces(
            text=teks_pay,
            textinfo="text",
            textposition="inside",
            insidetextorientation="horizontal",
            insidetextfont=dict(
                size=14,
                color=["white" if i == 0 else "#263238" for i in range(len(pay_df))],
            ),
            marker=dict(colors=warna_pay, line=dict(color="white", width=3)),
            hovertemplate="<b>%{label}</b><br>%{value:,} transaksi<br>%{percent}<extra></extra>",
            pull=[0.03 if i == 0 and len(pay_df) > 1 else 0.0 for i in range(len(pay_df))],
            sort=False,
        )
        fig_pay.update_layout(uniformtext_minsize=12, uniformtext_mode="hide")
        gaya_grafik(fig_pay, showlegend=False, margin_r=10, tinggi=380)
        st.plotly_chart(fig_pay, width="stretch")
        st.caption("Persentase dihitung dari jumlah transaksi. Oranye = metode terbanyak.")

    st.subheader("Menu paling laku")
    metrik_pilih = st.radio(
        "Tampilkan peringkat berdasarkan:",
        ["Omzet", "Jumlah terjual"],
        horizontal=True,
    )
    if metrik_pilih == "Omzet":
        top_menu = perf_menu.sort_values("total_omzet", ascending=False).head(10).copy()
        top_menu["nilai"] = top_menu["total_omzet"] / 1_000_000
        teks_menu = top_menu["total_omzet"].apply(fmt_juta).tolist()
        judul_menu = f"Omzet tertinggi: {top_menu.iloc[0]['menu_name']}"
        label_sumbu = "Omzet (juta Rp)"
    else:
        top_menu = perf_menu.sort_values("total_porsi", ascending=False).head(10).copy()
        top_menu["nilai"] = top_menu["total_porsi"]
        teks_menu = top_menu["total_porsi"].apply(lambda v: fmt_bulat(v)).tolist()
        judul_menu = f"Paling banyak terjual: {top_menu.iloc[0]['menu_name']}"
        label_sumbu = "Jumlah terjual (porsi/gelas)"

    fig_menu = px.bar(
        top_menu, x="nilai", y="menu_name", orientation="h", text=teks_menu,
        title=judul_menu,
        labels={"nilai": label_sumbu, "menu_name": ""},
    )
    fig_menu.update_yaxes(categoryorder="total ascending")
    sorot_bar_tertinggi(
        fig_menu, top_menu["nilai"], teks_menu,
        grid_axis="x", margin_r=130, rata_rata=False,
        label_semua=False, tinggi=420,
    )
    st.plotly_chart(fig_menu, width="stretch")
    st.caption("Hanya menu peringkat pertama yang diberi label agar grafik lebih mudah dibaca.")

# ==============================================================================
# TAB 2 — TREN & JAM SIBUK
# ==============================================================================
with tab_tren:
    tren = (
        df_daily_f.groupby(["date", "date_dt", "month", "day_of_week", "is_weekend"], as_index=False)
        .agg(omzet=("daily_revenue", "sum"), porsi=("daily_qty", "sum"))
        .sort_values("date_dt")
    )
    tren["ma7"] = tren["omzet"].rolling(7, min_periods=1).mean()
    tren["omzet_jt"] = tren["omzet"] / 1_000_000
    tren["ma7_jt"] = tren["ma7"] / 1_000_000
    puncak_harian = tren.loc[tren["omzet"].idxmax()]
    tgl_puncak = pd.to_datetime(puncak_harian["date"])
    label_puncak = (
        f"{tgl_puncak.day} {BULAN_MAP.get(tgl_puncak.month, tgl_puncak.month)} {tgl_puncak.year}"
    )

    st.subheader("Omzet harian")
    fig_tren = go.Figure()
    fig_tren.add_trace(go.Scatter(
        x=tren["date_dt"], y=tren["omzet_jt"], mode="lines",
        name="Omzet harian", line=dict(color="#90CAF9", width=1.6),
    ))
    fig_tren.add_trace(go.Scatter(
        x=tren["date_dt"], y=tren["ma7_jt"], mode="lines",
        name="Rata-rata 7 hari", line=dict(color="#0D47A1", width=2.8),
    ))
    fig_tren.update_layout(
        title=f"Omzet harian memuncak pada {label_puncak}",
        xaxis_title="Tanggal", yaxis_title="Omzet (juta Rp)", hovermode="x unified",
    )
    tandai_puncak(fig_tren, tren["date_dt"], tren["omzet_jt"], fmt_jt, label="Puncak")
    gaya_grafik(fig_tren, showlegend=True, margin_r=40, tinggi=420)
    st.plotly_chart(fig_tren, width="stretch")
    st.caption(
        "Garis biru muda = omzet harian. Garis biru tua = rata-rata 7 hari "
        "agar naik-turun lebih mudah dibaca."
    )

    col_bln, col_hari = st.columns(2)
    with col_bln:
        tren["year_month"] = tren["date_dt"].dt.to_period("M").astype(str)
        tren_bln = (
            tren.groupby("year_month", as_index=False)
            .agg(omzet=("omzet", "sum"), porsi=("porsi", "sum"))
            .sort_values("year_month")
        )
        tren_bln["omzet_jt"] = tren_bln["omzet"] / 1_000_000
        tren_bln["bulan_label"] = tren_bln["year_month"].apply(
            lambda ym: f"{BULAN_MAP.get(int(ym.split('-')[1]), ym)} {ym.split('-')[0]}"
        )
        bln_top = tren_bln.loc[tren_bln["omzet"].idxmax()]
        teks_bln = tren_bln["omzet"].apply(fmt_juta).tolist()
        fig_bln = px.bar(
            tren_bln, x="bulan_label", y="omzet_jt", text=teks_bln,
            title=f"Bulan terbaik: {bln_top['bulan_label']}",
            labels={"bulan_label": "", "omzet_jt": "Omzet (juta Rp)"},
        )
        sorot_bar_tertinggi(
            fig_bln, tren_bln["omzet_jt"], teks_bln,
            grid_axis="y", label_semua=False, tinggi=320,
        )
        st.plotly_chart(fig_bln, width="stretch")
        st.caption("Omzet bulanan; hanya bulan tertinggi yang diberi label.")

    with col_hari:
        hari_map = {
            0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis",
            4: "Jumat", 5: "Sabtu", 6: "Minggu",
        }
        per_hari = (
            tren.groupby(["day_of_week", "is_weekend"], as_index=False)["omzet"]
            .mean()
            .sort_values("day_of_week")
        )
        per_hari["omzet_jt"] = per_hari["omzet"] / 1_000_000
        per_hari["nama_hari"] = per_hari["day_of_week"].map(hari_map)
        per_hari["tipe"] = np.where(per_hari["is_weekend"] == 1, "Akhir pekan", "Hari kerja")
        hari_top = per_hari.loc[per_hari["omzet"].idxmax()]
        teks_hari = per_hari["omzet"].apply(fmt_juta).tolist()
        fig_day = px.bar(
            per_hari, x="nama_hari", y="omzet_jt", text=teks_hari, color="tipe",
            color_discrete_map={"Hari kerja": "#90A4AE", "Akhir pekan": "#546E7A"},
            title=f"Hari paling ramai: {hari_top['nama_hari']}",
            labels={"nama_hari": "", "omzet_jt": "Rata-rata omzet (juta Rp)", "tipe": ""},
        )
        sorot_bar_berkelompok(
            fig_day, per_hari, "nama_hari", "omzet_jt", teks_hari,
            sumbu_label="x", label_semua=False,
        )
        fig_day.add_hline(
            y=float(per_hari["omzet_jt"].mean()),
            line=dict(color="#78909C", dash="dot", width=1.2),
            layer="below",
            annotation_text="rata-rata", annotation_position="top right",
            annotation_font=dict(size=10, color="#607D8B"),
        )
        gaya_grafik(fig_day, showlegend=True, tinggi=320)
        st.plotly_chart(fig_day, width="stretch")
        st.caption("Perbandingan rata-rata omzet per hari dalam seminggu.")

    st.subheader("Jam paling ramai")
    jam_df = (
        df_trx_f.assign(jam=df_trx_f["datetime"].dt.hour)
        .groupby("jam", as_index=False)
        .agg(transaksi=("transaction_id", "count"), porsi=("quantity", "sum"))
        .sort_values("jam")
    )
    jam_df["label_jam"] = jam_df["jam"].apply(lambda j: f"{j:02d}:00")
    jam_top = jam_df.loc[jam_df["transaksi"].idxmax()]
    idx_jam = int(jam_df["transaksi"].to_numpy().argmax())
    teks_jam = [""] * len(jam_df)
    teks_jam[idx_jam] = f"{fmt_bulat(jam_df['transaksi'].iloc[idx_jam])} transaksi"
    fig_jam = px.bar(
        jam_df, x="label_jam", y="transaksi", text=teks_jam,
        title=f"Jam tersibuk: {jam_top['label_jam']}",
        labels={"label_jam": "Jam", "transaksi": "Jumlah transaksi"},
    )
    fig_jam.update_xaxes(type="category")
    sorot_bar_tertinggi(
        fig_jam, jam_df["transaksi"], teks_jam,
        grid_axis="y", label_semua=False, tinggi=320,
    )
    st.plotly_chart(fig_jam, width="stretch")
    st.caption("Data simulasi hanya mencakup pukul 06.00–20.59.")

# ==============================================================================
# TAB 3 — STOK & PREDIKSI
# ==============================================================================
with tab_stok:
    st.subheader("Seberapa naik-turun permintaan menu?")
    hari_grid = int(df_daily_f["date"].nunique())
    cv_df = (
        df_daily_f.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(mean_qty=("daily_qty", "mean"), std_qty=("daily_qty", "std"))
    )
    cv_df["std_qty"] = cv_df["std_qty"].fillna(0.0)
    cv_df["cv"] = np.where(
        (cv_df["mean_qty"] > 0) & (hari_grid > 1),
        (cv_df["std_qty"] / cv_df["mean_qty"]).round(3),
        0.0,
    )
    if hari_grid <= 1:
        st.info(
            "Filter saat ini hanya mencakup 1 hari; tingkat naik-turun ditetapkan 0 "
            "karena membutuhkan minimal 2 hari."
        )

    cv_df = cv_df.merge(
        df_menu[["menu_id", "unit", "unit_price", "safety_stock", "initial_stock"]],
        on="menu_id", how="left",
    ).sort_values("cv", ascending=False)
    cv_top = cv_df.iloc[0]
    judul_cv = (
        f"Menu paling naik-turun: {cv_top['menu_name']} "
        f"(CV {fmt_desimal(cv_top['cv'], 3)})"
        if hari_grid > 1
        else "Tingkat naik-turun belum bisa dihitung (butuh minimal 2 hari)"
    )

    fig_cv = px.scatter(
        cv_df, x="mean_qty", y="cv", size="safety_stock", color="category",
        color_discrete_map=WARNA_KATEGORI,
        hover_name="menu_name",
        hover_data={"mean_qty": ":.2f", "cv": ":.3f", "safety_stock": True, "initial_stock": True},
        title=judul_cv,
        labels={
            "mean_qty": "Rata-rata permintaan per hari",
            "cv": "Tingkat naik-turun (CV)",
            "category": "Kategori",
        },
    )
    fig_cv.add_hline(
        y=float(cv_df["cv"].mean()),
        line=dict(color="#78909C", dash="dot", width=1.2),
        layer="below",
        annotation_text="rata-rata", annotation_position="top right",
        annotation_font=dict(size=10, color="#607D8B"),
    )
    if hari_grid > 1:
        tandai_titik_ekstrem(fig_cv, cv_df, "mean_qty", "cv", "menu_name", label="★ Paling naik-turun")
        max_cv = float(cv_df["cv"].max())
        if np.isfinite(max_cv) and max_cv > 0:
            fig_cv.update_yaxes(range=[0, max_cv * 1.18])
    gaya_grafik(fig_cv, showlegend=True, margin_r=40, tinggi=440)
    fig_cv.update_layout(legend_title_text="")
    st.plotly_chart(fig_cv, width="stretch")
    st.caption(
        "Semakin ke atas, permintaan makin sulit diprediksi. "
        "Menu seperti ini perlu stok pengaman lebih besar."
    )

    with st.expander("Lihat tabel stok semua menu"):
        tabel_master = (
            cv_df[["menu_id", "menu_name", "category", "unit", "unit_price", "mean_qty", "cv", "safety_stock", "initial_stock"]]
            .rename(columns={
                "menu_id": "ID", "menu_name": "Menu", "category": "Kategori",
                "unit": "Satuan", "unit_price": "Harga (Rp)", "mean_qty": "Rata-rata/Hari",
                "cv": "Naik-Turun (CV)", "safety_stock": "Stok Aman", "initial_stock": "Stok Awal",
            })
            .copy()
        )
        kolom_cv = "Naik-Turun (CV)"
        cv_maks = float(tabel_master[kolom_cv].max()) if not tabel_master.empty else 0.0
        if not tabel_master.empty:
            idx_cv = tabel_master[kolom_cv].idxmax()
            tabel_master.loc[idx_cv, "Menu"] = "★ " + str(tabel_master.loc[idx_cv, "Menu"])
        st.caption("★ Baris kuning = menu dengan tingkat naik-turun tertinggi.")
        st.dataframe(
            tabel_master.style.apply(
                lambda row: ["background-color: #FFF8E1; font-weight: 700;"] * len(row)
                if row[kolom_cv] == cv_maks else [""] * len(row),
                axis=1,
            ).format({
                kolom_cv: lambda v: fmt_desimal(v, 3),
                "Rata-rata/Hari": lambda v: fmt_desimal(v, 2),
                "Harga (Rp)": lambda v: fmt_bulat(v),
            }),
            width="stretch", hide_index=True,
        )

    st.subheader("Perkiraan 3 hari ke depan & saran belanja stok")
    live_stock_map, live_safety_map, status_fs = ambil_stok_live_fs(
        fs_stock_url_input,
        df_menu,
        fs_token=fs_token_input,
        fs_username=fs_user_input,
        fs_password=fs_pass_input,
    )
    ae_payload, status_sumber, is_live_ae = load_ae_payload(
        df_menu,
        df_daily,
        api_url_input,
        api_key_input,
        live_stock_map,
        live_safety_map=live_safety_map,
        stock_source_mode=stock_source_mode,
    )
    api_label = ae_payload.get("data_label", "tidak_dicantumkan")
    model_info = ae_payload.get("model_info") if isinstance(ae_payload.get("model_info"), dict) else {}
    ae_warnings = ae_payload.get("warnings") if isinstance(ae_payload.get("warnings"), list) else []
    ae_skipped = ae_payload.get("skipped_items") if isinstance(ae_payload.get("skipped_items"), list) else []
    ae_disclaimer = str(ae_payload.get("disclaimer") or "").strip()

    if is_live_ae:
        tier_txt = model_info.get("tier", "-")
        ver_txt = f" v{model_info['version']}" if model_info.get("version") else ""
        st.caption(
            f"🟢 **Live AI aktif** · {model_info.get('name', 'Model AE')}{ver_txt} "
            f"(`{tier_txt}`) · acuan `{ae_payload.get('as_of_date', '-')}`"
        )
    elif normalize_ae_base_url(api_url_input):
        st.warning(status_sumber)

    if ae_warnings or ae_skipped:
        catatan_warn = [f"- {w}" for w in ae_warnings]
        for sk in ae_skipped[:5]:
            if isinstance(sk, dict):
                catatan_warn.append(f"- `{sk.get('menu_id', '?')}` dilewati: {sk.get('reason', '')}")
        if catatan_warn:
            st.info("**Catatan dari layanan AI:**\n" + "\n".join(catatan_warn))

    with st.expander("Sumber & status data prediksi"):
        st.markdown(f"**Sumber prediksi:** {status_sumber}")
        st.markdown(f"**Label data API:** `{api_label}`")
        st.markdown(f"**Tanggal acuan (`as_of_date`):** `{ae_payload.get('as_of_date', '-')}`")
        if model_info:
            st.markdown(f"**Model:** {model_info.get('name', '-')}")
            if model_info.get("tier"):
                st.markdown(f"**Tier model:** `{model_info['tier']}` (versi `{model_info.get('version', '-')}`)")
            if model_info.get("note"):
                st.markdown(f"**Evaluasi:** {model_info['note']}")
        if status_fs:
            st.markdown(f"**Sinkron stok FS:** {status_fs}")
        if ae_disclaimer:
            st.caption(ae_disclaimer)

    raw_recs_all = ae_payload.get("recommendations", [])
    recs_df = pd.DataFrame(raw_recs_all)
    if not recs_df.empty:
        if selected_cat != "Semua kategori":
            recs_df = recs_df[recs_df["category"] == selected_cat]
        if selected_menus:
            recs_df = recs_df[recs_df["menu_name"].isin(selected_menus)]
        recs_df = recs_df.copy()

    if recs_df.empty:
        st.warning("Tidak ada rekomendasi stok untuk pilihan menu ini.")
    else:
        recs_df["_restock_num"] = pd.to_numeric(recs_df["recommended_restock"], errors="coerce")
        kritis = int((recs_df["risk_status"] == "KRITIS").sum())
        waspada = int((recs_df["risk_status"] == "WASPADA").sum())
        aman = int((recs_df["risk_status"] == "AMAN").sum())
        tidak_lengkap = int((recs_df["risk_status"] == "DATA_TIDAK_LENGKAP").sum())
        total_restok = int(recs_df["_restock_num"].fillna(0).sum())

        tampilkan_kpi_stok(kritis, waspada, aman, total_restok)
        if tidak_lengkap > 0:
            st.info(
                f"Ada **{tidak_lengkap} menu** berstatus `DATA_TIDAK_LENGKAP` karena stok saat ini belum diisi "
                "(tidak dihitung sebagai 0)."
            )

        prioritas = recs_df.sort_values(
            ["_restock_num", "menu_id"], ascending=[False, True], na_position="last"
        )
        if kritis > 0:
            p_kritis = prioritas[prioritas["risk_status"] == "KRITIS"]
            p = p_kritis.iloc[0] if not p_kritis.empty else prioritas.iloc[0]
            if pd.notna(p["_restock_num"]):
                st.warning(
                    f"Ada **{kritis} menu** yang perlu segera dibeli. "
                    f"Prioritas utama: **{p['menu_name']}** — saran restok "
                    f"**{int(p['_restock_num'])} {p['unit']}**."
                )
            else:
                st.warning(f"Ada **{kritis} menu** berstatus KRITIS.")
        elif waspada > 0:
            st.info(f"Ada **{waspada} menu** yang perlu dipantau, tetapi belum kritis.")
        elif tidak_lengkap == len(recs_df):
            st.info("Stok seluruh menu terpilih belum diisi. Isi stok dulu untuk menghitung saran belanja.")
        else:
            st.success("Semua stok menu yang memiliki data lengkap masih aman.")

        st.markdown("#### Perkiraan total permintaan gerai")
        filtered_ids = set(recs_df["menu_id"].astype(str))
        as_of_dt = pd.to_datetime(ae_payload.get("as_of_date", df_daily["date_dt"].max()))
        hist_total = (
            df_daily[(df_daily["menu_id"].isin(filtered_ids)) & (df_daily["date_dt"] <= as_of_dt)]
            .groupby("date", as_index=False)["daily_qty"]
            .sum()
            .sort_values("date")
            .tail(14)
        )
        fc_agg = {}
        for _, r in recs_df.iterrows():
            for item in _safe_daily_forecast(r.get("daily_forecast")):
                fc_agg[item["date"]] = fc_agg.get(item["date"], 0.0) + item["predicted_qty"]
        fc_total_df = pd.DataFrame(
            [{"date": d, "pred": round(v, 1)} for d, v in sorted(fc_agg.items())]
        )

        fig_store = go.Figure()
        fig_store.add_trace(go.Scatter(
            x=hist_total["date"], y=hist_total["daily_qty"], mode="lines+markers",
            name="Penjualan 14 hari terakhir", line=dict(color="#1565C0", width=2.5),
        ))
        if not fc_total_df.empty and not hist_total.empty:
            fig_store.add_trace(go.Scatter(
                x=[hist_total["date"].iloc[-1]] + fc_total_df["date"].tolist(),
                y=[float(hist_total["daily_qty"].iloc[-1])] + fc_total_df["pred"].tolist(),
                mode="lines+markers", name="Perkiraan 3 hari",
                line=dict(color="#E65100", width=2.8, dash="dash"),
                marker=dict(symbol="diamond", size=9),
            ))
        fig_store.update_layout(
            title="Penjualan terakhir vs perkiraan 3 hari ke depan",
            xaxis_title="Tanggal", yaxis_title="Jumlah terjual (porsi/gelas)",
            hovermode="x unified",
        )
        tandai_puncak(
            fig_store, hist_total["date"], hist_total["daily_qty"],
            lambda v: fmt_bulat(v), label="Puncak historis",
        )
        if not fc_total_df.empty:
            tandai_puncak(
                fig_store, fc_total_df["date"], fc_total_df["pred"],
                lambda v: fmt_desimal(v, 1), label="Puncak perkiraan",
            )
        gaya_grafik(fig_store, showlegend=True, margin_r=40, tinggi=400)
        st.plotly_chart(fig_store, width="stretch")
        st.caption(
            "Garis putus-putus adalah perkiraan total 3 hari yang dibagi rata per hari "
            "(bukan angka pasti dan bukan prediksi pola naik-turun tiap hari)."
        )

        st.markdown("#### Prioritas belanja stok")
        top_restok = (
            recs_df[recs_df["_restock_num"].fillna(0) > 0]
            .sort_values("_restock_num", ascending=False)
            .head(8)
            .copy()
        )
        if top_restok.empty:
            st.success("Belum ada menu yang perlu dibeli; seluruh stok terisi masih aman.")
        else:
            top_restok["recommended_restock_int"] = top_restok["_restock_num"].astype(int)
            teks_restok = top_restok["recommended_restock_int"].apply(lambda v: f"{int(v)}").tolist()
            fig_restok = px.bar(
                top_restok, x="recommended_restock_int", y="menu_name", orientation="h",
                color="risk_status", color_discrete_map=WARNA_RISIKO, text=teks_restok,
                title=f"Paling banyak dibutuhkan: {top_restok.iloc[0]['menu_name']}",
                labels={
                    "recommended_restock_int": "Saran belanja (unit)",
                    "menu_name": "",
                    "risk_status": "Status",
                },
            )
            fig_restok.update_yaxes(categoryorder="total ascending")
            sorot_bar_berkelompok(
                fig_restok, top_restok, "menu_name", "recommended_restock_int",
                teks_restok, sumbu_label="y", label_semua=False,
            )
            gaya_grafik(fig_restok, grid_axis="x", showlegend=True, margin_r=70, tinggi=360)
            st.plotly_chart(fig_restok, width="stretch")
            st.caption(
                "Panjang batang = jumlah yang disarankan untuk dibeli. "
                "Warna = status stok."
            )

        with st.expander("Lihat detail per menu & coba simulator stok"):
            sim_l, sim_r = st.columns([1.6, 1])
            with sim_l:
                menu_pilih = st.selectbox(
                    "Pilih menu",
                    options=recs_df["menu_name"].tolist(),
                )
                row_pred = recs_df[recs_df["menu_name"] == menu_pilih].iloc[0]
                hist_menu = (
                    df_daily[(df_daily["menu_id"] == row_pred["menu_id"]) & (df_daily["date_dt"] <= as_of_dt)]
                    .sort_values("date_dt")
                    .tail(21)
                )
                fc_df = pd.DataFrame(_safe_daily_forecast(row_pred.get("daily_forecast")))

                fig_split = go.Figure()
                fig_split.add_trace(go.Scatter(
                    x=hist_menu["date"], y=hist_menu["daily_qty"], mode="lines+markers",
                    name="21 hari terakhir", line=dict(color="#1565C0", width=2.5),
                ))
                if not fc_df.empty and not hist_menu.empty:
                    fig_split.add_trace(go.Scatter(
                        x=[hist_menu["date"].iloc[-1]] + fc_df["date"].tolist(),
                        y=[float(hist_menu["daily_qty"].iloc[-1])] + fc_df["predicted_qty"].tolist(),
                        mode="lines+markers", name="Perkiraan 3 hari",
                        line=dict(color="#E65100", width=2.8, dash="dash"),
                        marker=dict(symbol="diamond", size=9),
                    ))
                fig_split.update_layout(
                    title=f"{menu_pilih} — riwayat vs perkiraan",
                    xaxis_title="Tanggal", yaxis_title=f"Jumlah ({row_pred['unit']})",
                    hovermode="x unified",
                )
                tandai_puncak(
                    fig_split, hist_menu["date"], hist_menu["daily_qty"],
                    lambda v: f"{fmt_bulat(v)} {row_pred['unit']}", label="Puncak historis",
                )
                if not fc_df.empty:
                    tandai_puncak(
                        fig_split, fc_df["date"], fc_df["predicted_qty"],
                        lambda v: f"{fmt_desimal(v, 1)} {row_pred['unit']}",
                        label="Puncak perkiraan",
                        textposition="top left",
                    )
                max_split_vals = []
                if not hist_menu.empty:
                    max_split_vals.append(float(hist_menu["daily_qty"].max()))
                if not fc_df.empty and "predicted_qty" in fc_df.columns:
                    max_split_vals.append(float(fc_df["predicted_qty"].max()))
                if max_split_vals and max(max_split_vals) > 0:
                    fig_split.update_yaxes(range=[0, max(max_split_vals) * 1.24])
                gaya_grafik(fig_split, showlegend=True, margin_r=48, tinggi=380)
                st.plotly_chart(fig_split, width="stretch")

                meta_parts = []
                iv = row_pred.get("prediction_interval")
                if isinstance(iv, dict) and iv.get("low") is not None and iv.get("high") is not None:
                    cov_pct = int(round(float(iv.get("coverage", 0.8)) * 100))
                    meta_parts.append(
                        f"**Kisaran {cov_pct}% (3 hari):** "
                        f"{fmt_desimal(float(iv['low']), 1)} – {fmt_desimal(float(iv['high']), 1)} {row_pred['unit']}"
                    )
                tr = row_pred.get("recent_trend")
                if isinstance(tr, dict) and tr.get("trend_pct") is not None:
                    tp = float(tr["trend_pct"])
                    tanda = "+" if tp > 0 else ""
                    meta_parts.append(f"**Tren 7 hari:** {tanda}{fmt_desimal(tp, 1)}%")
                iq = row_pred.get("input_quality")
                if isinstance(iq, str) and iq:
                    meta_parts.append(f"**Kelengkapan input:** `{iq}`")
                if meta_parts:
                    st.caption(" · ".join(meta_parts))
                if row_pred.get("below_forecast_demand") is True:
                    st.caption("⚠️ Stok saat ini lebih rendah dari estimasi permintaan 3 hari (risiko kehabisan stok).")

            with sim_r:
                st.markdown("**Coba hitung sendiri**")
                raw_curr = row_pred.get("current_stock")
                has_curr = pd.notna(raw_curr) and raw_curr is not None
                curr_default = int(raw_curr) if has_curr else 0
                if has_curr:
                    st.caption("Ubah sisa stok untuk melihat perubahan saran belanja.")
                else:
                    st.caption("Stok menu ini belum diisi (`DATA_TIDAK_LENGKAP`). Masukkan sisa stok untuk simulasi.")
                sim_stok = st.number_input(
                    f"Sisa stok sekarang ({row_pred['unit']})",
                    min_value=0,
                    max_value=max(500, curr_default + 100),
                    value=curr_default,
                    step=1,
                    key=f"sim_stok_{row_pred['menu_id']}_{curr_default if has_curr else 'none'}",
                )
                pred_val = float(row_pred["predicted_3d_qty"])
                safe_val = int(row_pred["safety_stock"])
                sim_restock = hitung_restock_baku(pred_val, safe_val, sim_stok)
                sim_status = klasifikasi_risiko(sim_stok, pred_val, safe_val)
                st.metric(
                    f"Saran belanja ({row_pred['unit']})",
                    f"{sim_restock} {row_pred['unit']}",
                    f"Status: {sim_status}",
                )
                st.code(
                    f"Rumus:\nmax(0, ceil(Pred_3_Hari)\n  + Stok_Aman - Sisa_Stok)\n"
                    f"= max(0, ceil({pred_val}) + {safe_val} - {sim_stok})\n"
                    f"= {sim_restock} {row_pred['unit']} [{sim_status}]",
                    language="text",
                )

        with st.expander("Lihat tabel lengkap saran belanja stok"):
            tampil_df = recs_df.copy()
            has_interval = (
                "prediction_interval" in tampil_df.columns
                and tampil_df["prediction_interval"].apply(lambda x: isinstance(x, dict)).any()
            )
            has_trend = (
                "recent_trend" in tampil_df.columns
                and tampil_df["recent_trend"].apply(lambda x: isinstance(x, dict) and x.get("trend_pct") is not None).any()
            )
            if has_interval:
                tampil_df["kisaran_80"] = tampil_df["prediction_interval"].apply(
                    lambda iv: (
                        f"{fmt_desimal(float(iv['low']), 1)} – {fmt_desimal(float(iv['high']), 1)}"
                        if isinstance(iv, dict) and iv.get("low") is not None and iv.get("high") is not None
                        else "-"
                    )
                )
            if has_trend:
                tampil_df["tren_7d"] = tampil_df["recent_trend"].apply(
                    lambda tr: (
                        f"{'+' if float(tr['trend_pct']) > 0 else ''}{fmt_desimal(float(tr['trend_pct']), 1)}%"
                        if isinstance(tr, dict) and tr.get("trend_pct") is not None
                        else "-"
                    )
                )

            tampil_cols = [
                "menu_id", "menu_name", "category", "risk_status",
                "current_stock", "safety_stock", "predicted_3d_qty",
            ]
            if has_interval:
                tampil_cols.append("kisaran_80")
            tampil_cols += ["recommended_restock", "unit"]
            if has_trend:
                tampil_cols.append("tren_7d")
            tampil_cols.append("calculation_basis")
            tampil_cols = [c for c in tampil_cols if c in tampil_df.columns]

            tabel_restok = (
                tampil_df[tampil_cols]
                .rename(columns={
                    "menu_id": "ID", "menu_name": "Menu", "category": "Kategori",
                    "risk_status": "Status", "current_stock": "Stok Saat Ini",
                    "safety_stock": "Stok Aman", "predicted_3d_qty": "Perkiraan 3 Hari",
                    "kisaran_80": "Kisaran 80%", "recommended_restock": "Saran Belanja",
                    "unit": "Satuan", "tren_7d": "Tren 7 Hari",
                    "calculation_basis": "Dasar Perhitungan",
                })
                .sort_values(["Saran Belanja", "ID"], ascending=[False, True], na_position="last")
                .copy()
            )
            if not tabel_restok.empty and "Saran Belanja" in tabel_restok.columns:
                sb_num = pd.to_numeric(tabel_restok["Saran Belanja"], errors="coerce")
                if sb_num.notna().any():
                    idx_restok = sb_num.idxmax()
                    if float(sb_num.loc[idx_restok]) > 0:
                        tabel_restok.loc[idx_restok, "Menu"] = (
                            "★ " + str(tabel_restok.loc[idx_restok, "Menu"])
                        )
            st.caption(
                "★ Baris kuning = saran belanja terbesar. Warna status: "
                "merah = segera dibeli, oranye = dipantau, hijau = aman, abu-abu = stok belum diisi."
            )
            fmt_restok = {
                "Stok Saat Ini": lambda v: "Belum diisi" if pd.isna(v) else fmt_bulat(v),
                "Stok Aman": lambda v: fmt_bulat(v),
                "Perkiraan 3 Hari": lambda v: fmt_desimal(v, 1),
                "Saran Belanja": lambda v: "Isi stok dulu" if pd.isna(v) else fmt_bulat(v),
            }
            fmt_restok = {k: v for k, v in fmt_restok.items() if k in tabel_restok.columns}
            styler_restok = gaya_tabel_restock(tabel_restok, "Saran Belanja", "Status")
            if fmt_restok:
                styler_restok = styler_restok.format(fmt_restok)
            st.dataframe(styler_restok, width="stretch", hide_index=True)

        with st.expander("Ringkasan penjelasan & rekomendasi", expanded=is_live_ae):
            filtered_ae_payload = prepare_recommendation_for_insight(ae_payload, filtered_ids)
            is_unfiltered_trx = (
                start_d == min_date
                and end_d == max_date
                and selected_cat == "Semua kategori"
                and not selected_menus
            )
            is_menu_filtered = len(filtered_ids) < len(raw_recs_all)

            if is_live_ae:
                base_url_live = normalize_ae_base_url(api_url_input)
                scope_choice = "full"
                if is_menu_filtered:
                    scope_label = st.radio(
                        "Cakupan ringkasan AI:",
                        [
                            f"Seluruh {len(raw_recs_all)} menu gerai (disarankan)",
                            f"Hanya {len(filtered_ids)} menu terfilter",
                        ],
                        horizontal=True,
                        key="insight_scope_radio",
                    )
                    scope_choice = "filtered" if scope_label.startswith("Hanya") else "full"

                rec_for_insight = (
                    filtered_ae_payload
                    if scope_choice == "filtered"
                    else prepare_recommendation_for_insight(ae_payload)
                )
                is_full_dates = start_d == min_date and end_d == max_date
                if scope_choice == "full":
                    df_kpi_src = (
                        df_trx
                        if is_full_dates
                        else df_trx[
                            (df_trx["order_date_dt"].dt.date >= start_d)
                            & (df_trx["order_date_dt"].dt.date <= end_d)
                        ]
                    )
                    kpi_for_insight = build_kpi_summary(
                        df_kpi_src,
                        full_kpi_json=load_full_kpi_json(),
                        is_unfiltered=is_full_dates,
                    )
                else:
                    kpi_for_insight = build_kpi_summary(
                        df_trx_f,
                        full_kpi_json=load_full_kpi_json(),
                        is_unfiltered=is_unfiltered_trx,
                    )
                insight_sig = hashlib.sha256(
                    json.dumps(
                        {
                            "url": base_url_live,
                            "scope": scope_choice,
                            "rec": rec_for_insight.get("recommendations", []),
                            "kpi": kpi_for_insight,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()[:20]

                insight_store = st.session_state.setdefault("ae_insight_cache", {})
                col_ai_btn, col_ai_note = st.columns([1, 2.6])
                with col_ai_btn:
                    gen_clicked = st.button("Buat Ringkasan AI", key="btn_generate_ai_insight", width="stretch")
                with col_ai_note:
                    st.caption(
                        "Memanggil `POST /api/v1/insight` hanya saat tombol diklik untuk menghemat kuota Gemini "
                        "(hasil sukses di-cache 10 menit di server AI)."
                    )

                insight_err_msg = ""
                if gen_clicked:
                    try:
                        with st.spinner("Menyusun & memverifikasi angka ringkasan AI..."):
                            res_ins = post_insight(
                                base_url_live,
                                recommendation=rec_for_insight,
                                kpi_summary=kpi_for_insight,
                                api_key=api_key_input,
                                timeout=DEFAULT_INSIGHT_TIMEOUT,
                            )
                        val_info = res_ins.get("validation") or {}
                        if val_info.get("passed") is True and res_ins.get("insight_text"):
                            insight_store[insight_sig] = res_ins
                        else:
                            insight_err_msg = (
                                "Keluaran `/api/v1/insight` tidak lolos verifikasi angka (`validation.passed = false`); "
                                "menampilkan narasi cadangan lokal."
                            )
                    except AEClientError as err:
                        insight_err_msg = f"Gagal memanggil `/api/v1/insight` ({err}). Menampilkan narasi cadangan lokal."
                    except Exception as err:
                        insight_err_msg = (
                            f"Terjadi kendala saat membuat ringkasan AI ({type(err).__name__}). "
                            "Menampilkan narasi cadangan lokal."
                        )

                if insight_err_msg:
                    st.warning(insight_err_msg)

                saved_ins = insight_store.get(insight_sig)
                if isinstance(saved_ins, dict):
                    mode_ins = saved_ins.get("mode", "deterministic_fallback")
                    latency_ms = saved_ins.get("latency_ms", 0)
                    cache_txt = " · dari cache" if saved_ins.get("cached") else ""
                    if mode_ins == "genai":
                        mdl = saved_ins.get("model") or "gemini"
                        st.success(f"**Ringkasan AI** (`{mdl}` · {latency_ms} ms{cache_txt} · angka terverifikasi)")
                    else:
                        reason_fb = saved_ins.get("fallback_reason") or "fallback"
                        st.info(
                            f"**Ringkasan otomatis** (mode cadangan AE · alasan: `{reason_fb}` · "
                            f"{latency_ms} ms · angka terverifikasi)"
                        )
                    st.markdown(str(saved_ins["insight_text"]).replace("$", r"\$"))
                else:
                    st.caption("Klik **Buat Ringkasan AI** di atas untuk narasi Gemini; di bawah ini ringkasan otomatis lokal.")
                    st.markdown(
                        buat_narasi_fallback(
                            total_omzet, rata_omzet_hari, total_porsi, filtered_ae_payload
                        )
                    )
            else:
                st.markdown(
                    buat_narasi_fallback(
                        total_omzet, rata_omzet_hari, total_porsi, filtered_ae_payload
                    )
                )
