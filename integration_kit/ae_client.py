"""
integration_kit/ae_client.py
Klien HTTP & validator kontrak untuk menghubungkan modul Data Science (Streamlit)
dengan layanan REST API AI Engineer (`warkop-segoro401-ai`, FastAPI).

Kontrak referensi: `warkop-segoro401-ai/docs/API_CONTRACT.md`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Mapping

import pandas as pd
import requests

DEFAULT_HISTORY_DAYS = 14
MAX_HISTORY_DAYS = 400
MAX_KPI_JSON_CHARS = 8000

DEFAULT_HEALTH_TIMEOUT = 60
DEFAULT_RECOMMEND_TIMEOUT = 60
DEFAULT_INSIGHT_TIMEOUT = 30

REQUIRED_REC_FIELDS = {
    "menu_id",
    "menu_name",
    "category",
    "unit",
    "current_stock",
    "safety_stock",
    "predicted_3d_qty",
    "recommended_restock",
    "risk_status",
}
VALID_RISK_STATUSES = {"KRITIS", "WASPADA", "AMAN", "DATA_TIDAK_LENGKAP"}

_KNOWN_SUFFIX_RE = re.compile(
    r"/(?:api/v1/(?:recommend|predict|insight|model-info|catalog|restock)|health|docs|openapi\.json)/?$",
    re.IGNORECASE,
)
_FS_KNOWN_SUFFIX_RE = re.compile(
    r"/(?:api(?:/v1)?/(?:menus|produk|stok|auth/login|health|db-health)|api)/?$",
    re.IGNORECASE,
)


class AEClientError(RuntimeError):
    """Kesalahan komunikasi atau respons non-200 dari layanan AI AE."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def normalize_ae_base_url(raw_url: str) -> str:
    """Normalisasi URL layanan AE menjadi base URL (tanpa trailing slash/path endpoint)."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    url = url.rstrip("/")
    url = _KNOWN_SUFFIX_RE.sub("", url).rstrip("/")
    return url


def normalize_fs_base_url(raw_url: str) -> str:
    """Normalisasi URL backend FS (`backend-segoro401`) menjadi root URL (mis. `http://localhost:3000`)."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    url = url.rstrip("/")
    url = _FS_KNOWN_SUFFIX_RE.sub("", url).rstrip("/")
    return url


def resolve_fs_menus_url(raw_url: str) -> str:
    """Resolve input URL FS menjadi endpoint GET daftar menu/stok (default `/api/menus`)."""
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    lower = url.lower()
    if lower.endswith(("/menus", "/produk")):
        return url
    if lower.endswith("/api") or lower.endswith("/api/v1"):
        return f"{url}/menus"
    root = normalize_fs_base_url(url)
    return f"{root}/api/menus"


def fs_bearer_headers(token: str = "") -> dict[str, str]:
    """Bangun header `Authorization: Bearer <token>` untuk backend FS."""
    tok = (token or "").strip()
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def login_fs_backend(
    fs_url: str,
    username: str,
    password: str,
    timeout: float = 15.0,
) -> str:
    """Login ke `POST {fs_root}/api/auth/login` (`backend-segoro401`) dan kembalikan token JWT."""
    root = normalize_fs_base_url(fs_url)
    if not root:
        raise AEClientError("URL backend FS masih kosong.")
    login_url = f"{root}/api/auth/login"
    try:
        resp = requests.post(
            login_url,
            json={"username": username.strip(), "password": password},
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise AEClientError(f"Login FS timeout setelah {int(timeout)} detik.", code="timeout") from exc
    except requests.RequestException as exc:
        raise AEClientError(f"Tidak dapat terhubung ke login FS ({type(exc).__name__}).", code="network") from exc

    try:
        body = resp.json()
    except ValueError:
        body = {}

    if resp.status_code != 200:
        msg = body.get("message") if isinstance(body, dict) else None
        raise AEClientError(
            f"Login FS gagal (HTTP {resp.status_code}): {msg or 'Periksa username/password.'}",
            status_code=resp.status_code,
            code="fs_auth_failed",
        )
    token = body.get("token") if isinstance(body, dict) else None
    if not isinstance(token, str) or not token.strip():
        raise AEClientError("Respons login FS tidak memuat field `token`.", status_code=resp.status_code)
    return token.strip()


def _norm_menu_name(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "").strip().lower())


def parse_fs_stock_items(
    raw_payload: Any,
    df_menu: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, int], int]:
    """Petakan respons `GET /api/menus` (`backend-segoro401` atau kontrak DS) ke kode `MNU-001..030`.

    Mendukung baik format DS (`menu_id`, `menu_name`, `current_stock`, `safety_stock`)
    maupun format `backend-segoro401` (`id`, `nama`, `stok`, `stok_aman`).

    Returns `(stock_map, safety_map, unmapped_count)`.
    """
    if isinstance(raw_payload, list):
        items = raw_payload
    elif isinstance(raw_payload, dict):
        items = raw_payload.get("data", raw_payload.get("items", raw_payload.get("menus", [])))
        if not isinstance(items, list):
            items = []
    else:
        items = []

    valid_ids = {str(x).strip() for x in df_menu["menu_id"].tolist()}
    name_to_id = {
        _norm_menu_name(row["menu_name"]): str(row["menu_id"]).strip()
        for _, row in df_menu.iterrows()
    }

    stock_map: dict[str, int] = {}
    safety_map: dict[str, int] = {}
    unmapped = 0

    for it in items:
        if not isinstance(it, dict):
            continue

        canonical_id: str | None = None
        raw_mid = it.get("menu_id")
        if raw_mid is not None and str(raw_mid).strip() in valid_ids:
            canonical_id = str(raw_mid).strip()

        if canonical_id is None:
            raw_name = it.get("menu_name") if it.get("menu_name") is not None else it.get("nama")
            norm_nm = _norm_menu_name(raw_name)
            if norm_nm and norm_nm in name_to_id:
                canonical_id = name_to_id[norm_nm]

        if canonical_id is None:
            raw_num_id = it.get("id") if it.get("id") is not None else raw_mid
            if raw_num_id is not None and not isinstance(raw_num_id, bool):
                try:
                    num_id = int(str(raw_num_id).strip())
                    cand = f"MNU-{num_id:03d}"
                    if cand in valid_ids:
                        canonical_id = cand
                except (TypeError, ValueError):
                    pass

        if canonical_id is None:
            unmapped += 1
            continue

        raw_stock = None
        for sk in ("current_stock", "stock", "stok"):
            if sk in it and it[sk] is not None:
                raw_stock = it[sk]
                break
        if raw_stock is not None and not isinstance(raw_stock, bool):
            try:
                stock_map[canonical_id] = max(0, int(round(float(raw_stock))))
            except (TypeError, ValueError):
                pass

        raw_safe = None
        for sfk in ("safety_stock", "stok_aman"):
            if sfk in it and it[sfk] is not None:
                raw_safe = it[sfk]
                break
        if raw_safe is not None and not isinstance(raw_safe, bool):
            try:
                safety_map[canonical_id] = max(0, int(round(float(raw_safe))))
            except (TypeError, ValueError):
                pass

    return stock_map, safety_map, unmapped


def auth_headers(api_key: str = "") -> dict[str, str]:
    """Bangun header autentikasi `X-API-Key` bila kunci diisi."""
    key = (api_key or "").strip()
    return {"X-API-Key": key} if key else {}


def key_fingerprint(api_key: str = "") -> str:
    """Hash pendek non-sensitif dari API key untuk membedakan entri cache."""
    key = (api_key or "").strip()
    if not key:
        return "no_key"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def extract_api_error(resp: requests.Response) -> tuple[str, str | None]:
    """Ubah error seragam FastAPI AE menjadi pesan Bahasa Indonesia yang aman (tanpa bocorkan key)."""
    code: str | None = None
    try:
        body = resp.json()
    except ValueError:
        body = None

    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        err = body["error"]
        code = str(err.get("code") or "") or None
        msg = str(err.get("message") or "").strip()
        details = err.get("details")
        detail_txt = ""
        if isinstance(details, list) and details:
            parts = []
            for d in details[:3]:
                if isinstance(d, dict):
                    fld = d.get("field", "")
                    dmsg = d.get("message", "")
                    parts.append(f"{fld}: {dmsg}" if fld else str(dmsg))
                else:
                    parts.append(str(d))
            if parts:
                detail_txt = " (" + "; ".join(parts) + ")"
        prefix = f"HTTP {resp.status_code}" + (f" [{code}]" if code else "")
        return f"{prefix}: {msg or 'Permintaan ditolak.'}{detail_txt}", code

    if resp.status_code == 401:
        return "HTTP 401 [unauthorized]: Header X-API-Key salah atau belum diisi.", "unauthorized"
    return f"HTTP {resp.status_code}: {resp.reason or 'Respons error dari layanan AI.'}", None


def _to_json_qty(val: float) -> int | float:
    num = max(0.0, float(val))
    if num.is_integer():
        return int(num)
    return round(num, 3)


def build_recommend_payload(
    df_menu: pd.DataFrame,
    df_daily: pd.DataFrame,
    as_of_date: str,
    stock_map: Mapping[str, int | None] | None = None,
    safety_map: Mapping[str, int] | None = None,
    history_days: int = DEFAULT_HISTORY_DAYS,
    data_label: str = "simulasi",
    include_safety_stock: bool = True,
) -> dict[str, Any]:
    """Susun body JSON valid untuk `POST /api/v1/recommend` (`extra='forbid'`).

    Selalu mengirim SEMUA menu di `df_menu` agar model Tier-1 (`lgbm_store`) aktif.
    Hari kosong di antara rentang riwayat otomatis diisi 0.
    """
    if history_days < 1 or history_days > MAX_HISTORY_DAYS:
        raise ValueError(f"history_days harus di antara 1 dan {MAX_HISTORY_DAYS}.")

    as_of_ts = pd.Timestamp(as_of_date).normalize()
    daily = df_daily[["menu_id", "date", "daily_qty"]].copy()
    daily["date_dt"] = pd.to_datetime(daily["date"]).dt.normalize()
    daily = daily[daily["date_dt"] <= as_of_ts]

    if daily.empty:
        raise ValueError(f"Tidak ada data harian pada atau sebelum tanggal {as_of_ts.strftime('%Y-%m-%d')}.")

    min_avail = daily["date_dt"].min()
    wanted_start = as_of_ts - pd.Timedelta(days=history_days - 1)
    start_ts = max(wanted_start, min_avail)
    date_grid = pd.date_range(start=start_ts, end=as_of_ts, freq="D")

    agg = (
        daily[daily["date_dt"] >= start_ts]
        .groupby(["menu_id", "date_dt"], as_index=False)["daily_qty"]
        .sum()
    )
    pivot = (
        agg.pivot(index="date_dt", columns="menu_id", values="daily_qty")
        .reindex(date_grid, fill_value=0.0)
        .fillna(0.0)
    )

    items: list[dict[str, Any]] = []
    menus_sorted = df_menu.sort_values("menu_id")
    for _, row in menus_sorted.iterrows():
        mid = str(row["menu_id"]).strip()
        if mid in pivot.columns:
            series = [_to_json_qty(v) for v in pivot[mid].tolist()]
        else:
            series = [0] * len(date_grid)

        item: dict[str, Any] = {
            "menu_id": mid,
            "recent_daily_qty": series,
        }
        if stock_map is not None and mid in stock_map:
            raw_stock = stock_map[mid]
            item["current_stock"] = None if raw_stock is None else max(0, int(raw_stock))
        else:
            item["current_stock"] = None

        if include_safety_stock:
            if safety_map is not None and mid in safety_map and safety_map[mid] is not None:
                item["safety_stock"] = max(0, int(safety_map[mid]))
            elif "safety_stock" in row and pd.notna(row["safety_stock"]):
                item["safety_stock"] = max(0, int(row["safety_stock"]))

        items.append(item)

    label = "riil" if str(data_label).strip().lower() == "riil" else "simulasi"
    return {
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "data_label": label,
        "items": items,
    }


def _check_non_negative_number(raw_val: Any, menu_id: Any, field: str) -> tuple[bool, str]:
    if isinstance(raw_val, bool):
        return False, f"Item {menu_id} memiliki tipe boolean pada `{field}`."
    try:
        num_val = float(raw_val)
    except (TypeError, ValueError):
        return False, f"Item {menu_id} memiliki tipe non-numerik pada `{field}`."
    if not math.isfinite(num_val):
        return False, f"Item {menu_id} memiliki nilai tidak terhingga/NaN pada `{field}`."
    if num_val < 0:
        return False, f"Item {menu_id} memiliki nilai negatif pada `{field}`."
    return True, "OK"


def validate_recommend_response(payload: Any) -> tuple[bool, str]:
    """Validasi skema respons `/api/v1/recommend` (termasuk status `DATA_TIDAK_LENGKAP`)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("recommendations"), list):
        return False, "Field `recommendations` tidak ditemukan atau bukan list."
    if len(payload["recommendations"]) == 0:
        return False, "Daftar `recommendations` kosong."

    for idx, item in enumerate(payload["recommendations"]):
        if not isinstance(item, dict):
            return False, f"Item ke-{idx} bukan objek JSON."
        kurang = REQUIRED_REC_FIELDS - set(item.keys())
        if kurang:
            return False, f"Item {item.get('menu_id', idx)} kekurangan field wajib: {sorted(kurang)}."

        mid = item["menu_id"]
        risk_val = item.get("risk_status")
        if not isinstance(risk_val, str) or risk_val not in VALID_RISK_STATUSES:
            return False, (
                f"Item {mid} memiliki `risk_status` tidak valid ({risk_val!r}); "
                f"harus salah satu dari {sorted(VALID_RISK_STATUSES)}."
            )

        for num_field in ("safety_stock", "predicted_3d_qty"):
            ok, msg = _check_non_negative_number(item[num_field], mid, num_field)
            if not ok:
                return False, msg

        if risk_val == "DATA_TIDAK_LENGKAP":
            for opt_field in ("current_stock", "recommended_restock"):
                if item[opt_field] is not None:
                    ok, msg = _check_non_negative_number(item[opt_field], mid, opt_field)
                    if not ok:
                        return False, msg
        else:
            for req_num in ("current_stock", "recommended_restock"):
                if item[req_num] is None:
                    return False, f"Item {mid} berstatus `{risk_val}` tetapi `{req_num}` bernilai null."
                ok, msg = _check_non_negative_number(item[req_num], mid, req_num)
                if not ok:
                    return False, msg

    return True, "OK"


def recompute_summary(recommendations: list[dict[str, Any]]) -> dict[str, int]:
    """Hitung ulang blok `summary` dari daftar `recommendations`."""
    count = lambda s: sum(1 for r in recommendations if r.get("risk_status") == s)  # noqa: E731
    total_restock = sum(
        int(r["recommended_restock"])
        for r in recommendations
        if r.get("recommended_restock") is not None
    )
    return {
        "total_menu": len(recommendations),
        "menu_kritis": count("KRITIS"),
        "menu_waspada": count("WASPADA"),
        "menu_aman": count("AMAN"),
        "menu_data_tidak_lengkap": count("DATA_TIDAK_LENGKAP"),
        "total_unit_restock": int(total_restock),
    }


def prepare_recommendation_for_insight(
    ae_payload: dict[str, Any],
    allowed_menu_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Siapkan salinan JSON bersih dari `ae_payload` untuk dikirim ke `POST /api/v1/insight`.

    Menggunakan dict asli (bukan DataFrame.to_dict) agar nilai `None` tidak berubah jadi `NaN`.
    """
    cleaned = copy.deepcopy(ae_payload)
    recs = cleaned.get("recommendations", [])
    if allowed_menu_ids is not None:
        recs = [r for r in recs if str(r.get("menu_id")) in allowed_menu_ids]
        cleaned["recommendations"] = recs
    cleaned["summary"] = recompute_summary(recs)
    return cleaned


def build_kpi_summary(
    df_trx_f: pd.DataFrame,
    full_kpi_json: dict[str, Any] | None = None,
    is_unfiltered: bool = False,
) -> dict[str, Any]:
    """Susun `kpi_summary` ringkas (dijamin <= 8.000 karakter) untuk `POST /api/v1/insight`."""
    if is_unfiltered and isinstance(full_kpi_json, dict):
        if len(json.dumps(full_kpi_json, ensure_ascii=False)) <= MAX_KPI_JSON_CHARS:
            return full_kpi_json

    total_omzet = int(df_trx_f["total_price"].sum())
    total_porsi = int(df_trx_f["quantity"].sum())
    total_trx = int(len(df_trx_f))
    hari_aktif = int(df_trx_f["order_date"].nunique())
    rata_omzet = round(total_omzet / hari_aktif, 1) if hari_aktif > 0 else 0.0

    kat_df = (
        df_trx_f.groupby("category", as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_qty=("quantity", "sum"))
        .sort_values("total_omzet", ascending=False)
    )
    kategori_teratas = [
        {
            "category": str(r["category"]),
            "total_omzet": int(r["total_omzet"]),
            "persen_omzet": round(float(r["total_omzet"]) / total_omzet * 100, 1) if total_omzet > 0 else 0.0,
            "total_qty": int(r["total_qty"]),
        }
        for _, r in kat_df.head(4).iterrows()
    ]

    menu_df = (
        df_trx_f.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_qty=("quantity", "sum"))
        .sort_values("total_omzet", ascending=False)
    )
    top_menu = [
        {
            "menu_id": str(r["menu_id"]),
            "menu_name": str(r["menu_name"]),
            "category": str(r["category"]),
            "total_omzet": int(r["total_omzet"]),
            "persen_omzet": round(float(r["total_omzet"]) / total_omzet * 100, 2) if total_omzet > 0 else 0.0,
            "total_qty": int(r["total_qty"]),
        }
        for _, r in menu_df.head(5).iterrows()
    ]

    summary: dict[str, Any] = {
        "data_label": "simulasi",
        "periode": {
            "start": str(df_trx_f["order_date"].min()),
            "end": str(df_trx_f["order_date"].max()),
            "total_days": hari_aktif,
        },
        "kpi_utama": {
            "total_omzet_idr": total_omzet,
            "rata_omzet_harian_idr": rata_omzet,
            "total_porsi": total_porsi,
            "total_transaksi_item": total_trx,
            "jumlah_menu": int(df_trx_f["menu_id"].nunique()),
        },
        "kategori_teratas": kategori_teratas,
        "top_5_menu_omzet": top_menu,
    }

    if len(json.dumps(summary, ensure_ascii=False)) > MAX_KPI_JSON_CHARS:
        summary.pop("top_5_menu_omzet", None)
    return summary


def _request_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = DEFAULT_RECOMMEND_TIMEOUT,
) -> dict[str, Any]:
    try:
        if method == "POST":
            resp = requests.post(url, json=payload, headers=headers or {}, timeout=timeout)
        else:
            resp = requests.get(url, headers=headers or {}, timeout=timeout)
    except requests.Timeout as exc:
        raise AEClientError(
            f"Timeout setelah {int(timeout)} detik (server hosting gratis mungkin sedang cold start).",
            code="timeout",
        ) from exc
    except requests.RequestException as exc:
        raise AEClientError(f"Tidak dapat terhubung ke layanan AI ({type(exc).__name__}).", code="network") from exc

    if resp.status_code != 200:
        msg, code = extract_api_error(resp)
        raise AEClientError(msg, status_code=resp.status_code, code=code)

    try:
        data = resp.json()
    except ValueError as exc:
        raise AEClientError("Respons layanan AI bukan JSON yang valid.", status_code=resp.status_code) from exc

    if not isinstance(data, dict):
        raise AEClientError("Format root JSON layanan AI harus berupa objek.", status_code=resp.status_code)
    return data


def fetch_health(base_url: str, timeout: float = DEFAULT_HEALTH_TIMEOUT) -> dict[str, Any]:
    """Panggil `GET /health` untuk mengecek / membangunkan layanan AE."""
    root = normalize_ae_base_url(base_url)
    if not root:
        raise AEClientError("Base URL layanan AI masih kosong.")
    return _request_json("GET", f"{root}/health", timeout=timeout)


def post_recommend(
    base_url: str,
    payload: dict[str, Any],
    api_key: str = "",
    timeout: float = DEFAULT_RECOMMEND_TIMEOUT,
) -> dict[str, Any]:
    """Panggil `POST /api/v1/recommend` pada layanan AE."""
    root = normalize_ae_base_url(base_url)
    if not root:
        raise AEClientError("Base URL layanan AI masih kosong.")
    return _request_json(
        "POST",
        f"{root}/api/v1/recommend",
        headers=auth_headers(api_key),
        payload=payload,
        timeout=timeout,
    )


def post_insight(
    base_url: str,
    recommendation: dict[str, Any],
    kpi_summary: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = DEFAULT_INSIGHT_TIMEOUT,
) -> dict[str, Any]:
    """Panggil `POST /api/v1/insight` pada layanan AE."""
    root = normalize_ae_base_url(base_url)
    if not root:
        raise AEClientError("Base URL layanan AI masih kosong.")
    body: dict[str, Any] = {"recommendation": recommendation}
    if kpi_summary is not None:
        body["kpi_summary"] = kpi_summary
    return _request_json(
        "POST",
        f"{root}/api/v1/insight",
        headers=auth_headers(api_key),
        payload=body,
        timeout=timeout,
    )
