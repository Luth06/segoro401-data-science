"""
scripts/validate_mvp.py
Validator otomatis end-to-end (CHK-01 s.d. CHK-06 + uji endpoint live FS/AE).
Otomatis menjalankan seeding SQLite jika file .db belum tersedia (aman di clone baru).
"""

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration_kit.fallback_insight import generate_fallback_insight
from integration_kit.seed_db import DB_PATH, seed_database

REQUIRED_AE_ITEM_FIELDS = {
    "menu_id", "menu_name", "category", "unit",
    "current_stock", "safety_stock", "predicted_3d_qty",
    "recommended_restock", "risk_status",
}


def sha256_lf(path: Path) -> str:
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def hitung_restock_baku(predicted_3d_qty: float, safety_stock: int, current_stock: int) -> int:
    return int(max(0, math.ceil(predicted_3d_qty) + int(safety_stock) - int(current_stock)))


def uji_artefak_lokal() -> list[tuple[str, bool, str]]:
    hasil = []

    db_rebuilt = False
    if not DB_PATH.exists():
        seed_database()
        db_rebuilt = True

    wajib_files = [
        "data/simulasi_transaksi_warkop_segoro401.csv",
        "data/simulasi_master_menu_warkop_segoro401.csv",
        "data/simulasi_agregasi_harian_ae_warkop_segoro401.csv",
        "contracts/data_contract_summary.json",
        "contracts/ringkasan_insight_visualisasi_warkop_segoro401.json",
        "contracts/mock_ae_response.json",
        "contracts/ae_edge_cases.json",
        "contracts/data_checksums.sha256.json",
        "integration_kit/warkop_segoro401_simulasi.db",
    ]
    missing = [f for f in wajib_files if not (ROOT / f).exists()]
    catatan_db = " (DB otomatis dibuat dari seed_db.py)" if db_rebuilt else ""
    hasil.append((
        "CHK-01 Kelengkapan Artefak & DB",
        len(missing) == 0,
        f"Semua 9 artefak inti tersedia{catatan_db}." if not missing else f"File hilang: {missing}",
    ))
    if missing:
        return hasil

    df_trx = pd.read_csv(ROOT / "data/simulasi_transaksi_warkop_segoro401.csv")
    conn = sqlite3.connect(DB_PATH)
    n_menu = conn.execute("SELECT COUNT(*) FROM master_menu").fetchone()[0]
    n_logs = conn.execute("SELECT COUNT(*) FROM stock_logs").fetchone()[0]
    n_trx, sum_qty, sum_rev = conn.execute(
        "SELECT COUNT(*), SUM(quantity), SUM(total_price) FROM transactions"
    ).fetchone()
    conn.close()

    ok_db = (
        n_menu == 30
        and n_logs == 30
        and n_trx == len(df_trx)
        and sum_qty == int(df_trx["quantity"].sum())
        and sum_rev == int(df_trx["total_price"].sum())
    )
    hasil.append((
        "CHK-02 Rekonsiliasi DB SQLite vs CSV",
        ok_db,
        f"menu={n_menu}, stock_logs={n_logs}, trx={n_trx:,}, porsi={sum_qty:,}, omzet=Rp{sum_rev:,.0f}",
    ))

    mock_ae = json.loads((ROOT / "contracts/mock_ae_response.json").read_text(encoding="utf-8"))
    recs = mock_ae.get("recommendations", [])
    bad_restock = []
    missing_fields = []
    for r in recs:
        kurang = REQUIRED_AE_ITEM_FIELDS - set(r.keys())
        if kurang:
            missing_fields.append(f"{r.get('menu_id')}:{sorted(kurang)}")
            continue
        expected = hitung_restock_baku(r["predicted_3d_qty"], r["safety_stock"], r["current_stock"])
        if r["recommended_restock"] != expected or r["recommended_restock"] < 0:
            bad_restock.append(r["menu_id"])
    statuses = {r.get("risk_status") for r in recs}
    has_all_statuses = {"KRITIS", "WASPADA", "AMAN"}.issubset(statuses)

    contract = json.loads((ROOT / "contracts/data_contract_summary.json").read_text(encoding="utf-8"))
    ok_contract_sync = (
        "fs_live_stock_endpoint" in contract
        and "split == 'test'" in str(contract.get("ae_feature_spec", {}).get("eval_3d_filter", ""))
    )
    hasil.append((
        "CHK-03 Skema, Rumus, Status & Sinkronisasi Kontrak",
        len(recs) == 30 and not bad_restock and not missing_fields and has_all_statuses and mock_ae.get("data_label") == "simulasi" and ok_contract_sync,
        f"30 menu lulus rumus >= 0, status lengkap {sorted(statuses)}, kontrak AE & stok FS sinkron."
        if (not bad_restock and not missing_fields and has_all_statuses and ok_contract_sync)
        else f"Mismatch={bad_restock}, missing={missing_fields}, statuses={statuses}, contract_sync={ok_contract_sync}",
    ))

    edge = json.loads((ROOT / "contracts/ae_edge_cases.json").read_text(encoding="utf-8"))
    edge_fails = []
    for tc in edge.get("restock_logic_cases", []):
        inp = tc["input"]
        got = hitung_restock_baku(inp["predicted_3d_qty"], inp["safety_stock"], inp["current_stock"])
        if got != tc["expected_recommended_restock"]:
            edge_fails.append(f"{tc['case_id']} (got={got}, exp={tc['expected_recommended_restock']})")
    err_cases = edge.get("invalid_api_payload_cases", [])
    ok_err_spec = len(err_cases) >= 4 and all("payload" in c and "expected_http_status" in c for c in err_cases)
    hasil.append((
        "CHK-04 Skenario Edge-Case Stok & Spesifikasi ERR-01..04",
        len(edge_fails) == 0 and ok_err_spec,
        f"4/4 skenario batas stok lulus & {len(err_cases)} spesifikasi payload error siap tembak ke AE."
        if (not edge_fails and ok_err_spec)
        else f"Gagal stok={edge_fails}, err_spec_ok={ok_err_spec}",
    ))

    insight_json = json.loads(
        (ROOT / "contracts/ringkasan_insight_visualisasi_warkop_segoro401.json").read_text(encoding="utf-8")
    )
    fb = generate_fallback_insight(insight_json, mock_ae)
    mv = fb["metrics_verified"]
    ok_fb = (
        fb["data_label"] == "simulasi"
        and "simulasi" in fb["insight_text"].lower()
        and "06.00–20.59" in fb["insight_text"]
        and mv["total_omzet_idr"] == sum_rev
        and mv["total_porsi"] == sum_qty
    )
    hasil.append((
        "CHK-05 Konsistensi Angka & Jam Fallback GenAI",
        ok_fb,
        f"Omzet=Rp{mv['total_omzet_idr']:,.0f}, porsi={mv['total_porsi']:,}, jam 06.00-20.59 & disclaimer cocok 100%.",
    ))

    # CHK-06 Verifikasi Checksum SHA-256 (LF-normalized lintas OS)
    cs_data = json.loads((ROOT / "contracts/data_checksums.sha256.json").read_text(encoding="utf-8"))
    cs_files = cs_data.get("files", {})
    cs_mismatches = []
    for rel_path, meta in cs_files.items():
        fpath = ROOT / rel_path
        if not fpath.exists():
            cs_mismatches.append(f"{rel_path}:MISSING")
            continue
        actual_hash = sha256_lf(fpath)
        if actual_hash != meta.get("sha256"):
            cs_mismatches.append(f"{rel_path}:HASH_MISMATCH")
    hasil.append((
        "CHK-06 Verifikasi Checksum SHA-256 (LF-Normalized)",
        len(cs_files) > 0 and len(cs_mismatches) == 0,
        f"{len(cs_files)}/{len(cs_files)} file cocok 100% lintas OS (CRLF/LF aman)."
        if not cs_mismatches
        else f"Tidak cocok: {cs_mismatches}",
    ))

    return hasil


def uji_endpoint_live(
    ae_url: str | None,
    ae_method: str,
    fs_url: str | None,
    test_ae_errors: bool,
    ae_predict_url: str | None = None,
) -> list[tuple[str, bool, str]]:
    hasil = []
    if ae_url:
        try:
            mock_ae = json.loads((ROOT / "contracts/mock_ae_response.json").read_text(encoding="utf-8"))
            if ae_method == "POST":
                body = {
                    "as_of_date": mock_ae.get("as_of_date", "2023-06-30"),
                    "horizon_days": 3,
                    "items": [
                        {
                            "menu_id": r["menu_id"],
                            "current_stock": r["current_stock"],
                            "safety_stock": r["safety_stock"],
                        }
                        for r in mock_ae.get("recommendations", [])
                    ],
                }
                r = requests.post(ae_url, json=body, timeout=10)
            else:
                r = requests.get(ae_url, timeout=10)

            data = r.json()
            recs = data.get("recommendations", [])
            valid_items = bool(recs) and all(
                REQUIRED_AE_ITEM_FIELDS.issubset(set(x.keys()))
                and float(x.get("recommended_restock", -1)) >= 0
                and float(x.get("predicted_3d_qty", -1)) >= 0
                for x in recs
            )
            ok = r.status_code == 200 and valid_items
            hasil.append((
                f"LIVE-AE Endpoint ({ae_method}) & Schema",
                ok,
                f"HTTP {r.status_code} | {len(recs)} menu | label={data.get('data_label', 'N/A')} | schema_ok={valid_items}",
            ))
        except Exception as exc:
            hasil.append((f"LIVE-AE Endpoint ({ae_method}) & Schema", False, f"Gagal terhubung: {exc}"))

        if test_ae_errors:
            err_target_url = ae_predict_url or ae_url
            edge = json.loads((ROOT / "contracts/ae_edge_cases.json").read_text(encoding="utf-8"))
            bad_cases = []
            for err_tc in edge.get("invalid_api_payload_cases", []):
                try:
                    resp_err = requests.post(err_target_url, json=err_tc["payload"], timeout=10)
                    if resp_err.status_code not in err_tc["expected_http_status"]:
                        bad_cases.append(f"{err_tc['case_id']}=HTTP {resp_err.status_code}")
                except Exception as exc:
                    bad_cases.append(f"{err_tc['case_id']}=EXC({exc})")
            hasil.append((
                "LIVE-AE Uji Input Error (ERR-01..ERR-04)",
                len(bad_cases) == 0,
                f"4/4 payload invalid ditolak 4xx oleh {err_target_url}."
                if not bad_cases
                else f"Tidak sesuai: {bad_cases}",
            ))

    if fs_url:
        try:
            r = requests.get(fs_url, timeout=10)
            ok = r.status_code == 200
            hasil.append((
                "LIVE-FS Health / Web App Check",
                ok,
                f"HTTP {r.status_code} dari {fs_url}",
            ))
        except Exception as exc:
            hasil.append(("LIVE-FS Health / Web App Check", False, f"Gagal terhubung: {exc}"))
    return hasil


def main():
    parser = argparse.ArgumentParser(description="Validator Otomatis MVP Warkop Segoro 401")
    parser.add_argument("--ae-url", default=None, help="URL endpoint Smart Stock Advisor tim AE")
    parser.add_argument("--ae-method", default="GET", choices=["GET", "POST"], help="Metode HTTP endpoint AE")
    parser.add_argument(
        "--ae-predict-url",
        default=None,
        help="URL endpoint POST prediksi AE untuk uji payload error ERR-01..04 (default memakai --ae-url)",
    )
    parser.add_argument("--fs-url", default=None, help="URL aplikasi web / endpoint health tim FS")
    parser.add_argument("--test-ae-errors", action="store_true", help="Jalankan uji payload invalid ERR-01..04 ke API AE")
    args = parser.parse_args()

    semua_uji = uji_artefak_lokal() + uji_endpoint_live(
        args.ae_url, args.ae_method, args.fs_url, args.test_ae_errors, args.ae_predict_url
    )

    print("=== HASIL VALIDASI OTOMATIS MODUL DATA SCIENCE ===")
    lulus_semua = True
    for kode, status, ket in semua_uji:
        label = "LULUS" if status else "GAGAL"
        if not status:
            lulus_semua = False
        print(f"[{label}] {kode} -> {ket}")

    if not lulus_semua:
        sys.exit(1)


if __name__ == "__main__":
    main()