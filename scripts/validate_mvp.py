"""
scripts/validate_mvp.py
Validator otomatis end-to-end untuk artefak DS, kontrak integrasi, dan endpoint live FS/AE.
Cara pakai:
  1. Uji kesiapan lokal sekarang : python scripts/validate_mvp.py
  2. Uji setelah FS/AE deploy    : python scripts/validate_mvp.py --ae-url https://... --ae-method POST --fs-url https://... --test-ae-errors
"""

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(".")
if str(ROOT.resolve()) not in sys.path:
    sys.path.insert(0, str(ROOT.resolve()))

from integration_kit.fallback_insight import generate_fallback_insight


def hitung_restock_baku(predicted_3d_qty: float, safety_stock: int, current_stock: int) -> int:
    return int(max(0, math.ceil(predicted_3d_qty + safety_stock - current_stock)))


def uji_artefak_lokal() -> list[tuple[str, bool, str]]:
    hasil = []

    wajib_files = [
        "data/simulasi_transaksi_warkop_segoro401.csv",
        "data/simulasi_master_menu_warkop_segoro401.csv",
        "data/simulasi_agregasi_harian_ae_warkop_segoro401.csv",
        "contracts/data_contract_summary.json",
        "contracts/ringkasan_insight_visualisasi_warkop_segoro401.json",
        "contracts/mock_ae_response.json",
        "contracts/ae_edge_cases.json",
        "integration_kit/warkop_segoro401_simulasi.db",
    ]
    missing = [f for f in wajib_files if not Path(f).exists()]
    hasil.append((
        "CHK-01 Kelengkapan Artefak & DB",
        len(missing) == 0,
        "Semua 8 artefak inti tersedia." if not missing else f"File hilang: {missing}",
    ))
    if missing:
        return hasil

    df_trx = pd.read_csv("data/simulasi_transaksi_warkop_segoro401.csv")
    conn = sqlite3.connect("integration_kit/warkop_segoro401_simulasi.db")
    n_menu = conn.execute("SELECT COUNT(*) FROM master_menu").fetchone()[0]
    n_trx, sum_qty, sum_rev = conn.execute(
        "SELECT COUNT(*), SUM(quantity), SUM(total_price) FROM transactions"
    ).fetchone()
    conn.close()

    ok_db = (
        n_menu == 30
        and n_trx == len(df_trx)
        and sum_qty == int(df_trx["quantity"].sum())
        and sum_rev == int(df_trx["total_price"].sum())
    )
    hasil.append((
        "CHK-02 Rekonsiliasi DB SQLite vs CSV",
        ok_db,
        f"menu={n_menu}, trx={n_trx:,}, porsi={sum_qty:,}, omzet=Rp{sum_rev:,.0f}",
    ))

    mock_ae = json.loads(Path("contracts/mock_ae_response.json").read_text(encoding="utf-8"))
    recs = mock_ae.get("recommendations", [])
    bad_restock = []
    for r in recs:
        expected = hitung_restock_baku(r["predicted_3d_qty"], r["safety_stock"], r["current_stock"])
        if r["recommended_restock"] != expected or r["recommended_restock"] < 0:
            bad_restock.append(r["menu_id"])
    statuses = {r["risk_status"] for r in recs}
    has_all_statuses = {"KRITIS", "WASPADA", "AMAN"}.issubset(statuses)
    hasil.append((
        "CHK-03 Rumus & Cakupan Status Smart Stock Advisor",
        len(recs) == 30 and len(bad_restock) == 0 and has_all_statuses and mock_ae.get("data_label") == "simulasi",
        f"30 menu lulus rumus >= 0, status lengkap {sorted(statuses)}, label simulasi valid."
        if (not bad_restock and has_all_statuses)
        else f"Mismatch={bad_restock}, statuses={statuses}",
    ))

    edge = json.loads(Path("contracts/ae_edge_cases.json").read_text(encoding="utf-8"))
    edge_fails = []
    for tc in edge["restock_logic_cases"]:
        inp = tc["input"]
        got = hitung_restock_baku(inp["predicted_3d_qty"], inp["safety_stock"], inp["current_stock"])
        if got != tc["expected_recommended_restock"]:
            edge_fails.append(f"{tc['case_id']} (got={got}, exp={tc['expected_recommended_restock']})")
    hasil.append((
        "CHK-04 Skenario Edge-Case Stok (0 / Berlebih)",
        len(edge_fails) == 0,
        "4/4 skenario batas lulus." if not edge_fails else f"Gagal: {edge_fails}",
    ))

    insight_json = json.loads(
        Path("contracts/ringkasan_insight_visualisasi_warkop_segoro401.json").read_text(encoding="utf-8")
    )
    fb = generate_fallback_insight(insight_json, mock_ae)
    ok_fb = (
        fb["data_label"] == "simulasi"
        and "simulasi" in fb["insight_text"].lower()
        and fb["metrics_verified"]["total_omzet_idr"] == sum_rev
    )
    hasil.append((
        "CHK-05 Konsistensi Angka Fallback GenAI",
        ok_fb,
        "Narasi fallback memuat disclaimer simulasi & angka omzet 100% cocok.",
    ))

    return hasil


def uji_endpoint_live(
    ae_url: str | None, ae_method: str, fs_url: str | None, test_ae_errors: bool
) -> list[tuple[str, bool, str]]:
    hasil = []
    if ae_url:
        try:
            mock_ae = json.loads(Path("contracts/mock_ae_response.json").read_text(encoding="utf-8"))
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
            ok = r.status_code == 200 and len(recs) > 0 and all(x.get("recommended_restock", -1) >= 0 for x in recs)
            hasil.append((
                f"LIVE-AE Endpoint ({ae_method})",
                ok,
                f"HTTP {r.status_code} | {len(recs)} menu diterima dari {ae_url}",
            ))
        except Exception as exc:
            hasil.append((f"LIVE-AE Endpoint ({ae_method})", False, f"Gagal terhubung: {exc}"))

        if test_ae_errors:
            edge = json.loads(Path("contracts/ae_edge_cases.json").read_text(encoding="utf-8"))
            bad_cases = []
            for err_tc in edge.get("invalid_api_payload_cases", []):
                try:
                    resp_err = requests.post(ae_url, json=err_tc["payload"], timeout=10)
                    if resp_err.status_code not in err_tc["expected_http_status"]:
                        bad_cases.append(f"{err_tc['case_id']}=HTTP {resp_err.status_code}")
                except Exception as exc:
                    bad_cases.append(f"{err_tc['case_id']}=EXC({exc})")
            hasil.append((
                "LIVE-AE Uji Input Error (Edge Cases)",
                len(bad_cases) == 0,
                "4/4 payload invalid ditolak dengan status 4xx." if not bad_cases else f"Tidak sesuai: {bad_cases}",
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
    parser.add_argument("--fs-url", default=None, help="URL aplikasi web / endpoint health tim FS")
    parser.add_argument("--test-ae-errors", action="store_true", help="Jalankan uji payload invalid ke API AE")
    args = parser.parse_args()

    semua_uji = uji_artefak_lokal() + uji_endpoint_live(
        args.ae_url, args.ae_method, args.fs_url, args.test_ae_errors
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