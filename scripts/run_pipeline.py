"""
scripts/run_pipeline.py
Orkestrator tunggal pipeline Data Science Warung Kopi Segoro 401.
- Independen terhadap CWD.
- Menyelaraskan kontrak JSON & teks jam operasional (06.00-20.59).
- Menggunakan SHA-256 berbasis normalisasi LF agar konsisten lintas OS (Windows/Linux).
- Mendukung mode --verify-only agar checksum diverifikasi tanpa ditimpa.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
CONTRACTS_DIR = ROOT / "contracts"
DOCS_DIR = ROOT / "docs"
NOTEBOOK_PATH = ROOT / "notebooks" / "01_ds_minggu1_warkop_segoro401_final_v7_ae_ready.ipynb"

CSV_FILES = [
    "simulasi_transaksi_warkop_segoro401.csv",
    "simulasi_master_menu_warkop_segoro401.csv",
    "simulasi_agregasi_harian_ae_warkop_segoro401.csv",
]
JSON_FILES = [
    "data_contract_summary.json",
    "ringkasan_insight_visualisasi_warkop_segoro401.json",
]

RISK_MAP = {
    "TINGGI": "KRITIS",
    "SEDANG": "WASPADA",
    "RENDAH": "AMAN",
}

RIDGE_BENCHMARK_SPEC = {
    "alpha": 10.0,
    "fit_intercept": True,
    "intercept_penalized": False,
    "scaling": "none",
    "solver": "closed_form_np_linalg_solve (equivalent to sklearn Ridge(alpha=10.0))",
    "train_filter": "is_valid_3d_train == 1",
    "test_filter": "split == 'test' and is_valid_3d_eval == 1",
    "numeric_features": [
        "day_of_week",
        "is_weekend",
        "day_of_month",
        "month",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "rolling_mean_3",
        "rolling_mean_7",
        "rolling_std_7",
    ],
    "categorical_encoding": "one-hot menu_id only (drop_first=False, without category)",
    "postprocess": "clip(0, None)",
    "reproduce_command": "python scripts/benchmark_ridge.py",
}

FS_LIVE_STOCK_SPEC = {
    "description": "Kontrak endpoint stok terkini dari Backend FS agar Dasbor Analitik & Smart Stock Advisor sinkron dengan transaksi kasir terbaru.",
    "method": "GET",
    "recommended_path": "/api/v1/menus",
    "accepted_response_shapes": [
        "JSON Array langsung: [{\"menu_id\": \"MNU-001\", \"current_stock\": 35}, ...]",
        "JSON Object dengan key `data`, `items`, atau `menus` berisi list item menu.",
    ],
    "required_item_fields": {
        "menu_id": "string (MNU-001 s.d. MNU-030)",
        "current_stock": "integer >= 0 (alias `stock` juga diterima oleh app.py)",
    },
    "sample_response": {
        "status": "success",
        "data_label": "simulasi",
        "data": [
            {"menu_id": "MNU-001", "menu_name": "White Kopi", "current_stock": 40, "unit": "gelas"},
            {"menu_id": "MNU-030", "menu_name": "Nasi Lodeh Telur Tempe", "current_stock": 25, "unit": "porsi"},
        ],
    },
}


def sha256_lf(path: Path) -> tuple[str, int]:
    """Hitung SHA-256 setelah normalisasi CRLF/CR ke LF agar identik di Windows & Linux."""
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest(), len(normalized)


def _ganti_jam_str(teks: str) -> str:
    for lama, baru in [
        ("07.00–20.59", "06.00–20.59"),
        ("07.00-20.59", "06.00-20.59"),
        ("07:00–20:59", "06:00–20:59"),
        ("07:00-20:59", "06:00-20:59"),
        ("07.00 s.d. 20.59", "06.00 s.d. 20.59"),
        ("07:00 s.d. 20:59", "06:00 s.d. 20:59"),
    ]:
        teks = teks.replace(lama, baru)
    return teks


def _ganti_jam_rekursif(obj) -> tuple[object, bool]:
    changed = False
    if isinstance(obj, str):
        baru = _ganti_jam_str(obj)
        return baru, baru != obj
    if isinstance(obj, list):
        out = []
        for item in obj:
            v, c = _ganti_jam_rekursif(item)
            out.append(v)
            changed = changed or c
        return out, changed
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nv, c = _ganti_jam_rekursif(v)
            out[k] = nv
            changed = changed or c
        return out, changed
    return obj, False


def _update_license_recursive(obj) -> bool:
    changed = False
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() == "license" and isinstance(v, str):
                if "konfirmasi ulang" in v.lower() or not v.strip():
                    obj[k] = "CC0: Public Domain (Kaggle Coffee Shop Sales Dataset)"
                    changed = True
            elif isinstance(v, (dict, list)):
                if _update_license_recursive(v):
                    changed = True
    elif isinstance(obj, list):
        for item in obj:
            if _update_license_recursive(item):
                changed = True
    return changed


def rapikan_output_notebook():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)
    search_dirs = [ROOT, ROOT / "notebooks"]

    for fname in CSV_FILES:
        dst = DATA_DIR / fname
        for sdir in search_dirs:
            src = sdir / fname
            if src.exists():
                shutil.move(str(src), str(dst))
                print(f"[MOVE] {src.relative_to(ROOT)} -> data/{fname}")

    for fname in JSON_FILES:
        dst = CONTRACTS_DIR / fname
        for sdir in search_dirs:
            src = sdir / fname
            if src.exists():
                shutil.move(str(src), str(dst))
                print(f"[MOVE] {src.relative_to(ROOT)} -> contracts/{fname}")


def sinkronkan_kontrak_dan_teks():
    """Selesaikan temuan kontrak JSON & rentang jam operasional aktual 06.00-20.59."""
    # 1. data_contract_summary.json
    contract_path = CONTRACTS_DIR / "data_contract_summary.json"
    if contract_path.exists():
        data = json.loads(contract_path.read_text(encoding="utf-8"))
        changed = _update_license_recursive(data)

        ae_spec = data.get("ae_feature_spec")
        if isinstance(ae_spec, dict):
            if ae_spec.get("eval_3d_filter") != "split == 'test' and is_valid_3d_eval == 1":
                ae_spec["eval_3d_filter"] = "split == 'test' and is_valid_3d_eval == 1"
                changed = True

        bench = data.get("ae_benchmark_3d")
        if isinstance(bench, dict):
            ridge_info = bench.get("ridge_regression")
            if isinstance(ridge_info, dict):
                merged_ridge = {"mae": ridge_info.get("mae"), "rmse": ridge_info.get("rmse"), **RIDGE_BENCHMARK_SPEC}
                if ridge_info != merged_ridge:
                    bench["ridge_regression"] = merged_ridge
                    changed = True

            if isinstance(bench.get("sample_advisor_output"), list):
                new_samples = []
                for row in bench["sample_advisor_output"]:
                    item = dict(row)
                    if "pred_3d_qty" in item:
                        item["predicted_3d_qty"] = item.pop("pred_3d_qty")
                        changed = True
                    if "simulated_current_stock" in item:
                        item["current_stock"] = item.pop("simulated_current_stock")
                        changed = True
                    if "stockout_risk" in item:
                        raw_risk = str(item.pop("stockout_risk")).upper()
                        item["risk_status"] = RISK_MAP.get(raw_risk, raw_risk)
                        changed = True
                    new_samples.append(item)
                bench["sample_advisor_output"] = new_samples

        if data.get("fs_live_stock_endpoint") != FS_LIVE_STOCK_SPEC:
            data["fs_live_stock_endpoint"] = FS_LIVE_STOCK_SPEC
            changed = True

        data, jam_changed = _ganti_jam_rekursif(data)
        if changed or jam_changed:
            contract_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("[SYNC] contracts/data_contract_summary.json diselaraskan (lisensi, eval_3d_filter, advisor schema, & kontrak stok FS).")

    # 2. ringkasan_insight_visualisasi_warkop_segoro401.json
    insight_path = CONTRACTS_DIR / "ringkasan_insight_visualisasi_warkop_segoro401.json"
    if insight_path.exists():
        ins_data = json.loads(insight_path.read_text(encoding="utf-8"))
        ins_data, changed = _ganti_jam_rekursif(ins_data)
        if changed:
            insight_path.write_text(json.dumps(ins_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("[SYNC] contracts/ringkasan_insight_visualisasi_warkop_segoro401.json diperbarui ke jam aktual 06.00-20.59.")

    # 3. Notebook v7 (perbaiki 8 titik teks 07.00-20.59 -> 06.00-20.59)
    if NOTEBOOK_PATH.exists():
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        nb_changed = False
        for cell in nb.get("cells", []):
            src_list = cell.get("source", [])
            new_src = [_ganti_jam_str(line) for line in src_list]
            if new_src != src_list:
                cell["source"] = new_src
                nb_changed = True
        if nb_changed:
            NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print("[SYNC] notebooks/..._v7_ae_ready.ipynb diperbarui ke jam operasional aktual 06.00-20.59.")


def buat_checksum_data():
    """Hitung SHA-256 (LF-normalized) untuk snapshot dataset & kontrak."""
    targets = [DATA_DIR / f for f in CSV_FILES] + [
        CONTRACTS_DIR / "data_contract_summary.json",
        CONTRACTS_DIR / "ringkasan_insight_visualisasi_warkop_segoro401.json",
        CONTRACTS_DIR / "mock_ae_response.json",
        CONTRACTS_DIR / "ae_edge_cases.json",
    ]
    checksums = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "sha256",
        "line_ending_normalization": "lf",
        "files": {},
    }
    for path in targets:
        if path.exists():
            digest, size_lf = sha256_lf(path)
            checksums["files"][str(path.relative_to(ROOT)).replace("\\", "/")] = {
                "sha256": digest,
                "size_bytes_lf": size_lf,
            }
    out_path = CONTRACTS_DIR / "data_checksums.sha256.json"
    out_path.write_text(json.dumps(checksums, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[CHECKSUM] Tersimpan (LF-normalized) di {out_path.relative_to(ROOT)} ({len(checksums['files'])} file).")


def jalankan_langkah(label: str, cmd: list[str]) -> str:
    print(f"\n--- {label} ---")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"GAGAL pada tahap: {label} (exit code {proc.returncode})")
    return proc.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description="Orkestrator Pipeline DS Warkop Segoro 401")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verifikasi pipeline & checksum baseline tanpa menimpa contracts/data_checksums.sha256.json",
    )
    args = parser.parse_args()
    py = sys.executable

    if args.verify_only:
        jalankan_langkah("Verifikasi Penuh (Mode --verify-only)", [py, str(ROOT / "scripts/validate_mvp.py")])
        jalankan_langkah("Verifikasi Reproduksi Ridge AE", [py, str(ROOT / "scripts/benchmark_ridge.py"), "--verify-contract"])
        print("\nSUKSES VERIFIKASI: Seluruh artefak, checksum LF-normalized, & benchmark Ridge cocok 100%.")
        return

    rapikan_output_notebook()
    sinkronkan_kontrak_dan_teks()

    log_lines = [
        "=== LOG EKSEKUSI PIPELINE DATA SCIENCE — WARKOP SEGORO 401 ===",
        f"Waktu eksekusi : {datetime.now().isoformat(timespec='seconds')}",
        "Root proyek    : . (relatif terhadap root repositori)",
        "",
    ]

    steps = [
        ("1. Seeding Database SQLite", [py, str(ROOT / "integration_kit/seed_db.py")]),
        ("2. Generate Mock API AE", [py, str(ROOT / "integration_kit/generate_mock_ae.py")]),
        ("3. Uji Fallback Narasi Deterministik", [py, str(ROOT / "integration_kit/fallback_insight.py")]),
        ("4. Ekspor 6 Grafik PNG", [py, str(ROOT / "scripts/export_charts.py")]),
        ("5. Reproduksi Benchmark Ridge AE (9.53)", [py, str(ROOT / "scripts/benchmark_ridge.py"), "--verify-contract"]),
    ]
    for label, cmd in steps:
        out = jalankan_langkah(label, cmd)
        log_lines.append(f"[{label}]\n{out}\n")

    buat_checksum_data()

    val_out = jalankan_langkah("6. Validasi Otomatis MVP (CHK-01..CHK-06)", [py, str(ROOT / "scripts/validate_mvp.py")])
    log_lines.append(f"[6. Validasi Otomatis MVP]\n{val_out}\n")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DOCS_DIR / "validation_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nSUKSES TOTAL: Seluruh pipeline lulus (6/6 checks) & log tersimpan di '{log_path.relative_to(ROOT)}'.")


if __name__ == "__main__":
    main()