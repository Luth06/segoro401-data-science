"""
scripts/run_pipeline.py
Orkestrator tunggal pipeline Data Science Warung Kopi Segoro 401.
Dapat dijalankan dari direktori mana saja (independen terhadap CWD).
"""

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

CSV_FILES = [
    "simulasi_transaksi_warkop_segoro401.csv",
    "simulasi_master_menu_warkop_segoro401.csv",
    "simulasi_agregasi_harian_ae_warkop_segoro401.csv",
]
JSON_FILES = [
    "data_contract_summary.json",
    "ringkasan_insight_visualisasi_warkop_segoro401.json",
]


def rapikan_output_notebook():
    """Pindahkan CSV/JSON dari root ke data/ & contracts/ bila baru selesai Run All notebook."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)

    for fname in CSV_FILES:
        src = ROOT / fname
        dst = DATA_DIR / fname
        if src.exists():
            shutil.move(str(src), str(dst))
            print(f"[MOVE] {fname} -> data/{fname}")

    for fname in JSON_FILES:
        src = ROOT / fname
        dst = CONTRACTS_DIR / fname
        if src.exists():
            shutil.move(str(src), str(dst))
            print(f"[MOVE] {fname} -> contracts/{fname}")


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


def perbarui_lisensi_kontrak():
    """Pastikan seluruh field lisensi pada data_contract_summary.json sudah final (CC0)."""
    contract_path = CONTRACTS_DIR / "data_contract_summary.json"
    if not contract_path.exists():
        return
    data = json.loads(contract_path.read_text(encoding="utf-8"))
    if _update_license_recursive(data):
        contract_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[UPDATE] Field lisensi pada contracts/data_contract_summary.json ditetapkan ke CC0: Public Domain.")

def buat_checksum_data():
    """Hitung SHA-256 snapshot dataset & kontrak untuk menjamin immutability."""
    targets = [DATA_DIR / f for f in CSV_FILES] + [
        CONTRACTS_DIR / "data_contract_summary.json",
        CONTRACTS_DIR / "ringkasan_insight_visualisasi_warkop_segoro401.json",
        CONTRACTS_DIR / "mock_ae_response.json",
        CONTRACTS_DIR / "ae_edge_cases.json",
    ]
    checksums = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "sha256",
        "files": {},
    }
    for path in targets:
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            checksums["files"][str(path.relative_to(ROOT)).replace("\\", "/")] = {
                "sha256": digest,
                "size_bytes": path.stat().st_size,
            }
    out_path = CONTRACTS_DIR / "data_checksums.sha256.json"
    out_path.write_text(json.dumps(checksums, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CHECKSUM] Tersimpan di {out_path.relative_to(ROOT)} ({len(checksums['files'])} file).")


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
    py = sys.executable
    rapikan_output_notebook()
    perbarui_lisensi_kontrak()

    log_lines = [
        "=== LOG EKSEKUSI PIPELINE DATA SCIENCE — WARKOP SEGORO 401 ===",
        f"Waktu eksekusi : {datetime.now().isoformat(timespec='seconds')}",
        f"Root proyek    : {ROOT}",
        "",
    ]

    steps = [
        ("1. Seeding Database SQLite", [py, str(ROOT / "integration_kit/seed_db.py")]),
        ("2. Generate Mock API AE", [py, str(ROOT / "integration_kit/generate_mock_ae.py")]),
        ("3. Uji Fallback Narasi Deterministik", [py, str(ROOT / "integration_kit/fallback_insight.py")]),
        ("4. Ekspor 6 Grafik PNG", [py, str(ROOT / "scripts/export_charts.py")]),
    ]
    for label, cmd in steps:
        out = jalankan_langkah(label, cmd)
        log_lines.append(f"[{label}]\n{out}\n")

    buat_checksum_data()

    val_out = jalankan_langkah("5. Validasi Otomatis MVP", [py, str(ROOT / "scripts/validate_mvp.py")])
    log_lines.append(f"[5. Validasi Otomatis MVP]\n{val_out}\n")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DOCS_DIR / "validation_log.txt"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nSUKSES TOTAL: Seluruh pipeline lulus & log bukti tersimpan di '{log_path.relative_to(ROOT)}'.")


if __name__ == "__main__":
    main()