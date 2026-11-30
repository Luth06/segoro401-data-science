"""
integration_kit/fallback_insight.py
Generator narasi Business Insight deterministik (fallback jika API GenAI gagal/timeout).
Menjamin 100% konsistensi angka dengan output analitik DS & model AE.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent


def format_rupiah(nominal: float) -> str:
    return f"Rp{nominal:,.0f}".replace(",", ".")


def generate_fallback_insight(
    kpi_summary: Dict[str, Any],
    ae_payload: Dict[str, Any],
    top_n_restock: int = 5,
) -> Dict[str, Any]:
    recs: List[Dict[str, Any]] = ae_payload.get("recommendations", [])
    perlu_restok = sorted(
        [r for r in recs if r.get("recommended_restock", 0) > 0],
        key=lambda x: (-x["recommended_restock"], x["menu_id"]),
    )

    kritis_count = sum(1 for r in recs if r.get("risk_status") == "KRITIS")
    waspada_count = sum(1 for r in recs if r.get("risk_status") == "WASPADA")
    aman_count = sum(1 for r in recs if r.get("risk_status") == "AMAN")

    kpi = kpi_summary.get("kpi_utama", kpi_summary)
    total_omzet = int(kpi.get("total_omzet_idr", kpi.get("total_omzet", 0)))
    rata_omzet = float(kpi.get("rata_omzet_harian_idr", kpi.get("rata_omzet_harian", 0)))
    total_porsi = int(kpi.get("total_porsi_terjual", kpi.get("total_porsi", 0)))
    data_label = ae_payload.get("data_label", "simulasi")

    baris_prioritas = []
    for item in perlu_restok[:top_n_restock]:
        baris_prioritas.append(
            f"- {item['menu_name']} ({item['menu_id']}): saran restok "
            f"{item['recommended_restock']} {item['unit']} "
            f"(estimasi 3 hari: {item['predicted_3d_qty']} {item['unit']}, "
            f"stok aman: {item['safety_stock']}, stok saat ini: {item['current_stock']})."
        )

    ringkasan_teks = (
        f"[Mode Fallback Deterministik — Label Data: {data_label}]\n"
        f"1. Ringkasan Kinerja Historis: Total omzet tercatat sebesar "
        f"{format_rupiah(total_omzet)} dengan rata-rata {format_rupiah(rata_omzet)}/hari "
        f"dan total penjualan {total_porsi:,} porsi.\n"
        f"2. Status Persediaan 3 Hari Ke Depan: Dari {len(recs)} menu aktif, terdapat "
        f"{kritis_count} menu KRITIS, {waspada_count} menu WASPADA, dan {aman_count} menu AMAN "
        f"({len(perlu_restok)} menu disarankan restok).\n"
        f"3. Prioritas Restok Teratas:\n"
        + ("\n".join(baris_prioritas) if baris_prioritas else "- Seluruh stok menu saat ini dalam kondisi aman.")
        + "\n4. Catatan Keterbatasan: Seluruh angka historis berasal dari data simulasi "
        "(jam operasional dataset publik 07.00–20.59) dan belum merepresentasikan transaksi riil "
        "Warung Kopi Segoro 401. Gunakan hanya sebagai referensi demonstrasi MVP."
    )

    return {
        "mode": "deterministic_fallback",
        "data_label": data_label,
        "insight_text": ringkasan_teks,
        "metrics_verified": {
            "total_omzet_idr": total_omzet,
            "total_porsi": total_porsi,
            "menu_kritis": kritis_count,
            "menu_waspada": waspada_count,
            "menu_aman": aman_count,
            "jumlah_menu_perlu_restok": len(perlu_restok),
        },
    }


if __name__ == "__main__":
    insight_path = ROOT / "contracts" / "ringkasan_insight_visualisasi_warkop_segoro401.json"
    mock_ae_path = ROOT / "contracts" / "mock_ae_response.json"
    if insight_path.exists() and mock_ae_path.exists():
        kpi_data = json.loads(insight_path.read_text(encoding="utf-8"))
        ae_data = json.loads(mock_ae_path.read_text(encoding="utf-8"))
        hasil = generate_fallback_insight(kpi_data, ae_data)
        print(hasil["insight_text"])
    else:
        print("Pastikan mock_ae_response.json dan ringkasan_insight_visualisasi_warkop_segoro401.json ada di contracts/.")