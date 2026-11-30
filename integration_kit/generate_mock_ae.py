"""
integration_kit/generate_mock_ae.py
Membangun contracts/mock_ae_response.json dari data v7 sebagai kontrak plug-and-play
untuk Frontend FS (halaman Smart Stock Advisor) dan referensi skema FastAPI AE.
"""

import json
import math
from pathlib import Path
import pandas as pd

OUT_JSON = Path("contracts/mock_ae_response.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def resolve_data(filename: str) -> Path:
    for p in [Path("data") / filename, Path(filename)]:
        if p.exists():
            return p
    raise FileNotFoundError(f"File '{filename}' tidak ditemukan.")


def klasifikasi_risiko(current_stock: int, predicted_3d: float, safety_stock: int) -> str:
    if current_stock <= safety_stock or current_stock < predicted_3d:
        return "KRITIS"
    if current_stock < (predicted_3d + safety_stock):
        return "WASPADA"
    return "AMAN"


def main():
    df_menu = pd.read_csv(resolve_data("simulasi_master_menu_warkop_segoro401.csv"))
    df_daily = pd.read_csv(resolve_data("simulasi_agregasi_harian_ae_warkop_segoro401.csv"))
    df_daily["date_dt"] = pd.to_datetime(df_daily["date"])

    last_date = df_daily["date_dt"].max()
    horizon_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 4)]

    recent_7d = (
        df_daily[df_daily["date_dt"] > (last_date - pd.Timedelta(days=7))]
        .groupby("menu_id", as_index=False)["daily_qty"]
        .mean()
        .rename(columns={"daily_qty": "recent_7d_avg"})
    )
    merged = df_menu.merge(recent_7d, on="menu_id", how="left").sort_values("menu_id").reset_index(drop=True)

    recommendations = []
    stock_multipliers = [0.25, 0.55, 1.0]

    for idx, row in merged.iterrows():
        avg_harian = max(0.0, float(row["recent_7d_avg"]))
        pred_h1 = round(avg_harian, 1)
        pred_h2 = round(avg_harian, 1)
        pred_h3 = round(avg_harian, 1)
        predicted_3d_qty = round(pred_h1 + pred_h2 + pred_h3, 1)

        safety_stock = int(row["safety_stock"])
        initial_stock = int(row["initial_stock"])
        current_stock = max(0, int(round(initial_stock * stock_multipliers[idx % len(stock_multipliers)])))

        kebutuhan_total = predicted_3d_qty + safety_stock
        recommended_restock = int(max(0, math.ceil(kebutuhan_total - current_stock)))
        risk_status = klasifikasi_risiko(current_stock, predicted_3d_qty, safety_stock)

        recommendations.append({
            "menu_id": row["menu_id"],
            "menu_name": row["menu_name"],
            "category": row["category"],
            "unit": row["unit"],
            "unit_price": int(row["unit_price"]),
            "current_stock": current_stock,
            "safety_stock": safety_stock,
            "predicted_3d_qty": predicted_3d_qty,
            "daily_forecast": [
                {"date": horizon_dates[0], "predicted_qty": pred_h1},
                {"date": horizon_dates[1], "predicted_qty": pred_h2},
                {"date": horizon_dates[2], "predicted_qty": pred_h3},
            ],
            "recommended_restock": recommended_restock,
            "risk_status": risk_status,
            "calculation_basis": (
                f"max(0, ceil({predicted_3d_qty} + {safety_stock} - {current_stock})) "
                f"= {recommended_restock} {row['unit']}"
            ),
            "data_label": "simulasi",
        })

    payload = {
        "status": "success",
        "source_mode": "mock_baseline_ds_plug_and_play",
        "data_label": "simulasi",
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "horizon_days": 3,
        "horizon_dates": horizon_dates,
        "model_info": {
            "name": "Baseline Moving Average 7 Hari (Mock Pra-Integrasi AE)",
            "note": "Akan digantikan otomatis oleh endpoint FastAPI model terbaik tim AE."
        },
        "summary": {
            "total_menu": len(recommendations),
            "menu_kritis": sum(1 for r in recommendations if r["risk_status"] == "KRITIS"),
            "menu_waspada": sum(1 for r in recommendations if r["risk_status"] == "WASPADA"),
            "menu_aman": sum(1 for r in recommendations if r["risk_status"] == "AMAN"),
            "total_unit_restock": sum(r["recommended_restock"] for r in recommendations),
        },
        "disclaimer": (
            "Angka prediksi dan rekomendasi restok ini dihitung dari data simulasi "
            "(bukan transaksi riil Warung Kopi Segoro 401). Hanya digunakan untuk demonstrasi MVP "
            "dan tidak boleh dijadikan dasar belanja stok riil sebelum divalidasi pemilik UMKM."
        ),
        "recommendations": recommendations,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SUKSES: {OUT_JSON} terbentuk ({payload['summary']}).")


if __name__ == "__main__":
    main()

"""integration_kit/generate_mock_ae.py Membangun contracts/mock_ae_response.json dari data v7 sebagai kontrak plug-and-play untuk Frontend FS (halaman Smart Stock Advisor) dan referensi skema FastAPI AE.
"""

import json
import math
from pathlib import Path
import pandas as pd

OUT_JSON = Path("contracts/mock_ae_response.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def resolve_data(filename: str) -> Path:
    for p in [Path("data") / filename, Path(filename)]:
        if p.exists():
            return p
    raise FileNotFoundError(f"File '{filename}' tidak ditemukan.")


def klasifikasi_risiko(current_stock: int, predicted_3d: float, safety_stock: int) -> str:
    if current_stock <= safety_stock or current_stock < predicted_3d:
        return "KRITIS"
    if current_stock < (predicted_3d + safety_stock):
        return "WASPADA"
    return "AMAN"


def main():
    df_menu = pd.read_csv(resolve_data("simulasi_master_menu_warkop_segoro401.csv"))
    df_daily = pd.read_csv(resolve_data("simulasi_agregasi_harian_ae_warkop_segoro401.csv"))
    df_daily["date_dt"] = pd.to_datetime(df_daily["date"])

    last_date = df_daily["date_dt"].max()
    horizon_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 4)]

    recent_7d = (
        df_daily[df_daily["date_dt"] > (last_date - pd.Timedelta(days=7))]
        .groupby("menu_id", as_index=False)["daily_qty"]
        .mean()
        .rename(columns={"daily_qty": "recent_7d_avg"})
    )
    merged = df_menu.merge(recent_7d, on="menu_id", how="left").sort_values("menu_id").reset_index(drop=True)

    recommendations = []
    stock_multipliers = [0.25, 0.55, 1.0]

    for idx, row in merged.iterrows():
        avg_harian = max(0.0, float(row["recent_7d_avg"]))
        pred_h1 = round(avg_harian, 1)
        pred_h2 = round(avg_harian, 1)
        pred_h3 = round(avg_harian, 1)
        predicted_3d_qty = round(pred_h1 + pred_h2 + pred_h3, 1)

        safety_stock = int(row["safety_stock"])
        initial_stock = int(row["initial_stock"])
        current_stock = max(0, int(round(initial_stock * stock_multipliers[idx % len(stock_multipliers)])))

        kebutuhan_total = predicted_3d_qty + safety_stock
        recommended_restock = int(max(0, math.ceil(kebutuhan_total - current_stock)))
        risk_status = klasifikasi_risiko(current_stock, predicted_3d_qty, safety_stock)

        recommendations.append({
            "menu_id": row["menu_id"],
            "menu_name": row["menu_name"],
            "category": row["category"],
            "unit": row["unit"],
            "unit_price": int(row["unit_price"]),
            "current_stock": current_stock,
            "safety_stock": safety_stock,
            "predicted_3d_qty": predicted_3d_qty,
            "daily_forecast": [
                {"date": horizon_dates[0], "predicted_qty": pred_h1},
                {"date": horizon_dates[1], "predicted_qty": pred_h2},
                {"date": horizon_dates[2], "predicted_qty": pred_h3},
            ],
            "recommended_restock": recommended_restock,
            "risk_status": risk_status,
            "calculation_basis": (
                f"max(0, ceil({predicted_3d_qty} + {safety_stock} - {current_stock})) "
                f"= {recommended_restock} {row['unit']}"
            ),
            "data_label": "simulasi",
        })

    payload = {
        "status": "success",
        "source_mode": "mock_baseline_ds_plug_and_play",
        "data_label": "simulasi",
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "horizon_days": 3,
        "horizon_dates": horizon_dates,
        "model_info": {
            "name": "Baseline Moving Average 7 Hari (Mock Pra-Integrasi AE)",
            "note": "Akan digantikan otomatis oleh endpoint FastAPI model terbaik tim AE."
        },
        "summary": {
            "total_menu": len(recommendations),
            "menu_kritis": sum(1 for r in recommendations if r["risk_status"] == "KRITIS"),
            "menu_waspada": sum(1 for r in recommendations if r["risk_status"] == "WASPADA"),
            "menu_aman": sum(1 for r in recommendations if r["risk_status"] == "AMAN"),
            "total_unit_restock": sum(r["recommended_restock"] for r in recommendations),
        },
        "disclaimer": (
            "Angka prediksi dan rekomendasi restok ini dihitung dari data simulasi "
            "(bukan transaksi riil Warung Kopi Segoro 401). Hanya digunakan untuk demonstrasi MVP "
            "dan tidak boleh dijadikan dasar belanja stok riil sebelum divalidasi pemilik UMKM."
        ),
        "recommendations": recommendations,
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SUKSES: {OUT_JSON} terbentuk ({payload['summary']}).")


if __name__ == "__main__":
    main()