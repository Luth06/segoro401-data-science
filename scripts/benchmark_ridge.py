"""
scripts/benchmark_ridge.py
Reproduksi deterministik dry-run benchmark AE (Baseline 3x Rolling-7 vs Ridge L2=10)
persis seperti Sub-bab 4.7 notebook v7.
- Independen terhadap CWD.
- Hanya membutuhkan pandas & numpy (sesuai requirements.txt).
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

NUM_FEATS = [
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
]
ALPHA = 10.0


def run_benchmark(csv_path: Path | None = None) -> dict:
    """Jalankan benchmark 3-day demand forecasting (Baseline vs Ridge L2=10)."""
    target_csv = csv_path or (ROOT / "data" / "simulasi_agregasi_harian_ae_warkop_segoro401.csv")
    ae_df = pd.read_csv(target_csv)

    # One-hot menu_id saja (tanpa category, tanpa drop_first, tanpa StandardScaler)
    X_all = pd.concat(
        [ae_df[NUM_FEATS], pd.get_dummies(ae_df["menu_id"], prefix="menu", dtype=float)],
        axis=1,
    )

    train_mask = ae_df["is_valid_3d_train"] == 1
    test_mask = (ae_df["split"] == "test") & (ae_df["is_valid_3d_eval"] == 1)

    X_train = X_all.loc[train_mask].to_numpy(dtype=float)
    y_train = ae_df.loc[train_mask, "target_next_3d_qty"].to_numpy(dtype=float)
    X_test = X_all.loc[test_mask].to_numpy(dtype=float)
    y_test = ae_df.loc[test_mask, "target_next_3d_qty"].to_numpy(dtype=float)

    pred_baseline_3d = ae_df.loc[test_mask, "rolling_mean_7"].to_numpy(dtype=float) * 3.0

    X_tr_b = np.column_stack([np.ones(len(X_train)), X_train])
    X_te_b = np.column_stack([np.ones(len(X_test)), X_test])
    reg_eye = np.eye(X_tr_b.shape[1]) * ALPHA
    reg_eye[0, 0] = 0.0  # Intercept tidak dikenai penalti L2
    weights = np.linalg.solve(X_tr_b.T @ X_tr_b + reg_eye, X_tr_b.T @ y_train)
    pred_ridge_3d = np.clip(X_te_b @ weights, 0, None)

    mae_base = float(np.mean(np.abs(y_test - pred_baseline_3d)))
    rmse_base = float(np.sqrt(np.mean((y_test - pred_baseline_3d) ** 2)))
    mae_ridge = float(np.mean(np.abs(y_test - pred_ridge_3d)))
    rmse_ridge = float(np.sqrt(np.mean((y_test - pred_ridge_3d) ** 2)))

    return {
        "source_csv": str(target_csv.relative_to(ROOT)).replace("\\", "/") if target_csv.is_relative_to(ROOT) else str(target_csv),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "baseline_rolling7": {"mae": round(mae_base, 2), "rmse": round(rmse_base, 2), "mae_raw": mae_base, "rmse_raw": rmse_base},
        "ridge_regression": {"mae": round(mae_ridge, 2), "rmse": round(rmse_ridge, 2), "mae_raw": mae_ridge, "rmse_raw": rmse_ridge},
    }


def main():
    parser = argparse.ArgumentParser(description="Reproduksi Benchmark Ridge 3-Hari AE Warkop Segoro 401")
    parser.add_argument(
        "--verify-contract",
        action="store_true",
        help="Verifikasi kecocokan angka hasil hitung terhadap contracts/data_contract_summary.json",
    )
    args = parser.parse_args()

    res = run_benchmark()
    base = res["baseline_rolling7"]
    ridge = res["ridge_regression"]

    print("=== REPRODUKSI BENCHMARK AE (HORIZON 3 HARI PADA TEST SPLIT) ===")
    print(f"Sumber data      : {res['source_csv']}")
    print(f"Sampel train/test: {res['train_samples']:,} / {res['test_samples']:,} baris")
    print(f"Baseline (3x R7) : MAE = {base['mae']:.2f} ({base['mae_raw']:.6f}) | RMSE = {base['rmse']:.2f} ({base['rmse_raw']:.6f})")
    print(f"Ridge (alpha=10) : MAE = {ridge['mae']:.2f} ({ridge['mae_raw']:.6f}) | RMSE = {ridge['rmse']:.2f} ({ridge['rmse_raw']:.6f})")

    if args.verify_contract:
        contract_path = ROOT / "contracts" / "data_contract_summary.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        bench = contract.get("ae_benchmark_3d", {})
        c_ridge = bench.get("ridge_regression", {})
        c_base = bench.get("baseline_rolling7", {})
        checks = [
            bench.get("test_samples") == res["test_samples"],
            c_base.get("mae") == base["mae"],
            c_base.get("rmse") == base["rmse"],
            c_ridge.get("mae") == ridge["mae"],
            c_ridge.get("rmse") == ridge["rmse"],
        ]
        if not all(checks):
            print(
                f"GAGAL: Hasil reproduksi tidak cocok dengan {contract_path.relative_to(ROOT)} "
                f"(kontrak ridge={c_ridge.get('mae')}/{c_ridge.get('rmse')}, aktual={ridge['mae']}/{ridge['rmse']})",
                file=sys.stderr,
            )
            sys.exit(1)
        print("VERIFIKASI KONTRAK: Cocok 100% dengan contracts/data_contract_summary.json.")


if __name__ == "__main__":
    main()
