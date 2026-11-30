"""
integration_kit/seed_db.py
Mengimpor simulasi_master_menu, simulasi_transaksi, dan 30 entri awal stock_logs
ke SQLite menggunakan seed_schema.sql (independen terhadap CWD).
"""

import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "integration_kit" / "seed_schema.sql"
DB_PATH = ROOT / "integration_kit" / "warkop_segoro401_simulasi.db"


def resolve_data(filename: str) -> Path:
    for p in [ROOT / "data" / filename, ROOT / filename]:
        if p.exists():
            return p
    raise FileNotFoundError(f"File '{filename}' tidak ditemukan di '{ROOT / 'data'}' maupun '{ROOT}'.")


def seed_database() -> dict:
    df_menu = pd.read_csv(resolve_data("simulasi_master_menu_warkop_segoro401.csv"))
    df_trx = pd.read_csv(resolve_data("simulasi_transaksi_warkop_segoro401.csv"))

    df_menu = df_menu.copy()
    df_menu["current_stock"] = df_menu["initial_stock"].astype(int)
    if "train_avg_daily_qty" not in df_menu.columns:
        df_menu["train_avg_daily_qty"] = df_menu["avg_daily_qty"]
    if "train_std_daily_qty" not in df_menu.columns:
        df_menu["train_std_daily_qty"] = 0.0

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

        kolom_menu = [
            "menu_id", "menu_name", "category", "unit", "unit_price",
            "avg_daily_qty", "train_avg_daily_qty", "train_std_daily_qty",
            "active_days", "total_qty",
            "safety_stock", "initial_stock", "current_stock", "data_label",
        ]
        kolom_trx = [
            "transaction_id", "datetime", "order_date", "menu_id", "menu_name",
            "category", "unit", "quantity", "unit_price", "total_price",
            "payment_method", "data_label",
        ]

        df_menu[kolom_menu].to_sql("master_menu", conn, if_exists="append", index=False)
        df_trx[kolom_trx].to_sql("transactions", conn, if_exists="append", index=False)

        df_logs = pd.DataFrame({
            "menu_id": df_menu["menu_id"],
            "change_type": "INITIAL",
            "qty_change": df_menu["initial_stock"].astype(int),
            "stock_after": df_menu["initial_stock"].astype(int),
            "note": "Stok awal seeding simulasi DS (v7)",
        })
        df_logs.to_sql("stock_logs", conn, if_exists="append", index=False)

        n_menu = conn.execute("SELECT COUNT(*) FROM master_menu").fetchone()[0]
        n_logs = conn.execute("SELECT COUNT(*) FROM stock_logs").fetchone()[0]
        n_trx, sum_qty, sum_rev = conn.execute(
            "SELECT COUNT(*), SUM(quantity), SUM(total_price) FROM transactions"
        ).fetchone()

        assert n_menu == len(df_menu) == 30, f"Jumlah menu tidak cocok: {n_menu}"
        assert n_logs == len(df_menu) == 30, f"Jumlah log stok awal tidak cocok: {n_logs}"
        assert n_trx == len(df_trx), f"Jumlah transaksi tidak cocok: {n_trx}"
        assert sum_qty == int(df_trx["quantity"].sum()), "Total porsi tidak rekonsiliasi!"
        assert sum_rev == int(df_trx["total_price"].sum()), "Total omzet tidak rekonsiliasi!"

        return {
            "db_path": str(DB_PATH.relative_to(ROOT)).replace("\\", "/"),
            "n_menu": n_menu,
            "n_logs": n_logs,
            "n_trx": n_trx,
            "sum_qty": sum_qty,
            "sum_rev": sum_rev,
        }
    finally:
        conn.close()


def main():
    res = seed_database()
    print(f"SUKSES SEEDING: {res['db_path']}")
    print(f"  master_menu  : {res['n_menu']} menu | stock_logs: {res['n_logs']} entri INITIAL")
    print(f"  transactions : {res['n_trx']:,} baris | {res['sum_qty']:,} porsi | Rp {res['sum_rev']:,.0f}")


if __name__ == "__main__":
    main()