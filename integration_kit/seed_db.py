"""
integration_kit/seed_db.py
Mengimpor simulasi_master_menu & simulasi_transaksi ke SQLite menggunakan seed_schema.sql
sekaligus memverifikasi rekonsiliasi angka (0 error).
"""

import sqlite3
from pathlib import Path
import pandas as pd

SCHEMA_PATH = Path("integration_kit/seed_schema.sql")
DB_PATH = Path("integration_kit/warkop_segoro401_simulasi.db")


def resolve_data(filename: str) -> Path:
    for p in [Path("data") / filename, Path(filename)]:
        if p.exists():
            return p
    raise FileNotFoundError(f"File '{filename}' tidak ditemukan.")


def main():
    df_menu = pd.read_csv(resolve_data("simulasi_master_menu_warkop_segoro401.csv"))
    df_trx = pd.read_csv(resolve_data("simulasi_transaksi_warkop_segoro401.csv"))

    df_menu = df_menu.copy()
    df_menu["current_stock"] = df_menu["initial_stock"].astype(int)

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

        kolom_menu = [
            "menu_id", "menu_name", "category", "unit", "unit_price",
            "avg_daily_qty", "active_days", "total_qty",
            "safety_stock", "initial_stock", "current_stock", "data_label"
        ]
        kolom_trx = [
            "transaction_id", "datetime", "order_date", "menu_id", "menu_name",
            "category", "unit", "quantity", "unit_price", "total_price",
            "payment_method", "data_label"
        ]

        df_menu[kolom_menu].to_sql("master_menu", conn, if_exists="append", index=False)
        df_trx[kolom_trx].to_sql("transactions", conn, if_exists="append", index=False)

        n_menu = conn.execute("SELECT COUNT(*) FROM master_menu").fetchone()[0]
        n_trx, sum_qty, sum_rev = conn.execute(
            "SELECT COUNT(*), SUM(quantity), SUM(total_price) FROM transactions"
        ).fetchone()

        assert n_menu == len(df_menu) == 30, f"Jumlah menu tidak cocok: {n_menu}"
        assert n_trx == len(df_trx), f"Jumlah transaksi tidak cocok: {n_trx}"
        assert sum_qty == int(df_trx["quantity"].sum()), "Total porsi tidak rekonsiliasi!"
        assert sum_rev == int(df_trx["total_price"].sum()), "Total omzet tidak rekonsiliasi!"

        print(f"SUKSES SEEDING: {DB_PATH}")
        print(f"  master_menu  : {n_menu} menu")
        print(f"  transactions : {n_trx:,} baris | {sum_qty:,} porsi | Rp {sum_rev:,.0f}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()