"""
scripts/export_charts.py
Mengekspor 6 grafik analisis bisnis (Sub-bab 6.1 - 6.6) ke assets/charts/
menggunakan artefak bersih dari notebook v7.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

OUT_DIR = Path("assets/charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def resolve_file(filename: str) -> Path:
    for candidate in [Path("data") / filename, Path(filename)]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"File '{filename}' tidak ditemukan di folder 'data/' maupun folder saat ini."
    )


def main():
    df_trx = pd.read_csv(
        resolve_file("simulasi_transaksi_warkop_segoro401.csv"),
        parse_dates=["datetime"],
    )
    df_master = pd.read_csv(resolve_file("simulasi_master_menu_warkop_segoro401.csv"))
    df_daily = pd.read_csv(resolve_file("simulasi_agregasi_harian_ae_warkop_segoro401.csv"))
    df_daily["date_dt"] = pd.to_datetime(df_daily["date"])

    total_omzet = df_trx["total_price"].sum()

    # 6.1 KPI Omzet & Kontribusi 4 Kategori Menu
    kpi_kat = (
        df_trx.groupby("category", as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
        .sort_values("total_omzet", ascending=False)
        .reset_index(drop=True)
    )
    kpi_kat["pct"] = kpi_kat["total_omzet"] / total_omzet * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(
        data=kpi_kat, x="total_omzet", y="category",
        hue="category", palette="viridis", legend=False, ax=axes[0]
    )
    axes[0].set_title("Total Omzet per Kategori Menu (Simulasi)", fontweight="bold")
    axes[0].set_xlabel("Total Omzet (IDR)")
    axes[0].set_ylabel("")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"Rp{x/1e6:.0f} jt"))
    for i, r in kpi_kat.iterrows():
        axes[0].text(
            r["total_omzet"] * 1.01, i,
            f"Rp{r['total_omzet']/1e6:.1f} jt ({r['pct']:.1f}%)",
            va="center", fontsize=9
        )
    axes[0].set_xlim(0, kpi_kat["total_omzet"].max() * 1.32)

    axes[1].pie(
        kpi_kat["total_omzet"],
        labels=kpi_kat["category"],
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("viridis", len(kpi_kat)),
        wedgeprops={"width": 0.45, "edgecolor": "white"},
    )
    axes[1].set_title("Proporsi Kontribusi Omzet Kategori (Simulasi)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_1_kpi_kategori.png", bbox_inches="tight")
    plt.close(fig)

    # 6.2 Peringkat Top 10 Menu (Omzet & Volume)
    perf_menu = (
        df_trx.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(total_omzet=("total_price", "sum"), total_porsi=("quantity", "sum"))
    )
    perf_menu["pct"] = perf_menu["total_omzet"] / total_omzet * 100
    top_omzet = perf_menu.sort_values("total_omzet", ascending=False).head(10).reset_index(drop=True)
    top_porsi = perf_menu.sort_values("total_porsi", ascending=False).head(10).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(
        data=top_omzet, x="total_omzet", y="menu_name",
        hue="category", dodge=False, palette="Set2", ax=axes[0]
    )
    axes[0].set_title("Top 10 Menu Berdasarkan Omzet (Simulasi)", fontweight="bold")
    axes[0].set_xlabel("Total Omzet (IDR)")
    axes[0].set_ylabel("")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"Rp{x/1e6:.0f} jt"))
    for i, r in top_omzet.iterrows():
        axes[0].text(
            r["total_omzet"] * 1.01, i,
            f"Rp{r['total_omzet']/1e6:.1f} jt ({r['pct']:.1f}%)",
            va="center", fontsize=8.5
        )
    axes[0].set_xlim(0, top_omzet["total_omzet"].max() * 1.34)
    axes[0].legend(title="Kategori", loc="lower right", fontsize=8)

    sns.barplot(
        data=top_porsi, x="total_porsi", y="menu_name",
        hue="category", dodge=False, palette="Set2", ax=axes[1]
    )
    axes[1].set_title("Top 10 Menu Berdasarkan Volume Porsi (Simulasi)", fontweight="bold")
    axes[1].set_xlabel("Total Porsi / Gelas")
    axes[1].set_ylabel("")
    for i, r in top_porsi.iterrows():
        axes[1].text(r["total_porsi"] * 1.01, i, f"{int(r['total_porsi']):,}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, top_porsi["total_porsi"].max() * 1.18)
    axes[1].legend(title="Kategori", loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_2_top10_menu.png", bbox_inches="tight")
    plt.close(fig)

    # 6.3 Tren Omzet Harian (MA-7) & Bulanan
    tren_harian = (
        df_daily.groupby(["date", "date_dt", "month", "day_of_week", "is_weekend"], as_index=False)
        .agg(omzet=("daily_revenue", "sum"), porsi=("daily_qty", "sum"))
        .sort_values("date_dt")
        .reset_index(drop=True)
    )
    tren_harian["ma7"] = tren_harian["omzet"].rolling(7, min_periods=1).mean()

    bulan_map = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun"}
    tren_bln = (
        tren_harian.groupby("month", as_index=False)
        .agg(omzet=("omzet", "sum"), porsi=("porsi", "sum"))
    )
    tren_bln["label"] = tren_bln["month"].map(bulan_map).fillna(tren_bln["month"].astype(str))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    axes[0].plot(tren_harian["date_dt"], tren_harian["omzet"], color="#90CAF9", lw=1.2, label="Omzet Harian")
    axes[0].plot(tren_harian["date_dt"], tren_harian["ma7"], color="#0D47A1", lw=2.2, label="MA-7 Hari")
    axes[0].set_title("Tren Omzet Harian Warkop Segoro 401 — 181 Hari (Simulasi)", fontweight="bold")
    axes[0].set_ylabel("Omzet Harian (IDR)")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"Rp{y/1e6:.1f} jt"))
    axes[0].legend()

    sns.barplot(
        data=tren_bln, x="label", y="omzet",
        hue="label", palette="Blues_d", legend=False, ax=axes[1]
    )
    axes[1].set_title("Total Omzet Bulanan (Simulasi)", fontweight="bold")
    axes[1].set_xlabel("Bulan")
    axes[1].set_ylabel("Total Omzet (IDR)")
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"Rp{y/1e6:.0f} jt"))
    for i, r in tren_bln.iterrows():
        axes[1].text(
            i, r["omzet"] * 1.02,
            f"Rp{r['omzet']/1e6:.1f} jt\n({int(r['porsi']):,} porsi)",
            ha="center", va="bottom", fontsize=9
        )
    axes[1].set_ylim(0, tren_bln["omzet"].max() * 1.18)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_3_tren_harian_bulanan.png", bbox_inches="tight")
    plt.close(fig)

    # 6.4 Perbandingan Weekday vs Weekend
    tren_harian["tipe_hari"] = np.where(tren_harian["is_weekend"] == 1, "Weekend", "Weekday")
    hari_map = {0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis", 4: "Jumat", 5: "Sabtu", 6: "Minggu"}
    tren_harian["nama_hari"] = tren_harian["day_of_week"].map(hari_map)

    mean_wd = tren_harian.loc[tren_harian["is_weekend"] == 0, "omzet"].mean()
    mean_we = tren_harian.loc[tren_harian["is_weekend"] == 1, "omzet"].mean()
    rasio = mean_we / mean_wd

    per_hari = (
        tren_harian.groupby(["day_of_week", "nama_hari"], as_index=False)["omzet"]
        .mean()
        .sort_values("day_of_week")
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(
        data=tren_harian, x="tipe_hari", y="omzet",
        hue="tipe_hari", palette=["#42A5F5", "#FF7043"], legend=False, ax=axes[0]
    )
    axes[0].set_title(f"Omzet Harian: Weekday vs Weekend (Rasio {rasio:.2f}x)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Omzet Harian (IDR)")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"Rp{y/1e6:.1f} jt"))

    sns.barplot(
        data=per_hari, x="nama_hari", y="omzet",
        hue="nama_hari", palette=["#42A5F5"] * 5 + ["#FF7043"] * 2, legend=False, ax=axes[1]
    )
    axes[1].set_title("Rata-rata Omzet per Hari (Simulasi)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Rata-rata Omzet (IDR)")
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"Rp{y/1e6:.1f} jt"))
    for i, r in per_hari.iterrows():
        axes[1].text(i, r["omzet"] * 1.015, f"Rp{r['omzet']/1e6:.2f} jt", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, per_hari["omzet"].max() * 1.15)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_4_weekday_vs_weekend.png", bbox_inches="tight")
    plt.close(fig)

    # 6.5 Distribusi Jam Sibuk (Rush Hour)
    jam_df = (
        df_trx.assign(jam=df_trx["datetime"].dt.hour)
        .groupby("jam", as_index=False)
        .agg(trx=("transaction_id", "count"), porsi=("quantity", "sum"))
        .sort_values("jam")
    )
    puncak = jam_df.loc[jam_df["trx"].idxmax()]
    puncak_jam = int(puncak["jam"])

    fig, ax1 = plt.subplots(figsize=(13, 5))
    colors = ["#D84315" if j == puncak_jam else "#64B5F6" for j in jam_df["jam"]]
    ax1.bar(jam_df["jam"], jam_df["trx"], color=colors, edgecolor="white")
    ax1.set_title(
        f"Jam Sibuk Transaksi — Puncak Pukul {puncak_jam:02d}:00 (Data Simulasi 07.00–20.59)",
        fontweight="bold"
    )
    ax1.set_xlabel("Jam Operasional (Format 24 Jam — Simulasi)")
    ax1.set_ylabel("Jumlah Transaksi", color="#1565C0")
    ax1.set_xticks(jam_df["jam"])
    ax1.set_xticklabels([f"{j:02d}:00" for j in jam_df["jam"]], rotation=45)

    ax2 = ax1.twinx()
    ax2.plot(jam_df["jam"], jam_df["porsi"], color="#2E7D32", marker="o", lw=2)
    ax2.set_ylabel("Total Porsi Terjual", color="#2E7D32")
    ax2.grid(False)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_5_jam_sibuk.png", bbox_inches="tight")
    plt.close(fig)

    # 6.6 Stabilitas Permintaan (CV) & Dasar Safety Stock
    cv_df = (
        df_daily.groupby(["menu_id", "menu_name", "category"], as_index=False)
        .agg(mean_qty=("daily_qty", "mean"), std_qty=("daily_qty", "std"))
    )
    cv_df["cv"] = (cv_df["std_qty"] / cv_df["mean_qty"]).round(3)
    cv_df = cv_df.merge(df_master[["menu_id", "safety_stock"]], on="menu_id", how="left")
    cv_df["volatilitas"] = pd.cut(
        cv_df["cv"],
        bins=[0, 0.48, 0.56, np.inf],
        labels=["Stabil (<=0.48)", "Moderat (0.48-0.56)", "Fluktuatif (>0.56)"]
    )
    cv_df = cv_df.sort_values("cv", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    sns.barplot(
        data=cv_df, x="cv", y="menu_name",
        hue="volatilitas", dodge=False,
        palette={"Stabil (<=0.48)": "#2E7D32", "Moderat (0.48-0.56)": "#F9A825", "Fluktuatif (>0.56)": "#C62828"},
        ax=axes[0]
    )
    axes[0].axvline(cv_df["cv"].mean(), color="black", ls="--", lw=1.2)
    axes[0].set_title("Coefficient of Variation (CV) 30 Menu Warkop", fontweight="bold")
    axes[0].set_xlabel("CV (std / mean)")
    axes[0].set_ylabel("")
    axes[0].legend(title="Volatilitas", loc="lower right", fontsize=8)

    sns.scatterplot(
        data=cv_df, x="mean_qty", y="cv",
        hue="category", size="safety_stock", sizes=(60, 260), alpha=0.85, ax=axes[1]
    )
    axes[1].set_title("Rata-rata Permintaan Harian vs Volatilitas (CV)", fontweight="bold")
    axes[1].set_xlabel("Rata-rata Permintaan Harian (porsi/hari)")
    axes[1].set_ylabel("CV")
    for _, r in pd.concat([cv_df.head(3), cv_df.tail(3)]).iterrows():
        axes[1].text(r["mean_qty"] + 0.15, r["cv"] + 0.004, r["menu_name"], fontsize=8)
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_6_stabilitas_cv_stok.png", bbox_inches="tight")
    plt.close(fig)

    print(f"SUKSES: 6 grafik PNG berhasil diekspor ke '{OUT_DIR}/'.")


if __name__ == "__main__":
    main()