# Modul Data Science — Aplikasi Kasir Pintar Warung Kopi Segoro 401

**Capstone Project Asah 2026 · Tim A26-CS253 (SBY ON TOP)**  
**Mitra UMKM:** Warung Kopi Segoro 401 (F&B — Surabaya; PIC: Latiffah Hannim)  
**Tim Data Science (DS):**
- Dian Faradis (`ds296b6y0448`)
- Muhammad Zulham Nur Zacky (`ds296b6y1289`)

**Anggota Lintas Peran:**
- **Full-Stack (FS):** Kiel Alfarez Limbong (`fs296b6y0898`), Dhamar Rizky Ananda (`fs296b6y1863`)
- **AI Engineer (AE):** John Edward Simanjuntak (`ae296b6y0844`), Adyatma Fikri (`ae004b6y0260`)

---

## 1. Latar Belakang Masalah UMKM & Peran Data
Berdasarkan wawancara dengan pemilik Warung Kopi Segoro 401 (23 Oktober 2026) dan analisis *5 Whys*, terdapat tiga persoalan utama operasional harian:
1. **Pencatatan pesanan manual berbasis kertas:** Rawan memicu *human error* saat jam ramai (frekuensi sekitar 7/10), menyebabkan pemilik menanggung kerugian penggantian pesanan yang keliru.
2. **Omzet harian dan bulanan tidak terekam rapi:** Catatan kertas bersifat sementara sehingga pemilik kesulitan mengevaluasi performa penjualan maupun menu penyumbang omzet utama.
3. **Pemantauan stok belum terstruktur:** Pengecekan persediaan dilakukan manual tanpa data laju konsumsi harian maupun batas stok aman (*safety stock*).

**Peran Data Science:** Karena UMKM belum memiliki riwayat transaksi digital, tim DS menyiapkan dataset simulasi bersih yang dipetakan ke **30 menu riil Warung Kopi Segoro 401** beserta kontrak data dan kamus data untuk mendukung:
- **Tim Full-Stack (FS):** *Seeding* database transaksi, katalog master menu, stok awal, serta agregasi grafik dasbor web.
- **Tim AI Engineer (AE):** Pelatihan dan evaluasi model *Demand Forecasting* 3 hari ke depan serta perhitungan *Smart Stock Advisor*.

---

## 2. Sumber Data & Keterbatasan Simulasi (Wajib Diperhatikan)
- **Dataset Mentah:** *Coffee Shop Sales Dataset* oleh Srimathy Sivanessan ([Kaggle](https://www.kaggle.com/datasets/srisyra02/coffee-shop-sales-dataset), lisensi publik **CC0: Public Domain**).
- **Status Data:** **DATA SIMULASI (`data_label = 'simulasi'`)** — bukan transaksi riil Warung Kopi Segoro 401.
- **Keterbatasan Operasional:**
  1. Rentang jam transaksi pada cabang terpilih (`store_id = 5`) mengikuti pola dataset publik (**06.00–20.59**, mencakup 2.536 transaksi pukul 06.00–06.59), sehingga belum merepresentasikan keramaian sesi malam aktual Warkop Segoro 401.
  2. Data hanya mencakup harga jual (*unit_price*) dan omzet kotor (*total_price*), belum mencakup Harga Pokok Penjualan (HPP) maupun laba bersih (*net profit*).
  3. Seluruh angka analitik dan prediksi AI **hanya digunakan untuk demonstrasi MVP** dan **tidak boleh dijadikan dasar keputusan pembelian stok riil** sebelum divalidasi dengan data transaksi asli UMKM minimal 2–4 minggu operasional.

---

## 3. Metodologi *Data Wrangling*, Audit Keseimbangan Data, & *Benchmark* AE
Seluruh tahapan terdokumentasi di `notebooks/01_ds_minggu1_warkop_segoro401_final_v7_ae_ready.ipynb` (54 sel, 20 aturan validasi lintas tabel):
1. **Seleksi 1 Cabang Representatif:** Dataset mentah (149.116 baris, 3 cabang New York) disaring ke 1 cabang dengan hari aktif penuh dan volume paling realistis untuk 1 gerai warkop (`store_id = 5` / *Lower Manhattan*, periode 1 Januari – 30 Juni 2023 / **181 hari**).
2. **Filter Kategori Siap Saji:** Mempertahankan 4 kategori (`Coffee`, `Tea`, `Drinking Chocolate`, `Bakery`) dan membuang kategori non-warkop (`Coffee beans`, `Branded`, `Loose Tea`, `Flavours`, `Packaged Chocolate`), menghasilkan **43.411 baris transaksi bersih**.
3. **Pemetaan Deterministik & Audit Keseimbangan Antarkelas (30 Menu):**
   - Seluruh `product_detail` dipetakan menggunakan pola *snake/zig-zag allocation* ke **30 menu aktual Warkop Segoro 401** (`MNU-001` s.d. `MNU-030`) agar tidak terjadi ketimpangan frekuensi ekstrem antar menu (*imbalanced class*).
   - Hasil audit kepadatan (Sub-bab 4.5 notebook `v7`) menunjukkan seluruh 30 menu memiliki cakupan hari aktif yang merata sepanjang 181 hari (tanpa menu kosong), sehingga tidak diperlukan oversampling sintetis yang berisiko merusak urutan kronologis deret waktu.
4. **Pembentukan *Complete Daily Grid* & Split Kronologis Anti-*Leakage*:**
   - Membentuk grid lengkap `181 hari × 30 menu = 5.430 baris` (hari tanpa transaksi diisi `0`), fitur kalender (`day_of_week`, `is_weekend`, `month`, `day_of_month`), fitur historis (`lag_1`, `lag_2`, `lag_3`, `lag_7`, `rolling_mean_3`, `rolling_mean_7`, `rolling_std_7` berbasis `shift(1)`), target 3 hari (`target_next_3d_qty`), serta flag batas horizon (`is_valid_3d_train`, `is_valid_3d_eval`).
   - Pembagian kronologis **80% `train` (`2023-01-01` s.d. `2023-05-24`)** dan **20% `test` (`2023-05-25` s.d. `2023-06-30`)**. Parameter `safety_stock` dan `initial_stock` dihitung murni dari partisi `train` (`train_avg_daily_qty`) untuk mencegah *data leakage*.
5. **Benchmark Awal & Dampak *Feature Engineering* (*Dry-Run* AE):** Notebook `v7` (Sub-bab 4.7) membandingkan 2 konfigurasi pada **1.020 sampel uji** horizon 3 hari (tersimpan di `contracts/data_contract_summary.json`):

| Model / Konfigurasi | Fitur Utama | MAE (Unit) | RMSE (Unit) | Penurunan Error vs Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline (3 × Rolling-7)** | Rata-rata bergerak 7 hari terakhir | `10,91` | `14,25` | — |
| **Ridge Regression (Dry-Run)** | 11 fitur kalender + *lag/rolling* (`shift(1)`) + one-hot `menu_id` (tanpa `category`, tanpa scaling, `alpha=10.0`) | **`9,53`** | **`12,45`** | **−12,6% MAE / −12,6% RMSE** |

*Reproduksi cepat:* jalankan `python scripts/benchmark_ridge.py` (membaca `data/simulasi_agregasi_harian_ae_warkop_segoro401.csv` dengan filter latih `is_valid_3d_train == 1` dan uji `split == 'test' and is_valid_3d_eval == 1`; spesifikasi penuh tersimpan di `contracts/data_contract_summary.json`).  
*Keterbatasan:* Benchmark ini menggunakan data simulasi dan berfungsi sebagai patokan minimal bagi evaluasi model final tim AE (John & Adyatma).

---

## 4. Struktur Repositori & Artefak Utama

```text
segoro401-data-science/
├── .gitattributes                                         # Standarisasi line ending LF lintas OS
├── .gitignore
├── data/
│   ├── simulasi_transaksi_warkop_segoro401.csv            # 43.411 baris transaksi bersih (untuk FS)
│   ├── simulasi_master_menu_warkop_segoro401.csv          # 30 katalog menu + parameter stok (untuk FS & AE)
│   └── simulasi_agregasi_harian_ae_warkop_segoro401.csv   # 5.430 baris deret waktu harian (untuk AE)
├── contracts/
│   ├── data_contract_summary.json                         # Skema tipe data, fitur AE, benchmark, & kontrak stok FS
│   ├── ringkasan_insight_visualisasi_warkop_segoro401.json # Agregasi KPI & temuan bisnis siap pakai dasbor
│   ├── mock_ae_response.json                              # Kontrak mock respons Smart Stock Advisor (10/10/10)
│   ├── ae_edge_cases.json                                 # Skenario uji batas stok & payload error API
│   └── data_checksums.sha256.json                         # Snapshot SHA-256 LF-normalized dataset & kontrak
├── notebooks/
│   └── 01_ds_minggu1_warkop_segoro401_final_v7_ae_ready.ipynb
├── scripts/
│   ├── run_pipeline.py                                    # Orkestrator 1 perintah seluruh pipeline DS
│   ├── benchmark_ridge.py                                 # Skrip reprodusibilitas benchmark Ridge AE (9.53 / 12.45)
│   ├── export_charts.py                                   # Ekspor 6 grafik PNG resolusi tinggi
│   └── validate_mvp.py                                    # Validator otomatis (CHK-01..06) & endpoint live FS/AE
├── integration_kit/
│   ├── seed_schema.sql                                    # DDL tabel master_menu, transactions, & stock_logs
│   ├── seed_db.py                                         # Impor & rekonsiliasi CSV -> SQLite/RDBMS
│   ├── generate_mock_ae.py                                # Generator kontrak JSON prediksi 3 hari
│   └── fallback_insight.py                                # Narasi Business Insight deterministik (anti-halusinasi)
├── assets/charts/                                         # 6 grafik PNG hasil analisis bisnis
├── docs/
│   ├── panduan_interpretasi_umkm.md                       # Panduan pengguna (pemilik UMKM)
│   ├── form_feedback_demo_umkm.md                         # Lembar evaluasi demonstrasi Minggu 4
│   ├── laporan_pengujian_minggu3_4.md                     # Bukti uji konsistensi & integrasi end-to-end
│   └── validation_log.txt                                 # Log hasil eksekusi pipeline & validator otomatis
├── app.py                                                 # Dasbor interaktif Streamlit (integrasi & Side Quest)
├── requirements.txt                                       # Versi dependensi terpin (Python >= 3.10)
└── README.md
```

---

## 5. Kamus Data (*Data Dictionary*)

### A. `simulasi_transaksi_warkop_segoro401.csv` (43.411 baris)
| Kolom | Tipe | Contoh | Keterangan |
| :--- | :--- | :--- | :--- |
| `transaction_id` | `int64` | `1` | Primary Key unik berurutan per baris item terjual. |
| `datetime` | `datetime64` | `2023-01-01 07:06:11` | Waktu transaksi ISO 8601 (terurut kronologis, rentang `06.00–20.59`). |
| `order_date` | `string` | `2023-01-01` | Tanggal (`YYYY-MM-DD`) untuk filter laporan omzet FS. |
| `menu_id` | `string` | `MNU-001` | Foreign Key ke `master_menu` (`MNU-001` s.d. `MNU-030`). |
| `menu_name` | `string` | `White Kopi` | Nama menu riil Warkop Segoro 401. |
| `category` | `string` | `Minuman Panas` | Kategori (`Minuman Panas`, `Minuman Dingin`, `Mie Instan`, `Nasi Segoro`). |
| `unit` | `string` | `gelas` | Satuan penjualan/stok (`gelas`, `botol`, `porsi`). |
| `quantity` | `int64` | `2` | Jumlah unit dibeli (`> 0`). |
| `unit_price` | `int64` | `5000` | Harga satuan dalam Rupiah (IDR). |
| `total_price` | `int64` | `10000` | Nilai transaksi (`quantity * unit_price`) dalam IDR. |
| `payment_method` | `string` | `Tunai` | Metode pembayaran simulasi (`Tunai` 65% / `QRIS Dinamis` 35%). |
| `data_label` | `string` | `simulasi` | Penanda eksplisit data simulasi. |

### B. `simulasi_master_menu_warkop_segoro401.csv` (30 baris)
| Kolom | Tipe | Contoh (`MNU-001`) | Keterangan |
| :--- | :--- | :--- | :--- |
| `menu_id` | `string` | `MNU-001` | Primary Key kode menu (`MNU-001` s.d. `MNU-030`). |
| `menu_name` | `string` | `White Kopi` | Nama menu untuk kasir & dasbor. |
| `category` | `string` | `Minuman Panas` | Kategori menu. |
| `unit` | `string` | `gelas` | Satuan stok (`gelas`, `botol`, `porsi`). |
| `unit_price` | `int64` | `5000` | Harga jual satuan (IDR). |
| `avg_daily_qty` | `float64` | `8.74` | Rata-rata penjualan harian historis (181 hari). |
| `train_avg_daily_qty` | `float64` | `7.85` | Rata-rata harian khusus partisi `train` (dasar stok anti-*leakage*). |
| `train_std_daily_qty` | `float64` | `4.19` | Standar deviasi harian khusus partisi `train`. |
| `active_days` | `int64` | `181` | Jumlah hari menu terjual minimal 1 unit. |
| `total_qty` | `int64` | `1582` | Total unit terjual selama 181 hari simulasi. |
| `safety_stock` | `int64` | `16` | Batas stok aman (`ceil(2 * train_avg_daily_qty)`, min 5). |
| `initial_stock` | `int64` | `40` | Stok awal *seeding* DB (`ceil(5 * train_avg_daily_qty)`, min 15). |
| `data_label` | `string` | `simulasi` | Penanda data simulasi. |

### C. `simulasi_agregasi_harian_ae_warkop_segoro401.csv` (5.430 baris)
Memuat kolom deret waktu lengkap (`date`, `menu_id`, `menu_name`, `category`, `unit`, `unit_price`, `daily_transactions`, `daily_qty`, `daily_revenue`), fitur kalender (`day_of_week`, `is_weekend`, `month`, `day_of_month`), fitur *lag/rolling* bebas *leakage*, target 3 hari (`target_next_3d_qty`), flag horizon (`is_valid_3d_train`, `is_valid_3d_eval`), `split` (`train`/`test`), dan `data_label`.

---

## 6. Panduan Penggunaan Artefak & Kontrak Integrasi (Tim FS & AE)

### Untuk Tim Full-Stack (FS)
1. **Seeding Database:** Gunakan `integration_kit/seed_schema.sql` dan `integration_kit/seed_db.py` untuk mengimpor 30 menu, 43.411 transaksi, dan 30 entri awal `stock_logs` (`INITIAL`).
2. **Acuan KPI & Mock UI:** Gunakan `contracts/ringkasan_insight_visualisasi_warkop_segoro401.json` sebagai acuan KPI default dan `contracts/mock_ae_response.json` (10 `KRITIS`, 10 `WASPADA`, 10 `AMAN`) untuk merakit UI *Smart Stock Advisor*.
3. **Kontrak Endpoint Stok Live FS (`fs_live_stock_endpoint`):** Agar dasbor `app.py` otomatis menghitung ulang rekomendasi restok saat kasir memotong stok, sediakan endpoint `GET` (mis. `/api/v1/menus`) yang mengembalikan array JSON (atau objek dengan key `data`/`items`/`menus`) berisi minimal `menu_id` dan `current_stock`:
   ```json
   {
     "status": "success",
     "data_label": "simulasi",
     "data": [
       { "menu_id": "MNU-001", "menu_name": "White Kopi", "current_stock": 40, "unit": "gelas" }
     ]
   }
   ```

### Untuk Tim AI Engineer (AE)
1. **Pelatihan & Evaluasi Model:** Gunakan `data/simulasi_agregasi_harian_ae_warkop_segoro401.csv` dengan filter `split == 'train' and is_valid_3d_train == 1` (latih) serta `split == 'test' and is_valid_3d_eval == 1` (uji MAE/RMSE 3 hari).
2. **Rumus *Smart Stock Advisor*:** `recommended_restock = max(0, ceil(predicted_3d_qty) + safety_stock - current_stock)` dengan `safety_stock` dari `simulasi_master_menu_warkop_segoro401.csv`.
3. **Fallback & Error Handling:** Impor `integration_kit/fallback_insight.py` sebagai cadangan narasi deterministik bila API LLM timeout, dan uji API terhadap `contracts/ae_edge_cases.json` (`ERR-01` s.d. `ERR-04`).

---

## 7. Ringkasan Temuan, Pertanyaan Bisnis, & Rekomendasi UMKM (Data Simulasi 181 Hari)
- **KPI Utama:** Total omzet simulasi sebesar **Rp427.799.000** (~**Rp427,8 juta**; rata-rata **Rp2.363.530/hari**; **65.558 porsi/gelas** terjual dalam **43.411 baris transaksi**).
- **Kontribusi Kategori & Top Menu:** Kategori **Minuman Dingin** menyumbang **59,2%** (`59,15%`) dari total omzet. Menu penyumbang omzet tertinggi adalah **Nasi Lodeh Telur Tempe (8,2%)** dan **Mi Kuah Telur (8,2%)**.
- **Pola Hari & Jam Sibuk:** Performa akhir pekan terhadap hari kerja relatif seimbang (**rasio *weekend*/*weekday* = 0,98x**). Pada data simulasi, puncak transaksi terjadi pada **pukul 10.00** (rentang aktual dataset publik **06.00–20.59**).
- **Stabilitas Permintaan (*Coefficient of Variation* / CV):** Menu paling stabil adalah **Mi Goreng Telur (`CV = 0,405`)**, sedangkan menu paling fluktuatif adalah **Drink Beng-Beng (`CV = 0,657`)** sehingga memerlukan pengawasan *safety stock* lebih ketat.

### Pertanyaan Bisnis yang Dijawab (8 Pertanyaan Utama)
1. Total omzet, rata-rata harian, volume porsi, dan kontribusi 4 kategori menu (Sub-bab 6.1).
2. Peringkat menu dengan omzet dan volume penjualan tertinggi dari 30 menu riil (Sub-bab 6.2).
3. Tren pergerakan omzet dan volume harian serta bulanan selama 181 hari (Sub-bab 6.3).
4. Perbandingan rata-rata performa hari kerja (*weekday*) vs akhir pekan (*weekend*) (Sub-bab 6.4).
5. Distribusi transaksi per jam operasional (`06.00–20.59` pada data simulasi) untuk memetakan jam sibuk (Sub-bab 6.5).
6. Stabilitas permintaan harian per menu menggunakan *Coefficient of Variation* (CV) sebagai dasar `safety_stock` (Sub-bab 6.6).
7. Prediksi permintaan harian per menu untuk horizon 3 hari ke depan (*Demand Forecasting* oleh AE).
8. Penentuan jumlah *restock* optimal ($\ge 0$ unit) pada *Smart Stock Advisor* (AE + FS).

**3 Pertanyaan Bisnis yang Belum Dapat Dijawab Saat Ini:**
- Jam sibuk aktual sesi malam (>21.00 WIB), karena data publik Kaggle hanya mencakup `06.00–20.59`.
- Menu dengan margin laba bersih (*net profit*) tertinggi, karena belum tersedia data HPP bahan baku.
- Kebutuhan *restock* riil berbasis faktor lokal Surabaya (cuaca/event), menunggu minimal 2–4 minggu transaksi asli UMKM.

### Rekomendasi Bisnis untuk Pemilik UMKM (Referensi Demonstrasi MVP)
- **Prioritas Bahan Kategori Utama:** Jaga ketersediaan bahan kategori *Minuman Dingin* (59,2% omzet) serta menu makanan bernilai transaksi tinggi (*Nasi Lodeh Telur Tempe* dan *Mi Kuah Telur*, masing-masing 8,2% omzet).
- **Perencanaan Stok Harian Merata:** Rasio omzet *weekend* terhadap *weekday* relatif seimbang (`0,98x`), sehingga alokasi stok akhir pekan tidak perlu dibuat terlalu ekstrem dibanding hari kerja.
- **Pengawasan Menu Berfluktuasi Tinggi:** Berikan perhatian ekstra pada batas `safety_stock` menu ber-CV tinggi seperti *Drink Beng-Beng* (`CV = 0,657`) dibanding menu stabil seperti *Mi Goreng Telur* (`CV = 0,405`).
- **Transisi ke Data Riil:** Kumpulkan log transaksi asli 24 jam dan daftar HPP selama 2–4 minggu operasional kasir untuk menggantikan data simulasi dan melatih ulang model AI.

![KPI Kategori](assets/charts/6_1_kpi_kategori.png)
![Top 10 Menu](assets/charts/6_2_top10_menu.png)
![Tren Penjualan](assets/charts/6_3_tren_harian_bulanan.png)
![Weekday vs Weekend](assets/charts/6_4_weekday_vs_weekend.png)
![Jam Sibuk](assets/charts/6_5_jam_sibuk.png)
![Stabilitas CV](assets/charts/6_6_stabilitas_cv_stok.png)

---

## 8. Prasyarat & Cara Reproduksi Pipeline Lokal
**Prasyarat:** Python **`>= 3.10`** (disarankan 3.10–3.12).

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/run_pipeline.py --verify-only
python scripts/benchmark_ridge.py --verify-contract
python -m streamlit run app.py
```
Perintah `python scripts/run_pipeline.py` menjalankan seluruh alur otomatis: sinkronisasi kontrak & teks jam aktual, *seeding* SQLite (30 menu, 43.411 transaksi, 30 entri `stock_logs`), pembuatan `contracts/mock_ae_response.json`, uji *fallback* narasi, ekspor 6 grafik PNG, pembuatan *checksum* SHA-256 LF-normalized (`contracts/data_checksums.sha256.json`), validasi `CHK-01` s.d. `CHK-06`, serta penyimpanan log di `docs/validation_log.txt`.

---

## 9. Hasil Uji Konsistensi & Status Integrasi Akhir (Diisi Minggu 3–4)
- **Tautan Dasbor Streamlit:** `[Isi setelah deploy ke Streamlit Cloud]`
- **Tautan Aplikasi Kasir Web (FS):** `[Isi setelah deploy tim FS]`
- **Tautan REST API Model (AE):** `[Isi setelah deploy tim AE]`
- **Status Rekonsiliasi Angka Kasir, Stok, Laporan Omzet, & Dasbor:** `[Lulus / Catatan uji Minggu 3–4]`
