# Laporan Pengujian Konsistensi Data & Integrasi MVP (Minggu 3–4)
**Tim A26-CS253 (SBY ON TOP) — Modul Data Science**

## 1. Pengujian Pra-Integrasi Lokal (Selesai)
Divalidasi menggunakan skrip otomatis `python scripts/validate_mvp.py`:
- [x] **CHK-01 Kelengkapan Artefak:** 3 CSV bersih, 4 JSON kontrak/uji, dan database SQLite tersedia.
- [x] **CHK-02 Rekonsiliasi Database:** 30 menu, 43.411 baris transaksi, 65.558 porsi, total omzet `Rp427.799.000` (0 selisih).
- [x] **CHK-03 Rumus *Smart Stock Advisor*:** Seluruh 30 menu menghasilkan saran restok $\ge 0$ unit dengan dasar hitung eksplisit.
- [x] **CHK-04 Skenario *Edge-Case* Stok:** Stok 0 dan stok melebihi kebutuhan tertangani tanpa angka negatif.
- [x] **CHK-05 Narasi *Fallback* Deterministik:** Angka KPI cocok 100% dengan data sumber dan mencantumkan penanda `simulasi`.

## 2. Pengujian Integrasi *End-to-End* Browser (Diisi Saat FS & AE Deploy)
- **URL Aplikasi Web (FS):** `[Isi URL deploy FS]`
- **URL REST API Model (AE):** `[Isi URL deploy FastAPI AE]`
- **URL Dasbor Streamlit (DS):** `[Isi URL Streamlit Cloud DS]`

| ID Uji | Skenario Pengujian | Hasil yang Diharapkan | Status | Catatan / Tangkapan Layar |
| :--- | :--- | :--- | :--- | :--- |
| **INT-01** | Impor data awal & tampilan KPI default | Total 30 menu; omzet awal sama dengan acuan DS (`Rp427.799.000`) & berlabel `simulasi`. | [ ] Lulus | |
| **INT-02** | Filter periode tanggal & filter per menu | Grafik tren dan kartu KPI berubah sesuai filter; rentang tanpa transaksi menampilkan pesan kosong rapi. | [ ] Lulus | |
| **INT-03** | Transaksi baru di Kasir & pemotongan stok | Total/kembalian benar; stok berkurang tepat sejumlah `quantity` saat transaksi tersimpan. | [ ] Lulus | |
| **INT-04** | Rekap laporan omzet pasca transaksi baru | Omzet harian dan riwayat struk langsung bertambah sesuai transaksi baru. | [ ] Lulus | |
| **INT-05** | Prediksi 3 hari & *Smart Stock Advisor* | Grafik memisahkan data historis vs prediksi AI; saran restok $\ge 0$ dan tampil *fallback* bila API AE mati. | [ ] Lulus | |