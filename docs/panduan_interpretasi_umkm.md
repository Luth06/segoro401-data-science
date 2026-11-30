# Panduan Membaca Laporan & Saran Stok Pintar (Smart Stock Advisor)
**Untuk Pemilik & Kasir Warung Kopi Segoro 401**

## 1. Memahami Tanda "Mode Data Simulasi"
- Selama masa demonstrasi awal, aplikasi menampilkan label **"Data Simulasi"** di bagian atas dasbor.
- Angka penjualan dan grafik yang tampil saat ini menggunakan data adaptasi 30 menu Warkop Segoro 401 dengan pola jam dataset publik **06.00–20.59** (bukan catatan transaksi asli warung).
- Begitu aplikasi kasir mulai dipakai mencatat pesanan pelanggan setiap hari selama 2–4 minggu, grafik dan saran stok akan diperbarui mengikuti penjualan nyata warung Anda.

## 2. Cara Membaca Grafik Dasbor Pemilik
1. **Kartu Ringkasan Omzet & Porsi:** Total omzet kotor dan jumlah gelas/porsi terjual pada rentang tanggal terpilih.
2. **Grafik Menu Terlaris:** Menunjukkan menu penyumbang omzet terbesar dan menu yang paling cepat habis porsinya.
3. **Grafik Data Historis vs Prediksi 3 Hari:** Garis **biru solid** adalah catatan penjualan yang sudah terjadi; garis **jingga putus-putus** adalah perkiraan kebutuhan 3 hari ke depan (H+1 s.d. H+3).

## 3. Cara Membaca Tabel *Smart Stock Advisor* (Saran Restok)
> **Saran Belanja (Restok) = max(0, Pembulatan Ke Atas(Perkiraan 3 Hari) + Stok Cadangan Aman − Sisa Stok Sekarang)**

- **MERAH (`KRITIS`):** Sisa stok sudah menyentuh batas cadangan aman atau lebih sedikit dari perkiraan 3 hari. **Segera belanja ulang.**
- **KUNING (`WASPADA`):** Stok cukup untuk 3 hari, namun mulai mendekati batas cadangan aman. **Siapkan rencana belanja.**
- **HIJAU (`AMAN`):** Stok mencukupi kebutuhan 3 hari beserta cadangan amannya (`Saran Restok = 0`).

## 4. Hal Penting Sebelum Belanja Bahan Baku
- Gunakan saran restok sebagai patokan bantu dan tetap sesuaikan dengan kondisi lapangan (cuaca, acara sekitar, hari libur).
- Selama label **"Data Simulasi"** masih aktif, jangan gunakan angka saran restok untuk pembelian bahan baku sungguhan.