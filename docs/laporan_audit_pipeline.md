LAPORAN AUDIT PIPELINE DATA SCIENCE — VERSI 2 (SETELAH PULL TERBARU)
Warung Kopi Segoro 401 — Tim A26-CS253 (SBY ON TOP)
Tanggal audit: 2026-11-30
Commit aktif: ede65c3 ("plsss fixxx"), sebelumnya f19847d ("fix mock distribusi dan readme")
Scope: folder segoro401-data-science, dari notebook awal sampai pipeline integrasi
Catatan metode: audit statis. Validator tidak bisa dijalankan di mesin ini karena modul requests tidak tersedia dan pandas sebelumnya diblokir kebijakan aplikasi. Verifikasi angka dilakukan dengan csv, json, hashlib, dan numpy.

KESIMPULAN SINGKAT

Lokal makin sesuai. Integrasi masih belum final.

Dari 11 temuan audit sebelumnya, 8 sudah diperbaiki di versi baru ini. Tiga hal masih perlu ditangani: dokumentasi pengujian integrasi masih placeholder, checksum tidak cocok di checkout Windows karena perbedaan line ending, dan notebook masih tanpa output terekam.

Status ringkas:
1. Pipeline lokal: LULAS secara statis dan sesuai kontrak.
2. Pipeline end-to-end: ALAT sudah siap, tapi BELUM dijalankan/didokumentasikan.
3. Reproducibility checksum: BELUM sesuai di mesin ini.

YANG SUDAH DIPERBAIKI DARI AUDIT SEBELUMNYA

1. Database otomatis dibuat
   Dulu: validate_mvp.py mensyaratkan file .db yang tidak ada dan di-ignore.
   Sekarang: validate_mvp.py baris 38-42 memanggil seed_database() bila DB belum ada. seed_db.py juga diekspor sebagai fungsi dan memakai path absolut berdasarkan ROOT.
   Status: SELESAI.

2. README dan orkestrasi pipeline
   Dulu: tidak ada README dan tidak ada entrypoint.
   Sekarang: ada README.MD dan scripts/run_pipeline.py. Semua script memakai ROOT = Path(__file__).resolve().parent.parent sehingga independen terhadap current working directory.
   Status: SELESAI, dengan catatan kecil pada bagian temuan baru.

3. Duplikat kode generate_mock_ae.py
   Dulu: script berisi salinan penuh dua kali, 9.922 byte.
   Sekarang: 126 baris, satu definisi saja.
   Status: SELESAI.

4. Validasi schema payload AE dan label data
   Dulu: hanya mengecek keberadaan field recommendations dan data_label default-nya simulasi.
   Sekarang: app.py punya validasi_schema_ae(), REQUIRED_REC_FIELDS, pengecekan numerik negatif, dan api_label diambil dari payload asli, bukan default simulasi. Validator punya REQUIRED_AE_ITEM_FIELDS yang setara.
   Status: SELESAI.

5. Uji payload error ERR-01..04
   Dulu: spesifikasi ada tapi tidak pernah dijalankan.
   Sekarang: validate_mvp.py punya argumen --ae-method GET/POST dan --test-ae-errors yang menembakkan keempat payload invalid ke endpoint AE.
   Status: ALAT SELESAI, EKSEKUSI BELUM.

6. Stok live FS sudah masuk dasbor
   Dulu: current_stock statis dari mock.
   Sekarang: app.py punya ambil_stok_live_fs() dan terapkan_stok_live_ke_payload() yang menghitung ulang restok dan status risiko memakai stok terbaru dari FS lewat GET JSON.
   Status: ALAT SELESAI, ENDPOINT BELUM DIISI.

7. Guard CV dan hardcoding grafik
   Dulu: CV bisa NaN/infinity, judul grafik mengunci 181 hari dan Jan-Jun.
   Sekarang: app.py baris 518-530 mengisi std NaN dengan 0 dan CV 0 bila hari aktif kurang dari 2. export_charts.py memakai BULAN_MAP 12 bulan dan n_hari dinamis, serta rasio weekend/weekday yang dijaga agar tidak dibagi nol.
   Status: SELESAI.

8. Lisensi, pin dependensi, distribusi status stok
   Dulu: lisensi masih "konfirmasi ulang", requirements memakai >=, mock hanya KRITIS/WASPADA.
   Sekarang: lisensi menjadi CC0: Public Domain, requirements menggunakan versi tetap, dan mock menghasilkan 10 KRITIS, 10 WASPADA, 10 AMAN dengan total restok 846 unit.
   Status: SELESAI.

TEMUAN BARU / YANG MASIH TERASA

1. Checksum tidak cocok di checkout ini
   contracts/data_checksums.sha256.json dibuat 2026-11-30T21:47:03 di mesin lain, D:\Engki\Kuliah\STUPEN\REPO.
   Hasil verifikasi lokal:
   - simulasi_transaksi: local 4.714.879 byte, expected 4.671.467 byte, hash beda.
   - simulasi_master_menu: local 2.738, expected 2.707, hash beda.
   - simulasi_agregasi_harian: local 720.782, expected 715.351, hash beda.
   - ringkasan_insight: local 2.503, expected 2.404, hash beda.
   - data_contract_summary, mock_ae_response, ae_edge_cases: cocok.
   Penyebabnya bukan perubahan isi, melainkan line ending. Git di mesin ini memakai core.autocrlf=true sehingga file checkout memakai CRLF. Selisih ukuran persis sama dengan jumlah baris: 43.412, 31, 5.431, dan 99. Checksum dibuat di sistem LF.
   Dampak: checksum saat ini tidak bisa dipakai sebagai bukti immutability lintas mesin.
   Saran: tambahkan .gitattributes dengan aturan eol=lf untuk csv/json, atau normalisasi isi sebelum hash, atau regenerasi checksum setelah checkout.

2. Checksum dibuat ulang, bukan diverifikasi
   scripts/run_pipeline.py baris 69-91 dan 128 hanya menulis checksum baru setiap kali pipeline dijalankan. Tidak ada langkah yang membandingkan checksum terhadap baseline yang tersimpan di Git.
   Dampak: checksum tidak pernah bisa gagal, sehingga kurang berguna sebagai kontrol perubahan.
   Saran: tambahkan mode verify yang menggagalkan pipeline bila hash berubah tanpa persetujuan.

3. Dokumentasi pengujian integrasi masih placeholder
   docs/laporan_pengujian_minggu3_4.md tidak berubah dari versi lama. URL FS, AE, dan Streamlit masih [Isi URL ...] dan INT-01 sampai INT-05 masih belum dicentang. README.MD baris 164-168 juga masih placeholder.
   Padahal alatnya sudah siap: --ae-url, --ae-method, --fs-url, --test-ae-errors, dan endpoint stok FS di sidebar.
   Saran: isi URL deploy, jalankan pengujian, dan tulis hasilnya.

4. Beberapa inkonsistensi dokumentasi
   - README.MD baris 76-77 menyebut docs/panduan_interpretasi_umkm.md dan docs/form_feedback_demo_umkm.md, tetapi kedua file itu tidak ada di folder docs saat ini.
   - Pohon struktur di README.MD baris 81 menulis README.md, sedangkan file aktual bernama README.MD. Di Windows tidak masalah, di sistem case-sensitive bisa membingungkan.
   - README.MD bagian 8 masih mencantumkan urutan manual dan belum menyebut scripts/run_pipeline.py yang sekarang sudah ada.
   - docs/validation_log.txt berisi path absolut mesin penulis, D:\Engki\Kuliah\STUPEN\REPO, sehingga bukan bukti yang bisa dijalankan ulang di checkout ini.

5. Notebook masih tanpa bukti eksekusi
   21 cell code masih execution_count null dan tidak ada output tersimpan, sama seperti audit sebelumnya.
   Saran: simpan output notebook atau ekspor log validasi ke docs.

6. Kontrak endpoint stok FS belum tertulis
   app.py mengharapkan JSON list atau objek dengan field menu_id dan current_stock atau stock, tetapi format ini belum ada di data_contract_summary.json maupun README.
   Saran: tambahkan spesifikasi endpoint stok FS ke kontrak agar tim FS bisa langsung mengikuti.

7. Validator belum bisa dijalankan di environment ini
   Percobaan menjalankan python scripts/validate_mvp.py menghasilkan ModuleNotFoundError: requests. Percobaan sebelumnya juga mengalami kegagalan impor pandas akibat kebijakan aplikasi.
   Ini bukan cacat kode, melainkan keterbatasan mesin audit. Hasil audit lokal tetap diverifikasi lewat csv/json/hashlib/numpy dan log yang tersimpan.

HAL YANG TETAP SESUAI (DIUJI ULANG)

1. Rekonsiliasi angka: 43.411 baris, 65.558 porsi, Rp427.799.000. Agregasi harian 5.430 baris. Semua cocok.
2. Benchmark AE: 1.020 sampel uji, Ridge MAE 9,53 / RMSE 12,45, baseline 10,91 / 14,25. Masih cocok dengan kontrak.
3. Rumus restok: 30 dari 30 rekomendasi di mock lolos rumus max(0, ceil(pred) + safety - current). Status 10/10/10.
4. Flag anti-leakage dan split kronologis masih benar.
5. Label simulasi pada UI, CSV, dan JSON masih konsisten.
6. Git check-ignore tetap menunjukkan *.db diabaikan, tetapi kini validator membangun DB otomatis sehingga tidak lagi menjadi blocker.

URUTAN PIPELINE TERBARU

1. python scripts/run_pipeline.py
   Otomatis: rapikan output notebook, perbarui lisensi, seed DB, generate mock, uji fallback, ekspor 6 grafik, tulis checksum, jalankan validator, dan tulis docs/validation_log.txt.

2. streamlit run app.py

3. Setelah FS dan AE deploy:
   python scripts/validate_mvp.py --ae-url <URL_AE> --ae-method POST --fs-url <URL_FS> --test-ae-errors
   Isi endpoint stok FS di sidebar dasbor.
   Lengkapi URL dan checklist INT-01 sampai INT-05 di docs/laporan_pengujian_minggu3_4.md dan README.MD.

REKOMENDASI PRIORITAS BERIKUTNYA

1. Perbaiki checksum lintas line ending dan tambahkan mode verify.
2. Isi dokumentasi serta jalankan uji integrasi end-to-end yang sekarang sudah didukung alatnya.
3. Tambahkan dokumen yang hilang atau hapus referensinya dari README.
4. Simpan output notebook atau log validasi terekam.
5. Tambahkan kontrak endpoint stok FS.
