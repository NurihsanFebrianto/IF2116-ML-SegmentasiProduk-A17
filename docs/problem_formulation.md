# Rumusan masalah

Project ID: A17 · IF A pagi · Kelompok ASIK

## Masalah

Bagaimana membedakan pola penjualan produk tanpa label segmen, dan seberapa konsisten kelompoknya saat data berubah?

## Tujuan

Memberi satu label segmen kepada setiap produk, menjelaskan profilnya dalam satuan asli, dan menguji keandalannya. Unit analisis adalah produk (`StockCode`).

Semua laporan M1–M7, notebook, data, dan model di repositori ini memakai produk (`StockCode`) sebagai unit analisis. Laporan UTS yang dikumpulkan masih mengelompokkan pelanggan, sehingga Milestone 1 dijalankan ulang untuk produk dan hasilnya ada di [laporan M1](../reports/M1/A17_M1.pdf). Dataset, urutan metode, dan kriteria keberhasilan tetap sama. [Laporan UTS](../reports/M1/A17_M1_UTS.pdf) disimpan tanpa perubahan sebagai arsip.

## Pertanyaan penelitian

1. Kelompok produk apa yang terbentuk dari Recency, Frequency, dan Monetary, dan apa cirinya?
2. Kombinasi fitur, algoritma, dan konfigurasi mana yang menghasilkan segmen paling terpisah dan stabil?
3. Seberapa konsisten segmen tersebut pada sampel, produk, dan periode yang berbeda?

## Jenis masalah dan metrik

Unsupervised learning (klasterisasi). Tidak ada target, sehingga akurasi, F1, dan RMSE tidak dipakai. Metrik: Silhouette, Davies-Bouldin, Calinski-Harabasz, dan Adjusted Rand Index (ARI).

## Kriteria keberhasilan

| Aspek | Ambang | Status |
|---|---|---|
| Kestabilan | ARI ≥ 0,80 | Terpenuhi (0,962 subsampel; 0,975 antar-fold) |
| Pemisahan | Silhouette latih dan holdout ≥ 0,26 | Terpenuhi (0,417 dan 0,423) |
| Ukuran | Segmen terkecil ≥ 1% atau beralasan bisnis | Terpenuhi (17,6%) |
| Kegunaan | Nama dan tindakan disetujui pengguna bisnis | Belum terpenuhi |
