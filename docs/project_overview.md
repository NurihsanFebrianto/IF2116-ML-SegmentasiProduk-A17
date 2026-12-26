# Ringkasan proyek

Project ID: A17 · IF A pagi · Kelompok ASIK

Judul: Segmentasi Produk Berbasis Recency, Frequency, dan Monetary (RFM) pada Dataset Online Retail II.

Model akhir K-Means K=4 (n_init=10); Silhouette latih 0,4168 dan holdout 0,4228.

Semua laporan M1–M7, notebook, data, dan model di repositori ini memakai produk (`StockCode`) sebagai unit analisis. Laporan UTS yang dikumpulkan masih mengelompokkan pelanggan, sehingga Milestone 1 dijalankan ulang untuk produk dan hasilnya ada di [laporan M1](../reports/M1/A17_M1.pdf). Dataset, urutan metode, dan kriteria keberhasilan tetap sama. [Laporan UTS](../reports/M1/A17_M1_UTS.pdf) disimpan tanpa perubahan sebagai arsip.

Model pembanding non-klasterisasi: Isolation Forest (experiments/anomaly.py). Hasil: results/tables/anomaly_*.csv dan Lampiran C laporan akhir.
