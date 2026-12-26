# Data

## Sumber dan lisensi

- **Dataset:** Online Retail II (Chen, D., 2012), UCI Machine Learning Repository.
- **Tautan dataset:** https://www.kaggle.com/datasets/adilhabib/online-retail-data-clustering
- **Sumber asli (DOI):** https://doi.org/10.24432/C5CG6D
- **Lisensi:** Creative Commons Attribution 4.0 (CC BY 4.0).
- **Salinan yang dipakai:** `online_retail_II.xlsx` dari tautan Kaggle di atas.
- **SHA-256:** tercatat di `results/evaluation/manifest.json`.
- **Ukuran:** 1.067.371 baris, 8 kolom, periode 1 Desember 2009 sampai 9 Desember 2011.

## Mengunduh ulang

Berkas mentah tidak di-commit. Jalankan dari folder utama:

```bash
python src/data_preprocessing.py
```

Skrip mengunduh berkas ke `data/raw/` bila belum ada. Bila unduhan gagal, unduh manual dari UCI atau Kaggle, simpan sebagai `data/raw/online_retail_II.xlsx`, lalu jalankan lagi.

## Alur pemrosesan

1. Hapus duplikat persis: 1.033.036 baris.
2. Hapus baris tanpa kode, tanggal, kuantitas atau harga: 1.033.036 baris (tidak ada yang kosong).
3. Keluarkan kode nonproduk dan voucer: 1.027.216 baris.
4. Pisahkan pembatalan dan nilai tidak positif: 1.003.340 penjualan sah.
5. Agregasi per StockCode: 4.724 produk.

Baris tanpa CustomerID tetap dipakai (226.761 penjualan sah), karena penjualan produknya sah.

## Isi folder

- `raw/`: berkas Excel mentah.
- `processed/`: `products.csv`, `early.csv`, `late.csv` (panel produk), `product_names.csv` (nama produk), dan `members.csv` (label segmen).
- `external/`: tidak ada data eksternal.
