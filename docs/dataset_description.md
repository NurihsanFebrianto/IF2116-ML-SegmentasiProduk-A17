# Dataset

Project ID: A17 · IF A pagi · Kelompok ASIK

Online Retail II (Chen, 2012), transaksi toko daring di Inggris Raya, 1 Desember 2009 – 9 Desember 2011. Lisensi CC BY 4.0. Cara mengunduh ada di [data/README.md](../data/README.md).

| Aspek | Nilai |
|---|---|
| Data mentah | 1.067.371 baris, 8 kolom |
| CustomerID kosong | 243.007 baris (22,77%) |
| Description kosong | 4.382 baris (0,41%) |
| Duplikat persis | 34.335 baris |
| Inggris Raya | 981.330 baris (91,94%) |
| Penjualan sah setelah pembersihan | 1.003.340 baris |
| Produk yang dianalisis | 4.724 |

## Fitur per produk

| Kode | Arti | Peran |
|---|---|---|
| R | Hari sejak produk terakhir terjual | Utama |
| F | Jumlah faktur yang memuat produk | Utama |
| M | Total nilai penjualan bruto (GBP) | Utama |
| U | Jumlah pembeli terdaftar yang berbeda | Tambahan (M3) |
| B | Rata-rata nilai per faktur | Tambahan (M3) |
| T | Hari sejak produk pertama terjual | Tambahan (M3) |
| V | Rasio nilai retur, 0–1 | Tambahan (M3) |
| Q | Porsi penjualan Oktober–Desember | Tambahan (M3) |
