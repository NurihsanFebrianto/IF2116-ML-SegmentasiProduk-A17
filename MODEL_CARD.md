# Kartu model A17 · ASIK · IF A pagi

## Tujuan dan populasi

Segmentasi deskriptif produk Online Retail II yang memiliki penjualan sah selama 1 Desember 2009 sampai 9 Desember 2011. Satu produk adalah satu `StockCode`. Ongkos kirim, biaya, penyesuaian, dan voucer dikeluarkan. Data didominasi Inggris Raya.

## Masukan dan keluaran

R adalah jumlah hari penuh sejak produk terakhir terjual sampai 10 Desember 2011 pukul 12.50. F menghitung faktur unik yang memuat produk, M adalah penjualan bruto GBP. Gunakan urutan R, F, M, rentang pengamatan sebanding dan nilai nonnegatif. Pipeline melakukan log1p dan StandardScaler lalu K-Means dengan K=4, k-means++, 10 inisialisasi dan seed 42. Terapkan remap dalam model.joblib untuk label 0 unggulan, 1 meredup, 2 reguler, 3 pasif. Nomor mentah dapat berbeda antarpercobaan.

## Kinerja dan batas

3.779 produk latih dan 945 holdout. Silhouette 0,4168 dan 0,4228. DB 0,806 dan 0,778. ARI subsampel 0,962 dan ARI lintas waktu 0,305. Label dapat berubah dan tidak meramalkan permintaan. M memakai penjualan bruto: produk 23843 tercatat £168.470 walau pesanannya dibatalkan. Data tidak memuat stok, harga pokok, atau status penghentian produk. Tinjau kasus batas dan ukur pergeseran profil sebelum keputusan berbiaya tinggi. Persetujuan pengguna bisnis masih terbuka.

## Uji tambahan

Taksonomi kategori produk tidak tersedia pada data mentah, sehingga kategori tidak dipakai sebagai fitur. T dan Q mengukur umur produk dan musim. Uji tambahan hanya pada data latih, tanpa pemilihan ulang berdasarkan holdout.

- GMM menguji empat tipe kovarians. Model tied memberi Silhouette tertinggi 0,409. Posterior maksimum di bawah 0,8 ditemukan pada 56,9% kasus Silhouette negatif K-Means dan 29,1% kasus lain. Ambang ini eksploratif.
- Hierarchical menguji Ward, average dan complete. Skor tertinggi 0,396 (ward). DBSCAN memakai min_samples 6 dan 10 dengan kuantil jarak tetangga 85%, 90% dan 95% termasuk titik sendiri. Skor tertinggi 0,277 mengecualikan noise dan mencakup 98,1% data. Dua metode ini tidak memiliki predict bawaan untuk produk baru.
- Pada 10 inisialisasi, kelompok dengan penjualan tertinggi pada K=3, 4 dan 5 berisi 1.702, 1.232 dan 716 produk latih dengan median 261, 359 dan 586 faktur. K=3 menyatukan produk reguler dan meredup, K=5 memecah produk unggulan lebih jauh. Lihat profil_k.csv.
- Bila M dihitung setelah retur, segmen hampir tidak berubah (ARI 0,984). Lihat sensitivitas_neto.csv.
