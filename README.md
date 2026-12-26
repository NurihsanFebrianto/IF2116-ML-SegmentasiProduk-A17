# UAS A17 • Segmentasi produk Online Retail II

**Segmentasi Produk Berbasis Recency, Frequency, dan Monetary (RFM) pada Dataset Online Retail II**

- **Project ID:** `A17`
- **Mata kuliah:** IF2116 Pembelajaran Mesin, kelas IF A pagi, Universitas Mikroskil
- **Kelompok:** ASIK
- **Kategori topik:** Klasterisasi (*unsupervised learning*)
- **Repository:** https://github.com/NurihsanFebrianto/IF2116-ML-SegmentasiProduk-A17.git

| Nama | NIM |
|---|---|
| Nurihsan Febrianto | 231111759 |
| Ryan Rafly Tanjung | 231111350 |
| Muhammad Alfisyahrin | 231112853 |

## Tujuan dan hasil

Mengelompokkan produk menurut waktu sejak terakhir terjual, jumlah faktur yang memuatnya, dan nilai penjualannya untuk membantu keputusan stok dan promosi. Model K-Means dengan empat segmen dan 10 inisialisasi mencapai Silhouette holdout 0,4228 dalam pengujian lokal. Isolation Forest dipakai sebagai pembanding non-klasterisasi. Sebanyak 1.538 dari 4.724 produk menyumbang 83,82% nilai penjualan.

![Kontribusi segmen](results/figures/shares.png)

[Laporan akhir](reports/final_report/A17_Laporan_Akhir_UAS_Segmentasi_Produk.pdf) · [Slide presentasi](reports/final_report/Presentasi_A17.pdf) ([PPT](reports/final_report/Presentasi_A17.pptx)) · [Laporan M1–M7](reports/) · [Notebook 01–09](notebooks/) ([versi gabungan](notebooks/archive/A17_Segmentasi_Produk_01-09.ipynb)) · [Hasil eksperimen](results/)

**Catatan unit analisis.** Semua laporan M1–M7, notebook, data, dan model di repositori ini memakai produk (`StockCode`) sebagai unit analisis. Laporan UTS yang dikumpulkan masih mengelompokkan pelanggan, sehingga Milestone 1 dijalankan ulang untuk produk dan hasilnya ada di [laporan M1](reports/M1/A17_M1.pdf). Dataset, urutan metode, dan kriteria keberhasilan tetap sama. [Laporan UTS](reports/M1/A17_M1_UTS.pdf) disimpan tanpa perubahan sebagai arsip.

## Panduan penilaian

[Laporan UTS, arsip versi pelanggan](reports/M1/A17_M1_UTS.pdf) · [Repository proyek](https://github.com/NurihsanFebrianto/IF2116-ML-SegmentasiProduk-A17.git)

| Tahap | Pertanyaan | Bukti |
|---|---|---|
| [M1](reports/M1/A17_M1.pdf) ([Word](reports/M1/A17_M1.docx)) | Bagaimana kondisi datanya, dan berapa jumlah segmen awal yang tepat? | [Audit data](results/tables/audit.csv) · [Pemilihan K](experiments/hyperparameter_tuning/sweep.csv) · [Kandidat awal](experiments/candidate_models/alternatif.csv) |
| [M2](reports/M2/A17_M2.pdf) ([Word](reports/M2/A17_M2.docx)) | Apakah pembelahan biner memperbaiki pemisahan segmen? | [Perbandingan model](experiments/model_comparison/M2.csv) |
| [M3](reports/M3/A17_M3.pdf) ([Word](reports/M3/A17_M3.docx)) | Apakah fitur tambahan atau pengurangan fitur membantu? | [Lima skenario](experiments/feature_experiments/M3.csv) |
| [M4](reports/M4/A17_M4.pdf) ([Word](reports/M4/A17_M4.docx)) | Apa pengaruh keanggotaan lunak Fuzzy C-Means? | [Hasil FCM](experiments/candidate_models/M4.csv) |
| [M5](reports/M5/A17_M5.pdf) ([Word](reports/M5/A17_M5.docx)) | Produk mana yang berada di batas segmen? | [Diagnosis](results/error_analysis/diagnosis.csv) · [Per segmen](results/error_analysis/segment_performance.csv) · [Learning curve](results/evaluation/learning_curve.csv) · [Uji sensitivitas](results/evaluation/stress.csv) |
| [M6](reports/M6/A17_M6.pdf) ([Word](reports/M6/A17_M6.docx)) | Konfigurasi mana yang stabil pada lima fold? | [36 kombinasi](experiments/hyperparameter_tuning/grid.csv) · [Pemilihan akhir](experiments/hyperparameter_tuning/choice.csv) |
| [M7](reports/M7/A17_M7.pdf) ([Word](reports/M7/A17_M7.docx)) | Apakah hasil bertahan pada produk dan periode lain? | [Holdout](results/evaluation/final.csv) · [Transisi](results/tables/transition.csv) |

### Membaca hasil

| Segmen | Produk | Median hari sejak terjual | Median faktur | Porsi nilai penjualan |
|---|---:|---:|---:|---:|
| Unggulan | 1.538 | 1 | 356 | 83,82% |
| Meredup | 1.067 | 313 | 64 | 9,31% |
| Reguler | 1.287 | 3 | 65 | 6,51% |
| Pasif | 832 | 429 | 6 | 0,36% |

Pada M3, fitur R dan M menghasilkan Silhouette 0,446 dalam dua dimensi. Ketika kedua pembagian dinilai di ruang RFM yang sama, skor RM turun menjadi 0,393 dan RFM mencapai 0,417. Frekuensi dipertahankan agar terlihat seberapa sering produk terjual.

Dari 3.146 produk yang terjual di kedua periode, 38,0% berpindah segmen. Hitung ulang segmen sebelum mengambil keputusan stok. Dampak terhadap laba belum diuji.

## Menjalankan

Python 3.12.

```bash
python -m pip install -r requirements.txt
python src/data_preprocessing.py       # Excel di data/raw, atau diunduh otomatis
python experiments/experiment.py       # M1 (pemilihan K) sampai M6
python experiments/stability.py        # memuat final.py: model akhir M7, profil, dan transisi
python experiments/tambahan.py
python experiments/anomaly.py          # Isolation Forest (pembanding)
python experiments/tuning_xai.py       # random search, Optuna, surrogate tree (lebih dari 5 menit)
python experiments/error_analysis.py   # kesalahan per segmen dan learning curve
python src/visualization.py
python experiments/verify.py
```

## Struktur repositori

- `docs/`: ringkasan, rumusan masalah, dataset, referensi.
- `data/`: data mentah, hasil agregasi, dan [dokumentasi data](data/README.md).
- `notebooks/`: 01–09 berurutan, dan `archive/` berisi satu notebook gabungan 01–09.
- `src/`: modul preprocessing, fitur, model, evaluasi, visualisasi.
- `experiments/`: skrip dan tabel hasil per tahap.
- `results/`: grafik, tabel, evaluasi, analisis kesalahan.
- `models/`: model akhir dan konfigurasinya.
- `reports/`: laporan M1–M7 versi produk (PDF dan Word), laporan akhir, slide, dan arsip laporan UTS.
- `reproducibility/`: lingkungan, seed, konfigurasi, petunjuk.
