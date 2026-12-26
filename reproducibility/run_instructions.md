# Menjalankan eksperimen

Python 3.12, dari folder utama repositori.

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

Urutan ini penting: `stability.py` membaca `grid.csv` dari `experiment.py`, dan `error_analysis.py` membaca `model.joblib` dari `final.py`.

Data hasil agregasi sudah tersedia di `data/processed/`, sehingga langkah `data_preprocessing.py` boleh dilewati.
