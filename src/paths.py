from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WHERE = {'segment_performance.csv': 'results/error_analysis', 'misassignment_pairs.csv': 'results/error_analysis', 'learning_curve.csv': 'results/evaluation', 'products.csv': 'data/processed', 'product_names.csv': 'data/processed', 'early.csv': 'data/processed', 'late.csv': 'data/processed', 'members.csv': 'data/processed', 'M2_baseline.csv': 'experiments/baseline', 'M2_acuan.csv': 'experiments/candidate_models', 'M2_bisect.csv': 'experiments/candidate_models', 'M2_pairs.csv': 'experiments/candidate_models', 'M4.csv': 'experiments/candidate_models', 'M4_hard.csv': 'experiments/candidate_models', 'M4_soft16.csv': 'experiments/candidate_models', 'M4_soft20.csv': 'experiments/candidate_models', 'M4_pairs.csv': 'experiments/candidate_models', 'alternatif.csv': 'experiments/candidate_models', 'posterior.csv': 'experiments/candidate_models', 'M3.csv': 'experiments/feature_experiments', 'M3_A.csv': 'experiments/feature_experiments', 'M3_B.csv': 'experiments/feature_experiments', 'M3_C.csv': 'experiments/feature_experiments', 'M3_D.csv': 'experiments/feature_experiments', 'M3_E.csv': 'experiments/feature_experiments', 'M3_pairs.csv': 'experiments/feature_experiments', 'stats.csv': 'experiments/feature_experiments', 'spearman.csv': 'experiments/feature_experiments', 'folds.csv': 'experiments/hyperparameter_tuning', 'grid.csv': 'experiments/hyperparameter_tuning', 'choice.csv': 'experiments/hyperparameter_tuning', 'sweep.csv': 'experiments/hyperparameter_tuning', 'profil_k.csv': 'experiments/hyperparameter_tuning', 'M2.csv': 'experiments/model_comparison', 'profile.csv': 'results/tables', 'segments5.csv': 'results/tables', 'eta.csv': 'results/tables', 'contoh_produk.csv': 'results/tables', 'sensitivitas_neto.csv': 'results/tables', 'transition.csv': 'results/tables', 'period.csv': 'results/tables', 'audit.csv': 'results/tables', 'final.csv': 'results/evaluation', 'temporal.csv': 'results/evaluation', 'stability_final.csv': 'results/evaluation', 'stress.csv': 'results/evaluation', 'diagnosis.csv': 'results/error_analysis', 'manifest.json': 'results/evaluation', 'model.joblib': 'models/final_model'}
NAMES = ["Unggulan", "Meredup", "Reguler", "Pasif"]  # urut median M tertinggi ke terendah


def panel(name):
    """Baca panel produk. StockCode dibaca sebagai teks karena sebagian memuat huruf."""
    import pandas as pd

    return pd.read_csv(fp(name + ".csv"), dtype={"StockCode": str}, index_col="StockCode")


def fp(name):
    path = ROOT / WHERE.get(name, "results/figures") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
