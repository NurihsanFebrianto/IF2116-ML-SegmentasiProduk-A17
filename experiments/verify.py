"""Periksa angka utama dan konsistensi antarberkas. Jalankan setelah semua skrip lain."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import fp, panel
import pandas as pd, numpy as np, joblib


def read(n):
    return pd.read_csv(fp(n + ".csv"))


# Data dan pembagian
d = panel("members")
assert len(d) == d.index.nunique() == 4724
assert d.split.value_counts().to_dict() == {"train": 3779, "holdout": 945}
assert read("audit").baris.tolist() == [1067371, 1033036, 1033036, 1027216, 1003340]
assert panel("products").index.equals(d.index)
assert len(read("product_names")) == 4724

# Kandidat, tuning, dan aturan pemilihan
g, f = read("grid"), read("folds")
keys = ["model", "k", "n_init"]
assert len(f) == 180 and len(g) == 36 and g.eligible.sum() == 32
assert f.groupby(keys).fold.nunique().eq(5).all()
assert np.allclose(f.groupby(keys).sil.mean(), g.set_index(keys).sort_index().sil)
valid = g[g.eligible]
top = valid[valid.sil >= valid.sil.max() - 0.001].sort_values("ari").iloc[-1]
assert (top.model, top.k, top.n_init) == ("KM", 4, 10)
assert len(read("alternatif")) == 13 and read("posterior").n.sum() == 3779
assert read("profil_k").groupby("k").n.sum().to_dict() == {3: 3779, 4: 3779, 5: 3779}

# Model final
b = joblib.load(fp("model.joblib"))
km = b["pipeline"].steps[-1][1]
assert (km.n_clusters, km.n_init, km.random_state) == (4, 10, 42)
assert (pd.Series(b["pipeline"].predict(d[b["features"]]), index=d.index).map(b["remap"]) == d.segment).all()
p, t = read("profile"), read("final")
assert p.n.tolist() == [1538, 1067, 1287, 832] and np.isclose(p["share"].sum(), 1)
assert np.allclose(t.sil, [0.41679, 0.42280], atol=5e-5)
assert np.allclose(t.db, [0.80592, 0.77843], atol=5e-5)
assert t.negative.tolist() == [51, 14]
a = read("stability_final").groupby("test").ari.mean()
assert np.allclose(a.loc[["sample", "fold"]], [0.96219, 0.97500], atol=5e-5)

# Ketahanan, periode, dan analisis kesalahan
assert len(read("stress")) == 120 and len(read("learning_curve")) == 50
assert read("transition").iloc[:, 1:].values.sum() == read("temporal").shared.iloc[0] == 3146
assert np.isclose(read("temporal").ari.iloc[0], 0.3045, atol=5e-5)
sp = read("segment_performance")
assert sp.n.sum() == 4724 and sp.negatif_latih.sum() == 51 and sp.negatif_holdout.sum() == 14
print("A17 lulus. Data, konfigurasi, stabilitas, dan analisis tambahan versi produk konsisten.")
