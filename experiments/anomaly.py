"""M7 tambahan. Isolation Forest sebagai model non-klasterisasi pembanding K-Means K=4."""
import sys
from itertools import combinations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_samples
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from paths import ROOT, NAMES, panel

T = ROOT / "results/tables"
d = panel("products")
tr, ho = train_test_split(d, test_size=0.2, random_state=42)
assert len(tr) == 3779
cols = list("RFM")
sc = StandardScaler().fit(np.log1p(tr[cols]))
f = lambda t: sc.transform(np.log1p(t[cols]))
Xtr, Xho = f(tr), f(ho)
jac = lambda a, b: (a & b).sum() / (a | b).sum()
mk = lambda n, ms, s, c=0.05: IsolationForest(n_estimators=n, max_samples=ms, contamination=c, random_state=s).fit(Xtr)

# 1. Tuning pada data latih: kriteria kestabilan daftar anomali antar 10 seed
rows = []
for n in (100, 200, 300):
    for ms in ("auto", 512, 1024):
        F = [mk(n, ms, s).predict(Xtr) == -1 for s in range(10)]
        rows.append(dict(n_estimators=n, max_samples=ms, jaccard=np.mean([jac(a, b) for a, b in combinations(F, 2)])))
g = pd.DataFrame(rows).sort_values(["jaccard", "n_estimators"], ascending=[False, True])
g.to_csv(T / "anomaly_grid.csv", index=False)
best = g.iloc[0]
ms = best.max_samples if best.max_samples == "auto" else int(best.max_samples)
m = mk(int(best.n_estimators), ms, 42)
a = m.predict(Xtr) == -1
score = -m.score_samples(Xtr)  # makin besar, makin anomali

# 2. Perbandingan dengan K-Means K=4 (n_init=10, seed 42)
km = KMeans(4, n_init=10, random_state=42).fit(Xtr)
lab, sil = km.labels_, silhouette_samples(Xtr, km.labels_)
neg = sil < 0
seg = pd.DataFrame(dict(lab=lab, a=a, M=tr.M.values, R=tr.R.values)).groupby("lab").agg(
    n=("a", "size"), anomali=("a", "sum"), medianM=("M", "median"), medianR=("R", "median"))
seg["persen_anomali"] = 100 * seg.anomali / seg.n
seg = seg.sort_values("medianM", ascending=False)
seg.to_csv(T / "anomaly_segments.csv")
cmp = dict(anomali=int(a.sum()), silhouette_negatif=int(neg.sum()), irisan=int((a & neg).sum()),
           jaccard=jac(a, neg), persen_negatif_ditandai=100 * (a & neg).sum() / neg.sum(),
           spearman_skor_vs_silhouette=spearmanr(score, sil)[0],
           top_nilai_20persen_ditandai=100 * a[tr.M.values >= np.quantile(tr.M, .8)].mean())
# sensitivitas contamination
for c in (0.01, 0.02, 0.05, 0.10):
    ac = mk(int(best.n_estimators), ms, 42, c).predict(Xtr) == -1
    cmp[f"jaccard_negatif_c{c}"] = jac(ac, neg)
pd.Series(cmp).to_csv(T / "anomaly_vs_kmeans.csv", header=["nilai"])

# 3. Penjelasan: permutation (perubahan rata-rata skor) dan TreeSHAP
rng = np.random.default_rng(42)
perm = {}
for j, c in enumerate(cols):
    ch = []
    for _ in range(10):
        Xp = Xtr.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        ch.append(np.abs(m.score_samples(Xp) - m.score_samples(Xtr)).mean())
    perm[c] = np.mean(ch)
sv = np.abs(shap.TreeExplainer(m).shap_values(Xtr)).mean(0)
ex = pd.DataFrame(dict(permutation=perm, mean_abs_shap=dict(zip(cols, sv))))
ex.to_csv(T / "anomaly_explain.csv")
prof = pd.DataFrame({"anomali": tr[a][cols].median(), "bukan_anomali": tr[~a][cols].median()})
prof.to_csv(T / "anomaly_profile.csv")

# 4. Holdout, dipakai sekali setelah semua keputusan tetap
ah = m.predict(Xho) == -1
kh = silhouette_samples(Xho, km.predict(Xho)) < 0
pd.Series(dict(n=len(ho), anomali=int(ah.sum()), persen=100 * ah.mean(), negatif=int(kh.sum()),
               irisan=int((ah & kh).sum()), jaccard=jac(ah, kh))).to_csv(T / "anomaly_holdout.csv", header=["nilai"])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].tick_params(axis="x", labelsize=7)
ax[0].bar(NAMES, seg.persen_anomali, color="#006E66")
ax[0].set(title="Anomali per segmen K-Means (%)", ylabel="persen produk")
ex.mean_abs_shap.plot.barh(ax=ax[1], color="#183555", title="Rata-rata |SHAP| skor anomali")
for q in ax:
    q.spines[["top", "right"]].set_visible(False)
ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
plt.tight_layout(); plt.savefig(ROOT / "results/figures/anomaly.png", dpi=160)
print(best.to_dict()); print(seg.round(2).to_string()); print(pd.Series(cmp).round(3).to_string())
print(ex.round(3).to_string()); print(prof.round(1).to_string()); print(pd.read_csv(T/"anomaly_holdout.csv").round(3).to_string())
