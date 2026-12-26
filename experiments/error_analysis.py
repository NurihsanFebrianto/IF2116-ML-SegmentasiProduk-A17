"""M5: distribusi kesalahan, kinerja per segmen, dan learning curve model final."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.model_selection import train_test_split
from paths import ROOT, NAMES, panel
from models import final_pipeline

COLS = list("RFM")
d = panel("products")
tr, ho = train_test_split(d, test_size=0.2, random_state=42)
bundle = joblib.load(ROOT / "models/final_model/model.joblib")
model, remap = bundle["pipeline"], bundle["remap"]

# 1. Kesalahan per segmen. Silhouette dihitung terpisah pada latih dan holdout,
#    sehingga jumlahnya sama dengan results/evaluation/final.csv.
rows = []
for split, t in [("latih", tr), ("holdout", ho)]:
    X = model[:-1].transform(t[COLS])
    raw = model[-1].predict(X)
    sil = silhouette_samples(X, raw)
    dist = model[-1].transform(X)
    dist[np.arange(len(t)), raw] = np.inf
    rows.append(pd.DataFrame(dict(
        split=split, segmen=pd.Series(raw).map(remap).values,
        tetangga=pd.Series(dist.argmin(1)).map(remap).values, sil=sil)))
z = pd.concat(rows, ignore_index=True)
g = z.groupby("segmen")
perf = pd.DataFrame(dict(
    nama=NAMES, n=g.size(), sil_rata=g.sil.mean(), sil_median=g.sil.median(),
    sil_min=g.sil.min(), negatif=g.sil.apply(lambda s: int((s < 0).sum())),
    persen_negatif=g.sil.apply(lambda s: 100 * (s < 0).mean())))
for split in ["latih", "holdout"]:
    s = z[z.split == split].groupby("segmen").sil
    perf[f"sil_{split}"] = s.mean()
    perf[f"negatif_{split}"] = s.apply(lambda x: int((x < 0).sum()))
perf.to_csv(ROOT / "results/error_analysis/segment_performance.csv")
neg = z[z.sil < 0]
pd.crosstab(neg.segmen, neg.tetangga).to_csv(ROOT / "results/error_analysis/misassignment_pairs.csv")

# 2. Learning curve: padanan untuk model tanpa label.
Xho_full = ho[COLS]
ref = model.predict(Xho_full)
curve = []
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    for seed in range(10):
        rng = np.random.default_rng(seed)
        sub = tr.iloc[rng.choice(len(tr), int(len(tr) * frac), replace=False)]
        m = final_pipeline().fit(sub[COLS])
        row = dict(fraction=frac, seed=seed, n=len(sub))
        for name, t in [("sil_latih", sub), ("sil_holdout", ho)]:
            row[name] = silhouette_samples(m[:-1].transform(t[COLS]), m.predict(t[COLS])).mean()
        row["ari_holdout"] = adjusted_rand_score(ref, m.predict(Xho_full))
        curve.append(row)
c = pd.DataFrame(curve)
c.to_csv(ROOT / "results/evaluation/learning_curve.csv", index=False)

# 3. Grafik
colors = ["#006E66", "#DB703A", "#183555", "#8CBFCC"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
ax[0].bar(NAMES, perf.persen_negatif, color=colors)
ax[0].bar_label(ax[0].containers[0], labels=[f"{int(v)}" for v in perf.negatif])
ax[0].set(title="Silhouette negatif per segmen", ylabel="Persen produk")
ax[0].tick_params(axis="x", labelsize=8)
agg = c.groupby("n")[["sil_latih", "sil_holdout"]].agg(["mean", "std"])
for col, color, label in [("sil_latih", colors[0], "Latih"), ("sil_holdout", colors[1], "Holdout")]:
    ax[1].errorbar(agg.index, agg[col]["mean"], agg[col]["std"], marker="o", capsize=3, color=color, label=label)
ax[1].set(title="Learning curve", xlabel="Jumlah data latih", ylabel="Silhouette")
ax[1].legend(frameon=False)
ax[0].yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
ax[1].yaxis.set_major_formatter(lambda v, _: f"{v:.3f}".replace(".", ","))
for q in ax:
    q.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "results/figures/error_learning.png", dpi=170)
plt.close(fig)
print(perf.round(4).to_string())
print(c.groupby("fraction")[["n", "sil_latih", "sil_holdout", "ari_holdout"]].mean().round(4))
print(pd.crosstab(neg.segmen, neg.tetangga))
