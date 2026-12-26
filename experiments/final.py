import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import fp, panel
"""M7. Evaluasi konfigurasi terpilih tanpa seleksi ulang pada holdout."""

from pathlib import Path
import pandas as pd, numpy as np, joblib
from sklearn.metrics import (
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score as ari,
)
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

threadpool_limits(1)


read = panel


d = read("products")
tr, h = train_test_split(d, test_size=0.2, random_state=42)
# Aturan keputusan setelah menelaah validasi. Dalam 0,001 dari skor tertinggi, utamakan ARI antar-seed.
grid = pd.read_csv(fp("grid.csv"))
ok = grid[grid.eligible]
g = ok[ok.sil >= ok.sil.max() - 0.001].sort_values("ari", ascending=False).iloc[0]
g.to_csv(fp("choice.csv"))
assert g.eligible
cols = ["R", "F", "M"]


def make(t):
    cls = KMeans if g.model == "KM" else BisectingKMeans
    return make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        cls(
            n_clusters=int(g.k), n_init=int(g.n_init), init="k-means++", random_state=42
        ),
    ).fit(t[cols])


def remap(m, d):
    order = d.groupby(m.predict(d[cols])).M.median().sort_values(ascending=False).index
    return dict(zip(order, range(len(order))))


def assign(m, mp, t):
    return pd.Series(m.predict(t[cols]), index=t.index).map(mp)


m = make(tr)
mp = remap(m, tr)
y = assign(m, mp, d)
assert y.equals(assign(make(tr), mp, d))
joblib.dump(dict(pipeline=m, remap=mp, features=cols), fp("model.joblib"))
assert y.equals(assign(joblib.load(fp("model.joblib"))["pipeline"], mp, d))
rows = []
for n, t in [("train", tr), ("holdout", h)]:
    x = m[:-1].transform(t[cols])
    a = y.loc[t.index]
    s = silhouette_samples(x, a)
    rows.append(
        [
            n,
            len(t),
            s.mean(),
            davies_bouldin_score(x, a),
            calinski_harabasz_score(x, a),
            (s < 0).sum(),
        ]
    )
    d.loc[t.index, "split"] = n
    d.loc[t.index, "sil"] = s
pd.DataFrame(rows, columns=["split", "n", "sil", "db", "ch", "negative"]).to_csv(
    fp("final.csv"), index=False
)
d["segment"] = y
d.to_csv(fp("members.csv"))
p = d.groupby("segment")[["R", "F", "M", "U", "B", "T", "V", "Q"]].median()
p["n"] = y.value_counts()
p["share"] = d.groupby("segment").M.sum() / d.M.sum()
p["neg"] = d.sil.lt(0).groupby(y).sum()
p.to_csv(fp("profile.csv"))


# Lima produk dengan penjualan tertinggi pada tiap segmen
nama = pd.read_csv(fp("product_names.csv"), dtype=str, index_col=0).Description
top = d.assign(nama=nama).sort_values(["segment", "M"], ascending=[True, False])
top.groupby("segment").head(5)[["segment", "nama", "R", "F", "M", "V"]].to_csv(fp("contoh_produk.csv"))


def eta(x):
    if x.name not in "VQ":
        x = np.log1p(x)
    return ((x.groupby(y).transform("mean") - x.mean()) ** 2).sum() / (
        (x - x.mean()) ** 2
    ).sum()


d[list("RFMUBVTQ")].apply(eta).to_csv(fp("eta.csv"), header=["eta2"])
# Periode independen dari pembagian acak, pusat dan transformasi tetap dari awal
a, b = read("early"), read("late")
mm = make(a)
order = remap(mm, a)
i = a.index.intersection(b.index)
ya, yb = assign(mm, order, a), assign(mm, order, b)
pd.crosstab(ya.loc[i].rename("awal"), yb.loc[i].rename("akhir")).to_csv(
    fp("transition.csv")
)
pd.DataFrame({"early": ya.value_counts(), "late": yb.value_counts()}).to_csv(
    fp("period.csv")
)
print(len(i), ari(ya.loc[i], yb.loc[i]), (ya.loc[i] == yb.loc[i]).mean())
pd.DataFrame(
    [
        dict(
            shared=len(i),
            ari=ari(ya.loc[i], yb.loc[i]),
            same=(ya.loc[i] == yb.loc[i]).mean(),
            sil_late=silhouette_samples(mm[:-1].transform(b[cols]), yb).mean(),
        )
    ]
).to_csv(fp("temporal.csv"), index=False)
