import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import fp, panel
"""A17 | M1 (pemilihan K) sampai M6. Jalankan setelah src/data_preprocessing.py atau gunakan panel di data/processed."""

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
import pandas as pd, numpy as np, joblib, time
from pathlib import Path
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score as ari,
)
from sklearn.model_selection import train_test_split, KFold
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

threadpool_limits(1)


def save(d, n):
    d.to_csv(fp(n + ".csv"), index=False, float_format="%.9g")


data = panel("products")
tr, ho = train_test_split(data, test_size=0.2, random_state=42)
assert len(tr) == 3779 and tr.index.intersection(ho.index).empty




from feature_engineering import raw, scale
from feature_selection import select
from models import fit, labels
from evaluation import metrics


X = scale(tr)


def study(name, cases):
    rows = []
    pairs = []
    for title, f, method, k, arg in cases:
        x = scale(tr, f)
        p = method, k, arg
        y = labels(x, *p)
        scores = []
        rng = np.random.default_rng(42)
        for rep in range(10):
            i, j = [
                rng.choice(len(x), int(0.8 * len(x)), replace=False) for _ in range(2)
            ]
            _, a, b = np.intersect1d(i, j, return_indices=True)
            v = ari(
                labels(scale(tr.iloc[i], f), *p)[a], labels(scale(tr.iloc[j], f), *p)[b]
            )
            scores.append(v)
            pairs.append([title, rep, v])
        row = dict(
            case=title,
            features=f,
            model=method,
            k=k,
            param=arg,
            **metrics(x, y, k),
            stable=np.mean(scores),
            sd=np.std(scores),
            vs4=ari(base, y),
            common=silhouette_samples(X, y).mean()
        )
        rows.append(row)
        print(title, round(row["sil"], 4), round(row["stable"], 4))
        tr.assign(label=y).groupby("label").median().to_csv(
            fp(name + "_" + title + ".csv")
        )
    save(pd.DataFrame(rows), name)
    save(pd.DataFrame(pairs, columns=["case", "rep", "ari"]), name + "_pairs")


base = labels(X)
# M2
study(
    "M2",
    [
        ("baseline", "RFM", "KM", 3, 10),
        ("acuan", "RFM", "KM", 4, 10),
        ("bisect", "RFM", "BK", 4, 10),
    ],
)
# M3 | Seleksi greedy sesuai prioritas R,M,F,U,T,Q. Buang korelasi absolut >= .80
tr.describe().T.assign(missing=tr.isna().sum(), skew=tr.skew()).to_csv(
    fp("stats.csv")
)
corr = tr.corr(method="spearman")
corr.to_csv(fp("spearman.csv"))


fs = select(tr, "RMF")
fe = select(tr, "RMFUTQ")
study(
    "M3",
    [(n, f, "KM", 4, 10) for n, f in zip("ABCDE", ["RFM", "RFMUTQ", fs, fe, "RFMUBV"])],
)
# M4 | Eksperimen keanggotaan lunak
study(
    "M4",
    [
        ("hard", "RFM", "KM", 4, 10),
        ("soft16", "RFM", "FCM", 4, 1.6),
        ("soft20", "RFM", "FCM", 4, 2.0),
    ],
)
U = fit(X, "FCM", 4, 2.0)
# M5 | diagnosis
s = silhouette_samples(X, base)
df = tr.assign(
    label=base, sil=s, negative=s < 0, confidence=U.max(1), ambig=U.max(1) < 0.5
)
save(df.reset_index().sort_values("sil"), "diagnosis")
df.groupby("label").agg(
    n=("M", "size"),
    R=("R", "median"),
    F=("F", "median"),
    M=("M", "median"),
    sil=("sil", "mean"),
    neg=("negative", "sum"),
    rate=("negative", "mean"),
    ambig=("ambig", "mean"),
).to_csv(fp("segments5.csv"))
rows = []
for k in range(2, 9):
    y = labels(X, "KM", k, 10)
    rows.append(dict(k=k, **metrics(X, y, k), vs4=ari(y, base)))
save(pd.DataFrame(rows), "sweep")
rows = []
for size in [0.25, 0.5, 0.75, 1.0]:
    for noise in [0, 0.1, 0.25]:
        for seed in range(10):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), int(len(X) * size), replace=False)
            sc = StandardScaler().fit(raw(tr.iloc[idx]))
            xx = sc.transform(raw(tr.iloc[idx]))
            m = fit(xx + rng.normal(0, noise, xx.shape))
            rows.append(
                [size, noise, seed, ari(base, m.predict(sc.transform(raw(tr))))]
            )
save(pd.DataFrame(rows, columns=["fraction", "sigma", "seed", "ari"]), "stress")
# M6 | Grid manual. Cek stabilitas, ukuran, lalu urutkan rerata siluet validasi.
folds = []
for method in ["KM", "BK"]:
    for k in range(3, 9):
        for arg in [1, 10, 20]:
            for h, (i, j) in enumerate(
                KFold(5, shuffle=True, random_state=42).split(tr)
            ):
                sc = StandardScaler().fit(raw(tr.iloc[i]))
                xt = sc.transform(raw(tr.iloc[i]))
                xv = sc.transform(raw(tr.iloc[j]))
                t = time.perf_counter()
                m = fit(xt, method, k, arg)
                dur = time.perf_counter() - t
                y = m.predict(xv)
                alt = fit(xt, method, k, arg, 43).predict(xv)
                folds.append(
                    dict(
                        model=method,
                        k=k,
                        n_init=arg,
                        fold=h,
                        seconds=dur,
                        seedARI=ari(y, alt),
                        **metrics(xv, y, k)
                    )
                )
fd = pd.DataFrame(folds)
save(fd, "folds")
grid = (
    fd.groupby(["model", "k", "n_init"])
    .agg(
        sil=("sil", "mean"),
        sd=("sil", "std"),
        db=("db", "mean"),
        ch=("ch", "mean"),
        ari=("seedARI", "mean"),
        small=("small", "min"),
        neg=("neg", "mean"),
        sec=("seconds", "mean"),
    )
    .reset_index()
)
grid["eligible"] = (grid.ari >= 0.8) & (grid.small >= 0.01)
grid = grid.sort_values(["eligible", "sil", "sd"], ascending=[False, False, True])
save(grid, "grid")
print(grid.head())
