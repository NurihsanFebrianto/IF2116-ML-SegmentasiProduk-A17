"""M5-M7 tambahan: random search dan Optuna (Isolation Forest), surrogate tree (K-Means), ambang contamination."""
import sys, time
from itertools import combinations, product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, optuna, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import silhouette_samples
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from paths import ROOT, panel
optuna.logging.set_verbosity(optuna.logging.WARNING)
T = ROOT / "results/tables"
d = panel("products")
tr, ho = train_test_split(d, test_size=0.2, random_state=42)
cols = list("RFM")
Xtr = StandardScaler().fit_transform(np.log1p(tr[cols]))
jac = lambda a, b: (a & b).sum() / (a | b).sum()
def stab(n, ms, c=0.05, seeds=range(5)):
    F = [IsolationForest(n_estimators=int(n), max_samples=int(ms), contamination=c, random_state=s).fit(Xtr).predict(Xtr) == -1 for s in seeds]
    return float(np.mean([jac(a, b) for a, b in combinations(F, 2)]))
re_eval = lambda n, ms: stab(n, ms, seeds=range(100, 110))   # seed baru: menguji bias seleksi
rows = []
t0 = time.time(); g = max(product((100, 200, 300), (256, 512, 1024)), key=lambda p: stab(*p)); tg = time.time() - t0
rows.append(dict(metode="Grid search", percobaan=9, skor_cari=stab(*g), sd_cari=0.0, skor_ulang=re_eval(*g), sd_ulang=0.0, detik=tg, konfigurasi=str(g)))
for name in ("Random search", "Optuna (TPE)"):
    S, R, Tm, cf = [], [], [], []
    for sd in range(3):
        t0 = time.time()
        if name == "Random search":
            rng = np.random.default_rng(sd); cand = [(int(rng.integers(100, 401)), int(np.exp(rng.uniform(np.log(128), np.log(2048))))) for _ in range(20)]
            b = max(cand, key=lambda p: stab(*p))
        else:
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=sd))
            st.optimize(lambda t: stab(t.suggest_int("n", 100, 400), t.suggest_int("ms", 128, 2048, log=True)), n_trials=20)
            b = (st.best_params["n"], st.best_params["ms"])
        Tm.append(time.time() - t0); S.append(stab(*b)); R.append(re_eval(*b)); cf.append(b)
    rows.append(dict(metode=name, percobaan=20, skor_cari=np.mean(S), sd_cari=np.std(S), skor_ulang=np.mean(R), sd_ulang=np.std(R), detik=np.mean(Tm), konfigurasi=str(cf)))
pd.DataFrame(rows).to_csv(T / "tuning_methods.csv", index=False)
ag = pd.read_csv(T / "anomaly_grid.csv").iloc[0]  # konfigurasi terpilih dari anomaly.py
BN, BM = int(ag.n_estimators), 256 if ag.max_samples == "auto" else int(ag.max_samples)
# ambang contamination (analog threshold W12)
km = KMeans(4, n_init=10, random_state=42).fit(Xtr); neg = silhouette_samples(Xtr, km.labels_) < 0
cr = []
for c in (0.01, 0.02, 0.05, 0.10):
    a = IsolationForest(n_estimators=BN, max_samples=BM, contamination=c, random_state=42).fit(Xtr).predict(Xtr) == -1
    cr.append(dict(contamination=c, ditandai=int(a.sum()), kestabilan=stab(BN, BM, c), irisan_negatif=int((a & neg).sum()), jaccard_negatif=jac(a, neg)))
pd.DataFrame(cr).to_csv(T / "tuning_contamination.csv", index=False)
# surrogate tree untuk segmen K-Means (fidelity dengan 5-fold CV pada data latih)
sr = []
for dp in (2, 3, 4, 5, 6):
    m = DecisionTreeClassifier(max_depth=dp, random_state=42)
    cv = cross_val_score(m, Xtr, km.labels_, cv=5); m.fit(Xtr, km.labels_)
    sr.append(dict(depth=dp, daun=m.get_n_leaves(), fidelity_train=m.score(Xtr, km.labels_), fidelity_cv=cv.mean(), sd_cv=cv.std()))
pd.DataFrame(sr).to_csv(T / "xai_surrogate.csv", index=False)
m3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xtr, km.labels_)
pi = permutation_importance(m3, Xtr, km.labels_, n_repeats=10, random_state=42)
pd.DataFrame(dict(fitur=cols, penurunan_akurasi=pi.importances_mean, sd=pi.importances_std)).to_csv(T / "xai_permutation.csv", index=False)
for f in ("tuning_methods", "tuning_contamination", "xai_surrogate", "xai_permutation"): print(f); print(pd.read_csv(T / f"{f}.csv").round(3).to_string(index=False))
