import numpy as np
from sklearn.cluster import KMeans, BisectingKMeans
from scipy.spatial.distance import cdist


def fit(x, method="KM", k=4, arg=10, seed=42):
    if method == "FCM":
        # Minimasi jumlah u^m * jarak^2 dengan inisialisasi K-Means
        centers = fit(x, "KM", k, 10, seed).cluster_centers_
        for step in range(2000):
            w = np.maximum(cdist(x, centers), 1e-10) ** (-2 / (arg - 1))
            u = w / w.sum(1, keepdims=True)
            z = (u**arg).T
            new = z @ x / z.sum(1, keepdims=True)
            if abs(new - centers).max() < 1e-6:
                return u
            centers = new
        raise RuntimeError("FCM belum konvergen")
    cls = KMeans if method == "KM" else BisectingKMeans
    return cls(n_clusters=k, n_init=arg, init="k-means++", random_state=seed).fit(x)


def labels(x, *p):
    m = fit(x, *p)
    return m.argmax(1) if isinstance(m, np.ndarray) else m.labels_




def final_pipeline(k=4, n_init=10, seed=42):
    """Pipeline model akhir: log1p, StandardScaler, K-Means."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        KMeans(n_clusters=k, n_init=n_init, init="k-means++", random_state=seed),
    )
