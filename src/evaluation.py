import numpy as np
from sklearn.metrics import silhouette_samples, davies_bouldin_score, calinski_harabasz_score


def metrics(x, y, k):
    a = silhouette_samples(x, y)
    return dict(
        sil=a.mean(),
        db=davies_bouldin_score(x, y),
        ch=calinski_harabasz_score(x, y),
        neg=(a < 0).mean(),
        small=np.bincount(y, minlength=k).min() / len(y),
    )


