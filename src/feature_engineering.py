import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from paths import fp


def raw(d, f="RFM"):
    a = d[list(f)].copy()
    for j in a:
        if j not in "VQ":
            a[j] = np.log1p(a[j])
    return a


def scale(d, f="RFM"):
    return StandardScaler().fit_transform(raw(d, f))


def build(d, ret, name):
    g = d.groupby("StockCode")
    snap = d.InvoiceDate.max() + pd.Timedelta(days=1)
    a = pd.DataFrame(
        dict(
            R=(snap - g.InvoiceDate.max()).dt.days,
            F=g.Invoice.nunique(),
            M=g.TotalPrice.sum(),
            U=g.CustomerID.nunique(),
            T=(snap - g.InvoiceDate.min()).dt.days,
        )
    )
    a["B"] = a.M / a.F
    a["V"] = (
        ret.groupby("StockCode").ReturnValue.sum().reindex(a.index, fill_value=0) / a.M
    ).clip(0, 1)
    a["Q"] = (
        d.TotalPrice.where(d.InvoiceDate.dt.month >= 10, 0).groupby(d.StockCode).sum()
        / a.M
    )
    a.to_csv(fp(name + ".csv"))
    print(name, len(a), snap)


