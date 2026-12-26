"""A17 • transaksi Online Retail II menjadi panel produk. Jalankan dari folder proyek."""

from pathlib import Path
import hashlib, json, sys, zipfile, urllib.request
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import fp, ROOT
from feature_engineering import build
path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/raw/online_retail_II.xlsx")
if not path.exists():
    urllib.request.urlretrieve(
        "https://www.kaggle.com/api/v1/datasets/download/adilhabib/online-retail-data-clustering",
        ROOT / "data/raw/retail.zip",
    )
    with zipfile.ZipFile(ROOT / "data/raw/retail.zip") as z:
        path.write_bytes(z.read("online_retail_II.xlsx"))
sheets = pd.read_excel(
    path, sheet_name=None, engine="calamine", dtype={"StockCode": str, "Invoice": str}
)
raw = pd.concat(sheets.values(), ignore_index=True).rename(
    columns={"Customer ID": "CustomerID"}
)
del sheets
for k in ["StockCode", "Invoice"]:
    raw[k] = raw[k].astype(str).str.strip()
raw["StockCode"] = raw.StockCode.str.upper()  # 85123a dan 85123A adalah produk yang sama
raw["CustomerID"] = raw.CustomerID.astype("Int64")
# ===== C1. PEMBERSIHAN TRANSAKSI (dengan jejak audit tiap langkah) =====
NON_PRODUCT = {
    "POST",
    "DOT",
    "M",
    "C2",
    "C3",
    "D",
    "S",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "B",
    "TEST001",
    "TEST002",
    "PADS",
}


def clean_transactions(df):
    steps = [("Data mentah", len(df))]
    d = df.drop_duplicates().copy()
    steps.append(("Hapus duplikat persis", len(d)))
    # CustomerID kosong tetap dipakai: penjualan produknya sah walau pembelinya tidak tercatat
    d = d.dropna(subset=["StockCode", "InvoiceDate", "Quantity", "Price"])
    steps.append(("Hapus kode/tanggal/qty/price kosong", len(d)))
    d = d[~(d["StockCode"].isin(NON_PRODUCT) | d["StockCode"].str.startswith("GIFT"))]
    steps.append(("Hapus StockCode non-produk", len(d)))
    is_cancel = d["Invoice"].str.upper().str.startswith("C")
    returns = d[is_cancel | (d["Quantity"] < 0)]
    returns = returns[returns["Price"] > 0].copy()
    sales = d[(~is_cancel) & (d["Quantity"] > 0) & (d["Price"] > 0)].copy()
    steps.append(("Sisa transaksi penjualan sah", len(sales)))
    sales["TotalPrice"] = sales["Quantity"] * sales["Price"]
    returns["ReturnValue"] = returns["Quantity"].abs() * returns["Price"]
    log = pd.DataFrame(steps, columns=["langkah", "baris"])
    log["dibuang"] = -log["baris"].diff().fillna(0).astype(int)
    return sales, returns, log


s, r, log = clean_transactions(raw)
print(log, len(r))
log.to_csv(fp("audit.csv"), index=False)
manifest = dict(
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    raw=len(raw),
    sales=len(s),
    returns=len(r),
    products=int(s.StockCode.nunique()),
    sales_tanpa_customer=int(s.CustomerID.isna().sum()),
    seed=42,
    missing=raw.isna().sum().to_dict(),
    country=raw.Country.value_counts().head().to_dict(),
)
(fp("manifest.json")).write_text(json.dumps(manifest, indent=2))
del raw


build(s, r, "products")
nama = s.dropna(subset=["Description"]).groupby("StockCode").Description.agg(lambda t: t.str.strip().mode().iloc[0])
nama.to_csv(fp("product_names.csv"))
cut = "2010-12-01"
for tag, early in [("early", True), ("late", False)]:
    build(s[(s.InvoiceDate < cut) == early], r[(r.InvoiceDate < cut) == early], tag)
