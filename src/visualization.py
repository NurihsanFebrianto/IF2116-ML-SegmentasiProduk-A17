import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
from paths import fp, panel, NAMES
"""Grafik untuk laporan A17."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd, numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator



def read(n):
    return pd.read_csv(fp(n + ".csv"))


a, b, c = "#006E66", "#DB703A", "#183555"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": c,
        "axes.edgecolor": "#b0bfca",
        "text.color": c,
        "xtick.color": c,
        "ytick.color": c,
    }
)


def fig():
    return plt.subplots(figsize=(8, 2.75), layout="constrained")


def koma(ax, digits, axis="y"):
    """Angka desimal pada sumbu memakai koma."""
    getattr(ax, axis + "axis").set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))
    )


def done(n):
    plt.savefig(fp(n + ".png"), dpi=165)
    plt.close()


d = panel("products")
f, x = fig()
v = d.M.sort_values().cumsum() / d.M.sum() * 100
x.plot(np.linspace(0, 100, len(v)+1), np.r_[0,v], color=a, lw=3)
x.plot([0, 100], [0, 100], ls="--", color="#B9C5D1")
x.set(
    xlabel="Produk kumulatif, urut dari nilai terendah (%)",
    ylabel="Nilai penjualan (%)",
)
share80 = np.interp(80,np.linspace(0,100,len(v)+1),np.r_[0,v])
x.scatter(80,share80,color=b)
x.text(82,4,f"80% produk\nmenyumbang {share80:.1f}%".replace(".",","),fontsize=9)
done("lorenz")
f, x = fig()
m = read("M3")
xx = np.arange(5)
for dx, col, label, color in [
    (-0.18, "common", "Silhouette pada RFM", a),
    (0.18, "stable", "ARI subsampel", c),
]:
    h = x.bar(xx + dx, m[col], 0.34, label=label, color=color)
    x.bar_label(
        h, labels=[f"{v:.3f}".replace(".", ",") for v in m[col]], fontsize=9, padding=2
    )
x.set_xticks(xx, m.features)
x.set_ylim(0, 1.22)
koma(x, 1)
x.legend(ncols=2, loc="upper center", frameon=False)
done("features")
f, x = fig()
z = read("diagnosis")
urut = z.groupby("label").M.median().sort_values(ascending=False).index
x.hist(
    [z[z.label == k].sil for k in urut],
    bins=35,
    stacked=True,
    label=NAMES,
    color=[a, b, c, "#8CBFCC"],
)
x.axvline(0, ls="--", color="#a63023")
x.set(xlabel="Silhouette per produk", ylabel="Jumlah produk")
koma(x, 1, "x")
x.set_xlim(-0.16, 0.70)
x.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.2, 1))
done("boundary")
f, x = fig()
s = read("stress").groupby(["fraction", "sigma"]).ari.mean().unstack()
for i, color in enumerate([a, c, b]):
    x.plot(
        s.index * 100,
        s.iloc[:, i],
        marker="o",
        color=color,
        label=("σ = " + str(s.columns[i])).replace(".", ","),
    )
x.set(
    xlabel="Porsi data latih (%)",
    ylabel="Rata-rata ARI",
    xticks=[25, 50, 75, 100],
    ylim=(0.80, 1.01),
)
koma(x, 2)
x.legend(frameon=False, ncols=3)
done("robust")
f, x = fig()
g = read("grid")
for name, color in [("KM", a), ("BK", b)]:
    r = g[(g.model == name) & (g.n_init == 10)].sort_values("k")
    x.errorbar(
        r.k,
        r.sil,
        yerr=r.sd,
        capsize=4,
        color=color,
        label="K-Means" if name == "KM" else "Bisecting K-Means",
        marker="o",
    )
x.set(xlabel="Jumlah kelompok (K)", ylabel="Silhouette validasi")
koma(x, 2)
x.legend(frameon=False)
done("tuning")
f, x = fig()
p = read("profile")
xx = np.arange(4)
for dx, vals, label, color in [
    (-0.18, p.n / p.n.sum(), "Produk", c),
    (0.18, p.share, "Nilai penjualan", a),
]:
    h = x.bar(xx + dx, vals * 100, 0.34, label=label, color=color)
    x.bar_label(h, labels=[f"{v:.1%}".replace(".", ",") for v in vals], padding=3)
x.set_xticks(xx, NAMES)
x.set_ylim(0, 98)
x.legend(frameon=False)
x.set_ylabel("Persentase (%)")
done("shares")

# Histogram RFM sebelum dan sesudah log1p (data latih)
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from evaluation import metrics
from feature_engineering import scale

d = panel("products")
tr, ho = train_test_split(d, test_size=0.2, random_state=42)
f, x = plt.subplots(2, 3, figsize=(8, 3.5), layout="constrained")
for j, (k, unit) in enumerate([("R", "hari"), ("F", "faktur"), ("M", "GBP")]):
    x[0, j].hist(tr[k], bins=40, color=c)
    x[0, j].set_title(f"{k} ({unit})", fontsize=10)
    x[0, j].xaxis.set_major_locator(MaxNLocator(4))
    x[1, j].hist(np.log1p(tr[k]), bins=40, color=a)
    x[1, j].set_title(f"ln(1 + {k})", fontsize=10)
for q in x.flat:
    q.tick_params(labelsize=8)
    q.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    q.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
x[0, 0].set_ylabel("Produk")
x[1, 0].set_ylabel("Produk")
done("histogram")

# Pemilihan K (Elbow dan Silhouette)
X = scale(tr)
rows = []
for k in range(2, 11):
    km = KMeans(k, init="k-means++", n_init=10, random_state=42).fit(X)
    rows.append((k, km.inertia_, metrics(X, km.labels_, k)["sil"]))
s = pd.DataFrame(rows, columns=["k", "inertia", "sil"])
f, x = plt.subplots(1, 2, figsize=(8, 2.75), layout="constrained")
x[0].plot(s.k, s.inertia, marker="o", color=c)
x[0].set(xlabel="Jumlah kelompok (K)", ylabel="Inertia")
x[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
x[1].axvspan(3, 8, alpha=0.1, color=b, label="Rentang bisnis K 3–8")
x[1].plot(s.k, s.sil, marker="o", color=a)
x[1].set(xlabel="Jumlah kelompok (K)", ylabel="Silhouette", yticks=np.arange(0.32, 0.49, 0.04))
koma(x[1], 2)
x[1].legend(frameon=False)
done("k_selection")

# Alur eksperimen dan pembagian data
f, x = plt.subplots(figsize=(8, 2.9), layout="constrained")
x.axis("off")
x.set(xlim=(0, 100), ylim=(0, 40))


def kotak(px, py, w, h, text, color, tc="white"):
    x.add_patch(plt.Rectangle((px, py), w, h, facecolor=color, edgecolor="none"))
    x.text(px + w / 2, py + h / 2, text, ha="center", va="center", fontsize=8, color=tc)


def panah(p, q, ls="-"):
    x.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#5b6b78", lw=1.3, ls=ls))


kotak(0, 14, 15, 12, "Data mentah\n1.067.371 baris", c)
kotak(19, 14, 15, 12, "Penjualan sah\n1.003.340 baris", c)
kotak(38, 14, 15, 12, "Agregasi RFM\n4.724 produk", c)
kotak(57, 26, 20, 13, "Data latih (80%)\n3.779 produk\nskala dan pusat dipelajari", a)
kotak(81, 26, 19, 13, "M2–M5: subsampel 80%\nM6: validasi 5-fold\npemilihan model", a)
kotak(57, 1, 20, 13, "Holdout (20%)\n945 produk\nhanya transformasi", b)
kotak(81, 1, 19, 13, "M7: evaluasi\nmodel final\ntanpa pemilihan ulang", b)
panah((15, 20), (19, 20)); panah((34, 20), (38, 20))
panah((53, 21.5), (57, 32)); panah((53, 18.5), (57, 8))
panah((77, 32.5), (81, 32.5)); panah((77, 7.5), (81, 7.5)); panah((90.5, 26), (90.5, 14))
done("alur")

# M2 | Silhouette dan kestabilan tiap model
KOMA3 = lambda v: f"{v:.3f}".replace(".", ",")
MODEL2 = [("baseline", "K-Means K=3\n(baseline)"), ("acuan", "K-Means K=4\n(acuan)"), ("bisect", "Bisecting\nK-Means K=4")]
m, q = read("M2").set_index("case"), read("M2_pairs")
f, x = plt.subplots(1, 2, figsize=(8, 2.75), layout="constrained")
h = x[0].bar([n for _, n in MODEL2], [m.sil[k] for k, _ in MODEL2], 0.5, color=a)
x[0].bar_label(h, labels=[KOMA3(m.sil[k]) for k, _ in MODEL2], padding=2)
x[0].set(ylabel="Silhouette", ylim=(0, 0.5))
koma(x[0], 1)
for i, (k, _) in enumerate(MODEL2):
    v = q[q.case == k].ari
    x[1].scatter(i + np.linspace(-0.14, 0.14, len(v)), v, s=26, color=c, alpha=0.75, linewidths=0,
                 label="Satu pasang subsampel" if i == 0 else None)
    x[1].plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=b, lw=2.5, label="Rata-rata" if i == 0 else None)
    x[1].text(i + 0.29, v.mean(), KOMA3(v.mean()), va="center", fontsize=9)
x[1].axhline(0.8, ls="--", lw=1, color="#8a97a3")
x[1].text(2.62, 0.803, "ambang 0,80", ha="right", va="bottom", fontsize=8)
x[1].set_xticks(range(3), [n for _, n in MODEL2])
x[1].set(ylabel="ARI antar-subsampel", ylim=(0.78, 1.03), xlim=(-0.45, 2.65))
koma(x[1], 2)
x[1].legend(frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
for t in x:
    t.tick_params(axis="x", labelsize=8.5)
done("model_comparison")

# M3 | Korelasi Spearman antarfitur
from matplotlib.colors import LinearSegmentedColormap

z = read("spearman").set_index("Unnamed: 0")
urut = list("RFMUBTVQ")
z = z.loc[urut, urut].to_numpy()
f, x = plt.subplots(figsize=(6.2, 4.1), layout="constrained")
peta = LinearSegmentedColormap.from_list("rfm", [b, "#F1F1EF", a])
g = x.imshow(np.where(np.tri(8, k=-1), z, np.nan), cmap=peta, vmin=-1, vmax=1, aspect="auto")
for i in range(8):
    for j in range(i):
        x.text(j, i, f"{round(z[i, j], 2) + 0:.2f}".replace(".", ",").replace("-", "−"), ha="center", va="center", fontsize=9,
               color="white" if abs(z[i, j]) > 0.75 else c, fontweight="bold" if abs(z[i, j]) >= 0.8 else "normal")
x.set_xticks(range(7), urut[:7])
x.set_yticks(range(1, 8), urut[1:])
x.set(xlim=(-0.5, 6.5), ylim=(7.5, 0.5))
x.spines[["left", "bottom"]].set_visible(False)
x.tick_params(length=0)
w = f.colorbar(g, ax=x, shrink=0.85, label="Korelasi Spearman", ticks=[-1, -0.5, 0, 0.5, 1])
w.outline.set_visible(False)
w.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",").replace("-", "−")))
done("spearman")

# M4 | Fuzzy C-Means: kasus batas dan bobot keanggotaan
m, z = read("M4").set_index("case"), read("diagnosis")
MODEL4 = [("hard", "K-Means"), ("soft16", "FCM\nm=1,6"), ("soft20", "FCM\nm=2,0")]
f, x = plt.subplots(1, 2, figsize=(8, 2.75), layout="constrained", width_ratios=[1, 1.5])
h = x[0].bar([n for _, n in MODEL4], [100 * m.neg[k] for k, _ in MODEL4], 0.5, color=a)
x[0].bar_label(h, labels=[f"{100 * m.neg[k]:.2f}%".replace(".", ",") for k, _ in MODEL4], padding=2, fontsize=9)
x[0].set(ylabel="Silhouette negatif (%)", ylim=(0, 3.8))
koma(x[0], 1)
kotak_ = np.arange(0.25, 1.0001, 0.05)
for neg, color, label in [(False, a, "Produk lain"), (True, b, "Silhouette negatif")]:
    v = z[z.negative == neg].confidence
    x[1].hist(v, bins=kotak_, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=2, color=color,
              label=f"{label} (n = {len(v):,})".replace(",", "."))
x[1].axvline(0.5, ls="--", lw=1, color="#8a97a3")
x[1].text(0.505, 31, "batas ambigu 0,50", fontsize=8, va="top")
x[1].set(xlabel="Bobot keanggotaan tertinggi (FCM, m=2,0)", ylabel="Persen produk", ylim=(0, 32))
koma(x[1], 1, "x")
x[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.86))
done("fcm")
