"""Figures des analyses C2 (transfert) et C4 (efficacité en données), dans exploration/figures/.

C4 est relu depuis figures/efficacite_donnees_par_batterie.csv (produit par 23_c_efficacite_donnees.py).
C2 reprend les scores notés dans 21_c_transfert.py, 25_c_pente_validation.py et 26_c_gru.py.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validation import ROOT

OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
GREEN, GREY, CORAL = "#2f8f2f", "#8a9a94", "#e0573f"

# ---- C4 : efficacité en données ----
res = pd.read_csv(OUT / "efficacite_donnees_par_batterie.csv")
per_seed = res.groupby(["model", "frac", "seed"]).agg(mae=("mae", "mean"), n=("n_train_cells", "mean")).reset_index()
curve = per_seed.groupby(["model", "frac"]).agg(mae=("mae", "mean"), lo=("mae", "min"), hi=("mae", "max"), n=("n", "mean"))
full = pd.DataFrame({"model": ["lightgbm", "pente"], "frac": [1.0, 1.0], "mae": [2.984, 5.660],
                     "lo": [2.984, 5.660], "hi": [2.984, 5.660], "n": [105, 105]}).set_index(["model", "frac"])
curve = pd.concat([curve, full]).sort_index()

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for model, color, label, dy in [("lightgbm", GREEN, "LightGBM", -16), ("pente", GREY, "Pente par batterie (sans ML)", 8)]:
    c = curve.loc[model]
    ax.plot(c["n"], c["mae"], marker="o", color=color, label=label, lw=2)
    ax.fill_between(c["n"], c["lo"], c["hi"], color=color, alpha=0.15, lw=0)
    for n, m in zip(c["n"], c["mae"]):
        ax.annotate(f"{m:.2f}".replace(".", ","), (n, m), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=9, color=color)
ax.axhline(11.07, ls="--", color=CORAL, lw=1)
ax.text(104, 10.6, "persistance 11,07", color=CORAL, ha="right", fontsize=9)
ax.set_xscale("log")
ax.set_xticks([11, 26, 52, 105], ["11", "26", "52", "105"])
ax.set_ylim(0, 12)
ax.set_xlabel("Batteries d'entraînement par pli (échelle log)")
ax.set_ylabel("MAE macro (points de SoH)")
ax.set_title("Le LightGBM progresse à chaque doublement de batteries, sans plateau", fontsize=11)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.88))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "efficacite_donnees.png", dpi=130)
plt.close()

# ---- C2 : transfert vers un domaine jamais vu ----
domains = ["4f3c", "8ee9", "ddb3"]
known = {"LightGBM": [2.86, 3.83, 3.92]}
unseen = {"LightGBM": [5.57, 4.85, 4.22], "Pente (sans ML)": [5.96, 4.44, 4.61], "GRU fourni": [6.00, 5.25, 5.55]}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(domains))
bars = [("LightGBM, domaine connu", known["LightGBM"], GREEN, None),
        ("LightGBM, jamais vu", unseen["LightGBM"], GREEN, "//"),
        ("Pente, jamais vu", unseen["Pente (sans ML)"], GREY, "//"),
        ("GRU fourni, jamais vu", unseen["GRU fourni"], "#c9d3cf", "//")]
w = 0.2
for i, (label, vals, color, hatch) in enumerate(bars):
    b = ax.bar(x + (i - 1.5) * w, vals, w, color=color, hatch=hatch, edgecolor="white", label=label)
    ax.bar_label(b, labels=[f"{v:.2f}".replace(".", ",") for v in vals], fontsize=8, padding=2)
ax.set_xticks(x, [f"{d}\n({n} batteries)" for d, n in zip(domains, [115, 6, 10])])
ax.set_ylabel("MAE (points de SoH)")
ax.set_title("Domaine jamais vu : l'avance du LightGBM fond (global 5,43 ; pente 5,79 ; GRU 5,93)", fontsize=11)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
ax.set_ylim(0, 7.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "transfert_domaines.png", dpi=130)
plt.close()
print(f"Figures écrites dans {OUT}")
