"""C6 — Le genou : à partir de quand le vieillissement accélère-t-il, et sous quelles conditions ?

Pour chaque batterie, on prend ses points de check-up (paires distinctes EFC_last_cu / soh_last_cu, au moins 6)
et on ajuste une courbe en deux droites qui se raccordent (« charnière ») : SoH = a + v1·EFC + (v2 − v1)·max(EFC − b, 0).
On écarte le rodage (CU avant 10 % de la durée suivie) : sinon la cassure tombe sur la chute rapide du début
de vie (52 batteries sur 92 au premier essai). Parmi les cassures où la perte accélère (v2 > v1), celle qui
minimise l'erreur est le genou candidat. On parle de genou si la perte au moins double (v2 ≥ 2 · v1),
avec au moins 3 CU de chaque côté. Méthode maison, simple : pas de code externe (knee-finder).
Puis on croise l'EFC du genou avec les conditions d'usage de C3 (figures/conditions_par_batterie.csv,
produit par 22_c_conditions.py).
Sorties : figures/genou_par_batterie.csv, figures/genou.png.

Résultats (samedi 5 décembre) : 59 batteries avec ≥ 6 CU après rodage, genou net chez 47 (80 %),
perte ×6 après le genou (médiane). SoH au genou : médiane 74,8 % (quartiles 72,8–81,3).
EFC du genou (médiane) : 4f3c 1083, 8ee9 609, ddb3 591. Spearman avec l'EFC du genou (47 batteries) :
heures à SoC haut par EFC −0,51 (p < 0,001), jours par EFC −0,38 (p = 0,009), SoC moyen −0,23 (p = 0,13),
température moyenne +0,06 et froid −0,06 (aucun lien). Genou tardif ↔ passage à 80 % tardif : +0,57.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validation import ROOT, load_train

OUT = ROOT / "exploration" / "figures"
MIN_CU, MIN_COTE, RAPPORT, RODAGE = 6, 3, 2.0, 0.10
COULEURS = {"4f3c": "#2f8f2f", "8ee9": "#e0573f", "ddb3": "#3a6fb0"}


def points_cu(c):
    cu = c[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates().sort_values("EFC_last_cu")
    return cu["EFC_last_cu"].to_numpy(float), cu["soh_last_cu"].to_numpy(float)


def charniere(x, y):
    """Meilleure courbe en deux droites raccordées ; renvoie (b, v1, v2, gain) ou None."""
    A1 = np.column_stack([np.ones_like(x), x])
    sse1 = np.linalg.lstsq(A1, y, rcond=None)[1]
    sse1 = float(sse1[0]) if sse1.size else 0.0
    best = None
    for i in range(MIN_COTE - 1, len(x) - MIN_COTE):
        b = x[i]
        A = np.column_stack([np.ones_like(x), x, np.maximum(x - b, 0)])
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(res[0]) if res.size else float(((A @ coef - y) ** 2).sum())
        if coef[2] < 0 and (best is None or sse < best[0]):  # coef[2] < 0 : la perte accélère
            best = (sse, b, -coef[1], -(coef[1] + coef[2]), coef)
    if best is None:
        return None
    sse, b, v1, v2, coef = best
    return {"efc_genou": b, "v1": v1, "v2": v2, "soh_genou": coef[0] + coef[1] * b,
            "gain_ajustement": 1 - sse / sse1 if sse1 > 0 else 0.0, "coef": coef}


def tableau(df):
    rows, fits = [], {}
    for cell_id, c in df.groupby("cell_id"):
        x, y = points_cu(c)
        garde = x >= RODAGE * x.max() if len(x) else x.astype(bool)
        x, y = x[garde], y[garde]
        if len(x) < MIN_CU:
            continue
        f = charniere(x, y)
        if f is None:
            continue
        genou = f["v2"] >= RAPPORT * max(f["v1"], 1e-4) and f["v2"] > 0
        fits[cell_id] = (x, y, f)
        rows.append({"cell_id": cell_id, "domaine": c["domain_id"].iloc[0][-4:], "n_cu": len(x),
                     "genou": genou, **{k: v for k, v in f.items() if k != "coef"}})
    return pd.DataFrame(rows), fits


def figure(tab, fits, cond):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    exemples = tab[tab["genou"]].sort_values("efc_genou")
    exemples = exemples.iloc[np.linspace(0, len(exemples) - 1, 4).astype(int)]
    for (_, r), col in zip(exemples.iterrows(), ["#2f8f2f", "#3a6fb0", "#e0573f", "#8a5fbf"]):
        x, y, f = fits[r["cell_id"]]
        xs = np.linspace(x.min(), x.max(), 200)
        a, s1, s2 = f["coef"]
        ax.plot(x, y, "o", color=col, ms=3.5, alpha=0.7)
        ax.plot(xs, a + s1 * xs + s2 * np.maximum(xs - f["efc_genou"], 0), color=col, lw=1.5)
        ax.axvline(f["efc_genou"], color=col, ls=":", lw=1)
    ax.set_xlabel("EFC")
    ax.set_ylabel("SoH aux check-ups (%)")
    ax.set_title("Quatre batteries : le genou (pointillés) arrive plus ou moins tôt", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    d = tab[tab["genou"]].merge(cond[["cell_id", "soc_haut_par_efc"]], on="cell_id")
    for dom, g in d.groupby("domaine"):
        ax.scatter(g["soc_haut_par_efc"], g["efc_genou"], s=18, alpha=0.8, color=COULEURS.get(dom), label=dom)
    r = d[["soc_haut_par_efc", "efc_genou"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("Heures à SoC haut par EFC")
    ax.set_ylabel("EFC du genou")
    ax.set_title(f"Plus de temps à SoC haut, genou plus tôt (Spearman {r:+.2f})".replace(".", ","), fontsize=10)
    ax.legend(title="Domaine", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "genou.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    tab, fits = tableau(load_train())
    tab.to_csv(OUT / "genou_par_batterie.csv", index=False)
    k = tab[tab["genou"]]
    print(f"{len(tab)} batteries avec ≥ {MIN_CU} CU ; genou net chez {len(k)} ({len(k) / len(tab):.0%})")
    print(k.groupby("domaine")[["efc_genou", "soh_genou", "v1", "v2"]].median().round(3).to_string())
    print("SoH au genou (quartiles) :", k["soh_genou"].quantile([.25, .5, .75]).round(1).tolist())
    cond = pd.read_csv(OUT / "conditions_par_batterie.csv")
    d = k.merge(cond.drop(columns=["domaine"]), on="cell_id")
    cols = [c for c in cond.columns if c not in ("cell_id", "domaine", "efc_a_80", "efc_total", "perte_par_efc")]
    corr = d[cols + ["efc_genou"]].corr(method="spearman")["efc_genou"].drop("efc_genou")
    print("Spearman avec l'EFC du genou :")
    print(corr.reindex(corr.abs().sort_values(ascending=False).index).round(2).to_string())
    figure(tab, fits, cond)
