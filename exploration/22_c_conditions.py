"""C3 — Quelles conditions d'usage vont avec un vieillissement rapide ?

Une ligne par batterie : sa vitesse moyenne de perte (soh_pct, autorisé ici car on analyse, on ne prédit pas)
et ses conditions d'usage moyennes. Corrélation de rang (Spearman) sur toutes les batteries, puis
dans le domaine 4f3c seul (115 batteries) : si un lien ne tient qu'entre domaines, c'est peut-être
le domaine (chimie, protocole) et pas la condition.
Sorties : figures/conditions_par_batterie.csv, figures/conditions_vs_vitesse.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validation import ROOT, load_train

OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
COULEURS = {"4f3c": "#2f8f2f", "8ee9": "#e0573f", "ddb3": "#3a6fb0"}


def tableau_batteries(df):
    rows = []
    for cell_id, c in df.groupby("cell_id"):
        c = c.sort_values("point_index")
        efc0, efc1 = c["EFC"].iloc[0], c["EFC"].iloc[-1]
        sous_80 = c.loc[c["soh_pct"] < 80, "EFC"]
        rows.append({
            "cell_id": cell_id,
            "domaine": c["domain_id"].iloc[0][-4:],
            "perte_par_efc": (c["soh_pct"].iloc[0] - c["soh_pct"].iloc[-1]) / max(efc1 - efc0, 1),
            "efc_a_80": sous_80.iloc[0] if len(sous_80) else np.nan,
            "efc_total": efc1,
            "t_mean": c["t_mean"].mean(),
            "t_max": c["t_max"].mean(),
            "soc_mean": c["soc_mean"].mean(),
            "soc_std": c["soc_std"].mean(),
            "soc_delta": c["soc_delta"].mean(),
            "i_rms": c["i_rms"].mean(),
            "rest_fraction": c["rest_fraction"].mean(),
            "froid_par_efc": c["cold_hours_cumulative"].iloc[-1] / efc1,
            "chaud_par_efc": c["hot_hours_cumulative"].iloc[-1] / efc1,
            "soc_haut_par_efc": c["high_soc_hours_cumulative"].iloc[-1] / efc1,
            "fort_courant_par_efc": c["high_c_rate_hours_cumulative"].iloc[-1] / efc1,
            "jours_par_efc": c["age_days"].iloc[-1] / efc1,
        })
    return pd.DataFrame(rows)


def correlations(cells):
    """Spearman avec la perte par EFC : toutes batteries, puis 4f3c seul."""
    num = cells.drop(columns=["cell_id", "domaine", "efc_a_80", "efc_total"])
    out = pd.DataFrame({
        "toutes (131)": num.corr(method="spearman")["perte_par_efc"],
        "4f3c seul (115)": num[cells["domaine"] == "4f3c"].corr(method="spearman")["perte_par_efc"],
    }).drop("perte_par_efc")
    return out.reindex(out["toutes (131)"].abs().sort_values(ascending=False).index)


def figure(cells, corr, cols):
    fig, axes = plt.subplots(1, len(cols), figsize=(4.3 * len(cols), 4), sharey=True)
    for ax, col in zip(axes, cols):
        for dom, g in cells.groupby("domaine"):
            ax.scatter(g[col], g["perte_par_efc"], label=dom, s=16, alpha=0.75, color=COULEURS.get(dom))
        r_all, r_4f3c = corr.loc[col]
        ax.set_title(f"{col}\nSpearman {r_all:+.2f} (4f3c seul {r_4f3c:+.2f})".replace(".", ","), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Perte moyenne (points de SoH / EFC, échelle log)")
    axes[0].legend(title="Domaine", frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "conditions_vs_vitesse.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    cells = tableau_batteries(load_train())
    cells.to_csv(OUT / "conditions_par_batterie.csv", index=False)
    print(cells.groupby("domaine")[["perte_par_efc", "efc_a_80", "efc_total"]].median().round(3).to_string())
    corr = correlations(cells)
    print(corr.round(2).to_string())
    # froid_par_efc, t_mean et t_max disent la même chose (Spearman -0,87 entre froid et t_mean dans 4f3c) :
    # on montre trois signaux distincts. t_mean et soc_mean sont quasi indépendants (0,13 dans 4f3c).
    figure(cells, corr, ["t_mean", "soc_mean", "rest_fraction"])

    # Résultats (samedi 5 décembre), Spearman avec la perte par EFC, toutes (131) | 4f3c seul (115) :
    #   froid_par_efc +0,50 | +0,50    t_mean -0,49 | -0,44    t_max -0,47 | -0,43
    #   soc_mean      +0,46 | +0,56    soc_haut_par_efc +0,43 | +0,41    chaud_par_efc -0,41 | -0,41
    #   rest_fraction +0,39 | +0,53    soc_delta +0,27 | +0,27    jours_par_efc +0,19 | +0,14
    #   fort_courant  +0,16 | +0,23    soc_std +0,14 | +0,06    i_rms +0,09 | +0,17
    # Lecture : le froid accélère (dépôt de lithium), le chaud non ; un SoC haut accélère (SEI).
    print(f"Figure écrite dans {OUT}")

    # C3 bis — lecture chimie : à température comparable, les domaines vieillissent-ils à la même vitesse ?
    # Une case avec 1 ou 2 batteries ne permet pas de conclure ; les domaines diffèrent aussi par leur protocole.
    cells["t_classe"] = pd.cut(cells["t_mean"], [-50, 15, 30, 45, 100],
                               labels=["froid", "tempéré", "chaud", "très chaud"])
    print(cells.pivot_table(index="t_classe", columns="domaine", values="perte_par_efc",
                            aggfunc="median", observed=False).round(3).to_string())
    print(cells.pivot_table(index="t_classe", columns="domaine", values="cell_id",
                            aggfunc="count", observed=False).to_string())
    # Résultats (perte médiane par EFC, nombre de batteries entre parenthèses) :
    #   froid      4f3c 0,068 (60)   ddb3 0,039 (3)                 Mann-Whitney p = 0,64
    #   tempéré    4f3c 0,026 (30)   8ee9 0,055 (5)                 Mann-Whitney p = 0,11
    #   chaud      4f3c 0,025 (25)   8ee9 0,061 (1)   ddb3 0,019 (1)   (une batterie : pas de conclusion)
    #   très chaud ddb3 0,019 (6)
    # Dans « tempéré », les 8ee9 ont 2,6 fois plus d'heures à SoC haut par EFC (2,99 contre 1,15) et sont plus
    # froides (17 contre 26 °C) : l'écart s'explique par l'usage, sans qu'il faille invoquer la cellule.
