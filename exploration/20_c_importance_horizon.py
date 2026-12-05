"""C1 — Sur quoi s'appuie le modèle, et comment l'erreur grandit avec l'horizon.

LightGBM (recette 04_lgbm.py) entraîné sur les plis 1 à 4, analysé sur le pli 0.
Nécessite la garde `if __name__ == "__main__":` dans 04_lgbm.py, sinon l'import relance sa validation.
Sorties : figures/importance_features.png, figures/erreur_par_horizon.png.

Résultats (samedi 5 décembre, pli 0, 27 batteries de test) :
  importance par famille (% du gain) : tendance passée 34,5 (drop_lin2 25,7, slope_2/4/all 8,8)
  usage 33,3 (soc_std 4,6, soc_mean 4,1, froid 3,6, t_mean 3,5…) ; horizon 18,5 (h_cu 12,0, h_origin 6,5)
  état au dernier CU 13,6 (soh_cu 5,7, efc_cu 4,7…).
  MAE par horizon (EFC)   0–50  50–100  100–200  200–400  400–800  >800
  LightGBM                1,37  2,25    3,38     4,66     4,83     7,20
  persistance             3,94  6,25    9,04     12,57    15,79    22,60
  part des paires (%)     4,9   4,7     9,0      15,7     22,4     43,3
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validation import ROOT, FEATURES, load_train, make_folds

lgbm = importlib.import_module("04_lgbm")
OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
GREEN, CORAL = "#2f8f2f", "#e0573f"
TRANCHES = [0, 50, 100, 200, 400, 800, np.inf]


def importance(model):
    """Part de chaque feature dans le gain total des arbres, en %."""
    imp = pd.Series(model.booster_.feature_importance("gain"), index=model.booster_.feature_name())
    return (imp / imp.sum() * 100).sort_values()


def erreurs_par_horizon(model, df_test):
    """Erreur absolue de chaque paire origine → cible, mêmes origines/cibles que le serveur."""
    rows = []
    for cell_id, g in df_test.groupby("cell_id"):
        g = g.sort_values("point_index")
        efc = g["EFC"].to_numpy(float)
        truth = g["soh_pct"].to_numpy(float)
        hist = g[FEATURES].reset_index(drop=True)
        for o in range(0, len(g), 8):
            t = np.arange(o + 8, len(g), 8)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            h = hist.iloc[: o + 1]
            pred = lgbm.predict_lgbm(model, h, efc[t])
            persist = h["soh_last_cu"].iloc[-1]
            for hz, p, y in zip(efc[t] - efc[o], pred, truth[t]):
                rows.append((cell_id, hz, abs(p - y), abs(persist - y)))
    err = pd.DataFrame(rows, columns=["cell_id", "horizon", "LightGBM", "Persistance"])
    err["tranche"] = pd.cut(err["horizon"], TRANCHES)
    return err


def table_par_tranche(err):
    """Moyenne par batterie puis par tranche : chaque batterie pèse autant, comme dans le score."""
    per_cell = err.groupby(["tranche", "cell_id"], observed=True)[["LightGBM", "Persistance"]].mean()
    table = per_cell.groupby("tranche", observed=True).mean()
    table["batteries"] = per_cell.groupby("tranche", observed=True).size()
    table["paires (%)"] = err.groupby("tranche", observed=True).size() / len(err) * 100
    return table


def figure_importance(imp):
    top = imp.tail(15)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.index, top.values, color=GREEN)
    for y, v in enumerate(top.values):
        ax.text(v + 0.3, y, f"{v:.1f}".replace(".", ","), va="center", fontsize=8)
    ax.set_xlabel("Part du gain total (%)")
    ax.set_title("Les 15 features les plus utilisées par le LightGBM (pli 0)", fontsize=11, loc="right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "importance_features.png", dpi=130)
    plt.close()


def figure_horizon(table):
    labels = ["0–50", "50–100", "100–200", "200–400", "400–800", "> 800"][: len(table)]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (col, color) in enumerate([("LightGBM", GREEN), ("Persistance", CORAL)]):
        b = ax.bar(x + (i - 0.5) * 0.38, table[col], 0.38, color=color, label=col)
        ax.bar_label(b, labels=[f"{v:.1f}".replace(".", ",") for v in table[col]], fontsize=8, padding=2)
    ax.axhline(5, ls="--", color="#555", lw=1)
    ax.text(-0.55, 5.3, "5 points", fontsize=8, color="#555")
    ax.set_xticks(x, [f"{lab}\n{p:.0f} %" for lab, p in zip(labels, table["paires (%)"])])
    ax.set_xlabel("Horizon depuis l'origine (EFC) ; en dessous, part des paires du score")
    ax.set_ylabel("MAE (points de SoH)")
    ax.set_title("L'erreur grandit avec l'horizon ; le LightGBM reste loin devant la persistance", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "erreur_par_horizon.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    df = load_train()
    folds = make_folds(df)
    test_cells = folds.index[folds == 0]
    model = lgbm.fit_lgbm(df[~df["cell_id"].isin(test_cells)])

    imp = importance(model)
    print(imp.sort_values(ascending=False).round(1).to_string())
    figure_importance(imp)

    err = erreurs_par_horizon(model, df[df["cell_id"].isin(test_cells)])
    table = table_par_tranche(err)
    print(table.round(2).to_string())
    figure_horizon(table)
    print(f"Figures écrites dans {OUT}")
