"""C9 — Résistance interne approchée : monte-t-elle avec l'âge, et avant le genou ?

Nos données ne donnent pas la résistance interne : seulement des résumés par cycle. On l'approche par
R_app = v_std / i_std (variation de tension / variation de courant, en ohms), lissée par une médiane glissante
sur les 32 lignes passées (causale : seulement le passé, comme le verrait le modèle).
Référence de chaque batterie : médiane de R_app entre 10 % et 25 % de la durée suivie (après le rodage, comme C6).
Trois questions :
  1. R_app monte-t-elle avec l'âge ?  2. Suit-elle la baisse de SoH ?
  3. Chez les batteries avec genou (C6), dépasse-t-elle +10 % avant le genou, et avec quelle avance ?
Contrôle : v_std dépend aussi de l'excursion de SoC (soc_std). On refait le calcul en ne gardant que les lignes
dont soc_std est à ±10 % de celui de la référence (usage comparable).
soh_pct n'est utilisé que pour l'analyse, jamais comme entrée.
Entrée : figures/genou_par_batterie.csv (31_c_genou.py).
Sorties : figures/resistance_par_batterie.csv, figures/resistance.png.

Résultats (samedi 5 décembre), toutes lignes | contrôle soc_std :
  120 | 110 batteries ; hausse en fin de suivi +25 % | +20 % ; en hausse avec l'âge 98 % | 97 %
  Spearman intra-batterie avec le SoH -0,97 | -0,96 ; R_app au passage sous 80 % de SoH +7 % | +5 %
  alerte +10 % avant le genou 77 % (313 EFC d'avance) | 72 % (361 EFC)
  MAIS alerte aussi chez 75 % | 67 % des batteries sans genou : signal d'usure continu, pas propre au genou.
  Entre deux CU (complémentaire) : Spearman partiel +0,11, faible (soh_pct y est une interpolation lisse).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from validation import ROOT, load_train

OUT = ROOT / "exploration" / "figures"
FENETRE, I_MIN, SEUIL_ALERTE, TENUE = 32, 0.1, 0.10, 3   # lissage (lignes), courant minimal (A), +10 %, 3 lignes de suite
REF = (0.10, 0.25)                                         # fenêtre de référence, en fraction de la durée suivie
GREEN, CORAL, GREY = "#1F6E1F", "#B8412C", "#8A9A94"


def courbe(c, controle=False):
    """R_app lissée et relative à la référence, pour une batterie (lignes triées). None si inutilisable."""
    c = c[c["i_std"] > I_MIN]
    if len(c) < 4 * FENETRE:
        return None
    efc = c["EFC"].to_numpy(float)
    span = efc[-1] - efc[0]
    in_ref = (efc >= efc[0] + REF[0] * span) & (efc <= efc[0] + REF[1] * span)
    if controle:
        s_ref = c["soc_std"].to_numpy(float)[in_ref]
        s0 = np.median(s_ref)
        c = c[(c["soc_std"] - s0).abs() <= 0.10 * s0]
        if len(c) < 4 * FENETRE:
            return None
        efc = c["EFC"].to_numpy(float)
        in_ref = (efc >= efc[0] + REF[0] * span) & (efc <= efc[0] + REF[1] * span)
    r = (c["v_std"] / c["i_std"]).rolling(FENETRE, min_periods=FENETRE // 2).median().to_numpy(float)
    if in_ref.sum() < 5:
        return None
    r0 = np.nanmedian(r[in_ref])
    return pd.DataFrame({"EFC": efc, "rel": r / r0 - 1, "soh": c["soh_pct"].to_numpy(float),
                         "soc_std": c["soc_std"].to_numpy(float), "r_brut": (c["v_std"] / c["i_std"]).to_numpy(float),
                         "apres_ref": efc > efc[0] + REF[1] * span})


def premiere_alerte(k):
    """Premier EFC après la référence où rel ≥ +10 % pendant TENUE lignes de suite."""
    ok = (k["rel"] >= SEUIL_ALERTE).to_numpy() & k["apres_ref"].to_numpy()
    run = np.convolve(ok.astype(int), np.ones(TENUE, int), "valid") == TENUE
    i = np.flatnonzero(run)
    return k["EFC"].iloc[i[0]] if i.size else np.nan


def tableau(df, genou, controle=False):
    rows, courbes = [], {}
    for cell_id, c in df.groupby("cell_id"):
        k = courbe(c.sort_values("point_index"), controle)
        if k is None:
            continue
        courbes[cell_id] = k
        apres = k[k["apres_ref"]].dropna()
        fin = apres[apres["EFC"] >= apres["EFC"].quantile(0.9)]
        g = genou.get(cell_id, np.nan)
        rows.append({"cell_id": cell_id, "domaine": c["domain_id"].iloc[0][-4:],
                     "hausse_fin": fin["rel"].median(),
                     "rho_age": spearmanr(apres["EFC"], apres["rel"])[0],
                     "rho_soh": spearmanr(apres["soh"], apres["rel"])[0],
                     "rho_socstd": spearmanr(k["soc_std"], k["r_brut"])[0],
                     "efc_genou": g, "efc_alerte": premiere_alerte(k),
                     "hausse_a_80": apres.loc[apres["soh"] < 80, "rel"].iloc[0] if (apres["soh"] < 80).any() else np.nan})
    t = pd.DataFrame(rows)
    t["avance"] = t["efc_genou"] - t["efc_alerte"]
    return t, courbes


def resume(t, titre):
    a = t.dropna(subset=["hausse_fin"])
    kn = t[t["efc_genou"].notna()]
    avant = kn["avance"] > 0
    print(f"=== {titre} : {len(a)} batteries ===")
    print(f"  R_app en fin de suivi vs référence : médiane {a['hausse_fin'].median():+.1%} ; "
          f"> +10 % chez {(a['hausse_fin'] > 0.10).mean():.0%} ; en hausse avec l'âge (rho > 0) chez {(a['rho_age'] > 0).mean():.0%}")
    print(f"  R_app au passage sous 80 % de SoH : médiane {t['hausse_a_80'].median():+.0%} "
          f"(quartiles {t['hausse_a_80'].quantile(0.25):+.0%} à {t['hausse_a_80'].quantile(0.75):+.0%}, {t['hausse_a_80'].notna().sum()} batteries)")
    print(f"  Spearman intra-batterie médian : avec l'âge {a['rho_age'].median():+.2f}, avec le SoH {a['rho_soh'].median():+.2f}, "
          f"R_app brute avec soc_std {a['rho_socstd'].median():+.2f}")
    print(f"  genou : {len(kn)} batteries ; alerte +10 % avant le genou chez {avant.mean():.0%} "
          f"(avance médiane {kn.loc[avant, 'avance'].median():.0f} EFC), jamais d'alerte chez {kn['efc_alerte'].isna().mean():.0%}")
    sans = t[t["efc_genou"].isna()]
    print(f"  sans genou détecté : alerte un jour chez {sans['efc_alerte'].notna().mean():.0%} de {len(sans)} batteries")
    print("  par domaine (hausse en fin de suivi, médiane) :",
          a.groupby("domaine")["hausse_fin"].median().map("{:+.0%}".format).to_dict())


def figure(t, courbes):
    kn = t[t["efc_genou"].notna() & t["efc_alerte"].notna()].sort_values("avance")
    ex = [kn.iloc[len(kn) // 4]["cell_id"], kn.iloc[len(kn) // 2]["cell_id"], kn.iloc[3 * len(kn) // 4]["cell_id"]] if len(kn) >= 4 else []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for cid, col in zip(ex, [GREEN, GREY, CORAL]):
        k = courbes[cid]
        k = k[k["EFC"] >= k["EFC"].iloc[0] + REF[0] * (k["EFC"].iloc[-1] - k["EFC"].iloc[0])]   # sans le rodage
        a1.plot(k["EFC"], 100 * k["rel"], color=col, lw=2, label=cid[-6:])
        a1.axvline(t.set_index("cell_id").loc[cid, "efc_genou"], color=col, ls="--", lw=1.2)
    a1.axhline(100 * SEUIL_ALERTE, color="black", lw=1, ls=":")
    a1.set_xlabel("EFC")
    a1.set_ylabel("R_app par rapport au début de vie (%)")
    a1.set_title("Trois batteries avec genou (tirets : genou)", fontsize=11)
    a1.legend(frameon=False, fontsize=9)
    for k in courbes.values():
        k = k[k["apres_ref"]]
        a2.plot(k["soh"], 100 * k["rel"], color=GREEN, alpha=0.18, lw=1)
    a2.set_xlim(100, 55)
    a2.set_ylim(-20, 150)
    a2.axvline(80, color=CORAL, ls="--", lw=1.2)
    a2.set_xlabel("SoH (%)")
    a2.set_ylabel("R_app par rapport au début de vie (%)")
    a2.set_title(f"La résistance suit la santé ({len(courbes)} batteries)", fontsize=11)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "resistance.png", dpi=130)
    plt.close()


def entre_check_ups(df):
    """Calcul complémentaire (non prévu dans l'hypothèse) : entre deux CU, la hausse de R_app depuis le dernier CU
    dit-elle quelque chose de la baisse de SoH depuis ce CU, au-delà du simple temps écoulé (h = EFC - EFC_last_cu) ?
    Corrélation partielle de Spearman, par batterie : on retire à chaque variable sa partie expliquée par h."""
    rhos = []
    for _, c in df.groupby("cell_id"):
        c = c.sort_values("point_index")
        c = c[c["i_std"] > I_MIN]
        if len(c) < 4 * FENETRE:
            continue
        r = (c["v_std"] / c["i_std"]).rolling(FENETRE, min_periods=FENETRE // 2).median()
        r_cu = r.groupby(c["EFC_last_cu"].to_numpy()).transform("first")   # R_app au premier cycle après le CU
        x = pd.DataFrame({"dr": (r / r_cu - 1).to_numpy(), "dsoh": (c["soh_last_cu"] - c["soh_pct"]).to_numpy(),
                          "h": (c["EFC"] - c["EFC_last_cu"]).to_numpy()}).dropna().rank()
        if len(x) < 50 or x["h"].std() == 0:
            continue
        res = {v: x[v] - np.polyval(np.polyfit(x["h"], x[v], 1), x["h"]) for v in ("dr", "dsoh")}
        rhos.append(spearmanr(res["dr"], res["dsoh"])[0])
    rhos = pd.Series(rhos)
    print(f"=== Entre deux CU ({len(rhos)} batteries) : hausse de R_app vs baisse de SoH, à temps écoulé égal ===")
    print(f"  Spearman partiel médian {rhos.median():+.2f} ; positif chez {(rhos > 0).mean():.0%} des batteries")


if __name__ == "__main__":
    df = load_train()
    entre_check_ups(df)
    g = pd.read_csv(OUT / "genou_par_batterie.csv")
    genou = g[g["genou"]].set_index("cell_id")["efc_genou"].to_dict()
    t, courbes = tableau(df, genou)
    resume(t, "R_app = v_std / i_std")
    tc, _ = tableau(df, genou, controle=True)
    resume(tc, "Contrôle : lignes à soc_std comparable (±10 %)")
    t.to_csv(OUT / "resistance_par_batterie.csv", index=False)
    figure(t, courbes)
    print(f"Figure écrite dans {OUT}")
