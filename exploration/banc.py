"""Banc d'essai double : précision (5 plis) + transfert (chaque domaine exclu à tour de rôle)."""
import pandas as pd
from validation import load_train, make_folds, cross_validate, score

# Référence = B14, la soumission n°2 (journal, B14)
REF = {"5 plis": 2.810, "domaine exclu (macro)": 6.664}
GAIN_MIN = 0.03             # en dessous, c'est le bruit des graines
TOLERANCE_TRANSFERT = 0.10  # les domaines exclus bougent beaucoup avec le hasard


def evaluer(nom, fit, predict):
    df = load_train()
    folds = make_folds(df)

    pc = cross_validate(fit, predict, df, folds)
    detail = pc.groupby("domain_id")["mae"].mean()

    exclu, cellules = {}, []
    for dom in sorted(df["domain_id"].unique()):
        model = fit(df[df["domain_id"] != dom])
        pc_dom = score(model, predict, df[df["domain_id"] == dom])
        exclu[dom[-4:]] = pc_dom["mae"].mean()
        cellules.append(pc_dom)

    # chaque batterie pèse autant, comme le score et comme le protocole de l'équipe (journal B10 à B14)
    res = {"5 plis": pc["mae"].mean(), "domaine exclu (macro)": pd.concat(cellules)["mae"].mean()}
    print(f"\n=== {nom} ===")
    print("5 plis par domaine   : " + " | ".join(f"{d[-4:]} {m:.2f}" for d, m in detail.items()))
    print("Domaine exclu        : " + " | ".join(f"{d} {m:.2f}" for d, m in exclu.items()))
    for k, v in res.items():
        print(f"{k:22s} {v:6.3f}   (référence {REF[k]:.3f}, écart {v - REF[k]:+.3f})")
    garde = (res["5 plis"] <= REF["5 plis"] - GAIN_MIN
             and res["domaine exclu (macro)"] <= REF["domaine exclu (macro)"] + TOLERANCE_TRANSFERT)
    print("=> GARDÉ : précision et transfert OK" if garde else "=> REJETÉ selon la règle précision + transfert")
    return res