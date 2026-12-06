"""Démo live de l'oral : prévoir la santé (SoH) d'une batterie que le modèle n'a jamais vue.

Lancer depuis la racine du dépôt :   streamlit run demo/app.py
Prérequis : demo/model_sans_pli4.txt (créé par python demo/entrainer_demo.py).

Les prévisions sont calculées EN DIRECT, avec exactement le même code que la soumission
(mes_soumissions/lgbm/submission.py → predict). Seul le modèle diffère : il est entraîné sans le pli 4,
donc toutes les batteries proposées ici sont inconnues pour lui.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
PLI_DEMO = 4
CELLULE_C7 = "cell_0e8dfbdc073358fd"  # batterie « typique » de la démo de Louis (C7)
SEUIL = 80.0


def charger_module(nom, chemin, dossier):
    sys.path.insert(0, str(dossier))  # pour que submission.py trouve ses voisins (features.py, pente.py)
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_resource
def charger_modeles():
    lgbm_dir = ROOT / "mes_soumissions" / "lgbm"
    pente_dir = ROOT / "exploration" / "soumission_pente"
    sub_lgbm = charger_module("sub_lgbm", lgbm_dir / "submission.py", lgbm_dir)
    sub_pente = charger_module("sub_pente", pente_dir / "submission.py", pente_dir)
    booster = lgb.Booster(model_file=str(HERE / "model_sans_pli4.txt"))
    return sub_lgbm, booster, sub_pente, sub_pente.load_model()


@st.cache_data
def charger_donnees():
    df = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    folds = pd.read_csv(ROOT / "exploration" / "folds.csv", index_col="cell_id")["fold"]
    cells = folds.index[folds == PLI_DEMO]
    df = df[df["cell_id"].isin(cells)].reset_index(drop=True)
    features = json.loads((ROOT / "schema.json").read_text(encoding="utf-8-sig"))["features"]
    return df, features


def passage_sous_80(efc, soh):
    sous = np.flatnonzero(np.asarray(soh) < SEUIL)
    return float(efc[sous[0]]) if sous.size else None


def fmt_efc(x):
    return "pas avant la fin du suivi" if x is None else f"{x:,.0f} EFC".replace(",", " ")


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Démo SoH — CESI Maker", page_icon="🔋", layout="wide")
st.title("🔋 Prévoir la santé d'une batterie jamais vue")
st.caption("Data Challenge Daher · équipe CESI Maker · prévisions calculées en direct par notre LightGBM "
           "(même code que la soumission n°2, modèle entraîné sans ces batteries)")

df, FEATURES = charger_donnees()
sub_lgbm, booster, sub_pente, params_pente = charger_modeles()

# --- choix de la batterie
infos = df.groupby("cell_id").agg(domaine=("domain_id", "first"), efc_max=("EFC", "max"),
                                  soh_min=("soh_pct", "min"), n_cu=("has_cu", "sum"))
infos = infos[infos["n_cu"] >= 3].sort_values("efc_max", ascending=False)
ids = list(infos.index)
if CELLULE_C7 in ids:
    ids.remove(CELLULE_C7)
    ids.insert(0, CELLULE_C7)


def libelle(c):
    r = infos.loc[c]
    tag = " · batterie typique (démo C7)" if c == CELLULE_C7 else ""
    return f"{c[5:13]} · domaine {r.domaine[-4:]} · {r.efc_max:,.0f} EFC · SoH final {r.soh_min:.0f} %{tag}".replace(",", " ")


with st.sidebar:
    st.header("Réglages")
    cell_id = st.selectbox("Batterie (jamais vue par le modèle)", ids, format_func=libelle)
    montrer_pente = st.checkbox("Comparer avec la pente (sans apprentissage)", value=True)
    montrer_verite = st.checkbox("Afficher la vraie courbe (inconnue du modèle)", value=True)
    st.divider()
    st.markdown("**Comment lire**\n\n"
                "- 🟧 **escalier** : les check-ups connus, la seule mesure de santé qu'on a ;\n"
                "- 🟦 **LightGBM** : notre prévision depuis *aujourd'hui* ;\n"
                "- 🟪 **pente** : on prolonge la vitesse récente ;\n"
                "- ⬜ **pointillé** : ce qui s'est vraiment passé ;\n"
                "- 🟥 **80 %** : fin de vie habituelle.")

cell = df[df["cell_id"] == cell_id].reset_index(drop=True)
efc = cell["EFC"].to_numpy(float)
soh_vrai = cell["soh_pct"].to_numpy(float)
# un nouveau check-up = la ligne où la date du dernier CU change (un CU peut couvrir plusieurs lignes)
efc_cu = cell["EFC_last_cu"].to_numpy(float)
cu_idx = np.flatnonzero(np.r_[True, np.diff(efc_cu) != 0])

# --- « aujourd'hui » : on avance check-up par check-up (boutons) ou finement (curseur)
cle = f"origine_{cell_id}"
if cle not in st.session_state:
    # départ : le check-up le plus proche du tiers de la vie suivie (assez d'historique, beaucoup de futur)
    st.session_state[cle] = int(cu_idx[np.argmin(np.abs(efc[cu_idx] - efc.max() / 3))])


def aller(sens):
    o = st.session_state[cle]
    if sens > 0:
        suivants = cu_idx[cu_idx > o]
        st.session_state[cle] = int(suivants[0]) if suivants.size else len(cell) - 2
    else:
        precedents = cu_idx[cu_idx < o]
        st.session_state[cle] = int(precedents[-1]) if precedents.size else 0


c1, c2, c3 = st.columns([1.2, 5, 1.2])
c1.button("◀ check-up préc.", on_click=aller, args=(-1,), use_container_width=True)
c3.button("check-up suiv. ▶", on_click=aller, args=(1,), use_container_width=True)
o = c2.slider("Aujourd'hui (ligne de l'historique)", 0, len(cell) - 2, key=cle,
              help="Le modèle ne voit que l'historique jusqu'à cette ligne.")

# --- prévision en direct
hist = cell[FEATURES].iloc[: o + 1]
cibles = efc[o + 1:]
t0 = time.perf_counter()
pred_lgbm = np.asarray(sub_lgbm.predict(booster, hist, cibles), dtype=float)
duree_ms = (time.perf_counter() - t0) * 1000
pred_pente = np.asarray(sub_pente.predict(params_pente, hist, cibles), dtype=float)
soh_cu = float(hist["soh_last_cu"].iloc[-1])
futur = soh_vrai[o + 1:]

# --- chiffres clés
vrai_80 = passage_sous_80(efc, soh_vrai)
lgbm_80 = passage_sous_80(cibles, pred_lgbm)
pente_80 = passage_sous_80(cibles, pred_pente)
mae = lambda p: float(np.mean(np.abs(p - futur)))

m = st.columns(5)
m[0].metric("Aujourd'hui", f"{efc[o]:,.0f} EFC".replace(",", " "), f"dernier check-up : {soh_cu:.1f} %",
            delta_color="off")
m[1].metric("Erreur moyenne LightGBM", f"{mae(pred_lgbm):.2f} pts",
            f"{len(cibles)} prévisions en {duree_ms:.0f} ms", delta_color="off")
m[2].metric("Erreur moyenne pente", f"{mae(pred_pente):.2f} pts")
m[3].metric("Erreur « rien ne change »", f"{mae(np.full_like(futur, soh_cu)):.2f} pts")


def ecart(prevu):
    if prevu is None or vrai_80 is None or vrai_80 <= efc[o]:
        return None
    d = prevu - vrai_80
    return f"{d:+.0f} EFC ({'trop tôt, prudent' if d < 0 else 'trop tard'})"


if vrai_80 is not None and vrai_80 <= efc[o]:
    m[4].metric("Passage sous 80 %", "déjà passé", f"à {vrai_80:,.0f} EFC".replace(",", " "), delta_color="off")
else:
    m[4].metric("Fin de vie prévue (80 %)", fmt_efc(lgbm_80),
                ecart(lgbm_80) or f"réel : {fmt_efc(vrai_80)}", delta_color="off")

# --- graphique
cu_connus = cu_idx[cu_idx <= o]
escalier = pd.DataFrame({"EFC": np.r_[efc[cu_connus], efc[o]],
                         "SoH": np.r_[cell["soh_last_cu"].to_numpy(float)[cu_connus], soh_cu],
                         "courbe": "check-ups connus"})
couches = [escalier]
couches.append(pd.DataFrame({"EFC": np.r_[efc[o], cibles], "SoH": np.r_[soh_cu, pred_lgbm], "courbe": "LightGBM"}))
if montrer_pente:
    couches.append(pd.DataFrame({"EFC": np.r_[efc[o], cibles], "SoH": np.r_[soh_cu, pred_pente], "courbe": "pente"}))
if montrer_verite:
    couches.append(pd.DataFrame({"EFC": efc, "SoH": soh_vrai, "courbe": "vraie courbe"}))
data = pd.concat(couches, ignore_index=True)

couleurs = alt.Scale(domain=["check-ups connus", "LightGBM", "pente", "vraie courbe"],
                     range=["#f59e0b", "#22d3ee", "#a78bfa", "#94a3b8"])
ymin = float(min(data["SoH"].min(), SEUIL) - 2)
base = alt.Chart(data).encode(
    x=alt.X("EFC:Q", title="cycles complets équivalents (EFC)", scale=alt.Scale(domain=[0, float(efc.max())])),
    y=alt.Y("SoH:Q", title="santé (SoH, %)", scale=alt.Scale(domain=[ymin, 101])),
    color=alt.Color("courbe:N", scale=couleurs, legend=alt.Legend(orient="bottom", title=None)),
)
lignes = alt.layer(
    base.transform_filter(alt.datum.courbe == "vraie courbe").mark_line(strokeDash=[5, 4], strokeWidth=1.5),
    base.transform_filter(alt.datum.courbe == "check-ups connus").mark_line(interpolate="step-after", strokeWidth=3),
    base.transform_filter(alt.datum.courbe == "pente").mark_line(strokeWidth=3, strokeDash=[10, 5]),
    base.transform_filter(alt.datum.courbe == "LightGBM").mark_line(strokeWidth=3.5),
)
seuil = alt.Chart(pd.DataFrame({"y": [SEUIL]})).mark_rule(color="#f87171", strokeDash=[6, 3], strokeWidth=2).encode(y="y:Q")
auj = alt.Chart(pd.DataFrame({"x": [efc[o]], "t": ["aujourd'hui"]}))
aujourdhui = auj.mark_rule(color="#e5e7eb", strokeWidth=1.5).encode(x="x:Q") + \
    auj.mark_text(dy=-8, color="#e5e7eb", align="left", dx=4).encode(x="x:Q", y=alt.value(12), text="t:N")
st.altair_chart((lignes + seuil + aujourdhui).properties(height=460), use_container_width=True)

st.caption(f"Avant « aujourd'hui », le modèle ne connaît que les check-ups (escalier). "
           f"La vraie courbe n'est jamais donnée au modèle : elle sert seulement à vérifier. "
           f"Vrai passage sous 80 % : {fmt_efc(vrai_80)}. Pente : {fmt_efc(pente_80)}.")
