"""C7 — Démo animée de l'oral : une batterie de test prédite au fil de sa vie.

Batterie choisie représentative, pas flatteuse : son erreur médiane sur la date du passage à 80 %
(56 EFC pour le LightGBM, 210 pour la pente, d'après figures/rul_par_origine.csv) est proche de la médiane
de toutes les batteries (52 et 190). Le modèle est entraîné sur les 4 autres plis : la batterie n'est jamais vue.
Pour 9 origines réparties de sa naissance au passage sous 80 %, on prédit le SoH sur une grille d'EFC futurs
(tous les 20 EFC, jusqu'à 1600 EFC après l'origine) avec le LightGBM (recette 04_lgbm.py) et la pente (pente.py),
et on lit le premier passage sous 80 %. Même méthode que 30_c_rul.py.
L'entraînement nécessite la garde « if __name__ == '__main__' » dans 04_lgbm.py.

Sorties :
  figures/demo_batterie.json : vraie courbe soh_pct, points de CU, prévisions par origine ;
  figures/demo_batterie.html : page animée autonome pour la démo de l'oral, à ouvrir dans un navigateur
  (sans réseau). Flèches ← → pour changer d'étape, espace pour pause ou lecture.
`python exploration/32_c_demo.py --page` refait seulement la page à partir du JSON, sans entraînement.

Résultats (samedi 5 décembre, cell_0e8dfbdc073358fd, domaine 4f3c, passage réel sous 80 % à 868 EFC ;
passage prévu, en EFC) :
  origine     2    113    218    322    434    546    650    755    867
  LightGBM  162    793    798    882    774    806    850    915    887
  pente       —    593    818   1102   1094   1086   1050   1015    887
Avec un seul CU, le LightGBM se trompe beaucoup (706 EFC trop tôt) ; ensuite il reste à 14–94 EFC de la vraie date,
alors que la pente l'annonce jusqu'à 234 EFC trop tard (et 275 trop tôt au début).
La dernière origine, presque sur le passage, n'est pas montrée dans la démo.
"""
import importlib
import json
import sys

import numpy as np
from validation import ROOT, FEATURES, load_train, make_folds

OUT = ROOT / "exploration" / "figures"
OUT.mkdir(exist_ok=True)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
CELL = ARGS[0] if ARGS else "cell_0e8dfbdc073358fd"
SEUIL, PAS, PORTEE, N_ORIGINES = 80.0, 20.0, 1600.0, 9
XMAX = 1300              # fin de l'axe de la démo (EFC)
FACTEUR_PRUDENT = 0.44   # C5 : retenir 44 % de la vie restante prédite pour n'être en retard que 5 % du temps


def premier_passage(grid, pred):
    sous = np.flatnonzero(np.asarray(pred) < SEUIL)
    return float(grid[sous[0]]) if sous.size else None


def exporter():
    """Entraîne sans la batterie, prédit depuis 9 origines, écrit figures/demo_batterie.json."""
    import pente
    lgbm = importlib.import_module("04_lgbm")   # importé ici : --page n'en a pas besoin
    df = load_train()
    folds = make_folds(df)
    k = folds[CELL]
    train = df[~df["cell_id"].isin(folds.index[folds == k])]
    m_lgbm, m_pente = lgbm.fit_lgbm(train), pente.fit(train)

    g = df[df["cell_id"] == CELL].sort_values("point_index").reset_index(drop=True)
    efc, soh = g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float)
    efc80 = efc[np.flatnonzero(soh < SEUIL)[0]]
    hist = g[FEATURES]
    cu = g.drop_duplicates(["EFC_last_cu", "soh_last_cu"])[["EFC_last_cu", "soh_last_cu"]].to_numpy(float)

    # origines du protocole serveur (une ligne sur 8), tant que le dernier CU est au-dessus de 80 %
    origines = [o for o in range(0, len(g), 8) if efc[o] < efc80 and g["soh_last_cu"].iloc[o] >= SEUIL]
    choix = np.unique(np.linspace(0, len(origines) - 1, N_ORIGINES).round().astype(int))
    etapes = []
    for i in choix:
        o = origines[i]
        h = hist.iloc[: o + 1]
        grid = efc[o] + np.arange(PAS, PORTEE + PAS, PAS)
        p_l = np.asarray(lgbm.predict_lgbm(m_lgbm, h, grid), float)
        p_p = np.asarray(pente.predict(m_pente, h, grid), float)
        etapes.append({"o": round(efc[o], 1), "cu": round(float(h["EFC_last_cu"].iloc[-1]), 1),
                       "l": [round(v, 2) for v in p_l], "p": [round(v, 2) for v in p_p],
                       "cl": premier_passage(grid, p_l), "cp": premier_passage(grid, p_p)})
        print(f"origine {efc[o]:6.0f} EFC : passage prévu LightGBM {etapes[-1]['cl']}, pente {etapes[-1]['cp']} "
              f"(réel {efc80:.0f})", flush=True)

    pas_courbe = max(1, len(g) // 120)
    out = {"cell": CELL, "dom": g["domain_id"].iloc[0][-4:], "efc80": round(efc80, 1),
           "true": [[round(a, 1), round(b, 2)] for a, b in zip(efc[::pas_courbe], soh[::pas_courbe])],
           "cu": [[round(a, 1), round(b, 2)] for a, b in cu], "frames": etapes}
    (OUT / "demo_batterie.json").write_text(json.dumps(out))
    print(f"écrit : {OUT / 'demo_batterie.json'}")


def page():
    """Page autonome figures/demo_batterie.html, construite à partir du JSON."""
    d = json.loads((OUT / "demo_batterie.json").read_text())
    etapes = []
    for f in d["frames"]:
        if f["o"] > d["efc80"] - 50:   # origine presque sur le passage : rien à montrer
            continue
        garde = [(f["o"] + PAS * (i + 1), l, p) for i, (l, p) in enumerate(zip(f["l"], f["p"]))
                 if i % 2 == 1 and f["o"] + PAS * (i + 1) <= XMAX]   # un point sur deux : tous les 40 EFC
        etapes.append({"o": round(f["o"]), "c": round(f["cu"]), "x": [round(x) for x, _, _ in garde],
                       "l": [round(l * 10) for _, l, _ in garde], "p": [round(p * 10) for _, _, p in garde],
                       "cl": round(f["cl"]) if f["cl"] else None, "cp": round(f["cp"]) if f["cp"] else None})
    data = {"t": [[round(a), round(b * 10)] for a, b in d["true"] if a <= XMAX],
            "u": [[round(a), round(b * 10)] for a, b in d["cu"]], "e": round(d["efc80"]),
            "k": FACTEUR_PRUDENT, "f": etapes}
    sous_titre = (f"Batterie de test {d['cell']} (domaine {d['dom']}), absente de l’entraînement, choisie typique : "
                  "son erreur sur la date est proche de la médiane des 126 batteries de test.")
    html = PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__SOUS_TITRE__", sous_titre)
    (OUT / "demo_batterie.html").write_text(html, encoding="utf-8")
    print(f"écrit : {OUT / 'demo_batterie.html'}")


PAGE = r"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>Démo — prévision du SoH d'une batterie</title>
<style>
html,body{margin:0;background:#FBFBF8;font-family:"Segoe UI",system-ui,-apple-system,Arial,sans-serif;color:#10201C}
.wrap{max-width:1664px;margin:24px auto;padding:0 24px}
h1{font-size:40px;margin:0 0 4px}
.sub{font-size:22px;color:#4A5568;margin:0 0 16px}
.ctl{display:flex;gap:12px;align-items:center;margin-top:8px;font-size:20px;color:#4A5568}
button{font:inherit;font-size:20px;padding:8px 18px;border:2px solid #1F6E1F;border-radius:8px;background:#fff;color:#1F6E1F;cursor:pointer}
svg{display:block;width:100%;height:auto}
.a{font-size:24px;fill:#4A5568}
.k{font-size:24px;fill:#4A5568}
.v{font-size:44px;font-weight:700}
.h{font-size:30px;font-weight:700;fill:#10201C}
.d{stroke-dasharray:1;stroke-dashoffset:1;animation:dr 1100ms ease-out forwards}
@keyframes dr{to{stroke-dashoffset:0}}
.f{animation:fi 500ms ease-out both}
@keyframes fi{from{opacity:0}to{opacity:1}}
</style></head><body>
<div class="wrap">
<h1>Une batterie jamais vue, prédite au fil de sa vie</h1>
<p class="sub">__SOUS_TITRE__</p>
<svg id="s" viewBox="0 0 1664 672" xmlns="http://www.w3.org/2000/svg">
<defs><clipPath id="cp"><rect x="96" y="20" width="1064" height="552"/></clipPath></defs>
<g id="ax"></g><g id="fx" clip-path="url(#cp)"></g><g id="pn"></g>
</svg>
<div class="ctl"><button id="bp">◀ Précédent</button><button id="bl">⏸ Pause</button><button id="bn">Suivant ▶</button>
<span>Clavier : ← → pour changer d’étape, espace pour pause ou lecture.</span></div>
</div>
<script>
const D=__DATA__;
const L=96,R=1160,T=20,B=572,X=x=>L+(R-L)*x/1300,Y=y=>B-(B-T)*(y/10-55)/45;
const NS="http://www.w3.org/2000/svg";
function el(p,n,a,t){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;p.appendChild(e);return e}
function path(pts){return pts.map((q,i)=>(i?"L":"M")+X(q[0]).toFixed(1)+" "+Y(q[1]).toFixed(1)).join("")}
function fr(n){return Math.round(n).toLocaleString("fr-FR")}
const ax=document.getElementById("ax"),fx=document.getElementById("fx"),pn=document.getElementById("pn");
for(const y of [60,70,80,90,100]){el(ax,"line",{x1:L,x2:R,y1:Y(y*10),y2:Y(y*10),stroke:"#E3E8E6","stroke-width":2});el(ax,"text",{x:L-14,y:Y(y*10)+8,"text-anchor":"end",class:"a"},y+" %")}
for(const x of [0,250,500,750,1000,1250]){el(ax,"text",{x:X(x),y:B+38,"text-anchor":"middle",class:"a"},fr(x))}
el(ax,"text",{x:R,y:B+76,"text-anchor":"end",class:"a"},"cycles complets équivalents (EFC)");
el(ax,"text",{x:L,y:B+76,class:"a"},"pointillés : la vraie courbe, cachée au modèle");
const PX=1214,KP=Math.round(D.k*100);
function show(i){
 const f=D.f[i];fx.innerHTML="";pn.innerHTML="";
 const past=D.t.filter(q=>q[0]<=f.c);
 el(fx,"rect",{x:X(f.o),y:T,width:R-X(f.o),height:B-T,fill:"#F2F6F4"});
 el(fx,"line",{x1:L,x2:R,y1:Y(800),y2:Y(800),stroke:"#B8412C","stroke-width":3,"stroke-dasharray":"10 8"});
 el(fx,"text",{x:L+12,y:Y(800)-14,class:"a",style:"fill:#B8412C"},"seuil 80 % : remplacement");
 el(fx,"path",{d:path(D.t),fill:"none",stroke:"#B5C1BD","stroke-width":3,"stroke-dasharray":"4 8"});
 el(fx,"path",{d:path(past),fill:"none",stroke:"#10201C","stroke-width":5,"stroke-linejoin":"round"});
 for(const u of D.u)if(u[0]<=f.c)el(fx,"circle",{cx:X(u[0]),cy:Y(u[1]),r:7,fill:"#10201C"});
 el(fx,"line",{x1:X(f.o),x2:X(f.o),y1:T,y2:B,stroke:"#10201C","stroke-width":2,"stroke-dasharray":"2 6"});
 const s0=[f.o,D.u.filter(u=>u[0]<=f.c).pop()[1]];
 el(fx,"path",{d:path([s0].concat(f.x.map((x,k)=>[x,f.p[k]]))),fill:"none",stroke:"#8A9A94","stroke-width":5,class:"d",pathLength:1});
 el(fx,"path",{d:path([s0].concat(f.x.map((x,k)=>[x,f.l[k]]))),fill:"none",stroke:"#1F6E1F","stroke-width":7,class:"d",pathLength:1,"stroke-linejoin":"round"});
 const pr=f.cl!=null?f.o+D.k*(f.cl-f.o):null;
 el(fx,"path",{d:`M${X(D.e)} ${Y(800)-14}l12 14l-12 14l-12-14z`,fill:"#10201C",class:"f"});
 if(f.cp!=null)el(fx,"circle",{cx:X(f.cp),cy:Y(800),r:12,fill:"#8A9A94",class:"f",style:"animation-delay:900ms"});
 if(f.cl!=null)el(fx,"circle",{cx:X(f.cl),cy:Y(800),r:13,fill:"#1F6E1F",stroke:"#fff","stroke-width":3,class:"f",style:"animation-delay:1000ms"});
 if(pr!=null)el(fx,"path",{d:`M${X(pr)} ${Y(800)+4}l-14 26h28z`,fill:"#C98A00",class:"f",style:"animation-delay:1200ms"});
 el(fx,"text",{x:X(f.o)+10,y:T+34,class:"a",style:"fill:#10201C"},"aujourd’hui");
 const tr=D.e-f.o;let y=40;
 el(pn,"text",{x:PX,y:y,class:"h"},"Aujourd’hui : "+fr(f.o)+" EFC");y+=70;
 const row=(lab,val,col,sub,ic)=>{el(pn,"path",{d:ic(PX+12,y-9),fill:col});el(pn,"text",{x:PX+34,y:y,class:"k"},lab);el(pn,"text",{x:PX,y:y+48,class:"v",style:"fill:"+col},val);if(sub)el(pn,"text",{x:PX,y:y+84,class:"k"},sub);y+=sub?130:96};
 const DI=(x,y)=>`M${x} ${y-12}l12 12l-12 12l-12-12z`,CI=(x,y)=>`M${x-11} ${y}a11 11 0 1 0 22 0a11 11 0 1 0-22 0`,TR=(x,y)=>`M${x} ${y-12}l13 23h-26z`;
 row("Passage réel sous 80 %","dans "+fr(tr)+" EFC","#10201C","",DI);
 const dl=f.cl!=null?f.cl-D.e:null,dp=f.cp!=null?f.cp-D.e:null;
 const ec=d=>d==null?"aucun passage prévu":(Math.abs(d)<10?"pile à l’heure":fr(Math.abs(d))+" EFC "+(d<0?"trop tôt":"trop tard"));
 row("Prévu par le LightGBM",f.cl!=null?"dans "+fr(f.cl-f.o)+" EFC":"—","#1F6E1F",ec(dl),CI);
 row("Prévu par la pente",f.cp!=null?"dans "+fr(f.cp-f.o)+" EFC":"au-delà","#6B7A75",ec(dp),CI);
 row("Date prudente ("+KP+" %)",pr!=null?"dans "+fr(pr-f.o)+" EFC":"—","#A87200",pr!=null&&pr<=D.e?"encore avant le seuil réel":"",TR);
 el(pn,"text",{x:PX,y:640,class:"k"},"Check-up "+D.u.filter(u=>u[0]<=f.c).length+" sur "+D.u.length+" · étape "+(i+1)+"/"+D.f.length);
}
let i=0,run=true;show(0);
const go=d=>{i=(i+d+D.f.length)%D.f.length;show(i)};
const bl=document.getElementById("bl");
const tog=()=>{run=!run;bl.textContent=run?"⏸ Pause":"▶ Lecture"};
const pause=()=>{if(run)tog()};
setInterval(()=>{if(run)go(1)},3400);
document.getElementById("bp").onclick=()=>{pause();go(-1)};
document.getElementById("bn").onclick=()=>{pause();go(1)};
bl.onclick=tog;
document.addEventListener("keydown",e=>{if(e.key==="ArrowRight"){pause();go(1)}else if(e.key==="ArrowLeft"){pause();go(-1)}else if(e.key===" "){e.preventDefault();tog()}});
</script>
</body></html>
"""


if __name__ == "__main__":
    if "--page" not in sys.argv:
        exporter()
    page()
