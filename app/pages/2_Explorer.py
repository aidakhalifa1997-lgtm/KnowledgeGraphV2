"""Explorer le graphe : on choisit un type de nœud, puis un nœud, et le graphe se recentre sur lui (profondeur 1).

Les voisins affichés sont plafonnés pour que le graphe reste lisible ; le plafond se règle avec le curseur.
Cliquer sur « Recentrer » à côté d'un voisin déplace la vue sur ce voisin.
"""
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from src.admin.neo import requete  # noqa: E402

st.set_page_config(page_title="Explorer le graphe · OriziaBot", page_icon=":material/hub:", layout="wide")

COULEURS = {"Procedure": "#C8683F", "Personne": "#C9A66B", "Acteur": "#B39A8C", "Direction": "#7F95A3",
            "Domaine": "#A8A08F", "Outil": "#B5838D", "Projet": "#8FA37E"}
CLES = {"Procedure": "reference", "Personne": "nom", "Acteur": "nom", "Direction": "nom",
        "Domaine": "nom", "Outil": "nom", "Projet": "code"}
LIBELLES = {"Procedure": "Procédure", "Personne": "Personne", "Acteur": "Acteur", "Direction": "Direction",
            "Domaine": "Domaine", "Outil": "Outil", "Projet": "Projet"}

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarNav"] {display: none;}
[data-testid="stSidebar"] {background: #E9E4DA; border-right: 1px solid #DAD3C7;}
html {font-size: clamp(18px, 1.1vw, 24px) !important;}
.block-container {max-width: min(100%, 82rem); padding-top: 3rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] a p {white-space: normal !important;}
[data-testid="stMetric"] {background: #FAF8F5; border: 1px solid #D3CBBD; border-radius: 12px; padding: 1.1rem 1.4rem; gap: 0.3rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {font-size: 1.05rem !important; color: #6B655B;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-size: 2.2rem !important; font-weight: 600; line-height: 1.2 !important;}
[data-testid="stCaptionContainer"] p {font-size: 1rem !important;}
[data-testid="stMarkdownContainer"] p {font-size: 1.1rem;}
[data-testid="stWidgetLabel"] p {font-size: 1.05rem !important;}
[data-baseweb="select"] * {font-size: 1.05rem !important;}
[data-testid="stAlert"] p {font-size: 1.05rem !important;}
.stButton button p {font-size: 1.05rem !important;}
h2, h3 {font-size: 1.7rem !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def liste_des_noeuds(type_: str) -> list[dict]:
    cle = CLES[type_]
    return requete(f"MATCH (n:{type_}) RETURN n.{cle} AS cle, coalesce(n.titre, n.libelle, n.description, '') AS detail "
                   "ORDER BY cle")


def voisins(type_: str, cle_noeud: str) -> list[dict]:
    """Tout ce qui est relié directement au nœud, avec le sens et les sources de la relation."""
    cle = CLES[type_]
    return requete(
        f"""
        MATCH (c:{type_} {{{cle}: $cle}})-[r]-(x)
        RETURN type(r) AS relation, startNode(r) = c AS sortant, coalesce(r.sources, []) AS sources,
               labels(x)[0] AS type,
               CASE labels(x)[0] WHEN 'Procedure' THEN x.reference WHEN 'Projet' THEN x.code ELSE x.nom END AS cle,
               coalesce(x.titre, x.description, x.libelle, '') AS detail
        """, cle=cle_noeud)


def plafonner(lignes: list[dict], maximum: int) -> list[dict]:
    """Garde au plus `maximum` voisins en répartissant sur les types de relation, pour que la vue reste variée."""
    groupes: dict = {}
    for l in sorted(lignes, key=lambda l: (l["relation"], l["cle"] or "")):
        groupes.setdefault((l["relation"], l["sortant"]), []).append(l)
    gardes = []
    while len(gardes) < maximum and any(groupes.values()):
        for g in groupes.values():
            if g and len(gardes) < maximum:
                gardes.append(g.pop(0))
    return gardes


def dessiner(type_: str, cle: str, detail: str, lignes: list[dict], noms_des_relations: bool) -> str:
    """Étoile : le nœud choisi au centre, ses voisins sur une ellipse (positions fixes, donc lisible et stable).
    Plusieurs relations entre les deux mêmes nœuds sont regroupées sur une seule flèche."""
    net = Network(height="640px", width="100%", directed=True, bgcolor="#FAF8F5", font_color="#2F2B26",
                  cdn_resources="in_line")
    net.toggle_physics(False)
    centre = f"{type_}:{cle}"
    net.add_node(centre, label=str(cle), title=detail or str(cle), color=COULEURS[type_], size=40,
                 font={"size": 22, "bold": True}, x=0, y=0)
    fleches: dict = {}                       # (voisin, sens) -> {"relations": [...], "sources": [...], "ligne": ...}
    for l in sorted(lignes, key=lambda l: (l["relation"], l["type"], str(l["cle"]))):
        f = fleches.setdefault((f"{l['type']}:{l['cle']}", l["sortant"]), {"relations": [], "sources": [], "ligne": l})
        f["relations"].append(l["relation"])
        f["sources"] += [x for x in (l["sources"] or []) if x not in f["sources"]]
    voisins_dessines = sorted({k[0] for k in fleches}, key=lambda v: (fleches_par_voisin(fleches, v), v))
    n = len(voisins_dessines)
    for i, v in enumerate(voisins_dessines):
        l = next(f["ligne"] for (nom, _), f in fleches.items() if nom == v)
        angle = 2 * math.pi * i / n - math.pi / 2
        net.add_node(v, label=str(l["cle"]), title=l["detail"] or str(l["cle"]),
                     color=COULEURS.get(l["type"], "#999"), size=26, font={"size": 18},
                     x=round(400 * math.cos(angle)), y=round(250 * math.sin(angle)))
    for (v, sortant), f in fleches.items():
        debut, fin = (centre, v) if sortant else (v, centre)
        net.add_edge(debut, fin, label="\n".join(f["relations"]) if noms_des_relations else "",
                     title="\n".join(f["relations"]) + "\nSource : " + ", ".join(f["sources"] or ["—"]),
                     font={"size": 14, "background": "#FAF8F5", "strokeWidth": 0}, color="#C9B8A8")
    return net.generate_html()


def fleches_par_voisin(fleches: dict, voisin: str) -> str:
    """Clé de tri : les voisins reliés par la même relation sont placés côte à côte."""
    return min(r for (nom, _), f in fleches.items() if nom == voisin for r in f["relations"])


def recentrer(type_: str, cle: str) -> None:
    st.session_state["exp_type"] = type_
    st.session_state[f"exp_noeud_{type_}"] = cle


with st.sidebar:
    st.page_link("app.py", label="Retour à OriziaBot", icon=":material/arrow_back:")
    st.page_link("pages/1_Administration.py", label="Administration", icon=":material/admin_panel_settings:")

st.title("Explorer le graphe")
st.caption("Choisis un type de nœud puis un nœud : le graphe se recentre sur lui avec ses voisins directs "
           "(profondeur 1). Survole un nœud ou une relation pour voir le détail et les procédures sources.")

c_type, c_noeud, c_max = st.columns([1, 2, 1])
type_ = c_type.selectbox("Type de nœud", list(CLES), format_func=lambda t: LIBELLES[t], key="exp_type")
noeuds = liste_des_noeuds(type_)
if not noeuds:
    st.info(f"Aucun nœud de type « {LIBELLES[type_]} » dans le graphe.")
    st.stop()
details = {n["cle"]: n["detail"] for n in noeuds}
cle = c_noeud.selectbox("Nœud", list(details), key=f"exp_noeud_{type_}",
                        format_func=lambda c: f"{c} · {details[c]}" if details[c] else str(c))
maximum = c_max.slider("Voisins affichés (maximum)", 5, 60, 25, step=5)

tous = voisins(type_, cle)
affiches = plafonner(tous, maximum)

m1, m2, m3 = st.columns(3)
m1.metric("Relations directes", len(tous))
m2.metric("Voisins affichés", len(affiches))
m3.metric("Types de relation", len({l["relation"] for l in tous}))
if len(tous) > len(affiches):
    st.warning(f"{len(tous) - len(affiches)} voisin(s) ne sont pas dessinés pour garder le graphe lisible "
               "(augmente le maximum pour en voir plus). Ils figurent tous dans le tableau ci-dessous.")

st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {LIBELLES[t]}" for t, c in COULEURS.items()),
            unsafe_allow_html=True)
nb_voisins = len({(l["type"], l["cle"]) for l in affiches})
noms = st.toggle("Afficher le nom des relations sur le graphe", value=nb_voisins <= 12,
                 help="Au-delà d'une douzaine de voisins les noms se chevauchent : ils restent visibles au survol "
                      "d'une flèche et dans le tableau.")
components.html(dessiner(type_, cle, details[cle], affiches, noms), height=660)

st.subheader("Voisins directs")
if tous:
    tableau = pd.DataFrame([{"Relation": l["relation"], "Sens": "→" if l["sortant"] else "←",
                             "Type": LIBELLES.get(l["type"], l["type"]), "Voisin": l["cle"],
                             "Détail": l["detail"], "Sources": ", ".join(l["sources"] or [])} for l in tous])
    st.dataframe(tableau.sort_values(["Relation", "Voisin"]), hide_index=True, width="stretch")
    st.caption("Sens : → le nœud choisi est le sujet de la relation ; ← il en est l'objet.")
    voisins_uniques = {(l["type"], l["cle"]): l for l in affiches}
    choix = st.selectbox("Recentrer la vue sur un voisin affiché", list(voisins_uniques), index=None,
                         placeholder="Choisir un voisin",
                         format_func=lambda k: f"{LIBELLES.get(k[0], k[0])} · {k[1]}")
    if choix:
        st.button(f"Recentrer sur {choix[1]}", on_click=recentrer, args=choix, type="primary")
else:
    st.info("Ce nœud n'a aucune relation.")
