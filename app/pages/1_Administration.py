"""Page d'administration : tableau de bord et liste du corpus (brique 1, lecture seule)."""
import hmac
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from src.admin import suppression, tableau  # noqa: E402

st.set_page_config(page_title="Administration · OriziaBot", page_icon=":material/admin_panel_settings:", layout="wide")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarNav"] {display: none;}
[data-testid="stSidebar"] {background: #E9E4DA; border-right: 1px solid #DAD3C7;}
</style>
""", unsafe_allow_html=True)

# --- accès protégé par un mot de passe (défini dans .env : ADMIN_PASSWORD=...) ---
mot_de_passe = os.getenv("ADMIN_PASSWORD", "")
if mot_de_passe and not st.session_state.get("admin_ok"):
    st.sidebar.page_link("app.py", label="Retour à OriziaBot", icon=":material/arrow_back:")
    st.title("Administration")
    saisie = st.text_input("Mot de passe administrateur", type="password")
    if saisie:
        if hmac.compare_digest(saisie, mot_de_passe):
            st.session_state.admin_ok = True
            st.rerun()
        st.error("Mot de passe incorrect.")
    st.stop()

st.sidebar.page_link("app.py", label="Retour à OriziaBot", icon=":material/arrow_back:")
st.title("Administration")
if not mot_de_passe:
    st.caption("Mode démonstration : aucun mot de passe défini (ajoute ADMIN_PASSWORD dans le fichier .env).")

etat = tableau.etat_du_systeme()
if not etat["Neo4j"]:
    st.error("Neo4j est injoignable. Vérifie que Docker tourne et que le conteneur est démarré.")
    st.stop()

onglet_bord, onglet_corpus, onglet_suppr = st.tabs(["Tableau de bord", "Corpus", "Supprimer une procédure"])

with onglet_bord:
    noeuds = pd.DataFrame(tableau.noeuds_par_type())
    lignes = tableau.liste_des_procedures()
    _, date_index = tableau.passages_par_procedure()
    nb_passages = sum(l["Passages"] for l in lignes)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Procédures dans le graphe", sum(1 for l in lignes if l["Statut"] != "Non chargé"))
    c2.metric("Nœuds", int(noeuds["nombre"].sum()) if not noeuds.empty else 0)
    c3.metric("Relations", tableau.nombre_de_relations())
    c4.metric("Passages indexés", nb_passages)
    st.caption(f"Dernière mise à jour de l'index de recherche : {date_index}")

    gauche, droite = st.columns([3, 2])
    with gauche:
        st.subheader("Nœuds par type")
        if not noeuds.empty:
            st.bar_chart(noeuds.set_index("type")["nombre"], color="#C8683F", horizontal=True, height=380)
    with droite:
        st.subheader("État du système")
        for nom, ok in etat.items():
            st.markdown(f":green[:material/check_circle:] {nom}" if ok else f":red[:material/cancel:] {nom}")

with onglet_corpus:
    lignes = tableau.liste_des_procedures()
    a_relire = [l["Référence"] for l in lignes if l["Qualité"] == "⚠ À relire"]
    if a_relire:
        st.warning(f"{len(a_relire)} procédure(s) à relire : {', '.join(a_relire)}. "
                   "Très peu de relations ont été extraites : le document est peut-être de mauvaise qualité (scan).")
    st.caption("Qualité : une procédure est signalée « À relire » si elle a moins de la moitié du nombre médian de relations.")

    colonnes = st.columns(3)
    directions = sorted({l["Direction"] for l in lignes})
    choix_direction = colonnes[0].multiselect("Direction", directions)
    choix_format = colonnes[1].multiselect("Format", sorted({l["Format"] for l in lignes}))
    choix_qualite = colonnes[2].multiselect("Qualité", sorted({l["Qualité"] for l in lignes}))

    tableau_corpus = pd.DataFrame(lignes)
    if choix_direction:
        tableau_corpus = tableau_corpus[tableau_corpus["Direction"].isin(choix_direction)]
    if choix_format:
        tableau_corpus = tableau_corpus[tableau_corpus["Format"].isin(choix_format)]
    if choix_qualite:
        tableau_corpus = tableau_corpus[tableau_corpus["Qualité"].isin(choix_qualite)]
    st.dataframe(tableau_corpus, hide_index=True, width="stretch")
    st.caption(f"{len(tableau_corpus)} procédure(s) affichée(s) sur {len(lignes)}.")
    if st.button("Actualiser", icon=":material/refresh:"):
        st.rerun()

with onglet_suppr:
    st.caption("Le document est la source de vérité : supprimer une procédure retire du graphe et de l'index "
               "tout ce qui venait d'elle seule. Le fichier est déplacé dans la corbeille, pas effacé.")
    lignes = tableau.liste_des_procedures()
    options = {f"{l['Référence']} · {l['Titre']}": l["Référence"] for l in lignes}
    choix = st.selectbox("Procédure à supprimer", list(options), index=None, placeholder="Choisir une procédure")

    if choix:
        reference = options[choix]
        info = suppression.apercu(reference)
        st.subheader(f"Impact de la suppression de {reference}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Relations supprimées", info["relations_supprimees"])
        c2.metric("Relations conservées (partagées)", info["relations_conservees"])
        c3.metric("Nœuds supprimés", len(info["noeuds_orphelins"]))
        c4.metric("Passages retirés de l'index", info["passages"])
        if info["noeuds_orphelins"]:
            with st.expander("Nœuds qui n'auraient plus aucune relation"):
                st.dataframe(pd.DataFrame(info["noeuds_orphelins"]), hide_index=True, width="stretch")
        st.caption(f"Document : {info['fichier'] or 'aucun fichier enregistré'}")

        st.warning("Après suppression, OriziaBot ne pourra plus répondre à partir de cette procédure.")
        confirme = st.text_input(f"Pour confirmer, tape la référence « {reference} »")
        if st.button("Supprimer définitivement du graphe et de l'index", type="primary",
                     disabled=confirme.strip().upper() != reference):
            try:
                resultat = suppression.supprimer(reference)
            except Exception as erreur:  # noqa: BLE001
                st.error(f"La suppression a échoué : {erreur}")
            else:
                st.success(f"{reference} supprimée : {resultat['noeuds_supprimes']} nœud(s) retiré(s), "
                           f"{resultat['passages_retires']} passage(s) retiré(s) de l'index. "
                           f"Document déplacé dans : {resultat['fichier_corbeille'] or 'aucun fichier'}.")
                st.info("Relance l'application (ou clique sur Actualiser) : le chatbot recharge l'index au démarrage.")
