"""Page d'administration : tableau de bord et liste du corpus (brique 1, lecture seule)."""
import hmac
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from src.admin import ajout, integration, registre, remplacement, suppression, tableau  # noqa: E402


def rafraichir_moteur() -> None:
    """Après un ajout, un remplacement ou une suppression : le chatbot (même processus Streamlit) relit
    le graphe et l'index à la question suivante. Sans cela, il garde en mémoire l'ancien catalogue des
    noms du graphe et l'ancien index jusqu'au redémarrage de Streamlit."""
    from src.agent import graphe
    from src.retrieval import vectoriel
    graphe.catalogue.cache_clear()
    vectoriel.charger_index.cache_clear()

st.set_page_config(page_title="Administration · OriziaBot", page_icon=":material/admin_panel_settings:", layout="wide")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarNav"] {display: none;}
[data-testid="stSidebar"] {background: #E9E4DA; border-right: 1px solid #DAD3C7;}
/* Proportions : tout est en rem, donc l'interface grandit avec la largeur de l'écran (18 px sur un portable, jusqu'à 24 px sur grand écran) */
html {font-size: clamp(18px, 1.1vw, 24px) !important;}
.block-container {max-width: min(100%, 82rem); padding-top: 3rem; padding-bottom: 3rem;}
/* Onglets : titres complets, bien séparés ; passent sur deux lignes si l'écran est étroit */
[role="tablist"], [data-baseweb="tab-list"] {gap: 0.4rem 2.2rem !important; flex-wrap: wrap !important; overflow: visible !important;}
[data-testid="stTab"] {padding: 0.7rem 0.2rem;}
[data-testid="stTab"] p, [data-baseweb="tab-list"] button p {font-size: 0.95rem !important; font-weight: 500; white-space: nowrap;}
[data-testid="stSidebar"] a p {white-space: normal !important;}
[data-testid="stMetric"] {background: #FAF8F5; border: 1px solid #D3CBBD; border-radius: 12px; padding: 1.1rem 1.4rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {font-size: 1.05rem !important; color: #6B655B; white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-size: 2.6rem !important; font-weight: 600; line-height: 1.2 !important;}
[data-testid="stMetric"] {gap: 0.3rem; min-height: 7.5rem;}
[data-testid="stCaptionContainer"] p {font-size: 1rem !important; line-height: 1.5;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {font-size: 1.1rem;}
[data-testid="stWidgetLabel"] p {font-size: 1.05rem !important;}
[data-baseweb="input"] input, [data-baseweb="select"] *, textarea {font-size: 1.05rem !important;}
[data-testid="stAlert"] p {font-size: 1.05rem !important;}
[data-testid="stExpander"] summary p {font-size: 1.1rem !important;}
.stButton button p {font-size: 1.1rem !important;}
.stButton button {padding: 0.6rem 1.4rem;}
h2, h3 {font-size: 1.7rem !important;}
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
st.sidebar.page_link("pages/2_Explorer.py", label="Explorer le graphe", icon=":material/hub:")
st.title("Administration")
if not mot_de_passe:
    st.caption("Mode démonstration : aucun mot de passe défini (ajoute ADMIN_PASSWORD dans le fichier .env).")

etat = tableau.etat_du_systeme()
if not etat["Neo4j"]:
    st.error("Neo4j est injoignable. Vérifie que Docker tourne et que le conteneur est démarré.")
    st.stop()

onglet_bord, onglet_corpus, onglet_ajout, onglet_charge, onglet_maj, onglet_suppr = st.tabs(
    ["Tableau de bord", "Corpus", "Ajouter une procédure", "Charger une procédure",
     "Mettre à jour une procédure", "Supprimer une procédure"])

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
            barres = alt.Chart(noeuds).mark_bar(color="#C8683F").encode(
                x=alt.X("nombre:Q", title=None, axis=None), y=alt.Y("type:N", sort="-x", title=None))
            valeurs = barres.mark_text(align="left", dx=6, fontSize=18, color="#2F2B26").encode(text="nombre:Q")
            st.altair_chart((barres + valeurs).properties(width="container", height=380)
                            .configure_axis(labelFontSize=18, labelColor="#2F2B26", domain=False, ticks=False)
                            .configure_view(strokeWidth=0))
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

with onglet_ajout:
    st.caption("Étape 1 : réception du document. Le fichier est contrôlé puis rangé dans le dossier des documents ; "
               "il apparaît avec le statut « Non chargé ». Le chargement dans le graphe et l'index se fait dans l'onglet suivant.")
    fichier = st.file_uploader("Document de la procédure (Word ou PDF)", type=["docx", "pdf"])
    if fichier is not None:
        contenu = fichier.getvalue()
        analyse = ajout.analyser(fichier.name, contenu)
        c1, c2, c3 = st.columns(3)
        c1.metric("Référence détectée", analyse["reference"] or "—")
        c2.metric("Format", analyse["format"])
        c3.metric("Taille", f"{analyse['taille_ko']} Ko")
        for erreur in analyse["erreurs"]:
            st.error(erreur)
        if not analyse["erreurs"]:
            st.info("Le document est valide. Il sera rangé dans le dossier des documents.")
            if st.button("Enregistrer le document", type="primary"):
                try:
                    resultat = ajout.enregistrer(fichier.name, contenu)
                except Exception as erreur:  # noqa: BLE001
                    st.error(f"L'enregistrement a échoué : {erreur}")
                else:
                    st.success(f"{resultat['reference']} enregistrée ({resultat['format']}) : {resultat['fichier']}. "
                               "Statut : Non chargé.")

    st.subheader("Documents en attente de chargement")
    attente = [l for l in tableau.liste_des_procedures() if l["Statut"] == "Non chargé"]
    if attente:
        for ligne in attente:
            ligne["Étape suivante"] = ("Analyse faite : clique sur « Charger dans le graphe et l'index »"
                                       if integration.apercu(ligne["Référence"]) else
                                       "Onglet « Charger une procédure » : analyser le document")
        st.dataframe(pd.DataFrame(attente)[["Référence", "Format", "Statut", "Étape suivante"]],
                     hide_index=True, width="stretch")
        st.caption("Une procédure reste « Non chargé » tant que le bouton « Charger dans le graphe et l'index » "
                   "n'a pas été cliqué : l'analyse seule n'écrit rien dans le graphe.")
    else:
        st.caption("Aucun document en attente.")

with onglet_charge:
    st.caption("Étape 2 : le document est lu, ses relations sont extraites par le LLM, puis tu vérifies l'aperçu avant "
               "toute écriture dans le graphe et dans l'index. Les autres procédures ne sont pas modifiées.")
    if "message_chargement" in st.session_state:
        st.success(st.session_state.pop("message_chargement"))
        st.info("Relance l'application : le chatbot recharge l'index au démarrage.")
    en_attente = {l["Référence"]: l for l in tableau.liste_des_procedures() if l["Statut"] == "Non chargé"}
    if not en_attente:
        st.info("Aucun document en attente de chargement. Dépose-en un dans l'onglet « Ajouter une procédure ».")
    else:
        cible = st.selectbox("Document à charger", list(en_attente),
                             format_func=lambda r: f"{r} · {en_attente[r]['Format']}")
        apercu = integration.apercu(cible)
        if st.button("Relancer l'analyse" if apercu else "Analyser le document", type="secondary" if apercu else "primary"):
            reussi = False
            with st.status(f"Analyse de {cible}…", expanded=True) as etat_analyse:
                try:
                    integration.analyser(cible, progression=etat_analyse.write)
                    etat_analyse.update(label="Analyse terminée", state="complete")
                    reussi = True
                except Exception as erreur:  # noqa: BLE001
                    etat_analyse.update(label="L'analyse a échoué", state="error")
                    st.error(str(erreur))
            if reussi:
                st.rerun()

        if apercu:
            st.subheader(f"Aperçu du chargement de {cible}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mode de lecture", apercu["mode"])
            c2.metric("Relations à écrire", len(apercu["relations"]))
            c3.metric("Nœuds à créer", len(apercu["noeuds_nouveaux"]))
            c4.metric("Passages à indexer", apercu["passages"])
            for message in apercu["bloquants"]:
                st.error(message)
            for message in apercu["avertissements"]:
                st.warning(message)
            with st.expander(f"Relations extraites ({len(apercu['relations'])})", expanded=True):
                st.dataframe(pd.DataFrame(apercu["relations"])[["relation", "sujet", "objet"]] if apercu["relations"]
                             else pd.DataFrame(), hide_index=True, width="stretch")
            if apercu["entrantes"]:
                with st.expander(f"Relations d'autres procédures vers {cible} ({len(apercu['entrantes'])})"):
                    st.dataframe(pd.DataFrame(apercu["entrantes"])[["source", "relation", "objet"]],
                                 hide_index=True, width="stretch")
            if apercu["quarantaine"]:
                with st.expander(f"Relations non chargées : personne à valider ({len(apercu['quarantaine'])})"):
                    st.dataframe(pd.DataFrame(apercu["quarantaine"])[["relation", "personne", "raison"]],
                                 hide_index=True, width="stretch")
            with st.expander(f"Nœuds à créer ({len(apercu['noeuds_nouveaux'])}) · déjà présents : {apercu['noeuds_existants']}"):
                if apercu["noeuds_nouveaux"]:
                    st.dataframe(pd.DataFrame(apercu["noeuds_nouveaux"]), hide_index=True, width="stretch")
            with st.expander("Texte lu par le système"):
                st.text_area("Texte", apercu["texte"], height=300, disabled=True, label_visibility="collapsed")

            titre = st.text_input("Titre de la procédure", value=integration.titre_propose(cible), key=f"titre_{cible}")
            st.caption("Le titre est proposé d'après le référentiel ou le nom du fichier : corrige-le si besoin. "
                       "Il est ajouté à data/referentiel/referentiel_procedures.csv s'il n'y figure pas.")
            if st.button("Charger dans le graphe et l'index", type="primary",
                         disabled=bool(apercu["bloquants"]) or not titre.strip()):
                reussi = False
                with st.status(f"Chargement de {cible}…", expanded=True) as etat_charge:
                    try:
                        resultat = integration.charger(cible, titre, progression=etat_charge.write)
                        etat_charge.update(label="Chargement terminé", state="complete")
                        reussi = True
                    except Exception as erreur:  # noqa: BLE001
                        etat_charge.update(label="Le chargement a échoué", state="error")
                        st.error(str(erreur))
                if reussi:
                    rafraichir_moteur()
                    st.session_state["message_chargement"] = (
                        f"{cible} chargée : {resultat['relations']} relations, {resultat['noeuds_crees']} nœud(s) "
                        f"créé(s), {resultat['passages']} passages indexés. Statut : Chargée.")
                    st.rerun()

with onglet_maj:
    st.caption("Remplace le document d'une procédure déjà chargée par une nouvelle version (actualisation, nouvelle "
               "édition). Le graphe et l'index sont recalculés pour cette procédure seule ; l'ancienne version est "
               "conservée dans data/versions. Tant que tu n'as pas confirmé, rien n'est modifié.")
    if "message_maj" in st.session_state:
        st.success(st.session_state.pop("message_maj"))
        st.info("Relance l'application : le chatbot recharge l'index au démarrage.")
    chargees = {f"{l['Référence']} · {l['Titre']}": l["Référence"]
                for l in tableau.liste_des_procedures() if l["Statut"] == "Chargée"}
    choix_maj = st.selectbox("Procédure à mettre à jour", list(chargees), index=None,
                             placeholder="Choisir une procédure", key="choix_maj")
    if choix_maj:
        ref = chargees[choix_maj]
        reg_actuel = registre.lire_registre().get(ref, {})
        st.caption(f"Version en place : {reg_actuel.get('fichier', '—')} · format {reg_actuel.get('format', '—')}"
                   + (f" · remplacée le {reg_actuel['remplace_le']}" if reg_actuel.get("remplace_le") else ""))
        depose = remplacement.fichier_depose(ref)

        if depose is None:
            nouveau = st.file_uploader(f"Nouvelle version de {ref} (Word ou PDF)", type=["docx", "pdf"], key=f"up_{ref}")
            if nouveau is not None:
                contenu = nouveau.getvalue()
                controle = remplacement.controler_depot(ref, nouveau.name, contenu)
                c1, c2 = st.columns(2)
                c1.metric("Format", controle["format"])
                c2.metric("Taille", f"{controle['taille_ko']} Ko")
                for erreur in controle["erreurs"]:
                    st.error(erreur)
                if not controle["erreurs"] and st.button("Déposer la nouvelle version", type="primary"):
                    try:
                        remplacement.deposer(ref, nouveau.name, contenu)
                    except Exception as erreur:  # noqa: BLE001
                        st.error(f"Le dépôt a échoué : {erreur}")
                    else:
                        st.rerun()
        else:
            ligne_depot, ligne_annuler = st.columns([4, 1])
            ligne_depot.info(f"Nouvelle version déposée : {depose.name}")
            if ligne_annuler.button("Annuler la mise à jour"):
                remplacement.abandonner(ref)
                st.rerun()
            comparaison = remplacement.apercu(ref)
            if st.button("Relancer l'analyse" if comparaison else "Analyser la nouvelle version",
                         type="secondary" if comparaison else "primary"):
                reussi = False
                with st.status(f"Analyse de la nouvelle version de {ref}…", expanded=True) as etat_maj:
                    try:
                        remplacement.analyser(ref, progression=etat_maj.write)
                        etat_maj.update(label="Analyse terminée", state="complete")
                        reussi = True
                    except Exception as erreur:  # noqa: BLE001
                        etat_maj.update(label="L'analyse a échoué", state="error")
                        st.error(str(erreur))
                if reussi:
                    st.rerun()

            if comparaison:
                st.subheader(f"Comparaison de {ref} : version en place et nouvelle version")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Relations inchangées", comparaison["inchangees"])
                c2.metric("Relations ajoutées", len(comparaison["ajoutees"]))
                c3.metric("Relations retirées", len(comparaison["retirees"]))
                c4.metric("Passages indexés",
                          f"{comparaison['passages_avant']} → {comparaison['passages_apres']}")
                for message in comparaison["bloquants"]:
                    st.error(message)
                for message in comparaison["avertissements"]:
                    st.warning(message)
                colonnes = ["relation", "sujet", "objet"]
                with st.expander(f"Relations ajoutées ({len(comparaison['ajoutees'])})", expanded=bool(comparaison["ajoutees"])):
                    st.dataframe(pd.DataFrame(comparaison["ajoutees"], columns=colonnes), hide_index=True, width="stretch")
                with st.expander(f"Relations retirées ({len(comparaison['retirees'])})", expanded=bool(comparaison["retirees"])):
                    st.dataframe(pd.DataFrame(comparaison["retirees"], columns=colonnes), hide_index=True, width="stretch")
                if comparaison["noeuds_nouveaux"]:
                    with st.expander(f"Nœuds à créer ({len(comparaison['noeuds_nouveaux'])})"):
                        st.dataframe(pd.DataFrame(comparaison["noeuds_nouveaux"]), hide_index=True, width="stretch")
                if comparaison["noeuds_orphelins"]:
                    with st.expander(f"Nœuds qui seraient supprimés, plus rattachés à rien ({len(comparaison['noeuds_orphelins'])})"):
                        st.dataframe(pd.DataFrame(comparaison["noeuds_orphelins"]), hide_index=True, width="stretch")
                if comparaison["quarantaine"]:
                    with st.expander(f"Relations non chargées : personne à valider ({len(comparaison['quarantaine'])})"):
                        st.dataframe(pd.DataFrame(comparaison["quarantaine"])[["relation", "personne", "raison"]],
                                     hide_index=True, width="stretch")
                with st.expander("Texte lu par le système (nouvelle version)"):
                    st.text_area("Texte", comparaison["texte"], height=300, disabled=True, label_visibility="collapsed")

                st.warning("Le remplacement retire du graphe et de l'index tout ce qui venait de l'ancienne version, "
                           "puis écrit la nouvelle. L'ancienne version est archivée, pas effacée.")
                confirme_maj = st.text_input("Pour confirmer le remplacement, tape « ok »", key=f"ok_maj_{ref}")
                if st.button("Remplacer la procédure", type="primary",
                             disabled=bool(comparaison["bloquants"]) or confirme_maj.strip().lower() != "ok"):
                    reussi = False
                    with st.status(f"Remplacement de {ref}…", expanded=True) as etat_rempl:
                        try:
                            resultat = remplacement.remplacer(ref, progression=etat_rempl.write)
                            etat_rempl.update(label="Remplacement terminé", state="complete")
                            reussi = True
                        except Exception as erreur:  # noqa: BLE001
                            etat_rempl.update(label="Le remplacement a échoué", state="error")
                            st.error(str(erreur))
                    if reussi:
                        rafraichir_moteur()
                        st.session_state["message_maj"] = (
                            f"{ref} mise à jour : {resultat['relations_avant']} → {resultat['relations_apres']} relations, "
                            f"{resultat['passages']} passages indexés, {resultat['noeuds_crees']} nœud(s) créé(s). "
                            f"Ancienne version archivée dans {resultat['archive']}.")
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
        confirme = st.text_input("Pour confirmer la suppression, tape « ok »")
        if st.button("Supprimer définitivement du graphe et de l'index", type="primary",
                     disabled=confirme.strip().lower() != "ok"):
            try:
                resultat = suppression.supprimer(reference)
            except Exception as erreur:  # noqa: BLE001
                st.error(f"La suppression a échoué : {erreur}")
            else:
                rafraichir_moteur()
                st.success(f"{reference} supprimée : {resultat['noeuds_supprimes']} nœud(s) retiré(s), "
                           f"{resultat['passages_retires']} passage(s) retiré(s) de l'index. "
                           f"Document déplacé dans : {resultat['fichier_corbeille'] or 'aucun fichier'} "
                           f"({resultat['fichiers_derives']} fichier(s) dérivé(s) déplacé(s) avec lui).")
