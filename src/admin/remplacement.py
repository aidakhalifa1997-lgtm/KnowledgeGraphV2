"""Mise à jour d'une procédure : remplacement de son document par une nouvelle version (brique 3c).

Principe : le document est la source de vérité. Remplacer une procédure, c'est retirer du graphe et de l'index ce qui
venait de l'ancienne version, puis y écrire ce qui vient de la nouvelle, en une seule opération contrôlée.

Quatre temps, séparés par la validation de l'administratrice :
  1. deposer()   : la nouvelle version est rangée à part, dans data/mises_a_jour/<réf>/. Rien n'est modifié ailleurs.
  2. analyser()  : le LLM extrait les relations de la nouvelle version (même fonction que pour un nouveau document).
  3. apercu()    : comparaison avec la version en place (relations ajoutées / retirées / inchangées, passages).
  4. remplacer() : écriture dans l'index, déplacement des fichiers, puis Neo4j (UNE transaction).
                   Si une étape échoue, tout est remis comme avant.

L'ancienne version n'est jamais effacée : elle est conservée dans data/versions/<réf>/<date>/ avec ses fichiers calculés.
Les relations qui viennent d'AUTRES procédures (ex. IT-01 « complète » IT-02) ne sont pas touchées.
"""
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from src.admin import integration, registre, suppression
from src.admin.ajout import MOTIF_REFERENCE, TAILLE_MAX_MO, _nom_sur
from src.admin.neo import ecrire, requete
from src.admin.tableau import SEUIL_QUALITE

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_MAJ = RACINE / "data" / "mises_a_jour"
DOSSIER_VERSIONS = RACINE / "data" / "versions"
DOSSIER_DOCUMENTS = registre.DOSSIER_DOCUMENTS
DOSSIER_TEXTES = integration.DOSSIER_TEXTES
DOSSIER_JSON = integration.DOSSIER_JSON


# ---------------------------------------------------------------- outils

def _dossier(reference: str) -> Path:
    return DOSSIER_MAJ / reference


def fichier_depose(reference: str):
    """Nouvelle version en attente pour cette procédure, ou None."""
    dossier = _dossier(reference)
    if not dossier.exists():
        return None
    trouves = [f for f in dossier.iterdir() if f.suffix.lower() in (".docx", ".pdf")]
    return trouves[0] if trouves else None


def _lire_json_depose(reference: str):
    """Résultat d'extraction de la nouvelle version, ou None s'il n'existe pas ou ne correspond plus au fichier."""
    chemin = _dossier(reference) / f"{reference}.json"
    depose = fichier_depose(reference)
    if depose is None or not chemin.exists():
        return None
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    return donnees if donnees.get("empreinte") == integration._empreinte(depose) else None


def _titre_actuel(reference: str) -> str:
    lignes = requete("MATCH (p:Procedure {reference: $ref}) RETURN p.titre AS titre", ref=reference)
    return (lignes[0]["titre"] if lignes else "") or integration.titre_propose(reference)


@contextmanager
def _avec_la_nouvelle_analyse(reference: str):
    """Le pipeline existant (chargement.preparer) lit toutes les analyses dans data/extracted/json.
    On lui présente un dossier temporaire où l'analyse de cette procédure est celle de la NOUVELLE version ;
    les vrais fichiers ne sont pas touchés."""
    from src.graph import chargement
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in chargement.DOSSIER_JSON.glob("*.json"):
            if f.stem != reference:
                shutil.copy(f, tmp / f.name)
        shutil.copy(_dossier(reference) / f"{reference}.json", tmp / f"{reference}.json")
        origine = chargement.DOSSIER_JSON
        chargement.DOSSIER_JSON = tmp
        try:
            yield
        finally:
            chargement.DOSSIER_JSON = origine


# ---------------------------------------------------------------- temps 1 : dépôt

def controler_depot(reference: str, nom_fichier: str, contenu: bytes) -> dict:
    """Contrôle la nouvelle version avant dépôt. Ne modifie rien. Retourne les erreurs bloquantes."""
    nom = _nom_sur(nom_fichier)
    extension = Path(nom).suffix.lower()
    erreurs = []
    if extension not in (".docx", ".pdf"):
        erreurs.append("Format non pris en charge : seuls les fichiers Word (.docx) et PDF sont acceptés.")
    if len(contenu) == 0:
        erreurs.append("Le fichier est vide.")
    elif len(contenu) > TAILLE_MAX_MO * 1024 * 1024:
        erreurs.append(f"Le fichier dépasse {TAILLE_MAX_MO} Mo.")
    if extension == ".pdf" and contenu[:4] != b"%PDF":
        erreurs.append("Ce fichier n'est pas un PDF valide.")
    if extension == ".docx" and contenu[:2] != b"PK":
        erreurs.append("Ce fichier n'est pas un document Word valide.")

    trouve = MOTIF_REFERENCE.search(nom.upper())
    detectee = trouve.group(1) if trouve else ""
    if not detectee:
        erreurs.append("Aucune référence détectée dans le nom du fichier : il doit commencer par la référence "
                       f"de la procédure, par exemple « {reference}_nouvelle_version.docx ».")
    elif detectee != reference:
        erreurs.append(f"Le fichier porte la référence {detectee}, mais la procédure à mettre à jour est {reference}.")

    entree = registre.lire_registre().get(reference, {})
    actuel = RACINE / entree["fichier"] if entree.get("fichier_present") and entree.get("fichier") else None
    if actuel is not None and actuel.exists() and contenu and \
            hashlib.sha256(contenu).hexdigest()[:16] == integration._empreinte(actuel):
        erreurs.append("Ce fichier est identique à la version actuellement en place : il n'y a rien à mettre à jour.")
    existant = DOSSIER_DOCUMENTS / nom
    if existant.exists() and (actuel is None or existant.resolve() != actuel.resolve()):
        erreurs.append(f"Un autre fichier nommé {nom} existe déjà dans le dossier des documents.")
    return {"nom": nom, "format": registre.format_du_fichier(Path(nom)) if extension in (".docx", ".pdf") else "—",
            "taille_ko": round(len(contenu) / 1024, 1), "erreurs": erreurs}


def deposer(reference: str, nom_fichier: str, contenu: bytes) -> dict:
    """Range la nouvelle version dans data/mises_a_jour/<réf>/ (remplace un éventuel dépôt précédent)."""
    if not integration._deja_chargee(reference):
        raise ValueError(f"{reference} n'est pas chargée dans le graphe : utilise « Ajouter » puis « Charger ».")
    controle = controler_depot(reference, nom_fichier, contenu)
    if controle["erreurs"]:
        raise ValueError(" ".join(controle["erreurs"]))
    abandonner(reference)
    _dossier(reference).mkdir(parents=True, exist_ok=True)
    (_dossier(reference) / controle["nom"]).write_bytes(contenu)
    return {"reference": reference, "fichier": controle["nom"], "format": controle["format"]}


def abandonner(reference: str) -> None:
    """Annule la mise à jour en cours : supprime la nouvelle version déposée et son analyse (rien d'autre)."""
    shutil.rmtree(_dossier(reference), ignore_errors=True)


# ---------------------------------------------------------------- temps 2 : analyse

def analyser(reference: str, progression=print) -> dict:
    depose = fichier_depose(reference)
    if depose is None:
        raise ValueError("Aucune nouvelle version déposée pour cette procédure.")
    for ancien in (_dossier(reference) / f"{reference}.json", _dossier(reference) / f"{reference}.txt"):
        ancien.unlink(missing_ok=True)
    # le « fichier » enregistré est l'emplacement FINAL du document : c'est là qu'il sera rangé
    return integration.extraire_document(depose, reference, (DOSSIER_DOCUMENTS / depose.name).relative_to(RACINE).as_posix(),
                                         _dossier(reference), _dossier(reference), progression)


# ---------------------------------------------------------------- temps 3 : comparaison

_RELATIONS_ACTUELLES = (
    "MATCH (a)-[r]->(b) WHERE $ref IN coalesce(r.sources, []) "
    "RETURN type(r) AS relation, coalesce(a.reference, a.nom, a.code) AS sujet, "
    "coalesce(b.reference, b.nom, b.code) AS objet")


def _passages_actuels(reference: str) -> int:
    if not integration.FICHIER_PASSAGES.exists():
        return 0
    passages = json.loads(integration.FICHIER_PASSAGES.read_text(encoding="utf-8"))
    return sum(1 for p in passages if p.get("reference") == reference)


def apercu(reference: str):
    """Compare la version en place et la nouvelle. Retourne None si la nouvelle version n'a pas été analysée.
    Ne modifie rien."""
    donnees = _lire_json_depose(reference)
    if donnees is None:
        return None
    from src.graph import chargement
    from src.retrieval.indexation import decouper

    with _avec_la_nouvelle_analyse(reference):
        p = chargement.preparer()
    plan = integration._plan(p, reference)

    cle = lambda r: (r["relation"], r["sujet"], r["objet"])          # noqa: E731
    avant = {cle(r) for r in requete(_RELATIONS_ACTUELLES, ref=reference)}
    apres = {cle(r) for r in plan["propres"]}
    ajoutees, retirees, communes = sorted(apres - avant), sorted(avant - apres), avant & apres

    texte = (_dossier(reference) / f"{reference}.txt").read_text(encoding="utf-8")
    existants = integration._noeuds_existants(plan["noeuds"])
    nouveaux = [{"type": t, "nom": n, "à vérifier": "oui" if v else ""}
                for (t, n), v in sorted(plan["noeuds"].items()) if (t, n) not in existants]
    garde = set(plan["noeuds"])                                        # nœuds que la nouvelle version rattache de nouveau
    orphelins = [{"type": o["type"], "nom": o["nom"]}
                 for o in suppression._noeuds_qui_deviendraient_orphelins(reference) if (o["type"], o["nom"]) not in garde]

    mode, nb, mediane = donnees.get("mode_lecture", ""), len(apres), integration._mediane_des_relations()
    avertissements, bloquants = [], []
    if mode in ("ocr", "mixte"):
        avertissements.append(f"Nouvelle version lue par reconnaissance de caractères (mode : {mode}) : relis le texte lu.")
    if avant and len(retirees) > 0.3 * len(avant):
        avertissements.append(f"La nouvelle version perd {len(retirees)} relations sur {len(avant)} "
                              f"({100 * len(retirees) // len(avant)} %) : vérifie que le document est complet et bien lu.")
    if nb and mediane and nb < SEUIL_QUALITE * mediane:
        avertissements.append(f"Seulement {nb} relations extraites (médiane du corpus : {mediane:g}) : "
                              "la procédure serait signalée « À relire ».")
    if not ajoutees and not retirees:
        avertissements.append("Les relations sont identiques à celles de la version en place : "
                              "seul le texte indexé changera.")
    inconnus = [f"{x['nom']} ({x['type']})" for x in nouveaux if x["à vérifier"]]
    if inconnus:
        avertissements.append("Noms absents du référentiel (nœuds marqués « à vérifier ») : " + ", ".join(inconnus) + ".")
    if plan["quarantaine"]:
        avertissements.append(f"{len(plan['quarantaine'])} relation(s) ne seront pas chargées : personne absente "
                              "de l'annuaire ou ambiguë.")
    if not nb:
        bloquants.append("Aucune relation exploitable n'a été extraite de la nouvelle version : remplacement impossible.")

    return {"reference": reference, "fichier": fichier_depose(reference).name, "mode": mode,
            "modele": donnees.get("modele", ""), "ajoutees": ajoutees, "retirees": retirees, "inchangees": len(communes),
            "relations_avant": len(avant), "relations_apres": nb,
            "passages_avant": _passages_actuels(reference), "passages_apres": len(decouper(texte)),
            "noeuds_nouveaux": nouveaux, "noeuds_orphelins": orphelins, "quarantaine": plan["quarantaine"],
            "texte": texte, "avertissements": avertissements, "bloquants": bloquants}


# ---------------------------------------------------------------- temps 4 : remplacement

def _deplacer(source: Path, cible: Path, journal: list) -> None:
    """Déplace un fichier et le note dans le journal, pour pouvoir tout remettre en place en cas d'échec."""
    cible.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(cible))
    journal.append((source, cible))


def _annuler(journal: list) -> None:
    for source, cible in reversed(journal):
        if cible.exists():
            shutil.move(str(cible), str(source))


def _remplacer_dans_le_graphe(tx, p: dict, plan: dict, reference: str, titre: str, ids_orphelins: list) -> None:
    """Une seule transaction : retire ce qui venait de l'ancienne version, écrit la nouvelle, puis supprime les
    nœuds restés sans aucune relation. Les relations d'autres procédures et le nœud de la procédure sont conservés."""
    tx.run(f"MATCH ()-[r]->() WHERE {suppression._SEULE_SOURCE} DELETE r", ref=reference)
    tx.run(f"MATCH ()-[r]->() WHERE {suppression._PARTAGEE} SET r.sources = [x IN r.sources WHERE x <> $ref]",
           ref=reference)
    integration._ecrire_graphe(tx, p, plan, reference, titre)
    if ids_orphelins:
        tx.run("MATCH (n) WHERE elementId(n) IN $ids AND NOT (n)--() DELETE n", ids=ids_orphelins)


def remplacer(reference: str, progression=print) -> dict:
    """Remplace la procédure par la nouvelle version analysée. À appeler après confirmation."""
    donnees = _lire_json_depose(reference)
    if donnees is None:
        raise ValueError("La nouvelle version n'a pas été analysée, ou le fichier a changé depuis : relance l'analyse.")
    if not integration._deja_chargee(reference):
        raise ValueError(f"{reference} n'est pas chargée dans le graphe.")
    depose = fichier_depose(reference)
    titre = _titre_actuel(reference)

    from src.graph import chargement
    from src.retrieval.indexation import decouper
    from src.retrieval.vectoriel import embeddings

    # 1) tout ce qui peut échouer sans rien modifier : plan d'écriture, texte découpé, vecteurs
    with _avec_la_nouvelle_analyse(reference):
        p = chargement.preparer()
    plan = integration._plan(p, reference)
    if not plan["propres"]:
        raise ValueError("Aucune relation à charger : remplacement impossible.")
    nouveaux_noeuds = len(plan["noeuds"]) - len(integration._noeuds_existants(plan["noeuds"]))
    ids_orphelins = [o["id"] for o in suppression._noeuds_qui_deviendraient_orphelins(reference)]
    relations_avant = len(requete(_RELATIONS_ACTUELLES, ref=reference))

    texte = (_dossier(reference) / f"{reference}.txt").read_text(encoding="utf-8")
    passages = [{"reference": reference, "texte": t} for t in decouper(texte)]
    if not passages:
        raise ValueError("Le texte de la nouvelle version ne donne aucun passage à indexer.")
    progression(f"Calcul des vecteurs de {len(passages)} passages…")
    vecteurs = np.asarray(embeddings([f"[{reference} – {titre}]\n{x['texte']}" for x in passages],
                                     "passage", afficher=False))
    if len(vecteurs) != len(passages):
        raise RuntimeError("Le service d'embeddings n'a pas renvoyé un vecteur par passage.")

    anciens_passages, anciens_vecteurs = integration._lire_index()
    garder = [i for i, x in enumerate(anciens_passages) if x.get("reference") != reference]
    base = [anciens_passages[i] for i in garder]
    if anciens_vecteurs is None or not garder:
        tous = vecteurs
    else:
        if anciens_vecteurs.shape[1] != vecteurs.shape[1]:
            raise ValueError("Les vecteurs n'ont pas la même dimension que ceux de l'index existant "
                             "(le modèle d'embedding a changé) : reconstruis l'index complet.")
        tous = np.vstack([anciens_vecteurs[garder], vecteurs.astype(anciens_vecteurs.dtype)])
    ancien_document = RACINE / registre.lire_registre()[reference]["fichier"]

    # 2) index, fichiers, puis Neo4j. À la moindre erreur : fichiers et index sont remis comme avant.
    horodatage = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    archive = DOSSIER_VERSIONS / reference / horodatage
    journal = []
    progression("Écriture dans l'index…")
    integration._ecrire_index(base + passages, tous)
    try:
        progression("Archivage de l'ancienne version…")
        _deplacer(ancien_document, archive / ancien_document.name, journal)
        for derive in integration._fichiers_derives(reference):
            _deplacer(derive, archive / "calcules" / derive.name, journal)
        progression("Mise en place de la nouvelle version…")
        _deplacer(depose, DOSSIER_DOCUMENTS / depose.name, journal)
        _deplacer(_dossier(reference) / f"{reference}.txt", DOSSIER_TEXTES / f"{reference}.txt", journal)
        _deplacer(_dossier(reference) / f"{reference}.json", DOSSIER_JSON / f"{reference}.json", journal)
        progression("Écriture dans Neo4j…")
        ecrire(lambda tx: _remplacer_dans_le_graphe(tx, p, plan, reference, titre, ids_orphelins))
    except Exception as erreur:  # noqa: BLE001
        _annuler(journal)
        if anciens_vecteurs is not None:
            integration._ecrire_index(anciens_passages, anciens_vecteurs)
        else:
            integration.FICHIER_PASSAGES.unlink(missing_ok=True)
            integration.FICHIER_VECTEURS.unlink(missing_ok=True)
        raise RuntimeError(f"Le remplacement a échoué ({erreur}). Rien n'a été modifié : l'ancienne version, "
                           "le graphe et l'index sont revenus à leur état d'origine.") from erreur

    # 3) mémoire de l'opération : registre, puis nettoyage du dépôt
    reg = registre.mettre_a_jour()                      # le nouveau fichier est dans data/raw : le registre le suit
    entree = reg[reference]
    entree.update({"titre": titre, "remplace_le": datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "modele": donnees.get("modele", ""), "relations": len(plan["propres"]), "passages": len(passages)})
    entree.setdefault("versions_archivees", []).append(
        {"date": horodatage, "dossier": archive.relative_to(RACINE).as_posix(), "fichier": ancien_document.name})
    registre.ecrire_registre(reg)
    abandonner(reference)
    return {"reference": reference, "relations_avant": relations_avant, "relations_apres": len(plan["propres"]),
            "noeuds_crees": nouveaux_noeuds, "passages": len(passages),
            "archive": archive.relative_to(RACINE).as_posix()}
