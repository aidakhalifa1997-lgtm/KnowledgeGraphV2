"""Ajout d'un document au corpus (première étape : réception et enregistrement).

Cette étape range le fichier dans data/raw et l'inscrit au registre. Elle ne lance ni l'extraction ni l'indexation :
le document apparaît dans la liste avec le statut « Non chargé ». Le chargement dans le graphe et l'index
se fait ensuite, dans l'onglet « Charger une procédure » (module integration).
"""
import re
from datetime import datetime
from pathlib import Path

from src.admin import registre
from src.admin.neo import requete

DOSSIER_DOCUMENTS = registre.DOSSIER_DOCUMENTS
TAILLE_MAX_MO = 25
MOTIF_REFERENCE = re.compile(r"([A-Z]{2,3}-\d{2})")            # même règle que le registre : ACH-01, IT-05, SEC-04


def _nom_sur(nom: str) -> str:
    """Garde le nom du fichier sans dossier ni caractère risqué (jamais de chemin fourni par l'utilisateur)."""
    nom = Path(nom).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", nom)


def analyser(nom_fichier: str, contenu: bytes) -> dict:
    """Contrôle un fichier avant enregistrement. Ne modifie rien.
    Retourne la référence, le format, la taille, et la liste des problèmes bloquants (erreurs)."""
    nom = _nom_sur(nom_fichier)
    extension = Path(nom).suffix.lower()
    erreurs = []

    if extension not in (".docx", ".pdf"):
        erreurs.append("Format non pris en charge : seuls les fichiers Word (.docx) et PDF sont acceptés.")
    if len(contenu) == 0:
        erreurs.append("Le fichier est vide.")
    elif len(contenu) > TAILLE_MAX_MO * 1024 * 1024:
        erreurs.append(f"Le fichier dépasse {TAILLE_MAX_MO} Mo.")
    # Le contenu doit correspondre à l'extension (un .pdf qui n'en est pas un fera échouer la lecture plus tard)
    if extension == ".pdf" and contenu[:4] != b"%PDF":
        erreurs.append("Ce fichier n'est pas un PDF valide.")
    if extension == ".docx" and contenu[:2] != b"PK":
        erreurs.append("Ce fichier n'est pas un document Word valide.")

    trouve = MOTIF_REFERENCE.search(nom.upper())
    reference = trouve.group(1) if trouve else ""
    if not reference:
        erreurs.append("Aucune référence détectée dans le nom du fichier. Le nom doit commencer par la référence, "
                       "par exemple « IT-09_gestion_des_acces.docx ».")

    doublon = ""
    if reference:
        entree = registre.lire_registre().get(reference)
        if entree and entree.get("fichier_present"):
            doublon = f"Un document existe déjà pour {reference} ({entree['fichier']})."
        else:
            if requete("MATCH (p:Procedure {reference: $ref})-[]->() RETURN p.reference AS r LIMIT 1", ref=reference):
                doublon = f"La procédure {reference} est déjà dans le graphe."
        if doublon:
            erreurs.append(doublon + " Pour la remplacer par une nouvelle version, utilise l'onglet « Mettre à jour une procédure » ; "
                           "pour la retirer, l'onglet « Supprimer une procédure ».")
    if not doublon and (DOSSIER_DOCUMENTS / nom).exists():
        erreurs.append(f"Un fichier nommé {nom} existe déjà dans le dossier des documents.")

    return {"nom": nom, "reference": reference,
            "format": registre.format_du_fichier(Path(nom)) if extension in (".docx", ".pdf") else "—",
            "taille_ko": round(len(contenu) / 1024, 1), "erreurs": erreurs}


def enregistrer(nom_fichier: str, contenu: bytes) -> dict:
    """Range le fichier dans data/raw et l'inscrit au registre. Refuse si l'analyse trouve un problème."""
    analyse = analyser(nom_fichier, contenu)
    if analyse["erreurs"]:
        raise ValueError(" ".join(analyse["erreurs"]))
    DOSSIER_DOCUMENTS.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_DOCUMENTS / analyse["nom"]
    chemin.write_bytes(contenu)
    reg = registre.mettre_a_jour()                          # détecte le nouveau fichier et l'inscrit
    entree = reg[analyse["reference"]]
    entree["ajoute_le"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    registre.ecrire_registre(reg)
    return {"reference": analyse["reference"], "fichier": entree["fichier"], "format": entree["format"]}
