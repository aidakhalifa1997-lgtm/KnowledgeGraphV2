"""Registre des documents du corpus : la liste de ce que la plateforme gère.

Le registre est un simple fichier JSON (data/admin/registre.json). Pour chaque procédure, il garde le fichier
source, son format et la date à laquelle la plateforme l'a enregistré.
Les documents restent la source de vérité : le graphe et l'index en sont dérivés.
"""
import json
import re
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
FICHIER_REGISTRE = RACINE / "data" / "admin" / "registre.json"
DOSSIER_DOCUMENTS = RACINE / "data" / "raw"
MOTIF_REFERENCE = re.compile(r"([A-Z]{2,3}-\d{2})")        # ex. ACH-01, IT-05, SEC-04


def format_du_fichier(chemin: Path) -> str:
    """Devine le format à partir de l'extension et du nom (les scans portent « scan » dans leur nom)."""
    nom = chemin.name.lower()
    if chemin.suffix.lower() == ".docx":
        return "Word"
    if "scan" in nom:
        if "degrad" in nom:
            return "Scan dégradé"
        if "moyen" in nom:
            return "Scan moyen"
        return "Scan"
    return "PDF natif"


def lire_registre() -> dict:
    """Retourne le registre {référence: {...}}, ou un dictionnaire vide s'il n'existe pas encore."""
    if not FICHIER_REGISTRE.exists():
        return {}
    return json.loads(FICHIER_REGISTRE.read_text(encoding="utf-8"))


def ecrire_registre(registre: dict) -> None:
    FICHIER_REGISTRE.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_REGISTRE.write_text(json.dumps(registre, ensure_ascii=False, indent=2), encoding="utf-8")


def mettre_a_jour() -> dict:
    """Compare le dossier des documents au registre : ajoute les nouveaux fichiers, signale ceux qui ont disparu.
    Les dates déjà enregistrées ne changent pas."""
    registre = lire_registre()
    trouves = set()
    if DOSSIER_DOCUMENTS.exists():
        for chemin in sorted(DOSSIER_DOCUMENTS.rglob("*")):
            if chemin.suffix.lower() not in (".docx", ".pdf"):
                continue
            ref = MOTIF_REFERENCE.search(chemin.name.upper())
            if not ref:
                continue
            reference = ref.group(1)
            trouves.add(reference)
            entree = registre.setdefault(reference, {"enregistre_le": datetime.now().strftime("%Y-%m-%d")})
            entree["fichier"] = chemin.relative_to(RACINE).as_posix()
            entree["format"] = format_du_fichier(chemin)
    for reference, entree in registre.items():
        entree["fichier_present"] = reference in trouves
    ecrire_registre(registre)
    return registre
