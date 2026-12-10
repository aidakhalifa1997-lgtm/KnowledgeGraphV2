"""Suppression d'une procédure : aperçu d'impact, puis retrait du graphe, de l'index et du corpus.

Principe : le document est la source de vérité, le graphe et l'index en sont dérivés.
Supprimer une procédure revient donc à retirer de ces deux vues tout ce qui venait de ce document seul.
  - Une relation dont la procédure est la seule source est supprimée.
  - Une relation partagée avec d'autres procédures est conservée ; on retire seulement la référence de ses sources.
  - Un nœud (hors procédures) qui n'a plus aucune relation est supprimé.
  - Les passages du document sont retirés de l'index de recherche.
  - Le fichier n'est pas effacé : il est déplacé dans data/corbeille/, avec les fichiers calculés à partir de lui
    (texte lu, résultat d'extraction), pour qu'une reconstruction complète ne le fasse pas revenir.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from src.admin import registre
from src.admin.neo import requete

RACINE = Path(__file__).resolve().parents[2]
FICHIER_PASSAGES = RACINE / "data" / "index" / "passages.json"
FICHIER_VECTEURS = RACINE / "data" / "index" / "vecteurs.npy"
DOSSIER_CORBEILLE = RACINE / "data" / "corbeille"

# « La relation ne tient plus que par cette procédure » : sa seule source est la procédure supprimée.
_SEULE_SOURCE = "$ref IN coalesce(r.sources, []) AND size(coalesce(r.sources, [])) = 1"
_PARTAGEE = "$ref IN coalesce(r.sources, []) AND size(coalesce(r.sources, [])) > 1"


def _noeuds_qui_deviendraient_orphelins(reference: str) -> list[dict]:
    """Nœuds touchés par la procédure et qui n'auraient plus aucune relation après sa suppression.
    Les procédures ne sont jamais supprimées ici : elles dépendent de leur propre document."""
    return requete(
        """
        MATCH (n)-[r0]-() WHERE NOT n:Procedure AND $ref IN coalesce(r0.sources, [])
        WITH DISTINCT n
        OPTIONAL MATCH (n)-[r]-()
        WHERE NOT ($ref IN coalesce(r.sources, []) AND size(coalesce(r.sources, [])) = 1)
        WITH n, count(r) AS restantes
        WHERE restantes = 0
        RETURN elementId(n) AS id, labels(n)[0] AS type, coalesce(n.nom, n.reference, '?') AS nom
        """, ref=reference)


def apercu(reference: str) -> dict:
    """Ce qui serait supprimé ou conservé. Ne modifie rien."""
    procedure = requete("MATCH (p:Procedure {reference: $ref}) RETURN p.titre AS titre", ref=reference)
    propres = requete(f"MATCH ()-[r]->() WHERE {_SEULE_SOURCE} RETURN count(r) AS n", ref=reference)[0]["n"]
    partagees = requete(f"MATCH ()-[r]->() WHERE {_PARTAGEE} RETURN count(r) AS n", ref=reference)[0]["n"]
    orphelins = _noeuds_qui_deviendraient_orphelins(reference)

    passages = json.loads(FICHIER_PASSAGES.read_text(encoding="utf-8")) if FICHIER_PASSAGES.exists() else []
    nb_passages = sum(1 for p in passages if p.get("reference") == reference)

    entree = registre.lire_registre().get(reference, {})
    return {
        "reference": reference,
        "titre": procedure[0]["titre"] if procedure else "",
        "dans_le_graphe": bool(procedure),
        "relations_supprimees": propres,
        "relations_conservees": partagees,
        "noeuds_orphelins": [{"type": o["type"], "nom": o["nom"]} for o in orphelins],
        "passages": nb_passages,
        "fichier": entree.get("fichier", ""),
    }


def _retirer_de_l_index(reference: str) -> int:
    """Retire les passages de la procédure (passages.json) et les lignes correspondantes de vecteurs.npy."""
    if not FICHIER_PASSAGES.exists():
        return 0
    passages = json.loads(FICHIER_PASSAGES.read_text(encoding="utf-8"))
    garder = [i for i, p in enumerate(passages) if p.get("reference") != reference]
    retires = len(passages) - len(garder)
    if retires == 0:
        return 0
    nouveaux = [passages[i] for i in garder]
    if FICHIER_VECTEURS.exists():
        vecteurs = np.load(FICHIER_VECTEURS)
        if len(vecteurs) != len(passages):
            raise RuntimeError("L'index est incohérent (passages et vecteurs n'ont pas la même taille). "
                               "Reconstruis-le avec : python -m src.retrieval.indexation")
        np.save(FICHIER_VECTEURS, vecteurs[garder])
    FICHIER_PASSAGES.write_text(json.dumps(nouveaux, ensure_ascii=False, indent=2), encoding="utf-8")
    return retires


def _mettre_a_la_corbeille(reference: str) -> str:
    """Déplace le document dans data/corbeille/ (jamais d'effacement définitif) et le retire du registre."""
    reg = registre.lire_registre()
    entree = reg.pop(reference, None)
    deplace = ""
    if entree and entree.get("fichier"):
        source = RACINE / entree["fichier"]
        if source.exists():
            DOSSIER_CORBEILLE.mkdir(parents=True, exist_ok=True)
            cible = DOSSIER_CORBEILLE / f"{datetime.now():%Y-%m-%d_%H%M%S}_{source.name}"
            shutil.move(str(source), str(cible))
            deplace = cible.relative_to(RACINE).as_posix()
    registre.ecrire_registre(reg)
    return deplace


def _mettre_les_derives_a_la_corbeille(reference: str) -> int:
    """Déplace le texte lu et le JSON d'extraction de la procédure (data/extracted) dans data/corbeille/."""
    textes = RACINE / "data" / "extracted"
    candidats = list(textes.glob(f"{reference}_*.txt")) + [
        textes / f"{reference}.txt", textes / "json" / f"{reference}.json", textes / "json" / f"{reference}_brut.txt"]
    deplaces = 0
    for source in candidats:
        if source.exists():
            DOSSIER_CORBEILLE.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(DOSSIER_CORBEILLE / f"{datetime.now():%Y-%m-%d_%H%M%S}_{source.name}"))
            deplaces += 1
    return deplaces


def supprimer(reference: str) -> dict:
    """Supprime la procédure du graphe, de l'index et du corpus. À appeler après confirmation."""
    orphelins = _noeuds_qui_deviendraient_orphelins(reference)
    ids = [o["id"] for o in orphelins]

    # 1) Graphe : relations propres, puis relations partagées, puis la procédure, puis les nœuds devenus vides
    requete(f"MATCH ()-[r]->() WHERE {_SEULE_SOURCE} DELETE r", ref=reference)
    requete(f"MATCH ()-[r]->() WHERE {_PARTAGEE} SET r.sources = [x IN r.sources WHERE x <> $ref]", ref=reference)
    requete("MATCH (p:Procedure {reference: $ref}) DETACH DELETE p", ref=reference)
    if ids:
        requete("MATCH (n) WHERE elementId(n) IN $ids AND NOT (n)--() DELETE n", ids=ids)

    # 2) Index de recherche
    passages_retires = _retirer_de_l_index(reference)

    # 3) Corpus
    fichier = _mettre_a_la_corbeille(reference)
    derives = _mettre_les_derives_a_la_corbeille(reference)
    return {"reference": reference, "noeuds_supprimes": len(ids), "passages_retires": passages_retires,
            "fichier_corbeille": fichier, "fichiers_derives": derives}
