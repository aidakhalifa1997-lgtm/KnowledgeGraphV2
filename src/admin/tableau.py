"""Chiffres du tableau de bord et liste des procédures (lecture seule : rien n'est modifié dans Neo4j)."""
import json
import os
import statistics
from datetime import datetime
from pathlib import Path

from src.admin import registre as reg
from src.admin.neo import requete

RACINE = Path(__file__).resolve().parents[2]
FICHIER_PASSAGES = RACINE / "data" / "index" / "passages.json"
FICHIER_VECTEURS = RACINE / "data" / "index" / "vecteurs.npy"
SEUIL_QUALITE = 0.5        # une procédure avec moins de 50 % de la médiane des relations est signalée « à relire »


def etat_du_systeme() -> dict:
    """Vérifie les trois éléments dont dépend la plateforme."""
    try:
        requete("RETURN 1 AS ok")
        neo4j_ok = True
    except Exception:
        neo4j_ok = False
    return {"Neo4j": neo4j_ok,
            "Clé NVIDIA": bool(os.getenv("NVIDIA_API_KEY")),
            "Index de recherche": FICHIER_PASSAGES.exists() and FICHIER_VECTEURS.exists()}


def noeuds_par_type() -> list[dict]:
    return requete("MATCH (n) RETURN labels(n)[0] AS type, count(n) AS nombre ORDER BY nombre DESC")


def nombre_de_relations() -> int:
    return requete("MATCH ()-[r]->() RETURN count(r) AS n")[0]["n"]


def passages_par_procedure() -> tuple[dict, str]:
    """Nombre de passages indexés par procédure, et date de la dernière mise à jour de l'index."""
    if not FICHIER_PASSAGES.exists():
        return {}, "—"
    compte = {}
    for passage in json.loads(FICHIER_PASSAGES.read_text(encoding="utf-8")):
        compte[passage["reference"]] = compte.get(passage["reference"], 0) + 1
    date = datetime.fromtimestamp(FICHIER_PASSAGES.stat().st_mtime).strftime("%d/%m/%Y %H:%M")
    return compte, date


def liste_des_procedures() -> list[dict]:
    """Une ligne par procédure : graphe + registre des documents + index."""
    procedures = requete("""
        MATCH (p:Procedure)
        OPTIONAL MATCH (p)-[:RATTACHEE_A_DIRECTION]->(d:Direction)
        OPTIONAL MATCH (p)-[:APPARTIENT_AU_DOMAINE]->(m:Domaine)
        RETURN p.reference AS reference, p.titre AS titre,
               head(collect(DISTINCT d.nom)) AS direction, head(collect(DISTINCT m.nom)) AS domaine
        ORDER BY reference""")
    relations = {l["reference"]: l["n"] for l in requete(
        "MATCH ()-[r]->() WHERE r.sources IS NOT NULL UNWIND r.sources AS reference "
        "RETURN reference, count(r) AS n")}
    passages, _ = passages_par_procedure()
    documents = reg.mettre_a_jour()

    non_nuls = [relations.get(p["reference"], 0) for p in procedures if relations.get(p["reference"], 0) > 0]
    mediane = statistics.median(non_nuls) if non_nuls else 0

    lignes, dans_le_graphe = [], set()
    for p in procedures:
        ref = p["reference"]
        dans_le_graphe.add(ref)
        n = relations.get(ref, 0)
        doc = documents.get(ref)
        # « Chargée » : le document est là et ses relations sont dans le graphe.
        # Une procédure citée par une autre mais jamais chargée est dans le graphe sans aucune relation propre.
        if doc and doc.get("fichier_present"):
            statut = "Chargée" if n > 0 else "Non chargé"
        else:
            statut = "Sans document"
        qualite = "—" if statut == "Non chargé" else (
            "⚠ À relire" if mediane and n < SEUIL_QUALITE * mediane else "OK")
        lignes.append({
            "Référence": ref, "Titre": p["titre"] or (doc or {}).get("titre", ""), "Direction": p["direction"] or "—",
            "Domaine": p["domaine"] or "—", "Format": doc["format"] if doc else "—",
            "Relations": n, "Passages": passages.get(ref, 0), "Qualité": qualite, "Statut": statut,
        })
    for ref, doc in documents.items():                     # documents connus mais absents du graphe
        if ref not in dans_le_graphe:
            lignes.append({"Référence": ref, "Titre": "", "Direction": "—", "Domaine": "—", "Format": doc["format"],
                           "Relations": 0, "Passages": passages.get(ref, 0), "Qualité": "—", "Statut": "Non chargé"})
    return sorted(lignes, key=lambda l: l["Référence"])
