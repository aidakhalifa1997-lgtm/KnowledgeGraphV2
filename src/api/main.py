"""API d'OriziaBot : première route, l'état du système.

Lancer (racine du dépôt, .venv activé) :   uvicorn src.api.main:app
Puis ouvrir :
    http://localhost:8000/etat                       état rapide (Neo4j, index, modèles configurés)
    http://localhost:8000/etat?tester_nvidia=true    ajoute un vrai appel à chaque modèle (peut durer jusqu'à 2 minutes si l'API NVIDIA est lente)
    http://localhost:8000/docs                       documentation interactive générée automatiquement
"""
import json
import time
from datetime import datetime

import numpy as np
from fastapi import FastAPI

from src.admin.neo import requete
from src.agent.moteur import MODELE, MODELE_REPONSE, appeler_llm
from src.retrieval.vectoriel import DOSSIER_INDEX, MODELE_EMBED, embeddings

app = FastAPI(title="OriziaBot API", version="0.1")


def etat_neo4j() -> dict:
    """Se connecte au graphe et compte les nœuds par type."""
    try:
        lignes = requete("MATCH (n) RETURN labels(n)[0] AS type, count(*) AS nombre ORDER BY type")
        return {"statut": "ok", "noeuds": {ligne["type"]: ligne["nombre"] for ligne in lignes}}
    except Exception as e:                       # on ne renvoie que le type d'erreur : jamais de mot de passe ni d'adresse
        return {"statut": "erreur", "type_erreur": type(e).__name__}


def etat_index() -> dict:
    """Lit l'index du RAG sur le disque (sans appeler l'API) et vérifie que ses deux fichiers vont ensemble."""
    fichier_passages, fichier_vecteurs = DOSSIER_INDEX / "passages.json", DOSSIER_INDEX / "vecteurs.npy"
    if not (fichier_passages.exists() and fichier_vecteurs.exists()):
        return {"statut": "absent"}
    try:
        passages = json.loads(fichier_passages.read_text(encoding="utf-8"))
        vecteurs = np.load(fichier_vecteurs, mmap_mode="r")       # lit seulement la forme du tableau, pas les valeurs
        return {"statut": "ok",
                "passages": len(passages),
                "procedures": len({p["reference"] for p in passages}),
                "dimension": int(vecteurs.shape[1]),
                "coherent": len(passages) == int(vecteurs.shape[0]),     # faux : l'index est à reconstruire
                "derniere_modification": datetime.fromtimestamp(fichier_vecteurs.stat().st_mtime).isoformat(timespec="seconds")}
    except Exception as e:
        return {"statut": "erreur", "type_erreur": type(e).__name__}


def tester_appel(appel) -> dict:
    """Exécute un petit appel à l'API NVIDIA et dit s'il a réussi."""
    debut = time.time()
    try:
        appel()
        return {"statut": "ok", "duree_s": round(time.time() - debut, 1)}
    except Exception as e:
        return {"statut": "erreur", "code_http": getattr(e, "status_code", None), "type_erreur": type(e).__name__,
                "duree_s": round(time.time() - debut, 1)}


def statut_global(neo4j: dict, index: dict, nvidia: dict | None) -> str:
    if neo4j["statut"] != "ok":
        return "erreur"                          # sans le graphe, le système ne peut pas répondre
    if index["statut"] != "ok" or not index.get("coherent", False):
        return "degrade"
    if nvidia and any(v["statut"] != "ok" for v in nvidia.values()):
        return "degrade"
    return "ok"


@app.get("/etat")
def etat(tester_nvidia: bool = False) -> dict:
    """État du système : graphe Neo4j, index du RAG, modèles configurés et, sur demande, test réel des modèles."""
    neo4j, index = etat_neo4j(), etat_index()
    nvidia = None
    if tester_nvidia:
        nvidia = {
            "analyse": tester_appel(lambda: appeler_llm("Réponds par un mot.", "Dis bonjour", max_tokens=10, modele=MODELE)),
            "reponse": tester_appel(lambda: appeler_llm("Réponds par un mot.", "Dis bonjour", max_tokens=10, modele=MODELE_REPONSE)),
            "embeddings": tester_appel(lambda: embeddings(["bonjour"], "query")),
        }
    resultat = {"statut": statut_global(neo4j, index, nvidia),
                "date": datetime.now().isoformat(timespec="seconds"),
                "neo4j": neo4j,
                "index": index,
                "modeles": {"analyse": MODELE, "reponse": MODELE_REPONSE, "embeddings": MODELE_EMBED}}
    if nvidia is not None:
        resultat["nvidia"] = nvidia
    return resultat
