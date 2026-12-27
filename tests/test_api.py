"""API : route GET /etat. Aucun appel réel à Neo4j ni à NVIDIA : les dépendances sont remplacées par des valeurs fixes."""
import json

import numpy as np
from fastapi.testclient import TestClient

from src.api import main

client = TestClient(main.app)
NEO4J_OK = {"statut": "ok", "noeuds": {"Procedure": 30}}
INDEX_OK = {"statut": "ok", "passages": 287, "procedures": 30, "dimension": 2048, "coherent": True}
APPEL_EN_ERREUR = {"statut": "erreur", "code_http": 404, "type_erreur": "NotFoundError", "duree_s": 0.1}


def test_statut_global():
    assert main.statut_global(NEO4J_OK, INDEX_OK, None) == "ok"
    assert main.statut_global({"statut": "erreur"}, INDEX_OK, None) == "erreur"
    assert main.statut_global(NEO4J_OK, {"statut": "absent"}, None) == "degrade"
    assert main.statut_global(NEO4J_OK, {**INDEX_OK, "coherent": False}, None) == "degrade"
    assert main.statut_global(NEO4J_OK, INDEX_OK, {"analyse": {"statut": "ok"}, "reponse": APPEL_EN_ERREUR}) == "degrade"


def test_etat_rapide(monkeypatch):
    monkeypatch.setattr(main, "etat_neo4j", lambda: NEO4J_OK)
    monkeypatch.setattr(main, "etat_index", lambda: INDEX_OK)
    reponse = client.get("/etat")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["statut"] == "ok"
    assert "nvidia" not in corps                       # aucun appel NVIDIA sans l'option demandée
    assert set(corps["modeles"]) == {"analyse", "reponse", "embeddings"}


def test_etat_avec_test_nvidia_en_erreur(monkeypatch):
    monkeypatch.setattr(main, "etat_neo4j", lambda: NEO4J_OK)
    monkeypatch.setattr(main, "etat_index", lambda: INDEX_OK)
    monkeypatch.setattr(main, "tester_appel", lambda appel: APPEL_EN_ERREUR)
    corps = client.get("/etat", params={"tester_nvidia": "true"}).json()
    assert corps["statut"] == "degrade"
    assert set(corps["nvidia"]) == {"analyse", "reponse", "embeddings"}


def test_etat_ne_renvoie_aucun_secret(monkeypatch):
    def requete_en_panne(*args, **kwargs):
        raise Exception("connexion refusée, mot de passe : motdepasse-secret-test")
    monkeypatch.setattr(main, "requete", requete_en_panne)
    corps = client.get("/etat")
    assert "motdepasse-secret-test" not in corps.text
    assert corps.json()["neo4j"] == {"statut": "erreur", "type_erreur": "Exception"}
    assert corps.json()["statut"] == "erreur"


def test_index_absent_puis_incoherent(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DOSSIER_INDEX", tmp_path)
    assert main.etat_index() == {"statut": "absent"}
    passages = [{"reference": "IT-01"}, {"reference": "IT-02"}, {"reference": "IT-02"}]
    (tmp_path / "passages.json").write_text(json.dumps(passages), encoding="utf-8")
    np.save(tmp_path / "vecteurs.npy", np.zeros((2, 4), dtype=np.float32))       # 2 vecteurs pour 3 passages
    resultat = main.etat_index()
    assert resultat["passages"] == 3 and resultat["procedures"] == 2 and resultat["dimension"] == 4
    assert resultat["coherent"] is False
