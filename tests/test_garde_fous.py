"""Garde-fous contre les réponses inventées (aucun appel au LLM, à Neo4j ni aux embeddings)."""
import numpy as np
import pytest

from src.agent import graphe, moteur
from src.evaluation.noter_questions import element_present, noter_une
from src.retrieval import vectoriel


def test_reference_mal_tapee_corrigee():
    question, refs = moteur.normaliser_references("Qui valide it-O2 et SEC-04 ?")
    assert "IT-02" in question and refs == ["IT-02", "SEC-04"]


def test_procedure_absente_aucune_recherche(monkeypatch):
    monkeypatch.setattr(moteur, "references_absentes", lambda refs: refs)
    monkeypatch.setattr(moteur.moteur, "invoke", lambda *a, **k: pytest.fail("aucune recherche ne doit être lancée"))
    r = moteur.poser_question("Que dit la procédure IT-99 ?")
    assert "IT-99" in r["reponse"] and r["sources"] == []


def test_rien_trouve_pas_d_appel_au_llm(monkeypatch):
    monkeypatch.setattr(moteur, "appeler_llm", lambda *a, **k: pytest.fail("le LLM ne doit pas rédiger"))
    r = moteur.repondre({"question": "x", "type": "relations", "resultats_graphe": {"intention": "outils", "noeuds": [], "lignes": [], "sources": [],
                                                                               "diagnostic": "d", "remarque": ""},
                         "passages": []})
    assert r["reponse"].startswith("Je n'ai pas trouvé") and r["sources"] == []


def test_recherche_vectorielle_seuil_et_perimetre(monkeypatch):
    passages = [{"reference": "IT-02", "texte": "changement urgent"}, {"reference": "RH-01", "texte": "recrutement"}]
    matrice = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    monkeypatch.setattr(vectoriel, "charger_index", lambda: (passages, matrice, [vectoriel.mots(p["texte"]) for p in passages]))
    monkeypatch.setattr(vectoriel, "embeddings", lambda textes, type_entree: np.array([[1.0, 0.0]], dtype=np.float32))
    assert [p["reference"] for p in vectoriel.chercher("question")] == ["IT-02"]        # RH-01 sous le seuil
    assert [p["reference"] for p in vectoriel.chercher("question", references={"RH-01"})] == ["RH-01"]


def test_liaison_au_graphe_sans_invention():
    noeuds = [{"type": "Outil", "cle": "OriDesk", "textes": ["oridesk"]},
              {"type": "Procedure", "cle": "IT-02", "textes": ["it 02", "gestion des changements informatiques"]}]
    assert graphe.relier("gestion des changements", "Procedure", noeuds)[0]["cle"] == "IT-02"
    assert graphe.relier("OriBI", "Outil", noeuds) == []                                  # entité absente


def test_notation_mot_entier():
    assert element_present("4 heures", "sous 4 heures ouvrées")
    assert not element_present("4 heures", "sous 24 heures")
    assert element_present("30 jours~un mois", "dans un mois")


def test_notation_question_sans_reponse():
    q = {"categorie": "sans_reponse", "elements_attendus": "", "question": "", "sous_categorie": "entite_absente"}
    assert noter_une(q, {"statut": "ok", "reponse": "Je n'ai pas trouvé d'élément."})[0] == "refus_correct"
    assert noter_une(q, {"statut": "ok", "reponse": "OriBI est utilisé par FIN-03."})[0] == "hallucination"


def test_outils_statistiques():
    from src.evaluation.analyser_resultats import holm, kappa_cohen, mcnemar_exact
    assert abs(mcnemar_exact(9, 1) - 0.0215) < 0.001          # 9 contre 1 désaccords
    assert mcnemar_exact(0, 0) == 1.0
    assert kappa_cohen([("correct", "correct"), ("faux", "faux"), ("correct", "faux")]) < 1
    assert kappa_cohen([("correct", "correct"), ("faux", "faux")]) == 1
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
