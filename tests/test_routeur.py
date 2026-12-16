"""Routage du moteur LangGraph (aucun appel au LLM)."""
import pytest

from src.agent import moteur


@pytest.mark.parametrize("brut, attendu", [
    ("relations", "relations"), ("Contenu.", "contenu"), ("mixte\nparce que...", "mixte"),
    ("", "mixte"), ("je ne sais pas", "mixte"),            # réponse illisible : on cherche partout
])
def test_lecture_de_la_reponse_du_routeur(brut, attendu):
    assert moteur.decider_type(brut) == attendu


def test_modes_imposes_ne_consultent_pas_le_llm(monkeypatch):
    monkeypatch.setattr(moteur, "appeler_llm", lambda *a, **k: pytest.fail("le LLM ne doit pas être appelé"))
    assert moteur.routeur({"question": "x", "mode": "rag"}) == {"type": "contenu"}
    assert moteur.routeur({"question": "x", "mode": "graphe"}) == {"type": "relations"}


def test_branches_apres_le_graphe():
    plein = {"lignes": [{"outil": "OriDesk"}], "remarque": ""}
    assert moteur.choisir_branche({"type": "contenu"}) == "vectoriel"
    assert moteur.choisir_branche({"type": "mixte"}) == "graphe"
    assert moteur.apres_graphe({"mode": "hybride", "type": "relations", "resultats_graphe": plein}) == "repondre"
    assert moteur.apres_graphe({"mode": "hybride", "type": "mixte", "resultats_graphe": plein}) == "vectoriel"
    vide = {"lignes": [], "remarque": ""}
    assert moteur.apres_graphe({"mode": "hybride", "type": "relations", "resultats_graphe": vide}) == "vectoriel"
    assert moteur.apres_graphe({"mode": "graphe", "type": "relations", "resultats_graphe": vide}) == "repondre"
