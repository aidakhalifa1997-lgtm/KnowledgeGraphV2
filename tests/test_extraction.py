"""Lecture et validation de la réponse du LLM d'extraction (aucun appel à l'API)."""
import pytest

from src.graph.extraction import analyser_reponse, valider


def test_json_retrouve_meme_avec_du_texte_autour():
    reponse = 'Voici le résultat :\n{"relations": [{"sujet": "IT-02", "relation": "UTILISE_OUTIL", "objet": "OriDesk"}], "acteurs": []}\nFin.'
    assert analyser_reponse(reponse)["relations"][0]["objet"] == "OriDesk"


def test_json_un_objet_par_ligne():
    reponse = ('{"sujet": "IT-02", "relation": "UTILISE_OUTIL", "objet": "OriDesk"}\n'
               '{"nom": "Service Desk", "nature": "équipe"}')
    donnees = analyser_reponse(reponse)
    assert len(donnees["relations"]) == 1 and len(donnees["acteurs"]) == 1


def test_reponse_sans_json():
    with pytest.raises(ValueError):
        analyser_reponse("Je ne peux pas répondre.")


def test_validation_ecarte_les_relations_incoherentes():
    donnees = {"relations": [
        {"sujet": "IT-02", "relation": "UTILISE_OUTIL", "objet": "OriDesk"},             # valide
        {"sujet": "IT-05", "relation": "UTILISE_OUTIL", "objet": "OriDesk"},             # sujet = autre procédure
        {"sujet": "IT-02", "relation": "INVENTEE", "objet": "X"},                         # type inconnu
        {"sujet": "IT-02", "relation": "DEPEND_DE", "objet": "IT-02"},                    # lien vers elle-même
        {"sujet": "IT-02", "relation": "DEPEND_DE", "objet": "la gestion des incidents"}, # pas une référence
        {"sujet": "IT-02", "relation": "ALIMENTE", "objet": "IT-05"},                     # valide
        {"sujet": "Nadia Berrada", "relation": "MEMBRE_DE", "objet": "DSI"},              # valide (relation de personne)
        {"sujet": "IT-02", "relation": "UTILISE_OUTIL", "objet": "  "},                   # objet vide
        "texte libre",                                                                    # pas un objet
    ]}
    valides, rejetees = valider(donnees, "IT-02")
    assert [r["relation"] for r in valides] == ["UTILISE_OUTIL", "ALIMENTE", "MEMBRE_DE"]
    assert len(rejetees) == 6
