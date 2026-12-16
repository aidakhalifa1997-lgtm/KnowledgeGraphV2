"""Résolution des entités avant le chargement dans Neo4j (aucune connexion à Neo4j)."""
from src.evaluation.comparer import normaliser
from src.graph.chargement import Resolveur, ResolveurPersonnes, cle_ocr, regrouper_acteurs


def test_regroupement_d_un_acteur_et_de_son_abreviation():
    corpus = {
        "SEC-01": {"relations": [{"sujet": "SEC-01", "relation": "IMPLIQUE_ACTEUR",
                                  "objet": "Responsable de la Sécurité des Systèmes d'Information (RSSI)"}]},
        "SEC-02": {"relations": [{"sujet": "SEC-02", "relation": "IMPLIQUE_ACTEUR", "objet": "RSSI"}]},
        "SEC-03": {"relations": [{"sujet": "SEC-03", "relation": "IMPLIQUE_ACTEUR", "objet": "rssi"}]},
    }
    canon = regrouper_acteurs(corpus)
    assert canon[normaliser("RSSI")] == canon[normaliser("Responsable de la Sécurité des Systèmes d'Information (RSSI)")]


def test_nom_hors_referentiel_marque_a_verifier():
    alias = {("Outil", normaliser("OriDesk")): "OriDesk", ("Outil", normaliser("Ori Desk")): "OriDesk"}
    res = Resolveur(alias, references_connues={"IT-02"})
    assert res.resoudre("Outil", "Ori-Desk") == ("OriDesk", False)       # alias, à la ponctuation près
    assert res.resoudre("Outil", "OriInconnu") == ("OriInconnu", True)    # absent : jamais fusionné, à vérifier
    assert res.resoudre("Procedure", "it-09") == ("IT-09", True)          # référence inconnue


def _personnes(mentions_docs: dict) -> ResolveurPersonnes:
    annuaire = [{"nom": n, "cle": normaliser(n), "ocr": cle_ocr(n), "fonction": "", "direction": ""}
                for n in ("Anass Idrissi", "Nadia Berrada")]
    mentions = {normaliser(n): {"graphie": n, "docs": set(d)} for n, d in mentions_docs.items()}
    return ResolveurPersonnes(annuaire, alias={}, noms_acteurs={normaliser("Service Desk")},
                              mentions=mentions, contexte={})


def test_personnes_regles_de_decision():
    p = _personnes({"Anass Idrissi": ["IT-01"], "Anass ldrissi": ["IT-04"], "Karim Inconnu": ["IT-01"],
                    "Service Desk": ["IT-01"], "IT-05": ["IT-01"]})
    assert p.resoudre("Anass Idrissi") == ("Anass Idrissi", None)        # règle 1 : nom exact
    assert p.resoudre("Anass ldrissi") == ("Anass Idrissi", None)        # règle 2 : faute d'OCR, forme rare
    assert p.resoudre("Karim Inconnu")[0] is None                        # règle 4 : absent de l'annuaire
    assert p.resoudre("Service Desk")[0] is None                          # une équipe n'est pas une personne
    assert p.resoudre("IT-05")[0] is None                                 # un code n'est pas une personne
