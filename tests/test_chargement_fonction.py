"""Rapprochement des personnes par la fonction (src/graph/chargement.py).

Dans une procédure, un nom lu associé à la fonction d'une autre personne de l'annuaire est remplacé par cette personne.
Ces tests reprennent les cas observés sur le scan RH-05, dont les noms sont déformés par l'OCR.
"""
from collections import Counter

import pytest

from src.graph import chargement as ch


def rel(relation, sujet, objet):
    return {"sujet": sujet, "relation": relation, "objet": objet}


@pytest.fixture(scope="module")
def annuaire():
    return ch.charger_annuaire(ch.charger_alias())


def personnes(corpus, ref):
    """Noms de personnes liés à la procédure par un rôle (rédacteur, valideur, contributeur, propriétaire)."""
    return [r["objet"] for r in corpus[ref]["relations"] if r["relation"].startswith("A_POUR_")]


def test_les_noms_deformes_de_rh05_sont_corriges(annuaire):
    corpus = {"RH-05": {"relations": [
        rel("A_POUR_REDACTEUR", "RH-05", "Sofia Mennous"), rel("OCCUPE_FONCTION", "Sofia Mennous", "Consultante Organisation"),
        rel("A_POUR_VALIDEUR", "RH-05", "Fatima Chraibi"), rel("OCCUPE_FONCTION", "Fatima Chraibi", "Directrice des Ressources Humaines"),
        rel("A_POUR_CONTRIBUTEUR", "RH-05", "Hicham Ouahrane"),
        rel("OCCUPE_FONCTION", "Hicham Ouahrane", "Responsable Paie et Administration du Personnel"),
        rel("A_POUR_CONTRIBUTEUR", "RH-05", "Rachid Benhaddou"), rel("OCCUPE_FONCTION", "Rachid Benhaddou", "Responsable Conformité"),
        rel("A_POUR_VALIDEUR", "RH-05", "Nadia Berrada"), rel("OCCUPE_FONCTION", "Nadia Berrada", "Directrice Financière"),
        rel("A_POUR_VALIDEUR", "RH-05", "Nadia Benmoud"),
        rel("OCCUPE_FONCTION", "Nadia Benmoud", "Directrice Transformation, Processus et Organisation"),
        rel("A_POUR_CONTRIBUTEUR", "RH-05", "RSSI"),
        rel("OCCUPE_FONCTION", "RSSI", "Responsable de la Sécurité des Systèmes d'Information")]}}
    ch.corriger_par_fonction(corpus, annuaire)
    assert personnes(corpus, "RH-05") == ["Sofia Mekouar", "Amina Chraibi", "Zineb Ouazzani", "Kenza Hajji",
                                          "Laila Skalli", "Najat Belkadi", "Ilham Tazi"]


def test_un_nom_exact_avec_sa_bonne_fonction_ne_change_pas(annuaire):
    """Nadia Berrada est corrigée dans RH-05 (fonction d'une autre personne) mais pas dans un document où sa fonction est la sienne."""
    corpus = {"SEC-02": {"relations": [
        rel("A_POUR_VALIDEUR", "SEC-02", "Nadia Berrada"), rel("OCCUPE_FONCTION", "Nadia Berrada", "Responsable Infrastructures et Cloud")]}}
    assert ch.corriger_par_fonction(corpus, annuaire) == []
    assert personnes(corpus, "SEC-02") == ["Nadia Berrada"]


def test_une_fonction_absente_de_l_annuaire_ne_change_rien(annuaire):
    corpus = {"IT-05": {"relations": [
        rel("A_POUR_REDACTEUR", "IT-05", "Jean Dupont"), rel("OCCUPE_FONCTION", "Jean Dupont", "Architecte logiciel")]}}
    assert ch.corriger_par_fonction(corpus, annuaire) == []
    assert personnes(corpus, "IT-05") == ["Jean Dupont"]


def test_un_nom_associe_a_deux_fonctions_est_laisse_tel_quel(annuaire):
    corpus = {"X-01": {"relations": [
        rel("A_POUR_REDACTEUR", "X-01", "Marc Test"),
        rel("OCCUPE_FONCTION", "Marc Test", "Responsable Conformité"), rel("OCCUPE_FONCTION", "Marc Test", "Directrice Financière")]}}
    assert ch.corriger_par_fonction(corpus, annuaire) == []
    assert personnes(corpus, "X-01") == ["Marc Test"]


def test_le_journal_compte_chaque_relation_remplacee(annuaire):
    """Une ligne par relation modifiée : ici le rôle (valideur) et la fonction de Fatima Chraibi, soit « x2 » dans le bilan."""
    corpus = {"RH-05": {"relations": [
        rel("A_POUR_VALIDEUR", "RH-05", "Fatima Chraibi"), rel("OCCUPE_FONCTION", "Fatima Chraibi", "Directrice des Ressources Humaines")]}}
    journal = ch.corriger_par_fonction(corpus, annuaire)
    assert Counter(journal) == {("RH-05", "Fatima Chraibi", "Amina Chraibi"): 2}
