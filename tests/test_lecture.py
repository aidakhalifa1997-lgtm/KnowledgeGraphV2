"""Lecture des procédures Word du corpus : chaque document doit contenir ses sections principales."""
from pathlib import Path

import pytest

from src.ingestion.lire_documents import lire_word

RACINE = Path(__file__).resolve().parents[1]
# Procédures Word du corpus (les copies de test, dont le nom contient « Copie », sont exclues)
FICHIERS_WORD = [f for f in sorted((RACINE / "data" / "raw").glob("*.docx")) if "Copie" not in f.name]


@pytest.mark.skipif(not FICHIERS_WORD, reason="corpus non copié dans data/raw")
@pytest.mark.parametrize("fichier", FICHIERS_WORD, ids=lambda f: f.name[:6])
def test_lecture_word_contient_les_sections(fichier):
    texte = lire_word(fichier)
    assert "Procédure" in texte
    assert "Règles de gestion" in texte
