"""Lecture des documents : Word, PDF natif et PDF scanné (OCR)."""
import shutil
from pathlib import Path

import pytest

from src.ingestion.lire_documents import lire_document, lire_word

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"


def premier(motif: str) -> Path:
    fichiers = sorted(DOSSIER_RAW.glob(motif))
    if not fichiers:
        pytest.skip(f"aucun fichier {motif} dans data/raw")
    return fichiers[0]


def test_lecture_word_garde_titre_et_tableaux():
    texte = lire_word(premier("*.docx"))
    assert "Procédure" in texte
    assert "Règles de gestion" in texte
    assert " | " in texte            # les cellules des tableaux sont séparées par « | »


def test_lecture_pdf_natif_sans_ocr():
    chemin = next((p for p in sorted(DOSSIER_RAW.glob("*.pdf")) if "_scan_" not in p.name), None)
    if chemin is None:
        pytest.skip("aucun PDF natif dans data/raw")
    texte, mode = lire_document(chemin)
    assert mode == "natif"
    assert chemin.name.split("_")[0] in texte      # la référence (ex. RH-01) est lue


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract n'est pas installé")
def test_lecture_pdf_scanne_par_ocr():
    texte, mode = lire_document(premier("*_scan_*.pdf"))
    assert mode in ("ocr", "mixte")
    assert len(texte) > 500


def test_format_non_gere():
    with pytest.raises(ValueError):
        lire_document(Path("procedure.txt"))
