"""Lecture des documents du corpus (Word, PDF natif, PDF scanné) et conversion en texte.

Usage (depuis la racine du dépôt) :
    python -m src.ingestion.lire_documents                 # lit tout data/raw
    python -m src.ingestion.lire_documents data/raw/word   # lit un dossier ou un fichier

Le texte obtenu est écrit dans data/extracted/<nom>.txt
"""
import io
import sys
from pathlib import Path

import docx                      # python-docx : lecture des fichiers Word
import pymupdf                   # PyMuPDF : lecture des PDF et rendu des pages en images
import numpy as np               # calcul sur les pixels (prétraitement des scans dégradés)
import pymupdf4llm               # conversion d'une page PDF en Markdown, avec ses tableaux
import pytesseract               # OCR (nécessite le programme Tesseract installé)
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image, ImageFilter

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_SORTIE = RACINE / "data" / "extracted"
SEUIL_TEXTE_PAR_PAGE = 50        # en dessous, on considère la page comme une image (scan)
LANGUE_OCR = "fra"
SEUIL_CONFIANCE_OCR = 80         # en dessous (confiance moyenne de Tesseract, 0 à 100), la page scannée est relue avec prétraitement
AGRANDISSEMENT_OCR = 2           # facteur d'agrandissement de l'image lors du prétraitement


def lire_word(chemin: Path) -> str:
    """Lit un .docx : paragraphes et tableaux, dans l'ordre du document."""
    document = docx.Document(chemin)
    lignes = []
    for element in document.element.body.iterchildren():
        if element.tag.endswith("}p"):
            texte = Paragraph(element, document).text.strip()
            if texte:
                lignes.append(texte)
        elif element.tag.endswith("}tbl"):
            for ligne in Table(element, document).rows:
                cellules = []
                for cellule in ligne.cells:
                    if cellule.text.strip() not in cellules:   # évite les doublons des cellules fusionnées
                        cellules.append(cellule.text.strip())
                lignes.append(" | ".join(cellules))
    return "\n".join(lignes)


def preparer_image(image: Image.Image) -> Image.Image:
    """Prétraitement d'un scan dégradé : niveaux de gris, suppression de l'éclairage inégal,
    étalement du contraste, agrandissement et netteté."""
    gris = image.convert("L")
    pixels = np.asarray(gris, dtype=np.float32)
    fond = np.asarray(gris.filter(ImageFilter.GaussianBlur(25)), dtype=np.float32)    # éclairage de la page
    plat = np.clip(pixels / np.maximum(fond, 1.0) * 255.0, 0, 255)                    # on divise par l'éclairage
    plat = (plat - plat.min()) / max(plat.max() - plat.min(), 1.0) * 255.0            # contraste étalé de 0 à 255
    image = Image.fromarray(plat.astype("uint8"))
    image = image.resize((image.width * AGRANDISSEMENT_OCR, image.height * AGRANDISSEMENT_OCR), Image.BICUBIC)
    return image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=0))


def confiance_moyenne(image: Image.Image) -> float:
    """Confiance moyenne de Tesseract (0 à 100) sur les mots de l'image ; 0 si aucun mot n'est lu."""
    donnees = pytesseract.image_to_data(image, lang=LANGUE_OCR, output_type=pytesseract.Output.DICT)
    notes = [float(c) for mot, c in zip(donnees["text"], donnees["conf"]) if mot.strip() and float(c) >= 0]
    return sum(notes) / len(notes) if notes else 0.0


def ocr_page(page, etiquette: str = "") -> str:
    """Transforme une page PDF en image puis la lit avec Tesseract.

    Si la lecture est peu fiable (confiance moyenne sous SEUIL_CONFIANCE_OCR), la page est relue
    après prétraitement. Les scans lisibles ne sont pas modifiés."""
    image_png = page.get_pixmap(dpi=200).tobytes("png")
    image = Image.open(io.BytesIO(image_png))
    confiance = confiance_moyenne(image)
    if confiance >= SEUIL_CONFIANCE_OCR:
        print(f"  OCR {etiquette} : confiance {confiance:.1f} -> lecture normale")
        return pytesseract.image_to_string(image, lang=LANGUE_OCR)
    print(f"  OCR {etiquette} : confiance {confiance:.1f} -> relecture avec prétraitement")
    return pytesseract.image_to_string(preparer_image(image), lang=LANGUE_OCR, config="--psm 6")


def lire_pdf(chemin: Path) -> tuple[str, str]:
    """Lit un PDF. Retourne (texte, mode) avec mode = 'natif', 'ocr' ou 'mixte'."""
    pages, modes = [], set()
    with pymupdf.open(chemin) as pdf:
        for numero, page in enumerate(pdf):
            texte = page.get_text().strip()
            if len(texte) >= SEUIL_TEXTE_PAR_PAGE:
                # page avec du texte : on le relit en Markdown pour garder la structure des tableaux
                # (get_text() met chaque cellule sur une ligne et fait perdre les colonnes)
                texte = pymupdf4llm.to_markdown(pdf, pages=[numero]).strip()
                modes.add("natif")
            else:
                texte = ocr_page(page, f"{chemin.name} p.{numero + 1}").strip()
                modes.add("ocr")
            pages.append(texte)
    mode = modes.pop() if len(modes) == 1 else "mixte"
    return "\n\n".join(pages), mode


def lire_document(chemin: Path) -> tuple[str, str]:
    """Retourne (texte, mode de lecture) selon l'extension du fichier."""
    extension = chemin.suffix.lower()
    if extension == ".docx":
        return lire_word(chemin), "word"
    if extension == ".pdf":
        return lire_pdf(chemin)
    raise ValueError(f"Format non géré : {chemin.name}")


def main(cibles: list[str]) -> None:
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    fichiers = []
    for cible in cibles or [str(RACINE / "data" / "raw")]:
        p = Path(cible)
        fichiers += sorted(p.rglob("*")) if p.is_dir() else [p]
    fichiers = [f for f in fichiers if f.suffix.lower() in (".docx", ".pdf")]
    if not fichiers:
        print("Aucun fichier .docx ou .pdf trouvé.")
        return
    for f in fichiers:
        try:
            texte, mode = lire_document(f)
        except Exception as erreur:
            print(f"ERREUR {f.name} : {erreur}")
            continue
        (DOSSIER_SORTIE / f"{f.stem}.txt").write_text(texte, encoding="utf-8")
        print(f"{f.name:60s} mode={mode:6s} {len(texte):6d} caractères")


if __name__ == "__main__":
    main(sys.argv[1:])
