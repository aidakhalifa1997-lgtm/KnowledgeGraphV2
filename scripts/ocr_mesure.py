"""Compare la lecture OCR « de départ » (celle du projet) et la lecture avec prétraitement de l'image.
Ne modifie rien dans le projet.

Usage (depuis la racine du dépôt) :
    python scripts/ocr_mesure.py data/raw/<fichier>.pdf

Écrit dans data/ocr_tests/ : l'image de chaque page (départ et prétraitée) et les deux textes lus.
Affiche, par page et pour chaque lecture : nombre de mots lus, confiance moyenne de Tesseract (0 à 100),
nombre de mots fiables (confiance >= 60).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytesseract
from PIL import Image, ImageFilter

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "data" / "ocr_tests"
LANGUE = "fra"
SEUIL_FIABLE = 60


def preparer(image: Image.Image) -> Image.Image:
    """Prétraitement : niveaux de gris, suppression de l'éclairage inégal, contraste, agrandissement x2, netteté."""
    gris = image.convert("L")
    g = np.asarray(gris, dtype=np.float32)
    fond = np.asarray(gris.filter(ImageFilter.GaussianBlur(25)), dtype=np.float32)
    plat = np.clip(g / np.maximum(fond, 1.0) * 255.0, 0, 255)
    plat = (plat - plat.min()) / max(plat.max() - plat.min(), 1.0) * 255.0
    img = Image.fromarray(plat.astype("uint8"))
    img = img.resize((img.width * 2, img.height * 2), Image.BICUBIC)
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=0))


def lire(image: Image.Image, config: str = "") -> tuple[str, list[float]]:
    """Retourne le texte lu et la confiance de chaque mot."""
    donnees = pytesseract.image_to_data(image, lang=LANGUE, config=config, output_type=pytesseract.Output.DICT)
    confiances = [float(c) for t, c in zip(donnees["text"], donnees["conf"]) if t.strip() and float(c) >= 0]
    texte = pytesseract.image_to_string(image, lang=LANGUE, config=config).strip()
    return texte, confiances


def resume(confiances: list[float]) -> str:
    if not confiances:
        return "  0 mots"
    moyenne = sum(confiances) / len(confiances)
    fiables = sum(1 for c in confiances if c >= SEUIL_FIABLE)
    return f"{len(confiances):4d} mots | conf {moyenne:4.1f} | fiables {fiables:4d}"


def mesurer(chemin: str) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    nom = Path(chemin).stem[:14]
    textes = {"depart": [], "prep": []}
    toutes = {"depart": [], "prep": []}
    print(f"Fichier : {Path(chemin).name}")
    print(f"  {'page':6s}| {'DE DÉPART (200 dpi)':36s}| PRÉTRAITÉ (x2, netteté, psm 6)")
    with pymupdf.open(chemin) as pdf:
        for numero, page in enumerate(pdf, start=1):
            image = Image.open(io.BytesIO(page.get_pixmap(dpi=200).tobytes("png")))
            prep = preparer(image)
            if numero == 1:
                image.save(SORTIE / f"{nom}_p1_depart.png")
                prep.save(SORTIE / f"{nom}_p1_pretraitee.png")
            t0, c0 = lire(image)
            t1, c1 = lire(prep, "--psm 6")
            textes["depart"].append(t0); textes["prep"].append(t1)
            toutes["depart"] += c0; toutes["prep"] += c1
            print(f"  p.{numero:<4d}| {resume(c0):36s}| {resume(c1)}")
    print(f"  {'TOTAL':6s}| {resume(toutes['depart']):36s}| {resume(toutes['prep'])}")
    (SORTIE / f"{nom}_texte_depart.txt").write_text("\n\n".join(textes["depart"]), encoding="utf-8")
    (SORTIE / f"{nom}_texte_pretraite.txt").write_text("\n\n".join(textes["prep"]), encoding="utf-8")
    print(f"Fichiers écrits dans {SORTIE}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python scripts/ocr_mesure.py <fichier.pdf>")
    mesurer(sys.argv[1])
