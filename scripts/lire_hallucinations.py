"""Affiche les réponses classées « hallucination » d'une série, pour les lire une par une.

Lancement :  python -m scripts.lire_hallucinations ana-ultra
"""
import csv
import sys
from pathlib import Path

serie = sys.argv[1] if len(sys.argv) > 1 else "ana-ultra"
fichier = Path("data/evaluation") / f"notation_100_hybride_{serie}.csv"
with open(fichier, encoding="utf-8-sig", newline="") as f:
    lignes = list(csv.DictReader(f, delimiter=";"))

for l in lignes:
    if (l["verdict_final"] or l["verdict_auto"]) == "hallucination":
        print(f"\n=== {l['id']} ({l['sous_categorie']}) ===")
        print("Question :", l["question"])
        print("Réponse  :", l["reponse"])
