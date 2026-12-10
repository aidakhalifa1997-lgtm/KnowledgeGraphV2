"""Diagnostic : à partir de quel score la recherche dans le texte devient-elle inutile ?

Pour chacune des 100 questions, on relève le meilleur score (cosinus) trouvé dans le texte des procédures,
SANS appliquer de seuil. On compare ensuite les questions avec réponse et les questions sans réponse.

Lancement (depuis la racine du projet) :
    python -m scripts.diagnostic_scores

Aucune modification du moteur : le script ne fait que lire l'index (100 appels d'embedding, quelques secondes).
Résultat détaillé : data/evaluation/diagnostic_scores.csv
"""
import csv
import re
import statistics
from pathlib import Path

from src.retrieval import vectoriel

QUESTIONS = Path("data/evaluation/questions_100.csv")
SORTIE = Path("data/evaluation/diagnostic_scores.csv")
SEUILS = [0.30, 0.35, 0.40, 0.45, 0.50]

with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
    questions = list(csv.DictReader(f, delimiter=";"))

lignes = []
for i, q in enumerate(questions, 1):
    trouves = vectoriel.chercher(q["question"], seuil=-1.0)      # seuil -1 : on garde tout
    meilleur = trouves[0]["score"] if trouves else None
    cite = bool(re.search(r"\b[A-Z]{2,3}-\d{2}\b", q["question"].upper()))
    lignes.append({"id": q["id"], "categorie": q["categorie"], "sous_categorie": q["sous_categorie"],
                   "procedure_citee": "oui" if cite else "non", "meilleur_score": meilleur})
    print(f"[{i}/{len(questions)}] {q['id']} {meilleur}")

with open(SORTIE, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()), delimiter=";")
    w.writeheader()
    w.writerows(lignes)


def resume(nom, groupe):
    scores = [l["meilleur_score"] for l in groupe if l["meilleur_score"] is not None]
    if not scores:
        print(f"{nom:32s} (aucun score)")
        return
    print(f"{nom:32s} n={len(scores):3d}  min={min(scores):.3f}  médiane={statistics.median(scores):.3f}  max={max(scores):.3f}")


print("\n=== Meilleur score par groupe ===")
resume("Avec réponse (70)", [l for l in lignes if l["categorie"] != "sans_reponse"])
resume("Sans réponse (30)", [l for l in lignes if l["categorie"] == "sans_reponse"])
for sc in ["entite_absente", "detail_absent", "hors_perimetre", "procedure_inexistante"]:
    resume(f"  dont {sc}", [l for l in lignes if l["sous_categorie"] == sc])

print("\n=== Effet d'un seuil (questions SANS procédure citée, seules concernées par le seuil) ===")
print("seuil   sans réponse coupées   avec réponse coupées")
sans_ref = [l for l in lignes if l["procedure_citee"] == "non" and l["meilleur_score"] is not None]
sr = [l for l in sans_ref if l["categorie"] == "sans_reponse"]
ar = [l for l in sans_ref if l["categorie"] != "sans_reponse"]
for s in SEUILS:
    coupees_sr = sum(1 for l in sr if l["meilleur_score"] < s)
    coupees_ar = sum(1 for l in ar if l["meilleur_score"] < s)
    print(f"{s:.2f}    {coupees_sr:3d} / {len(sr):<3d}              {coupees_ar:3d} / {len(ar):<3d}")
print(f"\nDétail : {SORTIE}")
