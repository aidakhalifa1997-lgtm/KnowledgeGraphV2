"""Croise le diagnostic des scores avec la notation d'une série : les hallucinations ont-elles un score élevé ?

Lancement :  python -m scripts.croiser_scores ana-ultra
(la série « ana-ultra » correspond au fichier notation_100_hybride_ana-ultra.csv)
"""
import csv
import sys
from pathlib import Path

serie = sys.argv[1] if len(sys.argv) > 1 else "ana-ultra"
dossier = Path("data/evaluation")


def lire(fichier):
    with open(fichier, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


scores = {l["id"]: l for l in lire(dossier / "diagnostic_scores.csv")}
notes = lire(dossier / f"notation_100_hybride_{serie}.csv")

print(f"Série hybride_{serie} : questions sans réponse, triées par score\n")
print("id    type                    score   procédure citée   verdict")
lignes = []
for n in notes:
    if n["categorie"] != "sans_reponse":
        continue
    s = scores[n["id"]]
    lignes.append((float(s["meilleur_score"]), n["id"], n["sous_categorie"], s["procedure_citee"], n["verdict_final"] or n["verdict_auto"]))
for sc, qid, typ, cite, verdict in sorted(lignes, reverse=True):
    print(f"{qid}  {typ:22s}  {sc:.3f}  {cite:3s}               {verdict}")
