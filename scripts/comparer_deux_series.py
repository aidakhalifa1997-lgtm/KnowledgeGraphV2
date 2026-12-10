"""Diagnostic : pourquoi deux séries de même configuration donnent-elles des résultats différents ?

Compare question par question deux fichiers de résultats et sépare :
  - le CONTEXTE récupéré (type de question, résultats du graphe, passages, sources)
  - la RÉPONSE rédigée.

Usage (depuis la racine du projet, environnement activé) :
    python -m scripts.comparer_deux_series hybride_ref hybride_ref2
"""
import csv
import sys
from pathlib import Path

DOSSIER = Path("data/evaluation")


def lire(serie):
    chemin = DOSSIER / f"resultats_100_{serie}.csv"
    if not chemin.exists():
        print(f"Fichier introuvable : {chemin}")
        sys.exit(1)
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f, delimiter=";")}


def contexte(r):
    return (
        r.get("type", ""),
        r.get("nb_resultats_graphe", ""),
        r.get("nb_passages", ""),
        r.get("sources", "").strip(),
    )


def normaliser(texte):
    return " ".join((texte or "").split())


if len(sys.argv) != 3:
    print("Usage : python -m scripts.comparer_deux_series <serie_A> <serie_B>")
    sys.exit(1)

a, b = lire(sys.argv[1]), lire(sys.argv[2])
communs = sorted(set(a) & set(b))

# Les modèles utilisés doivent être les mêmes pour que le diagnostic ait un sens.
for champ in ("modele_analyse", "modele_reponse", "modele_embeddings"):
    va = {r.get(champ, "") for r in a.values()}
    vb = {r.get(champ, "") for r in b.values()}
    print(f"{champ:18} A={sorted(va)}  B={sorted(vb)}")
print(f"Dates  A : {min(r.get('date','') for r in a.values())} → {max(r.get('date','') for r in a.values())}")
print(f"Dates  B : {min(r.get('date','') for r in b.values())} → {max(r.get('date','') for r in b.values())}")
print()

ctx_diff, ctx_meme_rep_diff, tout_meme = [], [], []
type_diff, graphe_diff, passages_diff, sources_diff = [], [], [], []
for i in communs:
    ra, rb = a[i], b[i]
    ca, cb = contexte(ra), contexte(rb)
    if ca[0] != cb[0]:
        type_diff.append(i)
    if ca[1] != cb[1]:
        graphe_diff.append(i)
    if ca[2] != cb[2]:
        passages_diff.append(i)
    if ca[3] != cb[3]:
        sources_diff.append(i)
    meme_rep = normaliser(ra.get("reponse")) == normaliser(rb.get("reponse"))
    if ca != cb:
        ctx_diff.append(i)
    elif not meme_rep:
        ctx_meme_rep_diff.append(i)
    else:
        tout_meme.append(i)

n = len(communs)
print(f"Questions comparées : {n}")
print(f"  Contexte ET réponse identiques                : {len(tout_meme)}")
print(f"  Contexte identique, réponse différente (LLM)  : {len(ctx_meme_rep_diff)}")
print(f"  Contexte différent (routage, graphe, passages): {len(ctx_diff)}")
print()
print("Détail des différences de contexte :")
print(f"  type de question différent      : {len(type_diff)}  {type_diff[:15]}")
print(f"  résultats du graphe différents  : {len(graphe_diff)}  {graphe_diff[:15]}")
print(f"  nombre de passages différent    : {len(passages_diff)}  {passages_diff[:15]}")
print(f"  sources citées différentes      : {len(sources_diff)}  {sources_diff[:15]}")
print()
print("Contexte identique mais réponse différente (premières questions) :")
print(f"  {ctx_meme_rep_diff[:20]}")
