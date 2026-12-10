"""Compare plusieurs séries de résultats (modes RAG / graphe / hybride, ou plusieurs LLM).

Lancement (depuis la racine du projet), après avoir noté chaque série avec noter_questions :
    python -m src.evaluation.comparer_series                          compare hybride, rag, graphe
    python -m src.evaluation.comparer_series --series hybride,hybride_ultra,hybride_glm

Entrées : data/evaluation/notation_100_<série>.csv (verdict_humain pris en compte s'il est rempli)
Sortie  : data/evaluation/comparaison_series.csv

Lecture des résultats :
  - Avec 100 questions, un écart de quelques points peut être dû au hasard. L'intervalle de confiance à 95 %
    (méthode de Wilson) de l'accuracy en donne l'ordre de grandeur ; si les intervalles se chevauchent
    largement, on ne peut pas conclure à une différence.
  - « Questions où seule la série A est juste » compte les questions sur lesquelles deux séries diffèrent
    (une question est juste si la réponse est correcte, ou si le refus est justifié).
"""
import argparse
import csv
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.evaluation.noter_questions import chemins, indicateurs, pct

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "data" / "evaluation"
SORTIE = DOSSIER / "comparaison_series.csv"
JUSTES = ("correct", "refus_correct")


def wilson(x, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion x/n (méthode de Wilson)."""
    if not n:
        return 0.0, 0.0
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - demi, centre + demi


def lire_notation(serie):
    _, notation, _ = chemins(serie)
    if not notation.exists():
        raise SystemExit(f"Fichier introuvable : {notation.name}. Lance d'abord noter_questions pour la série « {serie} ».")
    with open(notation, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def durees(lignes):
    v = []
    for l in lignes:
        try:
            v.append(float(l["duree_s"]))
        except (ValueError, KeyError):
            pass
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--series", default="hybride,rag,graphe")
    a = p.parse_args()
    series = [s.strip() for s in a.series.split(",") if s.strip()]

    donnees = {s: lire_notation(s) for s in series}
    k = {s: indicateurs(donnees[s]) for s in series}

    tableau = []                                           # [(libellé, [valeur par série])]

    def ajouter(libelle, f):
        tableau.append((libelle, [f(s) for s in series]))

    def titre(libelle):
        tableau.append((f"— {libelle} —", [""] * len(series)))

    titre("Indicateurs globaux (100 questions)")
    ajouter("Accuracy", lambda s: f"{100 * k[s]['accuracy']:.1f} %")
    ajouter("  intervalle de confiance à 95 % (Wilson)",
            lambda s: "{:.0f} – {:.0f} %".format(*(100 * x for x in wilson(k[s]["bonnes"] + k[s]["s"]["refus_correct"], k[s]["total"]))))
    ajouter("Précision (correctes / réponses données)", lambda s: f"{100 * k[s]['precision']:.1f} %")
    ajouter("Rappel (correctes / 70)", lambda s: f"{100 * k[s]['rappel']:.1f} %")
    ajouter("F1", lambda s: f"{100 * k[s]['f1']:.1f} %")
    ajouter("Taux d'hallucination (sur les 30 sans réponse)", lambda s: pct(k[s]["halluc"], k[s]["n_sans"]))
    ajouter("Refus justifiés (sur les 30 sans réponse)", lambda s: f"{k[s]['s']['refus_correct']} / {k[s]['n_sans']}")
    ajouter("Refus à tort (sur les 70 avec réponse)", lambda s: f"{k[s]['c']['refus']} / {k[s]['n_rep']}")
    ajouter("Questions en erreur technique", lambda s: k[s]["erreurs"])

    titre("Réponses correctes par catégorie")
    for cat, n in (("relations", 30), ("contenu", 25), ("mixte", 15)):
        def f(s, cat=cat):
            sous = [l for l in donnees[s] if l["categorie"] == cat]
            return f"{sum(1 for l in sous if l['verdict_final'] == 'correct')} / {len(sous)}"
        ajouter(f"{cat}", f)
    titre("Refus justifiés par type de question sans réponse")
    for sc in sorted({l["sous_categorie"] for l in donnees[series[0]] if l["categorie"] == "sans_reponse"}):
        def f(s, sc=sc):
            sous = [l for l in donnees[s] if l["categorie"] == "sans_reponse" and l["sous_categorie"] == sc]
            return f"{sum(1 for l in sous if l['verdict_final'] == 'refus_correct')} / {len(sous)}"
        ajouter(sc, f)

    titre("Durée de réponse")
    ajouter("Moyenne (s)", lambda s: f"{statistics.mean(durees(donnees[s])):.1f}" if durees(donnees[s]) else "n/a")
    ajouter("Médiane (s)", lambda s: f"{statistics.median(durees(donnees[s])):.1f}" if durees(donnees[s]) else "n/a")

    largeur = max(len(s) for s in series) + 2
    print("\n" + f"{'':<54}" + "".join(f"{s:>{max(largeur, 12)}}" for s in series))
    for libelle, valeurs in tableau:
        print(f"{libelle:<54}" + "".join(f"{str(v):>{max(largeur, 12)}}" for v in valeurs))

    if len(series) > 1:
        print("\nQuestions sur lesquelles deux séries diffèrent (juste = correcte ou refus justifié) :")
        par_id = {s: {l["id"]: l["verdict_final"] in JUSTES for l in donnees[s]} for s in series}
        for x, y in combinations(series, 2):
            seul_x = sorted(i for i in par_id[x] if par_id[x][i] and not par_id[y].get(i, False))
            seul_y = sorted(i for i in par_id[y] if par_id[y][i] and not par_id[x].get(i, False))
            print(f"  {x} contre {y} : seule « {x} » est juste sur {len(seul_x)} question(s), "
                  f"seule « {y} » est juste sur {len(seul_y)}.")
            tableau.append((f"Questions où seule « {x} » est juste face à « {y} »", [len(seul_x)] + [""] * (len(series) - 1)))
            tableau.append((f"Questions où seule « {y} » est juste face à « {x} »", [len(seul_y)] + [""] * (len(series) - 1)))

    with open(SORTIE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["indicateur"] + series)
        for libelle, valeurs in tableau:
            w.writerow([libelle] + valeurs)
    print(f"\nTableau enregistré : {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
