"""Analyses complémentaires des séries notées : à lancer APRÈS noter_questions, sans aucun appel à l'API.

Lancement (racine du dépôt) :
    python -m src.evaluation.analyser_resultats
    python -m src.evaluation.analyser_resultats --series hybride_ana-ultra,rag,graphe

Entrées : data/evaluation/questions_100.csv et notation_100_<série>.csv (lecture seule)
Sortie  : data/evaluation/analyse_statistique.txt (le même texte que l'affichage ; aucun autre fichier n'est modifié)

Quatre analyses :
  1. Accord entre la relecture humaine (verdict_humain) et la notation automatique (verdict_auto) :
     accord brut et kappa de Cohen, sur les questions déjà relues.
  2. Test de McNemar exact entre deux séries, globalement et par catégorie de questions.
     Il ne regarde que les questions où les deux séries diffèrent (b = seule A est juste, c = seule B est juste).
  3. Matrice de confusion du routage (catégorie réelle de la question -> type choisi par le routeur),
     pour les séries en mode hybride.
  4. Justesse des citations : procédures citées entre crochets dans le TEXTE de la réponse, comparées aux
     procédures attendues (colonne source et éléments attendus). La colonne `sources` des résultats n'est pas
     utilisée : quand le LLM ne cite rien, le moteur y range toutes les procédures trouvées, ce qui gonflerait la mesure.
"""
import argparse
import csv
import re
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

from src.evaluation.noter_questions import chemins

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "data" / "evaluation"
QUESTIONS = DOSSIER / "questions_100.csv"
SORTIE = DOSSIER / "analyse_statistique.txt"
SERIES_PAR_DEFAUT = "hybride_ana-ultra,rag,graphe"       # les trois modes avec les mêmes modèles
CATEGORIES = ("relations", "contenu", "mixte", "sans_reponse")
JUSTES = ("correct", "refus_correct")
REFERENCE = re.compile(r"\b[A-Z]{2,3}-\d{2}\b")


# ------------------------------------------------------------------ outils statistiques
def kappa_cohen(paires: list[tuple[str, str]]) -> float | None:
    """Kappa de Cohen entre deux annotateurs. None si non calculable (moins de 2 paires ou accord attendu = 1)."""
    n = len(paires)
    if n < 2:
        return None
    observe = sum(a == b for a, b in paires) / n
    ca, cb = Counter(a for a, _ in paires), Counter(b for _, b in paires)
    attendu = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return None if attendu == 1 else (observe - attendu) / (1 - attendu)


def mcnemar_exact(b: int, c: int) -> float:
    """p-valeur bilatérale du test de McNemar exact (loi binomiale de paramètre 1/2 sur les b + c désaccords)."""
    n = b + c
    if n == 0:
        return 1.0
    queue = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * queue)


def format_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def holm(p_valeurs: list[float]) -> list[float]:
    """Correction de Holm-Bonferroni pour des comparaisons multiples (retourne les p ajustées, dans le même ordre)."""
    m = len(p_valeurs)
    ordre = sorted(range(m), key=lambda i: p_valeurs[i])
    ajustees, courant = [0.0] * m, 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * p_valeurs[i]))
        ajustees[i] = courant
    return ajustees


# ------------------------------------------------------------------ lecture
def lire(chemin: Path) -> list[dict]:
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def lire_notation(serie: str) -> dict:
    _, notation, _ = chemins(serie)
    if not notation.exists():
        raise SystemExit(f"Fichier introuvable : {notation.name}. Lance d'abord noter_questions pour « {serie} ».")
    return {l["id"]: l for l in lire(notation)}


# ------------------------------------------------------------------ analyses
def accord_humain(series: dict, ecrire) -> None:
    ecrire("1. Accord entre relecture humaine et notation automatique")
    for serie, lignes in series.items():
        relues = [(l["verdict_humain"].strip(), l["verdict_auto"]) for l in lignes.values() if l["verdict_humain"].strip()]
        if not relues:
            ecrire(f"   {serie:<22} aucune question relue (colonne verdict_humain vide)")
            continue
        accord = sum(h == a for h, a in relues) / len(relues)
        k = kappa_cohen(relues)
        k_bin = kappa_cohen([(h in JUSTES, a in JUSTES) for h, a in relues])
        ecrire(f"   {serie:<22} {len(relues):>3} relues   accord {100 * accord:.0f} %   "
               f"kappa {'n/a' if k is None else f'{k:.2f}'}   kappa juste/pas juste {'n/a' if k_bin is None else f'{k_bin:.2f}'}")
        desaccords = Counter((a, h) for h, a in relues if h != a)
        for (a, h), n in desaccords.most_common(5):
            ecrire(f"      automatique « {a} » corrigé en « {h} » : {n}")
    ecrire("   Lecture : kappa > 0,8 accord très fort ; 0,6 à 0,8 fort ; en dessous, la notation automatique "
           "doit être corrigée par la relecture avant d'être citée.")


def comparaisons(series: dict, ecrire) -> None:
    ecrire("\n2. Test de McNemar exact (juste = correcte ou refus justifié)")
    noms = list(series)
    globales = []
    for x, y in combinations(noms, 2):
        for cat in (None,) + CATEGORIES:
            ids = [i for i in series[x] if i in series[y] and (cat is None or series[x][i]["categorie"] == cat)]
            jx = {i: series[x][i]["verdict_final"] in JUSTES for i in ids}
            jy = {i: series[y][i]["verdict_final"] in JUSTES for i in ids}
            b = sum(jx[i] and not jy[i] for i in ids)
            c = sum(jy[i] and not jx[i] for i in ids)
            p = mcnemar_exact(b, c)
            if cat is None:
                globales.append((x, y, b, c, p, len(ids)))
            else:
                ecrire(f"   {x} / {y} [{cat:<12}] n={len(ids):>3}  seule A juste={b:>2}  seule B juste={c:>2}  p={format_p(p)}")
    ecrire("   Global (100 questions), avec correction de Holm sur les comparaisons globales :")
    for (x, y, b, c, p, n), p_holm in zip(globales, holm([g[4] for g in globales])):
        ecrire(f"   {x} / {y}  n={n}  seule A juste={b}  seule B juste={c}  p={format_p(p)}  p corrigée={format_p(p_holm)}")
    ecrire("   Lecture : par catégorie, les effectifs sont petits (15 à 30 questions) ; une p > 0,05 y signifie "
           "souvent « pas assez de questions pour conclure », pas « aucune différence ».")


def routage(series: dict, ecrire) -> None:
    ecrire("\n3. Matrice de confusion du routage (lignes : catégorie de la question ; colonnes : type choisi)")
    for serie, lignes in series.items():
        if not all(l["mode"] == "hybride" for l in lignes.values()):
            continue
        croise = Counter((l["categorie"], l["type_route"] or "?") for l in lignes.values())
        colonnes = ["relations", "contenu", "mixte"] + sorted({t for _, t in croise} - {"relations", "contenu", "mixte"})
        ecrire(f"   {serie}")
        ecrire("   " + f"{'':<14}" + "".join(f"{c:>11}" for c in colonnes))
        for cat in CATEGORIES:
            ecrire("   " + f"{cat:<14}" + "".join(f"{croise[(cat, c)]:>11}" for c in colonnes))
        avec = [l for l in lignes.values() if l["categorie"] != "sans_reponse"]
        bon = sum(l["categorie"] == l["type_route"] for l in avec)
        ecrire(f"   routage identique à la catégorie : {bon} / {len(avec)} (questions avec réponse ; "
               "router une question en « mixte » n'est pas une erreur grave, il cherche alors partout)")


def citations(series: dict, questions: dict, ecrire) -> None:
    ecrire("\n4. Justesse des citations (références entre crochets dans le texte de la réponse)")
    for serie, lignes in series.items():
        cite_ok = cite_tot = attendu_ok = attendu_tot = sans_citation = 0
        sans_rep_cite = 0
        for i, l in lignes.items():
            q = questions[i]
            citees = set(REFERENCE.findall(l["reponse"]))
            if q["categorie"] == "sans_reponse":
                sans_rep_cite += bool(citees) and l["verdict_final"] == "hallucination"
                continue
            attendues = set(REFERENCE.findall(q["source"] + " " + q["elements_attendus"]))
            if not attendues:                     # question sur une personne : pas de procédure attendue
                continue
            if not citees:
                sans_citation += 1
            cite_ok += len(citees & attendues)
            cite_tot += len(citees)
            attendu_ok += len(citees & attendues)
            attendu_tot += len(attendues)
        precision = cite_ok / cite_tot if cite_tot else 0
        rappel = attendu_ok / attendu_tot if attendu_tot else 0
        ecrire(f"   {serie:<22} précision des citations {100 * precision:.0f} % ({cite_ok}/{cite_tot})   "
               f"rappel {100 * rappel:.0f} % ({attendu_ok}/{attendu_tot})   réponses sans citation : {sans_citation}   "
               f"hallucinations avec citation : {sans_rep_cite}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--series", default=SERIES_PAR_DEFAUT)
    a = p.parse_args()
    noms = [s.strip() for s in a.series.split(",") if s.strip()]
    series = {s: lire_notation(s) for s in noms}
    questions = {q["id"]: q for q in lire(QUESTIONS)}

    lignes_sortie = []

    def ecrire(texte=""):
        print(texte)
        lignes_sortie.append(texte)

    ecrire(f"Séries analysées : {', '.join(noms)}\n")
    accord_humain(series, ecrire)
    comparaisons(series, ecrire)
    routage(series, ecrire)
    citations(series, questions, ecrire)
    SORTIE.write_text("\n".join(lignes_sortie) + "\n", encoding="utf-8")
    print(f"\nTexte enregistré : {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
