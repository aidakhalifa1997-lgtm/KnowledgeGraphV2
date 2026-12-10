"""Pose les 100 questions au chatbot et enregistre chaque réponse.

Lancement (depuis la racine du projet) :
    python -m src.evaluation.executer_questions                 mode hybride (OriziaBot complet)
    python -m src.evaluation.executer_questions --mode rag      RAG seul (texte uniquement)
    python -m src.evaluation.executer_questions --mode graphe   graphe seul (Neo4j uniquement)

Un fichier de résultats par série : data/evaluation/resultats_100_<série>.csv
(la série est le mode, éventuellement suivi d'une étiquette : --etiquette ultra donne « hybride_ultra »).

Le fichier est réécrit après CHAQUE question : si le programme s'arrête (coupure réseau, service
NVIDIA indisponible, Ctrl+C), il suffit de relancer la même commande. Les questions déjà traitées
sont sautées, celles qui ont échoué (erreur ou alerte) sont retentées.

Chaque ligne garde le mode et les modèles utilisés. Si tu changes de modèle en cours de route, le
programme refuse de mélanger deux modèles dans un même fichier : utilise --refaire ou une autre --etiquette.

Options :
    --mode rag          hybride (défaut), rag ou graphe
    --etiquette ultra   nom ajouté à la série (pour comparer plusieurs LLM)
    --limite 5          ne traite que 5 questions (test rapide)
    --ids Q001,Q007     ne traite que ces questions
    --refaire           efface les résultats de cette série et recommence tout
    --pause 2           secondes d'attente entre deux questions (défaut : 1)
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "data" / "evaluation"
QUESTIONS = DOSSIER / "questions_100.csv"
MODES = ("hybride", "rag", "graphe")
CHAMPS = ["id", "statut", "duree_s", "mode", "modele_analyse", "modele_reponse", "modele_embeddings",
          "type", "nb_resultats_graphe", "nb_passages", "reponse", "sources", "explication", "alerte",
          "erreur", "date"]


def nom_serie(mode, etiquette=""):
    return f"{mode}_{etiquette}" if etiquette else mode


def fichier_resultats(serie):
    return DOSSIER / f"resultats_100_{serie}.csv"


def lire_questions():
    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def lire_resultats(fichier):
    if not fichier.exists():
        return {}
    with open(fichier, encoding="utf-8-sig", newline="") as f:
        return {ligne["id"]: ligne for ligne in csv.DictReader(f, delimiter=";")}


def ecrire_resultats(resultats, fichier):
    """Écriture atomique : fichier temporaire puis remplacement."""
    DOSSIER.mkdir(parents=True, exist_ok=True)
    temporaire = fichier.with_suffix(".tmp")
    with open(temporaire, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHAMPS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        for ident in sorted(resultats):
            w.writerow(resultats[ident])
    os.replace(temporaire, fichier)


def nb_lignes_graphe(r):
    """Nombre de faits trouvés par le graphe (0 si le graphe n'a pas été utilisé)."""
    g = r.get("resultats_graphe")
    if isinstance(g, dict):
        return len(g.get("lignes") or [])
    return len(g or [])


def poser(question, poser_question, mode, infos):
    """Pose une question (2 essais) et renvoie la ligne de résultat.
    Un essai est raté s'il y a une exception OU une alerte du moteur (ex. recherche dans le texte indisponible) :
    sans cela, une panne passerait pour un refus de répondre."""
    erreur, derniere = "", None
    for essai in (1, 2):
        debut = time.time()
        try:
            r = poser_question(question, mode=mode)
            alerte = r.get("alerte", "") or ""
            derniere = {
                "statut": "alerte" if alerte else "ok",
                "duree_s": round(time.time() - debut, 1),
                "type": r.get("type", ""),
                "nb_resultats_graphe": nb_lignes_graphe(r),
                "nb_passages": len(r.get("passages") or []),
                "reponse": r.get("reponse", ""),
                "sources": json.dumps(r.get("sources", ""), ensure_ascii=False, default=str),
                "explication": json.dumps(r.get("explication", ""), ensure_ascii=False, default=str),
                "alerte": alerte,
                "erreur": alerte,
            }
            if not alerte:
                return {**infos, **derniere}
            erreur = alerte
        except Exception as e:                       # on garde la cause pour le mémoire
            erreur = f"{type(e).__name__}: {e}"
            derniere = None
        if essai == 1:
            time.sleep(5)
    if derniere:                                     # alerte persistante : on garde la réponse, marquée « alerte »
        return {**infos, **derniere}
    return {**infos, "statut": "erreur", "duree_s": "", "type": "", "nb_resultats_graphe": "",
            "nb_passages": "", "reponse": "", "sources": "", "explication": "", "alerte": "", "erreur": erreur}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="hybride")
    p.add_argument("--etiquette", default="")
    p.add_argument("--limite", type=int)
    p.add_argument("--ids")
    p.add_argument("--refaire", action="store_true")
    p.add_argument("--pause", type=float, default=1.0)
    a = p.parse_args()

    from src.agent import moteur                      # import tardif : charge l'index
    from src.retrieval import vectoriel

    infos = {"mode": a.mode,
             "modele_analyse": getattr(moteur, "MODELE", ""),
             "modele_reponse": getattr(moteur, "MODELE_REPONSE", ""),
             "modele_embeddings": getattr(vectoriel, "MODELE_EMBED", "")}
    serie = nom_serie(a.mode, a.etiquette)
    fichier = fichier_resultats(serie)
    print(f"Série « {serie} » : mode {a.mode}, modèle d'analyse {infos['modele_analyse']}, "
          f"modèle de réponse {infos['modele_reponse']}, embeddings {infos['modele_embeddings']}", flush=True)

    questions = lire_questions()
    if a.ids:
        voulues = set(a.ids.split(","))
        questions = [q for q in questions if q["id"] in voulues]
    resultats = {} if a.refaire else lire_resultats(fichier)
    deja = {(l.get("modele_analyse", ""), l.get("modele_reponse", ""), l.get("modele_embeddings", "")) for l in resultats.values()}
    actuel = (infos["modele_analyse"], infos["modele_reponse"], infos["modele_embeddings"])
    if deja and deja != {actuel}:
        print("Ce fichier contient des résultats obtenus avec d'autres modèles :", file=sys.stderr)
        for d in sorted(deja):
            print("   ", d, file=sys.stderr)
        print("Pour ne pas mélanger deux modèles : relance avec --refaire, ou choisis une autre --etiquette.", file=sys.stderr)
        sys.exit(1)
    a_faire = [q for q in questions if resultats.get(q["id"], {}).get("statut") != "ok"]
    if a.limite:
        a_faire = a_faire[:a.limite]
    print(f"{len(questions)} questions, {len(a_faire)} à traiter.", flush=True)

    for i, q in enumerate(a_faire, 1):
        ligne = poser(q["question"], moteur.poser_question, a.mode, infos)
        ligne["id"] = q["id"]
        ligne["date"] = datetime.now().isoformat(timespec="seconds")
        resultats[q["id"]] = ligne
        ecrire_resultats(resultats, fichier)
        print(f"[{i}/{len(a_faire)}] {q['id']} {ligne['statut']:6} "
              f"{ligne['duree_s']}s  {ligne['type']}", flush=True)
        time.sleep(a.pause)

    erreurs = [k for k, v in resultats.items() if v["statut"] != "ok"]
    print(f"Terminé. Réponses obtenues : {len(resultats) - len(erreurs)}, en erreur ou en alerte : {len(erreurs)}.")
    if erreurs:
        print("Relance la même commande pour retenter :", ", ".join(sorted(erreurs)))


if __name__ == "__main__":
    main()
