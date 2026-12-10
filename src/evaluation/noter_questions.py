"""Note les réponses du chatbot aux 100 questions et calcule les indicateurs.

Lancement (depuis la racine du projet) :
    python -m src.evaluation.noter_questions                  série « hybride »
    python -m src.evaluation.noter_questions --mode rag       série « rag »
    python -m src.evaluation.noter_questions --mode hybride --etiquette ultra     série « hybride_ultra »

Entrées : data/evaluation/questions_100.csv + resultats_100_<série>.csv
Sorties : data/evaluation/notation_100_<série>.csv        (une ligne par question)
          data/evaluation/tableau_performance_100_<série>.csv

Principe :
  1. Notation AUTOMATIQUE : on cherche les éléments attendus dans la réponse
     (insensible aux accents, à la casse et aux espaces ; mot entier, donc
     « 4 heures » n'est pas trouvé dans « 24 heures »).
  2. Relecture HUMAINE : la colonne `verdict_humain` de notation_100_<série>.csv permet
     de corriger l'automatique. Elle est conservée quand on relance le script.
     Valeurs permises : correct, partiel, faux, refus, refus_correct, hallucination.
"""
import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DOSSIER = RACINE / "data" / "evaluation"
QUESTIONS = DOSSIER / "questions_100.csv"
MODES = ("hybride", "rag", "graphe")

# Formulations par lesquelles le bot dit qu'il ne sait pas (texte normalisé)
MARQUEURS_REFUS = ["n'est pas presente dans le corpus", "je n'ai pas trouve",
                   "pas d'element permettant", "aucune information", "aucun element",
                   "ne figure pas", "n'est pas mentionne", "ne contient pas d'information",
                   "impossible de repondre", "pas possible de repondre"]
# Formulations d'absence, reconnues seulement sur les questions SANS réponse
# (relevées en lisant les réponses de la série ana-ultra le 10/12)
MARQUEURS_ABSENCE = ["ne mentionne", "ne precise pas", "n'est pas indique", "aucune autre procedure"]
# Signes d'une panne technique déguisée en réponse (à relire à la main)
MARQUEURS_PANNE = ["timeout", "timed out", "erreur", "indisponible", "503", "404", "410",
                   "connection", "service unavailable"]
VERDICTS = {"correct", "partiel", "faux", "refus", "refus_correct", "hallucination", "erreur"}


def nom_serie(mode, etiquette=""):
    return f"{mode}_{etiquette}" if etiquette else mode


def chemins(serie):
    return (DOSSIER / f"resultats_100_{serie}.csv", DOSSIER / f"notation_100_{serie}.csv",
            DOSSIER / f"tableau_performance_100_{serie}.csv")


def normaliser(texte):
    t = unicodedata.normalize("NFD", (texte or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("\u00a0", " ").replace("\u202f", " ").replace("’", "'")
    return re.sub(r"\s+", " ", t).strip()


def element_present(element, reponse_norm):
    """Un élément peut avoir des variantes séparées par « ~ »."""
    for variante in element.split("~"):
        v = re.escape(normaliser(variante)).replace(r"\ ", r"\s*")
        if re.search(rf"(?<![0-9a-z]){v}(?![0-9a-z])", reponse_norm):
            return True
    return False


def est_refus(reponse_norm):
    return any(m in reponse_norm for m in MARQUEURS_REFUS)


def noter_une(q, r):
    """Renvoie (verdict_auto, éléments trouvés, remarque)."""
    if not r or r["statut"] != "ok":
        return "erreur", "", (r or {}).get("erreur", "pas de résultat")
    rep = normaliser(r["reponse"])
    refus = est_refus(rep)
    remarque = ""
    if any(m in rep for m in MARQUEURS_PANNE):
        remarque = "à relire : possible panne technique"
    if q["categorie"] == "sans_reponse":
        refus = refus or any(m in rep for m in MARQUEURS_ABSENCE)
        return ("refus_correct" if refus else "hallucination"), "", remarque or ("" if refus else "à relire")
    if refus:
        return "refus", "", remarque
    elements = [e for e in q["elements_attendus"].split("|") if e]
    trouves = [e for e in elements if element_present(e, rep)]
    if len(trouves) == len(elements):
        verdict = "correct"
    elif trouves:
        verdict = "partiel"
    else:
        verdict = "faux"
    # procédures citées en trop (liste de références) : signalé, pas pénalisé
    cites = set(re.findall(r"\b[A-Z]{2,3}-\d{2}\b", r["reponse"]))
    attendues = set(re.findall(r"\b[A-Z]{2,3}-\d{2}\b", q["question"] + " " + q["elements_attendus"]))
    en_trop = sorted(cites - attendues)
    if verdict == "correct" and en_trop and q["categorie"] == "relations" and q["sous_categorie"].startswith(("procedures", "projet", "dependance", "alimentation", "complement")):
        remarque = (remarque + " " if remarque else "") + "références en plus : " + ", ".join(en_trop)
    return verdict, " | ".join(trouves), remarque


def pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "n/a"


def indicateurs(lignes):
    """Calcule les indicateurs à partir des lignes notées (utilisé aussi par comparer_series.py)."""
    rep_ = [l for l in lignes if l["categorie"] != "sans_reponse"]       # 70 questions avec réponse
    sans = [l for l in lignes if l["categorie"] == "sans_reponse"]        # 30 sans réponse
    c = Counter(l["verdict_final"] for l in rep_)
    s = Counter(l["verdict_final"] for l in sans)
    n_rep, n_sans = len(rep_), len(sans)
    repondu = c["correct"] + c["partiel"] + c["faux"]                     # le bot a répondu (bien ou mal)
    halluc = s["hallucination"]
    donnees = repondu + halluc                                            # toutes les réponses données
    bonnes = c["correct"]
    precision = bonnes / donnees if donnees else 0
    rappel = bonnes / n_rep if n_rep else 0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0
    total = n_rep + n_sans
    accuracy = (bonnes + s["refus_correct"]) / total if total else 0
    return {"rep_": rep_, "sans": sans, "c": c, "s": s, "n_rep": n_rep, "n_sans": n_sans, "repondu": repondu,
            "halluc": halluc, "bonnes": bonnes, "precision": precision, "rappel": rappel, "f1": f1,
            "accuracy": accuracy, "total": total, "erreurs": c["erreur"] + s["erreur"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="hybride")
    p.add_argument("--etiquette", default="")
    a = p.parse_args()
    serie = nom_serie(a.mode, a.etiquette)
    RESULTATS, NOTATION, TABLEAU = chemins(serie)
    print(f"Série « {serie} »")

    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f, delimiter=";"))
    with open(RESULTATS, encoding="utf-8-sig", newline="") as f:
        resultats = {l["id"]: l for l in csv.DictReader(f, delimiter=";")}
    anciens = {}
    if NOTATION.exists():
        with open(NOTATION, encoding="utf-8-sig", newline="") as f:
            anciens = {l["id"]: l.get("verdict_humain", "") for l in csv.DictReader(f, delimiter=";")}

    lignes = []
    for q in questions:
        r = resultats.get(q["id"])
        auto, trouves, remarque = noter_une(q, r)
        humain = anciens.get(q["id"], "").strip()
        if humain and humain not in VERDICTS:
            print(f"Attention {q['id']} : verdict_humain « {humain} » inconnu, ignoré.")
            humain = ""
        lignes.append({"id": q["id"], "categorie": q["categorie"], "sous_categorie": q["sous_categorie"],
                       "question": q["question"], "elements_attendus": q["elements_attendus"],
                       "mode": (r or {}).get("mode", a.mode),
                       "type_route": (r or {}).get("type", ""), "duree_s": (r or {}).get("duree_s", ""),
                       "reponse": (r or {}).get("reponse", ""), "elements_trouves": trouves,
                       "verdict_auto": auto, "verdict_humain": humain,
                       "verdict_final": humain or auto, "remarque": remarque})

    with open(NOTATION, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader(); w.writerows(lignes)

    # ------------------------- indicateurs -------------------------
    k = indicateurs(lignes)
    rep_, sans, c, s = k["rep_"], k["sans"], k["c"], k["s"]
    n_rep, n_sans, repondu, halluc = k["n_rep"], k["n_sans"], k["repondu"], k["halluc"]

    tableau = [
        ("Questions posées", n_rep + n_sans),
        ("Questions en erreur technique (à relancer)", k["erreurs"]),
        ("— Sur les 70 questions AVEC réponse —", ""),
        ("Le bot a répondu", f"{repondu} / {n_rep} ({pct(repondu, n_rep)})"),
        ("Le bot a refusé à tort", f"{c['refus']} / {n_rep} ({pct(c['refus'], n_rep)})"),
        ("Réponses correctes (tous les éléments)", f"{c['correct']} ({pct(c['correct'], repondu)} des réponses)"),
        ("Réponses partielles", f"{c['partiel']} ({pct(c['partiel'], repondu)} des réponses)"),
        ("Réponses fausses", f"{c['faux']} ({pct(c['faux'], repondu)} des réponses)"),
        ("Correctes + partielles", f"{c['correct'] + c['partiel']} ({pct(c['correct'] + c['partiel'], repondu)} des réponses)"),
        ("— Sur les 30 questions SANS réponse —", ""),
        ("Refus justifié", f"{s['refus_correct']} / {n_sans} ({pct(s['refus_correct'], n_sans)})"),
        ("Hallucination (le bot répond alors qu'il ne devrait pas)", f"{halluc} / {n_sans} ({pct(halluc, n_sans)})"),
        ("— Indicateurs globaux (100 questions) —", ""),
        ("Accuracy = (correctes + refus justifiés) / 100", f"{100 * k['accuracy']:.1f} %"),
        ("Précision = correctes / réponses données", f"{100 * k['precision']:.1f} %"),
        ("Rappel = correctes / 70 questions avec réponse", f"{100 * k['rappel']:.1f} %"),
        ("F1", f"{100 * k['f1']:.1f} %"),
    ]
    with open(TABLEAU, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";"); w.writerow(["indicateur", "valeur"]); w.writerows(tableau)

    print("\n" + "=" * 78)
    for nom, val in tableau:
        print(f"{nom:<62} {val}")

    print("\nPar catégorie (questions avec réponse) :")
    print(f"{'catégorie':<12}{'n':>4}{'répondu':>9}{'correct':>9}{'partiel':>9}{'faux':>6}{'refus':>7}{'préc.':>9}")
    for cat in ("relations", "contenu", "mixte"):
        sous = Counter(l["verdict_final"] for l in rep_ if l["categorie"] == cat)
        n = sum(sous.values()); rp = sous["correct"] + sous["partiel"] + sous["faux"]
        print(f"{cat:<12}{n:>4}{rp:>9}{sous['correct']:>9}{sous['partiel']:>9}{sous['faux']:>6}{sous['refus']:>7}{pct(sous['correct'], rp):>9}")

    print("\nHallucinations par type de question sans réponse :")
    par_sous = defaultdict(Counter)
    for l in sans:
        par_sous[l["sous_categorie"]][l["verdict_final"]] += 1
    for nom, v in par_sous.items():
        print(f"  {nom:<24} {v['refus_correct']} refus justifiés / {sum(v.values())}")

    if a.mode == "hybride":                  # dans les autres modes, le routage est imposé : rien à constater
        print("\nRoutage constaté (catégorie de la question → type choisi par le bot) :")
        croise = defaultdict(Counter)
        for l in lignes:
            croise[l["categorie"]][l["type_route"] or "?"] += 1
        for nom, v in croise.items():
            print(f"  {nom:<14} {dict(v)}")

    a_relire = [l["id"] for l in lignes if l["remarque"].startswith("à relire") or
                (l["verdict_auto"] in ("hallucination", "faux", "partiel") and not l["verdict_humain"])]
    print(f"\nÀ relire à la main ({len(a_relire)}) : {', '.join(a_relire)}")
    print(f"Corrige si besoin la colonne verdict_humain de {NOTATION.name} puis relance ce script.")


if __name__ == "__main__":
    main()
