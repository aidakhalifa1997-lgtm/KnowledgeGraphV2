"""Explique l'écart entre le nombre de relations préparées par le chargement et le nombre de
relations présentes dans Neo4j (par exemple 1004 contre 793 au tableau de bord).

Le bilan de src.graph.chargement compte une ligne par relation ET par procédure source
(« Relations (avec doublons entre procédures) »). Dans Neo4j, MERGE ne crée qu'UNE relation
pour un même triplet (sujet, type, objet) : les procédures qui la citent sont rangées dans
sa propriété `sources`. Ce script refait le calcul et range la différence par cause.

Usage (racine du dépôt, .venv activé) :
    python -m scripts.expliquer_ecart_relations            # calcul à partir des JSON d'extraction (sans Neo4j)
    python -m scripts.expliquer_ecart_relations --neo4j    # compare en plus avec le contenu réel de Neo4j

Lecture seule : rien n'est écrit, ni dans Neo4j ni dans data/.
"""
import sys
from collections import Counter, defaultdict

from src.graph.chargement import preparer

PERSONNES = ("OCCUPE_FONCTION", "MEMBRE_DE")


def triplet(r: dict) -> tuple:
    return (r["t_sujet"], r["sujet"], r["relation"], r["t_objet"], r["objet"])


def analyser(relations: list[dict]) -> dict:
    sources = defaultdict(list)                       # triplet -> procédures sources (une entrée par ligne)
    for r in relations:
        sources[triplet(r)].append(r["source"])
    meme_doc = sum(len(s) - len(set(s)) for s in sources.values())          # répétée dans un même document
    autres_docs = Counter()                                                  # même triplet, documents différents
    for t, s in sources.items():
        if len(set(s)) > 1:
            autres_docs[t[2]] += len(set(s)) - 1
    return {"lignes": len(relations), "distinctes": len(sources), "meme_doc": meme_doc,
            "autres_docs": autres_docs, "sources": sources}


def lire_neo4j() -> Counter:
    from src.admin.neo import requete
    return Counter({l["type"]: l["n"] for l in requete("MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n")})


def main(args: list[str]) -> None:
    p = preparer()
    a = analyser(p["relations"])
    print("\n" + "=" * 78)
    print(f"Lignes préparées (une par relation et par procédure source) : {a['lignes']}")
    print(f"Relations distinctes après MERGE                            : {a['distinctes']}")
    print(f"Écart                                                       : {a['lignes'] - a['distinctes']}")
    print(f"  dont relation répétée dans un même document               : {a['meme_doc']}")
    total_autres = sum(a["autres_docs"].values())
    print(f"  dont même relation trouvée dans plusieurs documents       : {total_autres}")
    for rel, n in a["autres_docs"].most_common():
        print(f"      {rel:<24} {n}" + ("   (relation sur une personne, répétée dans chaque procédure qui la cite)"
                                       if rel in PERSONNES else ""))
    print(f"\nPour mémoire : {len(p['quarantaine'])} relations mises en quarantaine (personne à valider) "
          "ne sont comptées dans aucun des deux nombres.")

    if "--neo4j" in args:
        attendu = Counter(t[2] for t in a["sources"])
        reel = lire_neo4j()
        print("\nComparaison avec Neo4j (relations par type) :")
        print(f"  {'type':<24}{'attendu':>9}{'Neo4j':>8}{'écart':>7}")
        for rel in sorted(set(attendu) | set(reel)):
            ecart = reel[rel] - attendu[rel]
            print(f"  {rel:<24}{attendu[rel]:>9}{reel[rel]:>8}{ecart:>+7}")
        print(f"  {'TOTAL':<24}{sum(attendu.values()):>9}{sum(reel.values()):>8}"
              f"{sum(reel.values()) - sum(attendu.values()):>+7}")
        if sum(reel.values()) != sum(attendu.values()):
            print("\nUn écart restant vient du graphe lui-même : procédures ajoutées, remplacées ou supprimées "
                  "par l'administration depuis le dernier chargement, ou chargement fait avec d'autres JSON.")


if __name__ == "__main__":
    main(sys.argv[1:])
