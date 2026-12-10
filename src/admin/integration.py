"""Chargement d'un seul document dans le graphe et l'index (brique 3, étape 2).

Deux temps, séparés par la validation de l'administratrice :
  1. analyser() : lit le document, fait extraire les relations par le LLM et enregistre le résultat dans
                  data/extracted. Rien n'est écrit dans Neo4j ni dans l'index.
  2. charger()  : écrit dans Neo4j (une seule transaction) et ajoute les passages à l'index.

Le code réutilise les fonctions du pipeline existant (lire_documents, extraction, chargement, indexation) :
une procédure chargée ici est traitée comme si on avait relancé tout le pipeline, sans toucher aux autres.
"""
import csv
import hashlib
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.admin import registre
from src.admin.neo import ecrire, requete
from src.admin.tableau import SEUIL_QUALITE

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_TEXTES = RACINE / "data" / "extracted"
DOSSIER_JSON = DOSSIER_TEXTES / "json"
FICHIER_TITRES = RACINE / "data" / "referentiel" / "referentiel_procedures.csv"
FICHIER_PASSAGES = RACINE / "data" / "index" / "passages.json"
FICHIER_VECTEURS = RACINE / "data" / "index" / "vecteurs.npy"
MIN_CARACTERES = 300          # en dessous, la lecture a probablement échoué (scan illisible)
ESSAIS_LLM = 3


# ---------------------------------------------------------------- outils communs

def _fichier_source(reference: str) -> Path:
    entree = registre.lire_registre().get(reference)
    if not entree or not entree.get("fichier_present"):
        raise ValueError(f"Aucun document enregistré pour {reference}.")
    chemin = RACINE / entree["fichier"]
    if not chemin.exists():
        raise ValueError(f"Le fichier de {reference} est introuvable : {entree['fichier']}.")
    return chemin


def _empreinte(chemin: Path) -> str:
    """Identifie le contenu exact du fichier : une analyse n'est valable que pour ce contenu."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()[:16]


def _deja_chargee(reference: str) -> bool:
    """Une procédure est chargée si elle a au moins une relation sortante.
    (Un nœud créé seulement parce qu'une autre procédure le cite n'en a aucune.)"""
    return bool(requete("MATCH (p:Procedure {reference: $ref})-[]->() RETURN p.reference AS r LIMIT 1",
                        ref=reference))


def _fichiers_derives(reference: str) -> list[Path]:
    """Fichiers calculés à partir du document (texte lu, JSON d'extraction) : on peut toujours les refaire."""
    candidats = list(DOSSIER_TEXTES.glob(f"{reference}_*.txt")) + [
        DOSSIER_TEXTES / f"{reference}.txt",
        DOSSIER_JSON / f"{reference}.json",
        DOSSIER_JSON / f"{reference}_brut.txt"]
    return [c for c in candidats if c.exists()]


def _lire_json(reference: str):
    """Résultat d'extraction de la procédure, ou None s'il n'existe pas ou ne correspond plus au fichier."""
    chemin = DOSSIER_JSON / f"{reference}.json"
    if not chemin.exists():
        return None
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    try:
        if donnees.get("empreinte") != _empreinte(_fichier_source(reference)):
            return None
    except ValueError:
        return None
    return donnees


def titre_propose(reference: str) -> str:
    """Titre déjà connu (registre, référentiel), sinon déduit du nom du fichier. L'administratrice le corrige."""
    titre = registre.lire_registre().get(reference, {}).get("titre", "")
    if not titre and FICHIER_TITRES.exists():
        with open(FICHIER_TITRES, encoding="utf-8-sig", newline="") as f:
            for ligne in csv.DictReader(f, delimiter=";"):
                if ligne["reference"].strip().upper() == reference:
                    titre = ligne["titre"].strip()
    if not titre:
        nom = Path(registre.lire_registre().get(reference, {}).get("fichier", "")).stem
        titre = nom.replace(reference, "").replace("_", " ").strip().capitalize()
    return titre


# ---------------------------------------------------------------- temps 1 : analyse

def extraire_document(chemin: Path, reference: str, fichier_enregistre: str, dossier_texte: Path,
                      dossier_json: Path, progression=print) -> dict:
    """Lit un document et en fait extraire les relations par le LLM. Écrit <réf>.txt et <réf>.json dans les
    dossiers indiqués (jamais dans Neo4j ni dans l'index). Utilisée par l'analyse d'un nouveau document
    et par la mise à jour d'une procédure (module remplacement)."""
    if not os.getenv("NVIDIA_API_KEY"):
        raise ValueError("La clé NVIDIA_API_KEY est absente du fichier .env : l'extraction est impossible.")

    # imports tardifs : la lecture des PDF et l'OCR sont lourds, la page d'administration n'en a pas besoin ailleurs
    from openai import OpenAI

    from src.graph import extraction
    from src.ingestion.lire_documents import lire_document

    progression("Lecture du document…")
    texte, mode = lire_document(chemin)
    if len(texte.strip()) < MIN_CARACTERES:
        raise ValueError(f"Le texte lu est presque vide ({len(texte.strip())} caractères) : le document est "
                         "illisible ou le scan trop dégradé. Vérifie le fichier avant de recommencer.")

    dossier_texte.mkdir(parents=True, exist_ok=True)
    dossier_json.mkdir(parents=True, exist_ok=True)
    (dossier_texte / f"{reference}.txt").write_text(texte, encoding="utf-8")

    progression(f"Texte lu : {len(texte)} caractères (mode : {mode}). Extraction des relations par le LLM…")
    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.getenv("NVIDIA_API_KEY"), timeout=300)
    noms_officiels = extraction.charger_noms_officiels()
    for essai in range(1, ESSAIS_LLM + 1):               # le service NVIDIA est parfois instable
        try:
            resultat = extraction.extraire(texte, reference, client, noms_officiels)
            break
        except Exception as erreur:  # noqa: BLE001
            if essai == ESSAIS_LLM:
                raise RuntimeError(f"L'extraction a échoué après {ESSAIS_LLM} essais : {erreur}") from erreur
            progression(f"Essai {essai} échoué ({erreur}). Nouvel essai dans {5 * essai} s…")
            time.sleep(5 * essai)

    resultat.update({"fichier": fichier_enregistre, "empreinte": _empreinte(chemin),
                     "mode_lecture": mode, "analyse_le": datetime.now().strftime("%Y-%m-%d %H:%M")})
    (dossier_json / f"{reference}.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    progression(f"Extraction terminée : {len(resultat['relations'])} relations, {len(resultat['rejetees'])} rejetées.")
    return {"reference": reference, "mode": mode, "caracteres": len(texte),
            "relations": len(resultat["relations"]), "rejetees": len(resultat["rejetees"])}


def analyser(reference: str, progression=print) -> dict:
    """Lit le document puis extrait ses relations avec le LLM. Écrit seulement dans data/extracted."""
    chemin = _fichier_source(reference)
    if _deja_chargee(reference):
        raise ValueError(f"{reference} est déjà dans le graphe : rien à charger.")
    if not os.getenv("NVIDIA_API_KEY"):
        raise ValueError("La clé NVIDIA_API_KEY est absente du fichier .env : l'extraction est impossible.")
    for ancien in _fichiers_derives(reference):          # résultats d'une analyse précédente
        ancien.unlink()
    return extraire_document(chemin, reference, registre.lire_registre()[reference]["fichier"],
                             DOSSIER_TEXTES, DOSSIER_JSON, progression)


# ---------------------------------------------------------------- ce qui sera écrit

def _plan(p: dict, reference: str) -> dict:
    """Parmi tout ce que prépare chargement.preparer(), ne garde que ce qui concerne cette procédure."""
    propres = [r for r in p["relations"] if r["source"] == reference]
    # relations que d'AUTRES procédures déjà analysées portent vers celle-ci (ex. IT-01 « complète » IT-02)
    entrantes = [r for r in p["relations"]
                 if r["source"] != reference and r["t_objet"] == "Procedure" and r["objet"] == reference]
    noeuds = {("Procedure", reference): False}
    for r in propres:
        for t, nom in ((r["t_sujet"], r["sujet"]), (r["t_objet"], r["objet"])):
            noeuds[(t, nom)] = p["noeuds"].get((t, nom), False)
    quarantaine = [q for q in p["quarantaine"] if q["source"] == reference]
    return {"propres": propres, "entrantes": entrantes, "noeuds": noeuds, "quarantaine": quarantaine}


def _noeuds_existants(noeuds: dict) -> set:
    from src.graph.chargement import CLES
    existants = set()
    for type_ in {t for t, _ in noeuds}:
        noms = [n for t, n in noeuds if t == type_]
        cle = CLES[type_]
        for ligne in requete(f"MATCH (n:{type_}) WHERE n.{cle} IN $noms RETURN n.{cle} AS nom", noms=noms):
            existants.add((type_, ligne["nom"]))
    return existants


def _mediane_des_relations() -> float:
    lignes = requete("MATCH ()-[r]->() WHERE r.sources IS NOT NULL UNWIND r.sources AS reference "
                     "RETURN reference, count(r) AS n")
    valeurs = [l["n"] for l in lignes if l["n"] > 0]
    return statistics.median(valeurs) if valeurs else 0


def apercu(reference: str):
    """Ce que le chargement écrirait. Retourne None si le document n'a pas été (ou plus) analysé. Ne modifie rien."""
    donnees = _lire_json(reference)
    if donnees is None:
        return None
    from src.graph import chargement
    from src.retrieval.indexation import decouper

    p = chargement.preparer()
    plan = _plan(p, reference)
    texte = (DOSSIER_TEXTES / f"{reference}.txt").read_text(encoding="utf-8")
    existants = _noeuds_existants(plan["noeuds"])
    nouveaux = [{"type": t, "nom": n, "à vérifier": "oui" if v else ""}
                for (t, n), v in sorted(plan["noeuds"].items()) if (t, n) not in existants]
    inconnus = [f"{x['nom']} ({x['type']})" for x in nouveaux if x["à vérifier"]]

    mode, nb, mediane = donnees.get("mode_lecture", ""), len(plan["propres"]), _mediane_des_relations()
    avertissements, bloquants = [], []
    if mode in ("ocr", "mixte"):
        avertissements.append(f"Document lu par reconnaissance de caractères (mode : {mode}). La qualité dépend "
                              "du scan : relis le texte lu ci-dessous avant de charger.")
    if nb and mediane and nb < SEUIL_QUALITE * mediane:
        avertissements.append(f"Seulement {nb} relations extraites, alors que la médiane du corpus est de "
                              f"{mediane:g} : la procédure serait signalée « À relire ».")
    if inconnus:
        avertissements.append("Noms absents du référentiel (les nœuds seront marqués « à vérifier ») : "
                              + ", ".join(inconnus) + ".")
    if plan["quarantaine"]:
        avertissements.append(f"{len(plan['quarantaine'])} relation(s) ne seront pas chargées : personne absente "
                              "de l'annuaire ou ambiguë.")
    if donnees.get("rejetees"):
        avertissements.append(f"{len(donnees['rejetees'])} relation(s) rejetée(s) par le contrôle de cohérence.")
    if not nb:
        bloquants.append("Aucune relation exploitable n'a été extraite : le chargement est impossible.")

    return {"reference": reference, "mode": mode, "modele": donnees.get("modele", ""),
            "relations": plan["propres"], "entrantes": plan["entrantes"], "quarantaine": plan["quarantaine"],
            "noeuds_nouveaux": nouveaux, "noeuds_existants": len(existants),
            "passages": len(decouper(texte)), "texte": texte, "mediane": mediane,
            "avertissements": avertissements, "bloquants": bloquants}


# ---------------------------------------------------------------- temps 2 : chargement

def _ecrire_graphe(tx, p: dict, plan: dict, reference: str, titre: str) -> None:
    """Mêmes requêtes que chargement.charger(), limitées à cette procédure. Appelée dans UNE transaction."""
    from src.graph.chargement import CLES, lire_csv
    projets = {l["code"]: l["description"] for l in lire_csv("referentiel_projets.csv")}
    for (type_, nom), a_verifier in plan["noeuds"].items():
        cle = CLES[type_]
        tx.run(f"MERGE (n:{type_} {{{cle}: $nom}})", nom=nom)
        if a_verifier:
            tx.run(f"MATCH (n:{type_} {{{cle}: $nom}}) SET n.a_verifier = true", nom=nom)
        if p["variantes"].get((type_, nom)):
            tx.run(f"MATCH (n:{type_} {{{cle}: $nom}}) SET n.variantes = $v", nom=nom,
                   v=sorted(p["variantes"][(type_, nom)]))
        if p["libelles"].get((type_, nom)):
            tx.run(f"MATCH (n:{type_} {{nom: $code}}) SET n.libelle = $l", code=nom, l=p["libelles"][(type_, nom)])
        if type_ == "Acteur" and p["natures"].get(nom):
            tx.run("MATCH (a:Acteur {nom: $nom}) SET a.nature = coalesce(a.nature, $nature)",
                   nom=nom, nature=p["natures"][nom])
        if type_ == "Projet" and nom in projets:
            tx.run("MATCH (n:Projet {code: $c}) SET n.description = $d", c=nom, d=projets[nom])
    # la procédure est maintenant chargée : on lève le marqueur « à vérifier » qu'un autre document avait pu poser
    tx.run("MATCH (p:Procedure {reference: $r}) REMOVE p.a_verifier SET p.titre = $t", r=reference, t=titre)
    for r in plan["propres"] + plan["entrantes"]:      # une relation absente de la base n'est écrite que si ses deux nœuds existent
        tx.run(
            f"MATCH (a:{r['t_sujet']} {{{CLES[r['t_sujet']]}: $sujet}}), "
            f"(b:{r['t_objet']} {{{CLES[r['t_objet']]}: $objet}}) "
            f"MERGE (a)-[x:{r['relation']}]->(b) "
            "SET x.sources = CASE WHEN $source IN coalesce(x.sources, []) THEN x.sources "
            "ELSE coalesce(x.sources, []) + $source END",
            sujet=r["sujet"], objet=r["objet"], source=r["source"])


def _lire_index():
    """Index actuel : (passages, vecteurs). Refuse un index dont les deux fichiers ne sont pas alignés."""
    passages = json.loads(FICHIER_PASSAGES.read_text(encoding="utf-8")) if FICHIER_PASSAGES.exists() else []
    vecteurs = np.load(FICHIER_VECTEURS) if FICHIER_VECTEURS.exists() else None
    if (vecteurs is None and passages) or (vecteurs is not None and len(vecteurs) != len(passages)):
        raise RuntimeError("L'index est incohérent (passages et vecteurs n'ont pas la même taille). "
                           "Reconstruis-le avec : python -m src.retrieval.indexation")
    return passages, vecteurs


def _ecrire_index(passages: list, vecteurs) -> None:
    """Écrit les deux fichiers sous un nom temporaire puis les met en place (jamais de fichier à moitié écrit)."""
    FICHIER_PASSAGES.parent.mkdir(parents=True, exist_ok=True)
    tmp_p, tmp_v = FICHIER_PASSAGES.with_name("passages.json.tmp"), FICHIER_VECTEURS.with_name("vecteurs.npy.tmp")
    tmp_p.write_text(json.dumps(passages, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(tmp_v, "wb") as f:
        np.save(f, vecteurs)
    os.replace(tmp_p, FICHIER_PASSAGES)
    os.replace(tmp_v, FICHIER_VECTEURS)


def _inscrire_titre(reference: str, titre: str) -> bool:
    """Ajoute la procédure au référentiel des titres (utilisé par indexation et chargement) si elle n'y est pas."""
    if not FICHIER_TITRES.exists():
        return False
    with open(FICHIER_TITRES, encoding="utf-8-sig", newline="") as f:
        lecteur = csv.DictReader(f, delimiter=";")
        champs, lignes = lecteur.fieldnames, list(lecteur)
    if any(l["reference"].strip().upper() == reference for l in lignes):
        return False
    brut = FICHIER_TITRES.read_bytes()
    fin_de_ligne = "\r\n" if b"\r\n" in brut else "\n"
    with open(FICHIER_TITRES, "a", encoding="utf-8", newline="") as f:
        if brut and not brut.endswith(b"\n"):
            f.write(fin_de_ligne)
        ligne = {c: "" for c in champs}
        ligne.update({"reference": reference, "titre": titre})
        csv.DictWriter(f, fieldnames=champs, delimiter=";", lineterminator=fin_de_ligne).writerow(ligne)
    return True


def charger(reference: str, titre: str, progression=print) -> dict:
    """Écrit la procédure analysée dans l'index puis dans Neo4j. Si Neo4j échoue, l'index est remis comme avant."""
    titre = " ".join(str(titre).split())
    if not titre:
        raise ValueError("Le titre de la procédure est obligatoire.")
    donnees = _lire_json(reference)
    if donnees is None:
        raise ValueError("L'analyse du document est absente ou périmée : relance l'analyse.")
    if _deja_chargee(reference):
        raise ValueError(f"{reference} est déjà dans le graphe.")

    from src.graph import chargement
    from src.retrieval.indexation import decouper
    from src.retrieval.vectoriel import embeddings

    p = chargement.preparer()
    plan = _plan(p, reference)
    if not plan["propres"]:
        raise ValueError("Aucune relation à charger.")
    nouveaux_noeuds = len(plan["noeuds"]) - len(_noeuds_existants(plan["noeuds"]))

    # 1) tout ce qui peut échouer sans rien modifier : texte découpé, vecteurs calculés
    texte = (DOSSIER_TEXTES / f"{reference}.txt").read_text(encoding="utf-8")
    passages = [{"reference": reference, "texte": t} for t in decouper(texte)]
    if not passages:
        raise ValueError("Le texte du document ne donne aucun passage à indexer.")
    progression(f"Calcul des vecteurs de {len(passages)} passages…")
    a_indexer = [f"[{reference} – {titre}]\n{x['texte']}" for x in passages]    # même préfixe que indexation.py
    vecteurs = np.asarray(embeddings(a_indexer, "passage", afficher=False))
    if len(vecteurs) != len(passages):
        raise RuntimeError("Le service d'embeddings n'a pas renvoyé un vecteur par passage.")

    anciens_passages, anciens_vecteurs = _lire_index()
    garder = [i for i, x in enumerate(anciens_passages) if x.get("reference") != reference]
    base = [anciens_passages[i] for i in garder]
    if anciens_vecteurs is None or not garder:
        tous = vecteurs
    else:
        if anciens_vecteurs.shape[1] != vecteurs.shape[1]:
            raise ValueError("Les vecteurs n'ont pas la même dimension que ceux de l'index existant "
                             "(le modèle d'embedding a changé) : reconstruis l'index complet.")
        tous = np.vstack([anciens_vecteurs[garder], vecteurs.astype(anciens_vecteurs.dtype)])

    # 2) index, puis Neo4j ; en cas d'échec de Neo4j, l'index revient à son état d'origine
    progression("Écriture dans l'index…")
    _ecrire_index(base + passages, tous)
    progression("Écriture dans Neo4j…")
    try:
        ecrire(lambda tx: _ecrire_graphe(tx, p, plan, reference, titre))
    except Exception as erreur:  # noqa: BLE001
        if anciens_vecteurs is not None:
            _ecrire_index(anciens_passages, anciens_vecteurs)
        else:
            FICHIER_PASSAGES.unlink(missing_ok=True)
            FICHIER_VECTEURS.unlink(missing_ok=True)
        raise RuntimeError(f"Le chargement dans Neo4j a échoué ({erreur}). "
                           "Rien n'a été modifié : l'index est revenu à son état d'origine.") from erreur

    # 3) mémoire de l'opération : référentiel des titres et registre
    avertissements = []
    try:
        _inscrire_titre(reference, titre)
    except OSError as erreur:
        avertissements.append(f"Le titre n'a pas pu être ajouté à referentiel_procedures.csv ({erreur}).")
    reg = registre.lire_registre()
    reg[reference].update({"titre": titre, "charge_le": datetime.now().strftime("%Y-%m-%d %H:%M"),
                           "modele": donnees.get("modele", ""), "relations": len(plan["propres"]),
                           "passages": len(passages)})
    registre.ecrire_registre(reg)
    return {"reference": reference, "titre": titre, "relations": len(plan["propres"]),
            "relations_entrantes": len(plan["entrantes"]), "noeuds_crees": nouveaux_noeuds,
            "passages": len(passages), "avertissements": avertissements}
