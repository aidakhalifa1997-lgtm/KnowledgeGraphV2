"""Moteur de questions-réponses OriziaBot, construit comme un graphe LangGraph.

Chemin d'une question :
    routeur  ->  (graphe | vectoriel | graphe puis vectoriel)  ->  repondre

 - routeur    : le LLM classe la question : "contenu", "relations" ou "mixte"
 - graphe     : recherche dans Neo4j (GraphRAG)                [src/agent/graphe.py]
 - vectoriel  : recherche dans le texte des procédures (RAG)    [src/retrieval/vectoriel.py]
 - repondre   : rédaction de la réponse avec les sources       [à écrire ensuite]

Ce fichier contient pour l'instant le squelette et le routeur ; les trois autres nœuds sont des emplacements.
"""
import json
import os
import re
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openai import OpenAI

from src.agent import graphe
from src.retrieval import vectoriel

load_dotenv()

MODELE = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# Modèle qui RÉDIGE la réponse : peut être plus puissant que celui qui analyse la question (variable NVIDIA_ANSWER_MODEL du .env)
MODELE_REPONSE = os.getenv("NVIDIA_ANSWER_MODEL", MODELE)
REFLEXION = os.getenv("NVIDIA_ANSWER_THINKING", "0") == "1"      # mode « réflexion » du modèle de rédaction (plus lent, plus fiable)
TYPES = ("contenu", "relations", "mixte")

# Trois modes de fonctionnement, pour comparer RAG, GraphRAG et le système hybride dans l'évaluation :
#   hybride : le routeur choisit (comportement normal d'OriziaBot)
#   rag     : recherche dans le texte uniquement (RAG classique), le graphe n'est jamais utilisé
#   graphe  : recherche dans Neo4j uniquement (GraphRAG), sans repli vers le texte
MODES = ("hybride", "rag", "graphe")
LIBELLE_MODE = {"hybride": "hybride (routeur)", "rag": "RAG seul", "graphe": "graphe seul"}


class Etat(TypedDict, total=False):
    """Ce que les nœuds se transmettent."""
    question: str
    mode: str                 # hybride (par défaut), rag ou graphe
    type: str                 # décidé par le routeur (ou imposé par le mode)
    resultats_graphe: dict    # rempli par le nœud graphe (intention, noeuds, lignes, sources, diagnostic)
    passages: list            # rempli par le nœud vectoriel : [{reference, texte, score}]
    reponse: str
    sources: list             # références de procédures citées
    explication: str          # comment la réponse a été trouvée
    alerte: str               # panne technique rencontrée en route (lue par l'évaluation, pour ne pas la prendre pour un refus)


# ------------------------------------------------------------------ appel du LLM
_client = None


def appeler_llm(consigne: str, question: str, max_tokens: int = 200, modele: str | None = None,
                reflexion: bool = False) -> str:
    """Un appel au LLM. Par défaut sans mode « réflexion », pour rester rapide."""
    global _client
    if _client is None:
        _client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.getenv("NVIDIA_API_KEY"),
                         timeout=90, max_retries=1)      # un modèle qui ne répond pas ne doit pas bloquer tout le programme
    r = _client.chat.completions.create(
        model=modele or MODELE, temperature=0, max_tokens=max_tokens,
        messages=[{"role": "system", "content": consigne}, {"role": "user", "content": question}],
        extra_body={"chat_template_kwargs": {"enable_thinking": reflexion}})
    texte = r.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL).strip()


# ------------------------------------------------------------------ nœud 1 : le routeur
CONSIGNE_ROUTEUR = """Tu classes des questions posées sur une base de procédures bancaires.
Réponds par UN SEUL mot parmi : contenu, relations, mixte.

- contenu : la réponse se trouve dans le TEXTE d'une procédure (règle, étape, délai, seuil, définition, « que dit... », « comment... »).
- relations : la réponse vient des LIENS entre éléments (qui est responsable, quel expert, quels outils, quelles procédures dépendent d'une autre, procédures similaires, quelle direction).
- mixte : la question demande à la fois des liens et le contenu du texte.

Exemples :
Qui est responsable de la gestion des changements ? -> relations
Quelles procédures utilisent l'outil OriDesk ? -> relations
Quel est le délai de validation d'une demande d'achat ? -> contenu
Quelles procédures de la direction Achats mentionnent une double validation ? -> mixte"""


def decider_type(reponse_llm: str) -> str:
    """Lit la réponse du LLM. En cas de doute, 'mixte' : on cherche partout plutôt que de se tromper."""
    mot = re.sub(r"[^a-zé]", "", reponse_llm.lower().split()[0]) if reponse_llm.split() else ""
    return mot if mot in TYPES else "mixte"


def routeur(etat: Etat) -> Etat:
    mode = etat.get("mode", "hybride")
    if mode == "rag":                      # mode imposé : le LLM n'est pas consulté
        return {"type": "contenu"}
    if mode == "graphe":
        return {"type": "relations"}
    return {"type": decider_type(appeler_llm(CONSIGNE_ROUTEUR, etat["question"], max_tokens=10))}


def choisir_branche(etat: Etat) -> str:
    """Utilisé par LangGraph pour décider du nœud suivant."""
    return {"relations": "graphe", "contenu": "vectoriel", "mixte": "graphe"}[etat["type"]]


def apres_graphe(etat: Etat) -> str:
    """Question mixte, ou graphe sans résultat (repli) : on cherche aussi dans le texte.
    Mode « graphe seul » : jamais de recherche dans le texte, même si le graphe ne trouve rien."""
    if etat.get("mode") == "graphe":
        return "repondre"
    g = etat["resultats_graphe"]
    incomplet = not g["lignes"] or bool(g.get("remarque", "").strip())      # rien trouvé, ou information manquante dans le graphe
    return "vectoriel" if etat["type"] == "mixte" or incomplet else "repondre"


# ------------------------------------------------------------------ nœuds à écrire (emplacements)
def noeud_graphe(etat: Etat) -> Etat:
    return {"resultats_graphe": graphe.chercher(etat["question"], appeler_llm)}


def noeud_vectoriel(etat: Etat) -> Etat:
    try:
        g = etat.get("resultats_graphe") or {}
        citees = set(re.findall(r"\b[A-Z]{2,3}-\d{2}\b", etat["question"].upper()))
        if citees:                                         # procédure nommée dans la question : on cherche dedans
            perimetre = citees
        elif g.get("lignes") and (etat["type"] == "mixte" or g.get("remarque", "").strip()):
            perimetre = set(g.get("sources", []))          # le graphe a ciblé le périmètre (ou n'a pas tout : on complète)
        else:
            perimetre = None
        return {"passages": vectoriel.chercher(etat["question"], references=perimetre)}
    except Exception as e:                  # API d'embeddings indisponible : on continue avec le graphe seul
        return {"passages": [], "alerte": f"recherche dans le texte indisponible ({type(e).__name__})"}


CONSIGNE_REPONSE = """Tu es OriziaBot, l'assistant des procédures de la banque Orizia. Tu réponds en français, de façon claire et professionnelle.

Règles :
- Commence par la réponse directe en une phrase, puis donne le détail si nécessaire.
- Utilise UNIQUEMENT les faits du graphe et les passages de procédures fournis. N'ajoute rien venant d'ailleurs.
- Cite la procédure source entre crochets, par exemple [IT-02].
- Si une REMARQUE est fournie, signale-la en premier avec tes mots, sans écrire « Non applicable », puis présente quand même les autres faits. N'affirme jamais qu'un rôle existe si la remarque dit le contraire.
- Quand les faits contiennent des personnes (« personne ») et des équipes (« equipe »), présente d'abord les personnes avec leur rôle, puis les équipes. Ne supprime aucune personne.
- Si les faits concernent plusieurs éléments (colonne « element »), signale que la question est ambiguë et présente chaque cas séparément.
- N'écris jamais de noms techniques (A_POUR_..., relation, nœud, colonne, graphe de données). Ne commente pas la formulation de la question.
- Si la REMARQUE dit qu'une information manque dans le graphe, cherche-la dans les passages : si elle y figure, donne-la en citant la procédure ; sinon dis qu'elle n'a pas été trouvée.
- Quand on te demande quelles procédures « mentionnent » ou « prévoient » quelque chose, ne cite que celles dont un passage contient explicitement cette information. Si aucun passage ne la contient, réponds qu'aucune procédure du périmètre ne la mentionne. N'invente jamais.
- Réponds précisément à la question posée : ne confonds pas deux délais, deux seuils ou deux étapes différents. Si les passages ne donnent pas exactement l'information demandée, dis-le.
- Cite la procédure entre crochets à chaque information chiffrée.
- Pour des procédures « proches » ou « similaires », présente une liste numérotée, une procédure par ligne, avec les éléments communs indiqués pour elle, sans généraliser d'une procédure à l'autre. Explique en une phrase que la ressemblance vient de ces éléments partagés. Ne dis rien sur l'existence ou l'absence de liens directs entre les procédures.
- Pour une liste de personnes ou d'experts, donne pour chacune ses rôles et ses procédures exactement comme dans les faits, sans en ajouter ni en retirer.
- N'ajoute aucune remarque ni aucun commentaire sur ce qui ne figure pas dans les faits : ne signale une information manquante que si une ligne REMARQUE est fournie.
- Réponse courte (liste seulement s'il y a plusieurs éléments)."""

MAX_FAITS = 40


def faits_experts(g: dict) -> str:
    """Une ligne par personne, avec son nombre de procédures, ses procédures et ses rôles."""
    elements = ", ".join(dict.fromkeys(l["element"] for l in g["lignes"]))
    lignes = [f"Personnes liées aux procédures de : {elements} (classées par nombre de procédures)"]
    for l in g["lignes"][:MAX_FAITS]:
        roles = ", ".join(sorted(graphe.LIBELLE_ROLE.get(r, r) for r in l["roles"]))
        procedures = ", ".join(sorted(l["sources"]))
        lignes.append(f"- {l['personne']} : {len(l['sources'])} procédure(s) ({procedures}) ; rôles : {roles}")
    return "\n".join(lignes)


def faits_similaires(g: dict) -> str:
    """Une ligne par procédure similaire, avec les éléments qu'elle a en commun avec la procédure de départ."""
    depart = ", ".join(n["cle"] for n in g["noeuds"])
    lignes = [f"Procédures similaires à {depart} (classées par nombre d'éléments communs avec {depart})"]
    for l in g["lignes"][:MAX_FAITS]:
        communs = ", ".join(l["en_commun"])
        lignes.append(f"- {l['procedure']} ({l['titre']}) : {len(l['en_commun'])} élément(s) commun(s) : {communs}")
    return "\n".join(lignes)


def faits_en_texte(g: dict) -> str:
    entete = f"REMARQUE : {g['remarque'].strip()}\n" if g.get("remarque", "").strip() else ""
    lignes = g["lignes"]
    if g.get("intention") == "experts" and all("personne" in l and "roles" in l for l in lignes):
        return entete + faits_experts(g)
    if g.get("intention") == "similaires" and all("procedure" in l and "en_commun" in l for l in lignes):
        return entete + faits_similaires(g)
    return entete + "\n".join(json.dumps(l, ensure_ascii=False) for l in g["lignes"][:MAX_FAITS])


def elements_attendus(g: dict) -> list:
    """Noms (experts) ou références (similaires) que le texte doit citer ; liste vide pour les autres questions."""
    lignes = g.get("lignes", [])[:MAX_FAITS]
    if g.get("intention") == "experts" and all("personne" in l and "roles" in l for l in lignes):
        return [l["personne"] for l in lignes]
    if g.get("intention") == "similaires" and all("procedure" in l and "en_commun" in l for l in lignes):
        return [l["procedure"] for l in lignes]
    return []


def explication(g: dict, passages: list, type_question: str) -> str:
    """Comment la réponse a été trouvée (affichée sous la réponse)."""
    morceaux = [f"Question de type « {type_question} »"]
    if g:
        noeuds = ", ".join(f"{n['type']} {n['cle']}" for n in g["noeuds"]) or "aucun élément reconnu"
        morceaux.append(f"graphe : intention « {g['intention'] or '?'} », {noeuds}, {len(g['lignes'])} résultat(s)")
    if passages:
        morceaux.append(f"texte des procédures : {len(passages)} passage(s) (meilleur score {passages[0]['score']})")
    return " · ".join(morceaux)



def repondre(etat: Etat) -> Etat:
    g = etat.get("resultats_graphe") or {}
    passages = etat.get("passages") or []
    expl = explication(g, passages, etat["type"])
    mode = etat.get("mode", "hybride")
    if mode != "hybride":
        expl = f"Mode imposé : {LIBELLE_MODE[mode]} · " + expl
    if not g.get("lignes") and not passages:      # rien trouvé nulle part : on ne laisse pas le LLM inventer
        motif = g.get("diagnostic") or "aucun passage pertinent"
        return {"reponse": f"Je n'ai pas trouvé d'élément permettant de répondre ({motif}). "
                           "Pouvez-vous reformuler ou préciser la procédure, l'outil ou le domaine concerné ?",
                "sources": [], "explication": expl}
    contexte = f"Question : {etat['question']}"
    if g.get("lignes"):
        contexte += f"\n\nFaits issus du graphe :\n{faits_en_texte(g)}"
    if passages:
        contexte += "\n\nPassages des procédures :\n" + "\n\n".join(f"[{p['reference']}] {p['texte']}" for p in passages)
    texte = appeler_llm(CONSIGNE_REPONSE, contexte, max_tokens=2500 if REFLEXION else 900,
                        modele=MODELE_REPONSE, reflexion=REFLEXION)
    texte = re.sub(r"^\s*Non applicable\.?\s*", "", texte, flags=re.IGNORECASE)    # tournure parasite
    attendus = elements_attendus(g)
    if attendus and not all(a in texte for a in attendus):    # le LLM a oublié quelqu'un : on affiche la liste du graphe
        texte = faits_experts(g) if g["intention"] == "experts" else faits_similaires(g)
        expl += " · texte reconstruit à partir du graphe (réponse du LLM incomplète)"
    if g.get("troncature", "").strip():                       # liste coupée : on le dit nous-mêmes, sans passer par le LLM
        texte = texte.rstrip() + f"\n\nListe limitée : {g['troncature'].strip()}"
    disponibles = set(g.get("sources", [])) | {p["reference"] for p in passages}
    citees = [r for r in dict.fromkeys(re.findall(r"\b[A-Z]{2,3}-\d{2}\b", texte)) if r in disponibles]
    if g.get("intention") in ("experts", "similaires") and g.get("lignes"):
        sources = sorted(disponibles)       # toutes les procédures des lignes affichées, pas seulement celles que le LLM a citées
    else:
        sources = citees or sorted(disponibles)[:8]
    return {"reponse": texte.strip(), "sources": sources, "explication": expl}


# ------------------------------------------------------------------ assemblage du graphe LangGraph
def construire():
    g = StateGraph(Etat)
    g.add_node("routeur", routeur)
    g.add_node("graphe", noeud_graphe)
    g.add_node("vectoriel", noeud_vectoriel)
    g.add_node("repondre", repondre)
    g.set_entry_point("routeur")
    g.add_conditional_edges("routeur", choisir_branche, {"graphe": "graphe", "vectoriel": "vectoriel"})
    g.add_conditional_edges("graphe", apres_graphe, {"vectoriel": "vectoriel", "repondre": "repondre"})
    g.add_edge("vectoriel", "repondre")
    g.add_edge("repondre", END)
    return g.compile()


moteur = construire()


# ------------------------------------------------------------------ garde-fou : références de procédures
MOTIF_REFERENCE = re.compile(r"\b([A-Za-z]{2,3})-([0-9Oo]{2})\b")      # IT-02, et aussi IT-O2 (lettre O tapée à la place du zéro)


def normaliser_references(question: str) -> tuple[str, list[str]]:
    """Corrige la lettre O en zéro dans les références (IT-O2 -> IT-02) et retourne la question corrigée
    et la liste des références citées."""
    def corriger(m):
        return f"{m.group(1).upper()}-{m.group(2).upper().replace('O', '0')}"
    question = MOTIF_REFERENCE.sub(corriger, question)
    return question, list(dict.fromkeys(re.findall(r"\b[A-Z]{2,3}-\d{2}\b", question)))


def references_absentes(references: list[str]) -> list[str]:
    """Références citées qui ne sont pas dans le graphe. Si Neo4j ne répond pas, on ne bloque rien."""
    if not references:
        return []
    try:
        from src.admin.neo import requete
        presentes = {l["r"] for l in requete("MATCH (p:Procedure) WHERE p.reference IN $refs RETURN p.reference AS r",
                                             refs=references)}
    except Exception:
        return []
    return [r for r in references if r not in presentes]


def poser_question(question: str, mode: str = "hybride") -> dict:
    """Point d'entrée utilisé par l'application.
    mode : "hybride" (par défaut, comportement normal), "rag" (texte seul) ou "graphe" (Neo4j seul).
    Avant de répondre, on vérifie que les procédures citées existent : sinon le LLM risque d'attribuer
    à la procédure demandée le texte d'une procédure voisine.
    En mode "rag", cette vérification (qui interroge Neo4j) est désactivée : le RAG seul n'utilise pas le graphe."""
    if mode not in MODES:
        raise ValueError(f"Mode inconnu « {mode} » : choisir parmi {', '.join(MODES)}")
    corrigee, references = normaliser_references(question)
    absentes = references_absentes(references) if mode != "rag" else []
    if absentes and len(absentes) == len(references):
        noms = ", ".join(absentes)
        return {"question": question, "mode": mode, "type": "relations", "resultats_graphe": {"noeuds": [], "lignes": [], "sources": [], "intention": ""},
                "passages": [], "sources": [],
                "reponse": (f"La procédure {noms} n'est pas présente dans le corpus d'OriziaBot : elle n'a pas été chargée ou elle a été retirée. "
                            "Vérifie la référence saisie."),
                "explication": f"Vérification des références : {noms} absente du graphe, aucune recherche lancée"}
    resultat = moteur.invoke({"question": corrigee, "mode": mode})
    resultat["mode"] = mode
    if absentes:                                  # question mixte : une référence existe, l'autre non
        resultat["reponse"] = f"Note : {', '.join(absentes)} n'est pas dans le corpus.\n\n" + resultat["reponse"]
    if corrigee != question:
        resultat["explication"] = resultat.get("explication", "") + f" · question corrigée : « {corrigee} »"
    return resultat
