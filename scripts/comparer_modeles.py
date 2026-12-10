"""Compare plusieurs modèles de RÉDACTION sur des questions difficiles (la recherche reste identique).
    python -m scripts.comparer_modeles MODELE_1 MODELE_2 ...
Ajoute --reflexion pour activer le mode réflexion du modèle de rédaction.
"""
import sys
import time

import src.agent.moteur as moteur

QUESTIONS = [
    "Quel est le délai de validation d'une demande d'achat ?",
    "Que dit la procédure ACH-01 sur les étapes de la demande d'achat ?",
    "Qui est le validateur de ACH-01 ?",
    "Quelles procédures de la direction Achats mentionnent une double validation ?",
]

args = [a for a in sys.argv[1:] if not a.startswith("--")]
moteur.REFLEXION = "--reflexion" in sys.argv
for modele in args or [moteur.MODELE_REPONSE]:
    moteur.MODELE_REPONSE = modele
    print("\n" + "#" * 90 + f"\n# Modèle de rédaction : {modele}  (réflexion : {moteur.REFLEXION})")
    for q in QUESTIONS:
        debut = time.time()
        try:
            r = moteur.poser_question(q)
            print(f"\nQ : {q}\n({time.time() - debut:.1f} s) {r['reponse'][:700]}\nSources : {r['sources']}")
        except Exception as e:
            print(f"\nQ : {q}\nERREUR {type(e).__name__} : {str(e)[:200]}")
