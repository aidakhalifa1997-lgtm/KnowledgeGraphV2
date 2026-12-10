"""Teste un modèle NVIDIA seul (sans le moteur) : répond-il, et en combien de temps ?

Usage (depuis la racine du projet, environnement activé) :
    python -m scripts.test_modele z-ai/glm-5.3-flash
    python -m scripts.test_modele z-ai/glm-5.3-flash --sans-reflexion
"""
import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

if len(sys.argv) < 2:
    print("Usage : python -m scripts.test_modele <identifiant_du_modele> [--sans-reflexion]")
    sys.exit(1)

modele = sys.argv[1]
sans_reflexion = "--sans-reflexion" in sys.argv

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
    timeout=120,
)

parametres = dict(
    model=modele,
    messages=[{"role": "user", "content": "Réponds en une phrase : quelle est la capitale du Maroc ?"}],
    max_tokens=300,
)
if sans_reflexion:
    # Option non vérifiée pour GLM : si elle est refusée, le message d'erreur l'indiquera.
    parametres["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

print(f"Modèle : {modele} | sans réflexion : {sans_reflexion} | délai max : 120 s")
debut = time.time()
try:
    r = client.chat.completions.create(**parametres)
except Exception as e:
    print(f"ÉCHEC après {time.time() - debut:.1f} s : {type(e).__name__} : {e}")
    sys.exit(1)

duree = time.time() - debut
m = r.choices[0].message
raisonnement = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None)
print(f"OK en {duree:.1f} s")
print("Réponse :", m.content)
print("Raisonnement renvoyé :", "oui" if raisonnement else "non")
print("Tokens générés :", r.usage.completion_tokens if r.usage else "inconnu")
