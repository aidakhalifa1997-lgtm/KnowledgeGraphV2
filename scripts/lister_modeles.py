"""Liste les modèles de génération (hors embeddings, etc.) disponibles avec ta clé NVIDIA.
    python -m scripts.lister_modeles
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.getenv("NVIDIA_API_KEY"), timeout=60)
exclus = ("embed", "rerank", "retriev", "vlm", "vision", "guard", "safety", "parse", "clip", "reward", "image", "audio", "speech", "tts", "asr")
for nom in sorted(m.id for m in client.models.list().data):
    if not any(x in nom.lower() for x in exclus):
        print(nom)
