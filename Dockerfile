# Image de l'application OriziaBot (interface Streamlit + scripts Python).
# Neo4j tourne dans son propre conteneur (voir docker-compose.yml).
FROM python:3.12-slim

# Tesseract et le pack de langue française, pour lire les PDF scannés
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Le dossier data/ n'est pas copié dans l'image : il est monté depuis le dépôt (docker-compose.yml),
# pour que l'index, les extractions et les résultats restent sur la machine.

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
