# Image commune à l'application (Streamlit) et à l'API (FastAPI) d'OriziaBot.
FROM python:3.12-slim

ENV PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Tesseract et son pack de langue française : nécessaires à l'OCR des procédures scannées.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Les dépendances d'abord : cette couche n'est reconstruite que si requirements.txt change.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Le code. Les données (data/) et le fichier .env ne sont pas copiés : voir .dockerignore et docker-compose.yml.
COPY . .
