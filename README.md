# OriziaBot : plateforme de gestion des connaissances (Knowledge Graph et LLM)

Projet de fin d'études du Master Data Engineering (EHTP).
La plateforme lit des documents d'entreprise (Word, PDF, PDF scannés par OCR), en extrait un graphe de connaissances stocké dans Neo4j, et répond à des questions en langage naturel en combinant le graphe (GraphRAG) et la recherche dans le texte (RAG), avec explication de la réponse à partir du graphe.

Le corpus est fictif : 30 procédures d'une banque fictive, **Orizia**, réparties en cinq domaines (IT, sécurité IT, achats et logistique, finance, RH). Les personnes, outils, projets, seuils et délais sont inventés.

## Fonctionnement

```
documents (data/raw) → lecture et OCR → extraction par le LLM (JSON) → chargement dans Neo4j
                                      ↘ découpage en passages → index vectoriel
question → routeur LangGraph : relations → graphe | contenu → RAG | mixte → les deux → réponse avec sources
```

- Interface : application Streamlit (discussion, page Explorer par type de nœud, page Administration protégée par mot de passe).
- API : FastAPI, première route `GET /etat` (état du système).
- Modèles : API NVIDIA (analyse, rédaction, embeddings). **Une clé d'API NVIDIA est nécessaire** pour poser des questions et pour reconstruire l'index.

## Démarrage avec Docker (recommandé)

Prérequis : Docker Desktop.

1. Copier `.env.example` en `.env` et renseigner `NEO4J_PASSWORD` (8 caractères minimum) et `NVIDIA_API_KEY`.
2. Construire et lancer les trois services (Neo4j, application, API). Le premier build dure plusieurs minutes (jusqu'à 20 minutes) :
   ```bash
   docker compose up -d --build
   ```
3. Charger le graphe dans Neo4j (à partir des JSON fournis dans `data/extracted/json`) :
   ```bash
   docker compose run --rm app python -m src.graph.chargement --vider
   ```
4. Ouvrir :
   - application : http://localhost:8501
   - état du système : http://localhost:8000/etat (ajouter `?tester_nvidia=true` pour tester les modèles) ; documentation de l'API : http://localhost:8000/docs
   - Neo4j : http://localhost:7474 (utilisateur `neo4j`, mot de passe du `.env`)

Arrêt : `docker compose down`. Ne jamais ajouter `-v` : cela supprimerait le graphe.

## Démarrage sans Docker

Prérequis : Python 3.12, Tesseract avec le pack français (`tesseract --list-langs` doit afficher `fra`), et Neo4j (`docker compose up -d neo4j`).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate      Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py                 # application
uvicorn src.api.main:app                 # API
```

## Reconstruire les données depuis les documents

Chaque étape lit la sortie de la précédente. À lancer depuis la racine du dépôt, `.venv` activé.

| Étape | Commande | Sortie |
|---|---|---|
| Lecture et OCR | `python -m src.ingestion.lire_documents` | `data/extracted/<référence>_*.txt` |
| Extraction par le LLM | `python -m src.graph.extraction` (ou `... IT-02` pour une procédure) | `data/extracted/json/<référence>.json` |
| Simulation du chargement | `python -m src.graph.chargement --simulation` | bilan, rien n'est écrit |
| Chargement dans Neo4j | `python -m src.graph.chargement --vider` (efface puis recharge) | graphe |
| Index vectoriel | `python -m src.retrieval.indexation` | `data/index/` |

OCR : les pages scannées sont lues une première fois ; si la confiance moyenne de Tesseract est inférieure à 80, la page est relue après prétraitement de l'image.

## Évaluation

100 questions (70 avec réponse, 30 sans) dans `data/evaluation/questions_100.csv`.

```bash
python -m src.evaluation.executer_questions --mode hybride --etiquette essai   # pose les questions
python -m src.evaluation.noter_questions --mode hybride --etiquette essai      # notation automatique, relecture humaine possible
python -m src.evaluation.comparer_series --series hybride,rag,graphe           # comparaison des séries
python -m src.evaluation.comparer RH-05                                        # rappel de l'extraction d'une procédure
```

Les résultats des séries déjà exécutées sont dans `data/evaluation/`.

## Structure

```
app/             application Streamlit (discussion, Explorer, Administration)
src/api/         API FastAPI
src/ingestion/   lecture des documents et OCR
src/graph/       extraction par le LLM et chargement dans Neo4j
src/retrieval/   index vectoriel et recherche dans le texte
src/agent/       routeur et orchestration (LangGraph), recherche dans le graphe
src/admin/       ajout, remplacement et suppression de procédures
src/evaluation/  banc d'évaluation
data/raw/        documents du corpus
data/referentiel annuaire du personnel, procédures, projets, alias
data/reference/  relations de référence pour l'évaluation
docs/            schéma du graphe
scripts/         scripts utilitaires (tests des modèles NVIDIA, vérification de Neo4j)
tests/           tests automatiques
```

## Limites connues

- Les réponses dépendent d'un service externe (API NVIDIA). Vérifier son état avec `http://localhost:8000/etat?tester_nvidia=true`. La liste des modèles disponibles avec une clé s'obtient avec `python -m scripts.lister_modeles`.
- Les modèles sont ceux des résultats du mémoire ; changer de modèle d'embeddings oblige à reconstruire l'index.
- Les trois scans les plus dégradés (ACH-01, RH-05, SEC-01) restent moins bien extraits que les autres documents.
