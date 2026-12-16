# OriziaBot : Knowledge Graph et LLM pour les procédures d'entreprise

Projet de fin d'études du Master Data Engineering (EHTP).
La plateforme lit des procédures (Word, PDF natifs et PDF scannés), en extrait les entités et les relations avec un LLM guidé par un schéma, construit un graphe de connaissances dans Neo4j, indexe le texte pour une recherche vectorielle, puis répond aux questions en langage naturel. Un routeur (LangGraph) choisit pour chaque question la recherche dans le graphe, dans le texte, ou les deux.

## Données

Corpus fictif de 30 procédures d'une banque fictive, **Orizia** (IT, sécurité IT, achats et logistique, finance, RH). Les personnes, outils, projets, seuils et délais sont inventés.

| Dossier | Contenu | Versionné |
|---|---|---|
| `data/raw/` | les 30 procédures (`.docx`, PDF natifs, PDF scannés `*_scan_*`) | oui |
| `data/referentiel/` | noms officiels et alias, annuaire du personnel, projets, titres | oui |
| `data/reference/` | vérité terrain de l'extraction (sert seulement à l'évaluation) | oui |
| `data/evaluation/` | 100 questions, résultats et notations des séries | oui |
| `data/index/passages.json` | passages découpés pour la recherche vectorielle | oui |
| `data/index/vecteurs.npy` | vecteurs des passages | non (recalculé) |
| `data/extracted/` | texte lu et JSON d'extraction du LLM | non (recalculé) |

Le schéma du graphe est décrit dans [docs/schema_graphe.md](docs/schema_graphe.md).

## 1. Installation

Prérequis : Docker Desktop, Python 3.12 ou plus récent, et pour lire les scans en local, Tesseract avec le français (`tesseract --list-langs` doit afficher `fra`).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate      Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

Copier `.env.example` en `.env` et renseigner au minimum `NEO4J_PASSWORD` (8 caractères minimum) et `NVIDIA_API_KEY`. Le fichier `.env.example` indique aussi les modèles de la configuration évaluée. Le fichier `.env` n'est jamais versionné.

## 2. Démarrer Neo4j (ou toute la plateforme)

```bash
docker compose up -d neo4j          # Neo4j seul, l'application tourne en local
python -m scripts.verifier_neo4j    # vérifie la connexion
```

Interface web de Neo4j : http://localhost:7474 (utilisateur `neo4j`, mot de passe du `.env`).

Pour tout lancer dans Docker (Neo4j et l'application, Tesseract compris) :

```bash
docker compose up -d --build        # puis http://localhost:8501
```

Le dossier `data/` est monté dans le conteneur : l'index, les extractions et les résultats restent sur la machine.

## 3. Construire le graphe et l'index

Les étapes marquées « API » appellent le service NVIDIA (coût et quotas).

```bash
python -m src.ingestion.lire_documents          # 1. texte des 30 procédures -> data/extracted/*.txt
python -m src.graph.extraction                  # 2. API : entités et relations -> data/extracted/json/*.json
python -m src.evaluation.comparer               # 3. qualité de l'extraction (rappel, précision par relation)
python -m src.graph.chargement --simulation     # 4. bilan sans rien écrire (rapprochements, quarantaine)
python -m src.graph.chargement                  # 5. écriture dans Neo4j (relançable sans doublons)
python -m src.retrieval.indexation              # 6. API : vecteurs des passages -> data/index/
```

`NVIDIA_MODEL` sert à la fois à l'extraction et à l'analyse des questions : pour refaire l'extraction avec le modèle d'origine, remettre `NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b` le temps de l'étape 2.

## 4. Lancer l'application

```bash
streamlit run app/app.py
```

Trois pages : la discussion avec OriziaBot, l'exploration du graphe, et l'administration (ajout, remplacement et suppression d'une procédure). La page d'administration est protégée par `ADMIN_PASSWORD` s'il est renseigné dans `.env`.

## 5. Évaluation

```bash
python -m src.evaluation.executer_questions --mode hybride --etiquette ana-ultra   # API : 100 questions
python -m src.evaluation.noter_questions --mode hybride --etiquette ana-ultra      # notation automatique
python -m src.evaluation.comparer_series --series hybride_ana-ultra,rag,graphe     # tableau comparatif
python -m src.evaluation.analyser_resultats                                        # tests et analyses (sans API)
```

`analyser_resultats` calcule l'accord entre relecture humaine et notation automatique (kappa de Cohen), le test de McNemar exact entre séries (global et par catégorie), la matrice de confusion du routage et la justesse des citations. Il écrit `data/evaluation/analyse_statistique.txt` et ne modifie aucun autre fichier.

Relecture humaine : dans `notation_100_<série>.csv`, remplir la colonne `verdict_humain` (correct, partiel, faux, refus, refus_correct, hallucination), puis relancer `noter_questions` et `comparer_series`. Les verdicts humains sont conservés d'une exécution à l'autre.

## 6. Vérifications

```bash
pytest                                              # tests automatiques (aucun appel à l'API ni à Neo4j)
python -m scripts.expliquer_ecart_relations         # lignes préparées contre relations après MERGE
python -m scripts.expliquer_ecart_relations --neo4j # même chose, comparé au contenu réel de Neo4j
```

Le bilan du chargement compte une ligne par relation et par procédure source ; Neo4j ne garde qu'une relation par triplet (sujet, type, objet), avec la liste de ses sources. Les requêtes de [docs/requetes_verification.cypher](docs/requetes_verification.cypher) montrent la même chose directement dans Neo4j.

## Structure

```
app/             interface Streamlit (discussion, exploration, administration)
src/ingestion/   lecture des documents et OCR
src/graph/       extraction par le LLM et chargement dans Neo4j
src/retrieval/   indexation et recherche vectorielle
src/agent/       routeur, recherche dans le graphe et rédaction (LangGraph)
src/admin/       ajout, remplacement et suppression d'une procédure
src/evaluation/  banc d'évaluation
scripts/         scripts de diagnostic
tests/           tests automatiques
docs/            schéma du graphe, requêtes de vérification
```
