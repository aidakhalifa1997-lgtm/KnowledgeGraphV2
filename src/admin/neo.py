"""Connexion à Neo4j pour la partie administration."""
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
_driver = None


def _pilote():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                                       auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD")))
    return _driver


def requete(cypher: str, **params) -> list[dict]:
    """Exécute une requête Cypher et retourne les lignes sous forme de dictionnaires."""
    with _pilote().session() as session:
        return [ligne.data() for ligne in session.run(cypher, **params)]


def ecrire(fonction):
    """Exécute fonction(tx) dans UNE transaction : toutes les écritures réussissent, ou aucune n'est faite."""
    with _pilote().session() as session:
        return session.execute_write(fonction)
