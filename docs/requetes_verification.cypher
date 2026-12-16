// Requêtes de vérification du graphe (à coller dans http://localhost:7474). Lecture seule.

// 1. Nombre de relations dans le graphe (chiffre du tableau de bord)
MATCH ()-[r]->() RETURN count(r) AS relations;

// 2. Nombre de « lignes » au sens du bilan de chargement : une par relation et par procédure source.
//    Comparé au résultat 1, il montre l'effet de MERGE (une relation citée par plusieurs procédures
//    n'est écrite qu'une fois, avec la liste de ses sources).
MATCH ()-[r]->() RETURN sum(size(coalesce(r.sources, []))) AS lignes_par_source;

// 3. Relations citées par plusieurs procédures, par type
MATCH ()-[r]->() WHERE size(coalesce(r.sources, [])) > 1
RETURN type(r) AS type, count(r) AS relations, sum(size(r.sources) - 1) AS doublons_fusionnes
ORDER BY doublons_fusionnes DESC;

// 4. Relations sans source (ne devraient pas exister)
MATCH ()-[r]->() WHERE r.sources IS NULL OR size(r.sources) = 0 RETURN type(r) AS type, count(r) AS n;

// 5. Nœuds isolés (sans aucune relation), par type
MATCH (n) WHERE NOT (n)--() RETURN labels(n)[0] AS type, count(n) AS n;
