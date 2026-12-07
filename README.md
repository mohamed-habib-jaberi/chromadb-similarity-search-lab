# ChromaDB Similarity Search Lab

## Objectif

Transformer des fiches structurées en descriptions textuelles, générer leurs embeddings et rechercher des profils proches d’une requête. Les métadonnées permettent d’ajouter des contraintes exactes, comme un département ou un minimum d’expérience.

Projet pédagogique adapté du lab IBM Skills Network « Similarity Search on Employee Records using Python and Chroma DB » (auteur : Wojciech “Victor” Fulmyk ; contributrice : Richa Arora). Ce README rassemble les étapes nécessaires pour utiliser et comprendre le projet. Le code est réparti en modules pour distinguer données, préparation, configuration et recherche. Les exercices sur les livres ont leur propre script de lancement.

## Organisation

```text
.
├── app.py                      # Interface Gradio locale
├── similarity_employeedata.py   # Lancement du lab employés
├── books_advanced_search.py     # Lancement des Practice Exercises
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── employees.json           # 15 employés du document
│   └── books.json               # 8 livres du document
└── lab_search/
    ├── __init__.py
    ├── interactive.py          # Recherche interactive et collections en cache
    ├── config.py               # Modèle, client Chroma et distance cosinus
    ├── data_loader.py          # Lecture des fichiers JSON
    ├── documents.py            # Construction des textes et métadonnées
    ├── employees.py            # Recherches du lab employés
    └── books.py                # Recherches des exercices livres
```

Les scripts de lancement coordonnent les étapes. Pour modifier un profil, éditer `data/employees.json`. Pour changer une requête ou un filtre, éditer `lab_search/employees.py` ou `lab_search/books.py`. Pour changer le modèle, éditer `lab_search/config.py`.

## Installation et lancement

Depuis ce dossier, avec Python 3.11 :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python similarity_employeedata.py
python books_advanced_search.py
```

Dans un nouveau terminal, réactiver l’environnement avec `source .venv/bin/activate`. Le premier lancement télécharge `all-MiniLM-L6-v2` et nécessite Internet.

Dans Skills Network sous Linux, le document demande PyTorch pour CPU. Avant d’installer les autres dépendances :

```bash
python3.11 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3.11 -m pip install -r requirements.txt
python3.11 similarity_employeedata.py
python3.11 books_advanced_search.py
```

Utiliser le même interpréteur pour installer les dépendances et lancer les scripts. Dans le terminal Skills Network décrit par le document, `python3` pointe vers Python 3.10 et ne voit pas les paquets installés pour Python 3.11.

## Interface Gradio

L’interface interactive est un ajout au lab : elle réutilise les données, les descriptions et la configuration Chroma existantes.

Dans votre environnement activé :

```bash
python -m pip install -r requirements.txt
python app.py
```

Après `python app.py`, attendre le message `Running on local URL` dans le terminal. Pour la session présentée dans les captures, l’adresse est [http://127.0.0.1:7861](http://127.0.0.1:7861).

```text
* Running on local URL: http://127.0.0.1:7861
```

Ouvrir cette URL dans le navigateur, puis sélectionner **Employees** ou **Books**. Gradio essaie normalement le port 7860 et peut choisir 7861 ou un autre port si celui-ci est occupé : utiliser toujours l’adresse réellement affichée dans le terminal. Cette URL fonctionne sur la machine où le serveur est lancé ; le dépôt GitHub contient le code mais ne lance pas l’application.

Laisser le terminal ouvert pendant l’utilisation. Arrêter le serveur avec **Ctrl+C**.

1. Choisir l’onglet **Employees** ou **Books**.
2. Sélectionner le mode : **Semantic search**, **Metadata filters** ou **Combined search**.
3. Saisir une requête pour les modes sémantique et combiné.
4. Choisir les filtres : département, ville et expérience pour les employés ; genre et note pour les livres.
5. Cliquer sur **Search employees** ou **Search books**. Les exemples remplissent les champs ; cliquer ensuite sur Search.
6. Lire le tableau : la distance cosinus est plus petite pour les résultats proches. En mode filtres, la distance est vide car il n’y a pas de classement sémantique.

Le mode sémantique ignore les filtres. Le mode filtres ignore la requête et affiche toutes les correspondances. Le nombre Top results s’applique aux modes sémantique et combiné. Le mode combiné applique les filtres exacts et classe les documents admissibles par proximité sémantique.

Les collections sont préparées lors de la première recherche puis réutilisées pendant la session. Le premier chargement du modèle peut prendre un moment. Si vous modifiez les JSON, redémarrez l’application pour recharger les données.

```mermaid
flowchart LR
    A[Champs Gradio] --> B[interactive.py : mode et filtres]
    B --> C[Collection employés ou livres]
    C --> D[query pour similarité ou get pour filtres]
    D --> E[Tableau de résultats]
```

Sources : [app.py](app.py) pour l’interface et [lab_search/interactive.py](lab_search/interactive.py) pour la recherche. Gradio est fixé à la version 6.10.0 et Hugging Face Hub à une version inférieure à 1.0 pour conserver la compatibilité avec les dépendances de ce lab.

## Parcours des données

```mermaid
flowchart TD
    A[Fichier JSON : employés ou livres] --> B[data_loader.py : charger les fiches]
    B --> C[documents.py : textes, IDs et métadonnées]
    D[config.py : modèle et collection Chroma] --> E[collection.add]
    C --> E
    E --> F[Embeddings générés automatiquement]
    F --> G[Collection en mémoire]
    G --> H[employees.py ou books.py]
    H --> I[Résultats affichés dans le terminal]
```

## Les étapes du processus, avec le code

### 1. Charger les données structurées

Source : [lab_search/data_loader.py](lab_search/data_loader.py).

```python
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_records(filename):
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
```

Le JSON devient une liste de dictionnaires Python. Chaque dictionnaire représente une fiche : ID, nom, rôle, compétences, expérience, etc. Le chemin calculé à partir du module permet de retrouver les données même si le terminal est ouvert ailleurs.

Les employés viennent de [data/employees.json](data/employees.json) et les livres de [data/books.json](data/books.json). Ces données sources restent sur disque ; elles sont distinctes de la collection Chroma temporaire.

### 2. Préparer le modèle et créer la collection

Source : [lab_search/config.py](lab_search/config.py).

```python
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.Client()
collection = client.create_collection(
    name="employee_collection",
    metadata={"description": "A collection for storing employees data"},
    embedding_function=ef,
    configuration={"hnsw": {"space": "cosine"}},
)
```

Cet extrait illustre la configuration utilisée par la fonction `create_collection(name, description)`. Le modèle transforme du texte en vecteurs de 384 nombres. Le premier lancement peut télécharger ses fichiers. La même fonction d’embedding sert aux documents et aux requêtes.

HNSW organise les vecteurs pour accélérer la recherche de voisins approximatifs. La distance cosinus compare leurs directions : une distance plus faible indique une plus grande proximité. `chromadb.Client()` utilise ici une collection en mémoire.

### 3. Transformer les fiches en descriptions textuelles

Source : [lab_search/documents.py](lab_search/documents.py).

```python
documents = []
for employee in employees:
    document = f"{employee['role']} with {employee['experience']} years of experience in {employee['department']}. "
    document += f"Skills: {employee['skills']}. Located in {employee['location']}. "
    document += f"Employment type: {employee['employment_type']}."
    documents.append(document)
```

Un modèle de texte doit recevoir une description, plutôt qu’un dictionnaire Python brut. On combine donc les attributs utiles pour comparer les profils : métier, compétences, expérience et localisation.

Pour les livres, la description combine titre, auteur, résumé, thèmes, cadre, genre et année. La façon de construire ce texte influence les résultats de similarité.

### 4. Conserver les IDs et les métadonnées

```python
keys = ("name", "department", "role", "experience", "location", "employment_type")
ids = [employee["id"] for employee in employees]
metadatas = [
    {key: employee[key] for key in keys}
    for employee in employees
]
```

Les trois listes doivent rester alignées : `ids[0]`, `documents[0]` et `metadatas[0]` décrivent le même employé. Chaque ID est unique.

La description sert à la recherche sémantique. Les métadonnées servent aux contraintes exactes : par exemple, `experience` reste un nombre pour permettre un filtre « au moins 8 ans ». Elles servent aussi à afficher le nom et le rôle dans les résultats.

### 5. Ajouter les documents et générer les embeddings

```python
collection.add(ids=ids, documents=documents, metadatas=metadatas)
print(f"Number of documents: {collection.count()}")
```

Il n’est pas nécessaire de calculer manuellement les vecteurs : Chroma appelle la fonction d’embedding configurée, puis stocke les vecteurs avec les textes, IDs et métadonnées. Le nombre attendu est **15 employés** ou **8 livres**.

`add()` ajoute de nouveaux enregistrements ; pour mettre à jour des IDs existants, utiliser une opération adaptée comme `update()` ou `upsert()`.

### 6. Exécuter une recherche sémantique

Source : [lab_search/employees.py](lab_search/employees.py).

```python
results = collection.query(
    query_texts=["Python developer with web development experience"],
    n_results=3,
)
```

Chroma transforme la requête en embedding avec le même modèle, puis renvoie les trois voisins les plus proches. `query_texts` est une liste : chaque texte correspond à une recherche indépendante.

Cette opération classe les profils par proximité sémantique ; elle n’impose pas que chaque résultat contienne littéralement le mot Python.

### 7. Appliquer des filtres exacts ou une recherche combinée

```python
engineering = collection.get(where={"department": "Engineering"})
senior = collection.get(where={"experience": {"$gte": 10}})
```

`get(where=...)` récupère les fiches qui satisfont les critères, sans les classer par similarité. Pour imposer ces critères tout en classant les résultats selon une requête, passer `where` à `query()` :

```python
results = collection.query(
    query_texts=["senior Python developer full-stack"],
    n_results=5,
    where={
        "$and": [
            {"experience": {"$gte": 8}},
            {"location": {"$in": ["San Francisco", "New York", "Seattle"]}},
        ]
    },
)
```

La recherche retient uniquement les fiches qui satisfont les filtres et classe leurs embeddings par proximité avec la requête. Elle peut renvoyer moins de cinq résultats si moins de cinq fiches satisfont les contraintes.

### 8. Lire les résultats et afficher les profils

```python
for i, (doc_id, document, distance) in enumerate(zip(
    results["ids"][0],
    results["documents"][0],
    results["distances"][0],
)):
    metadata = results["metadatas"][0][i]
    print(f"{metadata['name']} ({doc_id}) — Distance: {distance:.4f}")
```

`[0]` sélectionne les résultats de la première requête. `i` sélectionne un document dans cette liste. `zip()` associe son ID, sa description et sa distance. Les métadonnées au même indice permettent d’afficher son nom.

Pour `get()`, les résultats sont des listes plates : utiliser `results["metadatas"][i]`, sans `[0]`.

### 9. Relier les étapes dans le script de lancement

Sources : [similarity_employeedata.py](similarity_employeedata.py) et [books_advanced_search.py](books_advanced_search.py).

```python
records = load_records("employees.json")
collection = create_collection("employee_collection", "A collection for storing employees data")
ids, documents, metadatas = prepare_employees(records)
collection.add(ids=ids, documents=documents, metadatas=metadatas)
perform_advanced_search(collection)
```

Le script employés appelle ces étapes dans `main()`. Le script livres suit le même parcours avec `books.json`, `prepare_books()`, `book_collection` et `perform_book_search()`. Les deux collections sont séparées.

Le bloc `if __name__ == "__main__": main()` lance le programme lorsqu’on exécute directement son fichier.

## Trois façons de rechercher

| Opération | But | Résultats |
| --- | --- | --- |
| `collection.query(query_texts=[...])` | Trouver les documents proches du sens de la requête | Voisins classés par distance |
| `collection.get(where={...})` | Sélectionner des fiches selon des critères exacts | Fiches correspondantes, sans classement sémantique |
| `collection.query(query_texts=[...], where={...})` | Combiner proximité sémantique et contraintes exactes | Voisins répondant aux filtres |

### Exemple de recherche combinée

```python
results = collection.query(
    query_texts=["senior Python developer full-stack"],
    n_results=5,
    where={
        "$and": [
            {"experience": {"$gte": 8}},
            {"location": {"$in": ["San Francisco", "New York", "Seattle"]}}
        ]
    }
)
```

`$gte` signifie « supérieur ou égal ». `$in` accepte une valeur appartenant à une liste. `$and` impose toutes les conditions.

Les critères d’expérience et de localisation sont exacts. La présence de compétences Python est évaluée par similarité du texte ; cette requête ne garantit donc pas que chaque résultat possède explicitement la compétence Python.

## Recherches du lab employés

- Développeurs Python ayant de l’expérience en développement web.
- Profils de leadership et de management.
- Employés du département Engineering.
- Employés ayant au moins 10 ans d’expérience.
- Employés à San Francisco ou Los Angeles.
- Recherche sémantique de développeurs Python seniors avec filtres : au moins 8 ans d’expérience et localisation dans trois villes.

## Practice Exercises : livres

- Recherche sémantique d’aventures fantastiques et magiques.
- Filtre sur les genres Fantasy ou Science Fiction.
- Filtre sur les notes supérieures ou égales à 4.3.
- Recherche sémantique de thèmes dystopiques avec une note minimale de 4.0.

**Précisions sur le document fourni :** l’énoncé parle d’un filtre de note à 4.0, mais sa solution utilise 4.3 pour la recherche uniquement par note. Ce projet conserve 4.3 comme dans la solution. La recherche combinée évoque des livres dystopiques, mais son seul filtre exact porte sur la note : le genre Dystopian n’est pas imposé.

Les défis bonus (décennie, nombre de pages, thèmes multiples) restent des exercices à réaliser ; ils ne font pas partie des scripts fournis ici.

## Lire les résultats

Pour `query()`, les résultats sont regroupés par requête : `results["documents"][0]` contient les documents de la première requête. Les IDs, distances et métadonnées suivent le même ordre.

Pour `get()`, les listes sont plates : `results["metadatas"][i]` donne les métadonnées du document d’indice `i`.

**Une distance cosinus plus petite signifie une plus grande similarité.** Ce n’est pas un pourcentage. Demander les voisins les plus proches ne garantit pas leur pertinence : aucun seuil de distance n’est appliqué dans ces exemples.

## Choix d’organisation

- La fonction d’embedding est passée à l’argument `embedding_function` de `create_collection`; la configuration HNSW conserve `space="cosine"`.
- Le paramètre inutilisé `all_items` est retiré de la fonction de recherche employés ; le compteur utilise `collection.count()`.
- Les données et les exemples de recherche sont conservés. Les fonctions de recherche sont placées au niveau de leur module plutôt qu’à l’intérieur de `main()`.
- Les erreurs de préparation remontent avec leur traceback Python. La fonction de recherche employés conserve le traitement d’erreur fourni par le lab.

## Stockage et vérification

Les deux scripts utilisent `chromadb.Client()` : leurs collections sont en mémoire et recréées à chaque nouvelle exécution. Les JSON sont les données sources conservées sur disque.

Vérifications effectuées : syntaxe de tous les fichiers Python, chargement des deux jeux de données, nombre et unicité des IDs, construction des documents et conservation des valeurs numériques dans les métadonnées.

Les captures fournies par l’utilisateur le 7 décembre 2026 montrent une exécution du script employés sous Python 3.14.7 : la collection contient 15 documents et les recherches sémantiques, les filtres et la recherche combinée produisent des résultats. Cette exécution n’a pas été relancée par l’assistant. Les recherches interactives employés et livres ont ensuite été exécutées par l’assistant : filtres employés (6 résultats Engineering avec 10 ans ou plus), recherche sémantique (3 résultats), recherche combinée Dystopian avec note minimale de 4.0 (2 résultats), absence de correspondances et rejet d’une requête vide. La vérification des dépendances (`pip check`) passe. Les deux onglets Gradio ont été testés dans le navigateur : trois résultats employés et trois recommandations de livres sont affichés. Le script de lancement livres complet n’a pas été relancé séparément.

## Output — Exécution du lab employés

Captures fournies par l’utilisateur le 7 décembre 2026, après lancement de :

```bash
python -u similarity_employeedata.py
```

### Chargement du modèle et recherches sémantiques

La première capture montre le téléchargement du modèle, la création de `employee_collection`, l’ajout des **15 documents** et les résultats des recherches sur les développeurs Python et les profils de management.

![Output employés : chargement du modèle et recherches sémantiques](docs/images/employee-output-similarity.png)

### Filtres sur les métadonnées et recherche combinée

La deuxième capture montre **8 employés Engineering**, **6 employés avec au moins 10 ans d’expérience**, **3 employés à San Francisco ou Los Angeles**, puis **4 résultats** pour la recherche combinée avec les filtres d’expérience et de localisation.

![Output employés : filtres sur les métadonnées et recherche combinée](docs/images/employee-output-filters-combined.png)

Les messages `Failed to send telemetry event ...` sont visibles, mais n’empêchent pas cette exécution de produire les résultats affichés. Les distances mesurent la proximité des embeddings : les conditions numériques et géographiques sont exactes, tandis que la compétence Python est évaluée par similarité sémantique.

## Captures — Interface Gradio

Captures fournies par l’utilisateur le 7 décembre 2026, après l’intégration de Gradio. Pour ouvrir cette interface depuis le dossier du projet et l’environnement Python activé :

```bash
python -m pip install -r requirements.txt
python app.py
```

Ouvrir l’URL affichée dans le terminal : [http://127.0.0.1:7861](http://127.0.0.1:7861) dans la session illustrée. Les deux onglets utilisent la même URL.

### Onglet Employees : configuration d’une recherche

La capture présente la requête `Python developer with web development experience`, le mode **Combined search**, un maximum de **2 résultats** et un minimum de **5 ans d’expérience**. Aucun département ni ville spécifique n’est imposé (`All`). Le tableau et le statut sont encore vides dans cette capture ; cliquer sur **Search employees** pour lancer la recherche avec ces paramètres.

![Interface Gradio : recherche sur les employés](docs/images/gradio-employees-interface.png)

### Onglet Books : résultats d’une recherche

La requête `magical fantasy adventure with friendship and courage` retourne **3 résultats** :

| Livre | Distance cosinus |
| --- | --- |
| Harry Potter and the Philosopher’s Stone | 0.5385 |
| The Lord of the Rings | 0.6017 |
| The Hunger Games | 0.6631 |

Le mode **Combined search** est sélectionné, avec le genre `All` et une note minimale de `0` : ces filtres acceptent tous les livres du jeu de données. Les résultats sont donc classés selon leur proximité sémantique avec la requête. Une distance plus petite indique une plus grande similarité.

![Interface Gradio : résultats de recommandations de livres](docs/images/gradio-books-results.png)

## Code source complet

Les sections suivantes reproduisent le code actuel des modules. Les fichiers liés sont les sources à modifier ; les extraits du README servent à la lecture.

<details>
<summary>similarity_employeedata.py</summary>

Source : [similarity_employeedata.py](similarity_employeedata.py).

```python
"""Launch the employees lab example."""
import sys

print(f"Python {sys.version.split()[0]} — loading project modules...", flush=True)
from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_employees
from lab_search.employees import perform_advanced_search


def main():
    print("Loading dataset...", flush=True)
    records = load_records("employees.json")
    collection = create_collection("employee_collection", "A collection for storing employees data")
    print(f"Collection created: {collection.name}")
    ids, documents, metadatas = prepare_employees(records)
    # Store IDs, documents, and metadata; Chroma generates embeddings automatically.
    print("Generating document embeddings and adding records...", flush=True)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print("Collection contents:")
    print(f"Number of documents: {collection.count()}")
    print("Running employee searches...", flush=True)
    perform_advanced_search(collection)


if __name__ == "__main__":
    main()
```

</details>

<details>
<summary>books_advanced_search.py</summary>

Source : [books_advanced_search.py](books_advanced_search.py).

```python
"""Launch the books lab example."""
import sys

print(f"Python {sys.version.split()[0]} — loading project modules...", flush=True)
from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_books
from lab_search.books import perform_book_search


def main():
    print("Loading dataset...", flush=True)
    records = load_records("books.json")
    collection = create_collection("book_collection", "A collection for storing books data")
    print(f"Collection created: {collection.name}")
    ids, documents, metadatas = prepare_books(records)
    # Store IDs, documents, and metadata; Chroma generates embeddings automatically.
    print("Generating document embeddings and adding records...", flush=True)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print("Collection contents:")
    print(f"Number of documents: {collection.count()}")
    print("Running book searches...", flush=True)
    perform_book_search(collection)


if __name__ == "__main__":
    main()
```

</details>

<details>
<summary>lab_search/config.py</summary>

Source : [lab_search/config.py](lab_search/config.py).

```python
"""Shared Chroma and embedding configuration."""

MODEL_NAME = "all-MiniLM-L6-v2"


def create_collection(name, description):
    print("Importing Chroma DB...", flush=True)
    import chromadb
    from chromadb.utils import embedding_functions

    print("Loading SentenceTransformer model (first run may download files)...", flush=True)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    # Create an in-memory client; data is not persisted between script runs.
    print("Creating the in-memory Chroma collection...", flush=True)
    client = chromadb.Client()
    return client.create_collection(
        name=name,
        metadata={"description": description},
        embedding_function=ef,
        configuration={"hnsw": {"space": "cosine"}},
    )
```

</details>

<details>
<summary>lab_search/data_loader.py</summary>

Source : [lab_search/data_loader.py](lab_search/data_loader.py).

```python
"""Load JSON datasets relative to the project, independent of the working directory."""
import json
from pathlib import Path

# Locate the data folder from this file, regardless of the terminal directory.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_records(filename):
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
```

</details>

<details>
<summary>lab_search/documents.py</summary>

Source : [lab_search/documents.py](lab_search/documents.py).

```python
"""Build the lab text descriptions and filtering metadata."""


def prepare_employees(employees):
    documents = []
    for employee in employees:
        document = f"{employee['role']} with {employee['experience']} years of experience in {employee['department']}. "
        document += f"Skills: {employee['skills']}. Located in {employee['location']}. "
        document += f"Employment type: {employee['employment_type']}."
        documents.append(document)
    # Select structured attributes to retain for display and exact filtering.
    keys = ("name", "department", "role", "experience", "location", "employment_type")
    return ([r["id"] for r in employees], documents,
            [{key: r[key] for key in keys} for r in employees])


def prepare_books(books):
    documents = []
    for book in books:
        document = f"{book['title']} by {book['author']}. {book['description']} "
        document += f"Themes: {book['themes']}. Setting: {book['setting']}. "
        document += f"Genre: {book['genre']} published in {book['year']}."
        documents.append(document)
    keys = ("title", "author", "genre", "year", "rating", "pages")
    return ([r["id"] for r in books], documents,
            [{key: r[key] for key in keys} for r in books])
```

</details>

<details>
<summary>lab_search/employees.py</summary>

Source : [lab_search/employees.py](lab_search/employees.py).

```python
"""Search examples from the supplied IBM lab."""

def perform_advanced_search(collection):
    try:
        print('=== Similarity Search Examples ===')
        print('\n1. Searching for Python developers:')
        query_text = 'Python developer with web development experience'
        results = collection.query(query_texts=[query_text], n_results=3)
        print(f"Query: '{query_text}'")
        # A smaller cosine distance indicates a more similar result.
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     Role: {metadata['role']}, Department: {metadata['department']}")
            print(f'     Document: {document[:100]}...')
        print('\n2. Searching for leadership and management roles:')
        query_text = 'team leader manager with experience'
        results = collection.query(query_texts=[query_text], n_results=3)
        print(f"Query: '{query_text}'")
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     Role: {metadata['role']}, Experience: {metadata['experience']} years")
        print('\n=== Metadata Filtering Examples ===')
        print('\n3. Finding all Engineering employees:')
        results = collection.get(where={'department': 'Engineering'})
        print(f"Found {len(results['ids'])} Engineering employees:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['role']} ({metadata['experience']} years)")
        print('\n4. Finding employees with 10+ years experience:')
        results = collection.get(where={'experience': {'$gte': 10}})
        print(f"Found {len(results['ids'])} senior employees:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['role']} ({metadata['experience']} years)")
        print('\n5. Finding employees in California:')
        results = collection.get(where={'location': {'$in': ['San Francisco', 'Los Angeles']}})
        print(f"Found {len(results['ids'])} employees in California:")
        for (i, doc_id) in enumerate(results['ids']):
            metadata = results['metadatas'][i]
            print(f"  - {metadata['name']}: {metadata['location']}")
        print('\n=== Combined Search: Similarity + Metadata Filtering ===')
        print('\n6. Finding senior Python developers in major tech cities:')
        query_text = 'senior Python developer full-stack'
        results = collection.query(query_texts=[query_text], n_results=5, where={'$and': [{'experience': {'$gte': 8}}, {'location': {'$in': ['San Francisco', 'New York', 'Seattle']}}]})
        print(f"Query: '{query_text}' with filters (8+ years, major tech cities)")
        print(f"Found {len(results['ids'][0])} matching employees:")
        for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
            metadata = results['metadatas'][0][i]
            print(f"  {i + 1}. {metadata['name']} ({doc_id}) - Distance: {distance:.4f}")
            print(f"     {metadata['role']} in {metadata['location']} ({metadata['experience']} years)")
            print(f'     Document snippet: {document[:80]}...')
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            print(f'No documents found similar to "{query_text}"')
            return
        print(f'Top 3 similar documents to "{query_text}":')
        for i in range(min(3, len(results['ids'][0]))):
            doc_id = results['ids'][0][i]
            score = results['distances'][0][i]
            text = results['documents'][0][i]
            if not text:
                print(f' - ID: {doc_id}, Text: "Text not available", Score: {score:.4f}')
            else:
                print(f' - ID: {doc_id}, Text: "{text}", Score: {score:.4f}')
    except Exception as error:
        print(f'Error in advanced search: {error}')
```

</details>

<details>
<summary>lab_search/books.py</summary>

Source : [lab_search/books.py](lab_search/books.py).

```python
"""Search examples from the supplied IBM lab."""

def perform_book_search(collection):
    print('=== Book Similarity Search ===')
    print('\n1. Finding magical fantasy adventures:')
    results = collection.query(query_texts=['magical fantasy adventure with friendship and courage'], n_results=3)
    # A smaller cosine distance indicates a more similar result.
    for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
        metadata = results['metadatas'][0][i]
        print(f"  {i + 1}. {metadata['title']} by {metadata['author']} - Distance: {distance:.4f}")
    print('\n=== Metadata Filtering ===')
    print('\n2. Finding Fantasy and Science Fiction books:')
    results = collection.get(where={'genre': {'$in': ['Fantasy', 'Science Fiction']}})
    for (i, doc_id) in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['genre']} ({metadata['rating']}★)")
    print('\n3. Finding highly-rated books (4.3+):')
    results = collection.get(where={'rating': {'$gte': 4.3}})
    for (i, doc_id) in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['rating']}★")
    print('\n=== Combined Search ===')
    print('\n4. Finding highly-rated dystopian books:')
    results = collection.query(query_texts=['dystopian society control oppression future'], n_results=3, where={'rating': {'$gte': 4.0}})
    for (i, (doc_id, document, distance)) in enumerate(zip(results['ids'][0], results['documents'][0], results['distances'][0])):
        metadata = results['metadatas'][0][i]
        print(f"  {i + 1}. {metadata['title']} ({metadata['year']}) - {metadata['rating']}★")
        print(f'     Distance: {distance:.4f}')
```

</details>

<details>
<summary>lab_search/__init__.py</summary>

Source : [lab_search/__init__.py](lab_search/__init__.py).

```python
"""Chroma employee and book search lab."""
```

</details>

<details>
<summary>requirements.txt</summary>

Source : [requirements.txt](requirements.txt).

```text
chromadb==1.0.12
sentence-transformers==4.1.0
torch

gradio==6.10.0
huggingface-hub>=0.34,<1.0
```

</details>


<details>
<summary>app.py</summary>

Source : [app.py](app.py).

```python
"""Launch the local Gradio interface for employee and book searches."""
print("Loading Gradio interface...", flush=True)
import gradio as gr

from lab_search.data_loader import load_records
from lab_search.interactive import search_books, search_employees

MODES = ["Semantic search", "Metadata filters", "Combined search"]


def employee_search(*args):
    try:
        return search_employees(*args)
    except Exception as error:
        raise gr.Error(str(error)) from error


def book_search(*args):
    try:
        return search_books(*args)
    except Exception as error:
        raise gr.Error(str(error)) from error


def build_app():
    employees = load_records("employees.json")
    books = load_records("books.json")
    with gr.Blocks(title="ChromaDB Similarity Search Lab") as demo:
        gr.Markdown("# ChromaDB Similarity Search Lab\nExplore 15 employee profiles and 8 books.")
        gr.Markdown("Choose semantic search, exact metadata filters, or combine both. "
                    "Semantic search ignores the filter controls; metadata mode ignores the query. "
                    "The first search loads the embedding model and may take a moment.")
        with gr.Tab("Employees"):
            query = gr.Textbox(label="Search query", value="Python developer with web development experience")
            with gr.Row():
                mode = gr.Dropdown(MODES, value="Combined search", label="Search mode")
                limit = gr.Slider(1, 15, value=3, step=1, label="Top results (semantic / combined)")
            with gr.Row():
                department = gr.Dropdown(["All"] + sorted({r["department"] for r in employees}), value="All", label="Department")
                location = gr.Dropdown(["All"] + sorted({r["location"] for r in employees}), value="All", label="Location")
                experience = gr.Slider(0, 20, value=0, step=1, label="Minimum experience (years)")
            button = gr.Button("Search employees", variant="primary")
            status = gr.Textbox(label="Search status", interactive=False)
            output = gr.Dataframe(headers=["ID", "Name", "Role", "Department", "Experience", "Location", "Distance", "Description"], interactive=False, label="Results")
            inputs = [query, mode, limit, department, location, experience]
            button.click(employee_search, inputs, [output, status], api_name="search_employees", concurrency_limit=1, concurrency_id="chroma_search")
            gr.Examples([
                ["Python developer with web development experience", "Semantic search", 3, "All", "All", 0],
                ["team leader manager with experience", "Combined search", 3, "Engineering", "All", 8],
                ["", "Metadata filters", 3, "Engineering", "All", 10],
            ], inputs, label="Employee examples")
        with gr.Tab("Books"):
            query = gr.Textbox(label="Search query", value="magical fantasy adventure with friendship and courage")
            with gr.Row():
                mode = gr.Dropdown(MODES, value="Combined search", label="Search mode")
                limit = gr.Slider(1, 8, value=3, step=1, label="Top results (semantic / combined)")
                genre = gr.Dropdown(["All"] + sorted({r["genre"] for r in books}), value="All", label="Genre")
                rating = gr.Slider(0, 5, value=0, step=0.1, label="Minimum rating")
            button = gr.Button("Search books", variant="primary")
            status = gr.Textbox(label="Search status", interactive=False)
            output = gr.Dataframe(headers=["ID", "Title", "Author", "Genre", "Year", "Rating", "Distance", "Description"], interactive=False, label="Results")
            inputs = [query, mode, limit, genre, rating]
            button.click(book_search, inputs, [output, status], api_name="search_books", concurrency_limit=1, concurrency_id="chroma_search")
            gr.Examples([
                ["magical fantasy adventure with friendship and courage", "Semantic search", 3, "All", 0],
                ["dystopian society control oppression future", "Combined search", 3, "Dystopian", 4],
                ["", "Metadata filters", 3, "Fantasy", 4.3],
            ], inputs, label="Book examples")
    return demo


if __name__ == "__main__":
    build_app().queue().launch(server_name="127.0.0.1", share=False)
```

</details>

<details>
<summary>lab_search/interactive.py</summary>

Source : [lab_search/interactive.py](lab_search/interactive.py).

```python
"""Reusable search operations for the interactive interface."""
from functools import lru_cache

from lab_search.config import create_collection
from lab_search.data_loader import load_records
from lab_search.documents import prepare_books, prepare_employees


@lru_cache(maxsize=2)
def get_collection(dataset):
    records = load_records(f"{dataset}.json")
    prepare = prepare_employees if dataset == "employees" else prepare_books
    collection = create_collection(f"{dataset}_interactive", f"Interactive {dataset} search")
    ids, documents, metadatas = prepare(records)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def search(dataset, query, mode, limit, conditions):
    collection = get_collection(dataset)
    where = None
    if mode != "Semantic search" and conditions:
        where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    candidates = collection.get(**({"where": where} if where else {}))
    if not candidates["ids"]:
        return [], "No records match these filters."
    if mode == "Metadata filters":
        records = zip(candidates["ids"], candidates["documents"], candidates["metadatas"])
        matches = [(doc_id, document, metadata, None) for doc_id, document, metadata in records]
        return matches, f"{len(matches)} records match the filters. No similarity ranking."
    if not query.strip():
        raise ValueError("Enter a query for semantic search.")
    results = collection.query(
        query_texts=[query.strip()], n_results=min(int(limit), len(candidates["ids"])),
        **({"where": where} if where else {}),
    )
    matches = list(zip(results["ids"][0], results["documents"][0],
                       results["metadatas"][0], results["distances"][0]))
    return matches, f"{len(matches)} results. Lower cosine distance means greater similarity."


def search_employees(query, mode, limit, department, location, experience):
    conditions = [{"experience": {"$gte": int(experience)}}]
    if department != "All":
        conditions.append({"department": department})
    if location != "All":
        conditions.append({"location": location})
    matches, status = search("employees", query, mode, limit, conditions)
    rows = [[doc_id, m["name"], m["role"], m["department"], m["experience"],
             m["location"], round(distance, 4) if distance is not None else None, document]
            for doc_id, document, m, distance in matches]
    return rows, status


def search_books(query, mode, limit, genre, rating):
    conditions = [{"rating": {"$gte": float(rating)}}]
    if genre != "All":
        conditions.append({"genre": genre})
    matches, status = search("books", query, mode, limit, conditions)
    rows = [[doc_id, m["title"], m["author"], m["genre"], m["year"], m["rating"],
             round(distance, 4) if distance is not None else None, document]
            for doc_id, document, m, distance in matches]
    return rows, status
```

</details>
